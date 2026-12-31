//! Lightweight async HTTP + SSE Avatar Popup Server for Aerva.
//!
//! Built directly on `tokio::net::TcpListener` so it adds **zero extra crate
//! dependencies** and compiles in seconds with a tiny memory footprint on
//! Mac mini M4.
//!
//! Endpoints:
//! - `GET  /`            → 3D Three.js avatar viewer (`assets/avatar/index.html`)
//! - `GET  /model.glb`   → streams `ImageToStl.com_Tasha 5.2.glb` (or `assets/avatar/character.glb`)
//! - `GET  /api/events`  → Server-Sent Events (SSE) stream of live avatar state changes
//! - `POST /api/state`   → trigger avatar state (`idle|listening|thinking|speaking|hidden`)
//! - `POST /api/chat`    → run a command through [`AervaAgent`] and animate the avatar

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, Mutex};
use tracing::{debug, info, warn};

use crate::agent::{AervaAgent, RouteOutcome};
use crate::error::Result;
use crate::voice::speaker;

/// Event broadcast over SSE (`/api/events`) to pop up and animate the 3D character.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvatarEvent {
    /// One of `"idle"`, `"listening"`, `"thinking"`, `"speaking"`, or `"hidden"`.
    pub state: String,
    /// Optional subtitle text shown below the avatar.
    #[serde(default)]
    pub message: String,
}

/// Request body for `POST /api/chat`.
#[derive(Debug, Deserialize)]
struct ChatRequest {
    message: String,
}

/// Shared state held across concurrent HTTP connections.
struct ServerState {
    agent: Mutex<AervaAgent>,
    tx: broadcast::Sender<AvatarEvent>,
    html_path: PathBuf,
    model_path: PathBuf,
    speak_replies: bool,
}

/// Locate the avatar GLB model inside the repository (prefers `assets/avatar/character.glb`,
/// then `ImageToStl.com_Tasha 5.2.glb` at repo root).
pub fn find_avatar_model() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("assets/avatar/character.glb"),
        PathBuf::from("ImageToStl.com_Tasha 5.2.glb"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

/// Start the Aerva Avatar HTTP + SSE server on `bind_addr` (e.g. `127.0.0.1:7878`).
pub async fn run_avatar_server(
    agent: AervaAgent,
    bind_addr: &str,
    speak_replies: bool,
    open_browser: bool,
) -> Result<()> {
    let html_path = PathBuf::from("assets/avatar/index.html");
    let model_path = find_avatar_model().unwrap_or_else(|| PathBuf::from("ImageToStl.com_Tasha 5.2.glb"));
    let (tx, _) = broadcast::channel::<AvatarEvent>(32);

    let state = Arc::new(ServerState {
        agent: Mutex::new(agent),
        tx,
        html_path,
        model_path: model_path.clone(),
        speak_replies,
    });

    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr: SocketAddr = listener.local_addr()?;
    let url = format!("http://{local_addr}");

    println!("Aerva 3D Avatar Server running at {url}");
    println!("Model: {} (found: {})", model_path.display(), model_path.is_file());
    println!("Press Ctrl+C to stop.");

    if open_browser && cfg!(target_os = "macos") {
        let _ = tokio::process::Command::new("open").arg(&url).spawn();
    }

    loop {
        let (stream, peer) = listener.accept().await?;
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(stream, state).await {
                debug!(%peer, error = %err, "Connection closed");
            }
        });
    }
}

/// Handle a single HTTP/1.1 connection (supports SSE streaming for `/api/events`).
async fn handle_connection(mut stream: TcpStream, state: Arc<ServerState>) -> Result<()> {
    let mut buf = vec![0u8; 16_384];
    let n = stream.read(&mut buf).await?;
    if n == 0 {
        return Ok(());
    }

    let raw = String::from_utf8_lossy(&buf[..n]);
    let mut lines = raw.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let full_path = parts.next().unwrap_or("/");
    let path = full_path.split('?').next().unwrap_or("/");

    // Extract body after blank line separator for POST requests.
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.trim())
        .unwrap_or("");

    debug!(method, path, "Avatar HTTP request");

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            serve_file(&mut stream, &state.html_path, "text/html; charset=utf-8").await?;
        }
        ("GET", "/model.glb") => {
            serve_file(&mut stream, &state.model_path, "model/gltf-binary").await?;
        }
        ("GET", "/api/events") => {
            serve_sse(&mut stream, state.tx.subscribe()).await?;
        }
        ("POST", "/api/state") => {
            match serde_json::from_str::<AvatarEvent>(body) {
                Ok(evt) => {
                    info!(state = %evt.state, "Broadcasting avatar state");
                    let _ = state.tx.send(evt);
                    write_json(&mut stream, "200 OK", r#"{"ok":true}"#).await?;
                }
                Err(err) => {
                    let msg = format!(r#"{{"ok":false,"error":"{err}"}}"#);
                    write_json(&mut stream, "400 Bad Request", &msg).await?;
                }
            }
        }
        ("POST", "/api/chat") => {
            let Ok(req) = serde_json::from_str::<ChatRequest>(body) else {
                write_json(&mut stream, "400 Bad Request", r#"{"error":"invalid JSON"}"#).await?;
                return Ok(());
            };

            let _ = state.tx.send(AvatarEvent {
                state: "thinking".to_string(),
                message: "Thinking…".to_string(),
            });

            let (reply, voice_cfg) = {
                let mut agent = state.agent.lock().await;
                let voice_cfg = agent.tool_context().config.voice.clone();
                let reply = match agent.route_command(&req.message).await {
                    Ok(RouteOutcome::Reply(r)) => r,
                    Ok(RouteOutcome::Exit) => "Going back to standby.".to_string(),
                    Err(e) => {
                        warn!(error = %e, "Agent error handling avatar chat");
                        format!("Sorry, I hit an error: {e}")
                    }
                };
                (reply, voice_cfg)
            };

            let _ = state.tx.send(AvatarEvent {
                state: "speaking".to_string(),
                message: reply.clone(),
            });

            if state.speak_replies {
                let spoken = reply.clone();
                tokio::spawn(async move {
                    let _ = speaker::speak(&spoken, &voice_cfg).await;
                });
            }

            let resp_json = serde_json::json!({ "reply": reply }).to_string();
            write_json(&mut stream, "200 OK", &resp_json).await?;
        }
        ("OPTIONS", _) => {
            let header = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\n\r\n";
            stream.write_all(header.as_bytes()).await?;
        }
        _ => {
            write_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#).await?;
        }
    }

    Ok(())
}

/// Stream a static file with an explicit MIME type.
async fn serve_file(stream: &mut TcpStream, path: &Path, content_type: &str) -> Result<()> {
    match tokio::fs::read(path).await {
        Ok(bytes) => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                bytes.len()
            );
            stream.write_all(header.as_bytes()).await?;
            stream.write_all(&bytes).await?;
        }
        Err(_) => {
            write_json(stream, "404 Not Found", r#"{"error":"file not found"}"#).await?;
        }
    }
    Ok(())
}

/// Stream Server-Sent Events (SSE) until the client disconnects.
async fn serve_sse(stream: &mut TcpStream, mut rx: broadcast::Receiver<AvatarEvent>) -> Result<()> {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(header.as_bytes()).await?;

    // Send initial idle state immediately so the client syncs on connect.
    let init = "data: {\"state\":\"idle\",\"message\":\"\"}\n\n";
    stream.write_all(init.as_bytes()).await?;

    while let Ok(evt) = rx.recv().await {
        if let Ok(json) = serde_json::to_string(&evt) {
            let frame = format!("data: {json}\n\n");
            if stream.write_all(frame.as_bytes()).await.is_err() {
                break;
            }
        }
    }
    Ok(())
}

/// Write a compact JSON HTTP response.
async fn write_json(stream: &mut TcpStream, status: &str, body: &str) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    Ok(())
}
