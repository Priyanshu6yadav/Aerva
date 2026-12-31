//! Aerva v1.0 — Autonomous local-first AI agent in Rust for Mac mini M4.
//!
//! Run `aerva` (or `aerva chat`) for an interactive REPL session, or use a
//! dedicated subcommand:
//! - `aerva ask "<goal>"` — single-shot autonomous task execution
//! - `aerva voice [--audio file.wav]` — voice mode with Whisper CLI + macOS `say`
//! - `aerva status` — system telemetry & Ollama health diagnostics
//! - `aerva ocr [image.png]` — capture/read screen text with bounding boxes
//! - `aerva search "<query>"` — concurrent web research with source citations

mod agent;
mod avatar;
mod config;
mod error;
mod llm;
mod memory;
mod tools;
mod voice;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use tokio::io::{self, AsyncBufReadExt, BufReader};
use tracing_subscriber::EnvFilter;

use crate::agent::{AervaAgent, RouteOutcome, AERVA_VERSION};
use crate::config::AervaConfig;
use crate::llm::OllamaClient;
use crate::memory::MemoryStore;
use crate::tools::system;
use crate::tools::vision;
use crate::tools::web;

/// Command-line interface for Aerva.
#[derive(Debug, Parser)]
#[command(
    name = "aerva",
    version = AERVA_VERSION,
    about = "Autonomous local-first AI agent in Rust, optimized for Mac mini M4."
)]
struct Cli {
    /// Enable verbose debug logging (`RUST_LOG=debug`).
    #[arg(short, long, global = true)]
    verbose: bool,

    /// Subcommand to execute (defaults to interactive `chat` mode).
    #[command(subcommand)]
    command: Option<Commands>,
}

/// Available Aerva CLI subcommands.
#[derive(Debug, Subcommand)]
enum Commands {
    /// Interactive chat REPL with autonomous multi-step tool execution.
    Chat,
    /// Execute a single goal autonomously and print the result.
    Ask {
        /// Natural-language task or question for Aerva.
        goal: String,
    },
    /// Launch voice mode ("Hey Aerva") with optional Whisper WAV transcription.
    Voice {
        /// Optional WAV file to transcribe using `whisper-cli`.
        #[arg(long)]
        audio: Option<PathBuf>,
    },
    /// Show hardware telemetry, memory, disk, network, and Ollama health.
    Status,
    /// Capture the screen (on macOS) and run local OCR with bounding boxes.
    Ocr {
        /// Optional path to an existing screenshot/image file.
        path: Option<PathBuf>,
    },
    /// Run concurrent web search, page extraction, and local LLM synthesis.
    Search {
        /// Search query to research.
        query: String,
    },
    /// Launch the 3D Avatar popup & web dashboard server (works on Mac & phone).
    Serve {
        /// Address and port to bind (use `0.0.0.0:7878` to access from your phone on Wi-Fi).
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: String,
        /// Speak replies aloud using macOS `say`.
        #[arg(long)]
        speak: bool,
        /// Automatically open the avatar window in the default browser on macOS.
        #[arg(long)]
        open: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_logging(cli.verbose);

    // Load layered configuration: defaults -> aerva.toml -> AERVA_* env vars.
    let cfg = Arc::new(AervaConfig::load()?);
    let llm = OllamaClient::new(&cfg.llm)?;
    let memory = Arc::new(MemoryStore::open(&cfg.paths.memory_file)?);
    let mut agent = AervaAgent::new(Arc::clone(&cfg), llm.clone(), memory)?;

    match cli.command.unwrap_or(Commands::Chat) {
        Commands::Chat => run_chat_repl(&mut agent, &cfg).await?,
        Commands::Ask { goal } => match agent.route_command(&goal).await? {
            RouteOutcome::Reply(reply) => println!("{reply}"),
            RouteOutcome::Exit => println!("Goodbye!"),
        },
        Commands::Voice { audio } => {
            voice::listener::run_voice_loop(&mut agent, &cfg.voice, audio.as_deref()).await?;
        }
        Commands::Status => run_status_report(&llm, &agent).await,
        Commands::Ocr { path } => run_ocr_command(&cfg, path).await?,
        Commands::Search { query } => {
            let ctx = agent.tool_context();
            let answer = web::research_web(
                &ctx.http,
                &ctx.llm,
                &query,
                cfg.web.max_search_results,
                cfg.web.max_pages_to_read,
                cfg.web.max_chars_per_page,
                cfg.web.request_timeout_secs,
            )
            .await?;
            println!("{answer}");
        }
        Commands::Serve { bind, speak, open } => {
            avatar::run_avatar_server(agent, &bind, speak, open).await?;
        }
    }

    Ok(())
}

/// Configure structured tracing output respecting `RUST_LOG` or `--verbose`.
fn init_logging(verbose: bool) {
    let filter = if verbose {
        EnvFilter::new("aerva=debug,info")
    } else {
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("aerva=warn"))
    };

    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

/// Interactive terminal chat loop (Rust upgrade of the original `main.py`).
async fn run_chat_repl(agent: &mut AervaAgent, cfg: &AervaConfig) -> Result<()> {
    println!(
        "Aerva v{AERVA_VERSION} (Rust) ready | model: {} | tools: {} | max_steps: {}",
        cfg.llm.model,
        agent.registry().len(),
        cfg.agent.max_steps
    );
    println!("Type 'help' for commands or 'exit' to quit.\n");

    let stdin = BufReader::new(io::stdin());
    let mut lines = stdin.lines();

    loop {
        print!("You: ");
        std::io::stdout().flush().ok();

        let Some(line) = lines.next_line().await? else {
            println!("\nAerva: Goodbye!");
            break;
        };

        match agent.route_command(&line).await? {
            RouteOutcome::Reply(reply) => println!("Aerva: {reply}\n"),
            RouteOutcome::Exit => {
                println!("Aerva: Goodbye!");
                break;
            }
        }
    }

    Ok(())
}

/// Print a concise system health and Ollama connectivity report.
async fn run_status_report(llm: &OllamaClient, agent: &AervaAgent) {
    println!("=== Aerva v{AERVA_VERSION} System Status ===");
    println!("Hardware : {}", system::collect_system_info().await);
    println!("CPU      : {}", system::collect_cpu_usage().await);
    println!("Memory   : {}", system::collect_memory_usage().await);
    println!("Disk     : {}", system::collect_disk_usage().await);
    println!("Network  : {}", system::collect_network_status().await);
    println!("Tools    : {} registered", agent.registry().len());

    match llm.health_check().await {
        Ok(models) => {
            let names = if models.is_empty() {
                "(no models pulled yet)".to_string()
            } else {
                models
                    .into_iter()
                    .map(|m| m.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            println!(
                "Ollama   : ONLINE ({}) | active: {} | installed: {}",
                llm.host(),
                llm.model(),
                names
            );
        }
        Err(err) => {
            println!("Ollama   : OFFLINE ({err})");
        }
    }
}

/// Run local screen capture (macOS) + OCR and display recognized text elements.
async fn run_ocr_command(cfg: &AervaConfig, custom_path: Option<PathBuf>) -> Result<()> {
    let target = match custom_path {
        Some(p) => p,
        None => {
            let default_path = cfg.screenshot_path();
            if cfg!(target_os = "macos") {
                vision::capture_screen(&default_path).await?
            } else {
                default_path
            }
        }
    };

    let elements = vision::extract_text_from_image(&target).await?;
    println!("{}", vision::format_ocr_elements(&elements));
    Ok(())
}
