//! Async HTTP client for the local Ollama inference server.
//!
//! Why direct HTTP instead of a heavy SDK wrapper?
//! - Zero Python/FFI overhead and full connection pooling via `reqwest`
//! - Explicit timeouts and structured errors when Ollama isn't running
//! - Works identically with `qwen3:1.7b`, `qwen3:4b`, `llama3.2`, or any local model
//!   accelerated by Apple Metal on Mac mini M4.

use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::config::LlmConfig;
use crate::error::{AervaError, Result};

/// A single chat message sent to or received from Ollama `/api/chat`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    /// One of `"system"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// Plain-text content of the message.
    pub content: String,
}

impl ChatMessage {
    /// Construct a system instruction message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    /// Construct a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    /// Construct an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Request payload for Ollama's `/api/chat` endpoint.
#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    think: bool,
    options: OllamaOptions,
}

/// Generation options sent with each request.
#[derive(Debug, Serialize)]
struct OllamaOptions {
    temperature: f32,
}

/// Response payload from Ollama's `/api/chat` endpoint.
#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: ChatMessage,
}

/// Lightweight health payload returned by Ollama's `/api/tags` endpoint.
#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaModelInfo>,
}

/// Metadata for a single locally installed Ollama model.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaModelInfo {
    /// Model name/tag, e.g. `"qwen3:1.7b"`.
    pub name: String,
}

/// Reusable async client for communicating with a local Ollama server.
#[derive(Debug, Clone)]
pub struct OllamaClient {
    http: Client,
    host: String,
    model: String,
    think: bool,
    temperature: f32,
}

impl OllamaClient {
    /// Create a new [`OllamaClient`] from [`LlmConfig`].
    pub fn new(cfg: &LlmConfig) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs))
            .pool_max_idle_per_host(4)
            .build()?;

        Ok(Self {
            http,
            host: cfg.ollama_host.trim_end_matches('/').to_string(),
            model: cfg.model.clone(),
            think: cfg.think,
            temperature: cfg.temperature,
        })
    }

    /// Return the configured model tag (e.g. `"qwen3:1.7b"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Return the configured Ollama base URL.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Send a multi-turn chat request to Ollama and return the assistant reply.
    pub async fn chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let url = format!("{}/api/chat", self.host);
        let payload = OllamaChatRequest {
            model: &self.model,
            messages,
            stream: false,
            think: self.think,
            options: OllamaOptions {
                temperature: self.temperature,
            },
        };

        debug!(model = %self.model, messages = messages.len(), "Calling Ollama /api/chat");

        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                AervaError::Llm(format!(
                    "Could not reach Ollama at {} ({e}). Is `ollama serve` running?",
                    self.host
                ))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(AervaError::Llm(format!(
                "Ollama returned HTTP {status}: {body}"
            )));
        }

        let parsed: OllamaChatResponse = resp
            .json()
            .await
            .map_err(|e| AervaError::Llm(format!("Failed to decode Ollama response: {e}")))?;

        Ok(parsed.message.content.trim().to_string())
    }

    /// Check whether Ollama is reachable and list locally installed models.
    pub async fn health_check(&self) -> Result<Vec<OllamaModelInfo>> {
        let url = format!("{}/api/tags", self.host);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .map_err(|e| AervaError::Llm(format!("Ollama unreachable at {}: {e}", self.host)))?;

        if !resp.status().is_success() {
            return Err(AervaError::Llm(format!(
                "Ollama health check returned HTTP {}",
                resp.status()
            )));
        }

        let tags: OllamaTagsResponse = resp.json().await?;
        Ok(tags.models)
    }
}
