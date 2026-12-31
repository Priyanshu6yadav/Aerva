//! Unified error types for the Aerva autonomous agent.
//!
//! Using [`thiserror`] gives every subsystem (LLM client, tools, voice pipeline,
//! memory store, and configuration) strongly typed, zero-overhead error variants
//! that compose cleanly with `?` and produce clear diagnostic messages.

use thiserror::Error;

/// Top-level error enum covering all Aerva runtime failures.
#[derive(Debug, Error)]
pub enum AervaError {
    /// Failed to communicate with the local Ollama server or decode its response.
    #[error("LLM error: {0}")]
    Llm(String),

    /// A tool failed to execute or received invalid arguments.
    #[error("Tool '{tool}' failed: {message}")]
    Tool {
        /// Canonical name of the tool that failed.
        tool: String,
        /// Human-readable reason for failure.
        message: String,
    },

    /// A requested action was blocked by Aerva's safety guardrails.
    #[error("Safety policy blocked action: {0}")]
    SafetyBlocked(String),

    /// HTTP networking or HTML extraction failure.
    #[error("Web error: {0}")]
    Web(String),

    /// Configuration file or environment variable error.
    #[error("Configuration error: {0}")]
    Config(String),

    /// Audio, wake-word, VAD, STT, or TTS pipeline failure.
    #[error("Voice pipeline error: {0}")]
    Voice(String),

    /// Persistent memory store read/write failure.
    #[error("Memory error: {0}")]
    Memory(String),

    /// Underlying filesystem or process I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// URL parsing or validation error.
    #[error("Invalid URL: {0}")]
    Url(#[from] url::ParseError),

    /// HTTP client error returned by `reqwest`.
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
}

/// Convenience alias used throughout Aerva modules.
pub type Result<T> = std::result::Result<T, AervaError>;
