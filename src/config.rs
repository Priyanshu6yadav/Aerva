//! Runtime configuration for Aerva.
//!
//! Configuration is loaded in three layered steps (later layers override earlier ones):
//! 1. Built-in defaults tuned for a **Mac mini M4** running local Ollama (`qwen3:1.7b`).
//! 2. Optional TOML file at `./aerva.toml` or `~/.aerva/aerva.toml`.
//! 3. Environment variables prefixed with `AERVA_` (e.g. `AERVA_MODEL=qwen3:4b`).
//!
//! Zero external runtime dependencies are required; the struct is serialized/deserialized
//! once at startup and shared read-only via `&AervaConfig` or `Arc<AervaConfig>`.

use std::env;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{AervaError, Result};

/// Complete configuration for the Aerva autonomous AI agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AervaConfig {
    /// Local Ollama LLM configuration.
    pub llm: LlmConfig,
    /// Autonomous ReAct agent loop settings.
    pub agent: AgentConfig,
    /// Voice pipeline settings (wake word, VAD, Whisper STT, macOS TTS).
    pub voice: VoiceConfig,
    /// Web search and page extraction limits.
    pub web: WebConfig,
    /// Safety guardrails for autonomous execution.
    pub safety: SafetyConfig,
    /// Local paths for models, screenshots, and persistent memory.
    pub paths: PathsConfig,
}

/// Local Ollama server & model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// Base URL for the local Ollama HTTP API.
    pub ollama_host: String,
    /// Default model tag (fast and memory-efficient on Apple Silicon M4).
    pub model: String,
    /// Disable Qwen3 chain-of-thought reasoning tags for lower latency.
    pub think: bool,
    /// Sampling temperature (lower = more deterministic tool selection).
    pub temperature: f32,
    /// HTTP timeout in seconds per LLM inference call.
    pub timeout_secs: u64,
}

/// Autonomous reasoning loop parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentConfig {
    /// Maximum tool-execution iterations per user goal (prevents runaway loops).
    pub max_steps: usize,
    /// Maximum conversation turns kept in short-term RAM context.
    pub max_history_turns: usize,
    /// Per-tool execution timeout in seconds.
    pub tool_timeout_secs: u64,
}

/// Voice input/output pipeline settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceConfig {
    /// Human-readable wake phrase label.
    pub wake_word_label: String,
    /// Key emitted by the custom `aerva.onnx` wake-word model.
    pub wake_word_key: String,
    /// Audio sample rate in Hz (OpenWakeWord & Whisper expect 16 kHz mono PCM).
    pub sample_rate: u32,
    /// Wake-word chunk size in samples (1280 samples @ 16 kHz = 80 ms).
    pub wake_chunk_size: usize,
    /// Wake-word detection threshold `[0.0, 1.0]`.
    pub wake_threshold: f32,
    /// Minimum consecutive chunks above threshold before triggering (noise immunity).
    pub wake_patience: usize,
    /// Cooldown duration in milliseconds after a wake-word trigger.
    pub wake_debounce_ms: u64,
    /// VAD chunk size in samples (512 samples @ 16 kHz = 32 ms).
    pub vad_chunk_size: usize,
    /// Normalized RMS energy threshold for speech detection.
    pub vad_threshold: f32,
    /// Trailing silence duration (seconds) required to finish recording.
    pub silence_duration_secs: f32,
    /// Hard cap on recording duration (seconds) per utterance.
    pub max_recording_secs: f32,
    /// Optional macOS `say` voice name (e.g. `"Samantha"`, `"Daniel"`, `"Rishi"`).
    pub tts_voice: Option<String>,
    /// Optional macOS `say` speaking rate in words per minute.
    pub tts_rate: Option<u32>,
    /// Optional path/command name for Whisper CLI (`whisper-cli` or `whisper`).
    pub whisper_cmd: String,
    /// Whisper model name or path (used when invoking Whisper CLI).
    pub whisper_model: String,
}

/// Web search & reading configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebConfig {
    /// Maximum number of DuckDuckGo search results to retrieve.
    pub max_search_results: usize,
    /// Maximum number of top result pages fetched concurrently during research.
    pub max_pages_to_read: usize,
    /// Character cap per fetched webpage (protects small LLM context windows).
    pub max_chars_per_page: usize,
    /// HTTP timeout in seconds per webpage request.
    pub request_timeout_secs: u64,
}

/// Safety guardrails governing autonomous tool execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SafetyConfig {
    /// Whether the `run_shell` tool is allowed to execute shell commands.
    /// Defaults to `false` for safe autonomous operation; opt in via config/env.
    pub allow_shell_tool: bool,
    /// Whether file writes outside the working directory are blocked.
    pub restrict_files_to_workspace: bool,
    /// Allowed URL schemes when opening or fetching URLs.
    pub allowed_url_schemes: Vec<String>,
}

/// Filesystem paths used by Aerva.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    /// Path to the custom wake-word ONNX model (`models/aerva.onnx`).
    pub wake_word_model: PathBuf,
    /// Directory where macOS screenshots are saved.
    pub screenshots_dir: PathBuf,
    /// File path for persistent JSON long-term memory.
    pub memory_file: PathBuf,
    /// Workspace root for safe autonomous file operations.
    pub workspace_dir: PathBuf,
}

impl Default for AervaConfig {
    fn default() -> Self {
        Self {
            llm: LlmConfig::default(),
            agent: AgentConfig::default(),
            voice: VoiceConfig::default(),
            web: WebConfig::default(),
            safety: SafetyConfig::default(),
            paths: PathsConfig::default(),
        }
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            ollama_host: "http://127.0.0.1:11434".to_string(),
            model: "qwen3:1.7b".to_string(),
            think: false,
            temperature: 0.2,
            timeout_secs: 90,
        }
    }
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_steps: 5,
            max_history_turns: 12,
            tool_timeout_secs: 45,
        }
    }
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            wake_word_label: "Hey Aerva".to_string(),
            wake_word_key: "aerva".to_string(),
            sample_rate: 16_000,
            wake_chunk_size: 1_280,
            wake_threshold: 0.75,
            wake_patience: 2,
            wake_debounce_ms: 1_500,
            vad_chunk_size: 512,
            vad_threshold: 0.015,
            silence_duration_secs: 0.8,
            max_recording_secs: 10.0,
            tts_voice: None,
            tts_rate: None,
            whisper_cmd: "whisper-cli".to_string(),
            whisper_model: "base.en".to_string(),
        }
    }
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            max_search_results: 5,
            max_pages_to_read: 3,
            max_chars_per_page: 8_000,
            request_timeout_secs: 10,
        }
    }
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            allow_shell_tool: false,
            restrict_files_to_workspace: true,
            allowed_url_schemes: vec!["http".to_string(), "https".to_string()],
        }
    }
}

impl Default for PathsConfig {
    fn default() -> Self {
        let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let home_aerva = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".aerva");

        Self {
            wake_word_model: cwd.join("models").join("aerva.onnx"),
            screenshots_dir: cwd.join("screenshots"),
            memory_file: home_aerva.join("memory.json"),
            workspace_dir: cwd,
        }
    }
}

impl AervaConfig {
    /// Load configuration from built-in defaults, optional `aerva.toml`, and `AERVA_*` env vars.
    pub fn load() -> Result<Self> {
        let mut cfg = Self::default();

        // Check project-local config first, then user global config in ~/.aerva/aerva.toml.
        let candidates = [
            PathBuf::from("aerva.toml"),
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".aerva")
                .join("aerva.toml"),
        ];

        for path in &candidates {
            if path.is_file() {
                cfg = Self::load_from_file(path)?;
                break;
            }
        }

        cfg.apply_env_overrides();
        Ok(cfg)
    }

    /// Parse a TOML configuration file into [`AervaConfig`].
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        toml::from_str(&raw).map_err(|e| {
            AervaError::Config(format!("Failed to parse {}: {e}", path.display()))
        })
    }

    /// Apply `AERVA_*` environment variable overrides for quick runtime tuning.
    pub fn apply_env_overrides(&mut self) {
        if let Ok(val) = env::var("AERVA_OLLAMA_HOST") {
            self.llm.ollama_host = val;
        }
        if let Ok(val) = env::var("AERVA_MODEL") {
            self.llm.model = val;
        }
        if let Ok(val) = env::var("AERVA_MAX_STEPS") {
            if let Ok(parsed) = val.parse::<usize>() {
                self.agent.max_steps = parsed.max(1);
            }
        }
        if let Ok(val) = env::var("AERVA_ALLOW_SHELL") {
            self.safety.allow_shell_tool = matches!(
                val.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            );
        }
        if let Ok(val) = env::var("AERVA_TTS_VOICE") {
            if !val.trim().is_empty() {
                self.voice.tts_voice = Some(val);
            }
        }
        if let Ok(val) = env::var("AERVA_WAKE_THRESHOLD") {
            if let Ok(parsed) = val.parse::<f32>() {
                self.voice.wake_threshold = parsed.clamp(0.1, 0.99);
            }
        }
    }

    /// Return the default screenshot output path (`<screenshots_dir>/screen.png`).
    pub fn screenshot_path(&self) -> PathBuf {
        self.paths.screenshots_dir.join("screen.png")
    }
}
