//! Modular tool registry and execution framework for Aerva.
//!
//! Every capability exposed to the autonomous agent implements the async [`Tool`] trait.
//! Tools are registered inside [`ToolRegistry`], validated against timeouts and safety
//! guardrails, and invoked uniformly by name with JSON arguments.

pub mod filesystem;
pub mod system;
pub mod vision;
pub mod web;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, warn};

use crate::config::AervaConfig;
use crate::error::{AervaError, Result};
use crate::llm::OllamaClient;
use crate::memory::MemoryStore;

/// Shared runtime dependencies available to every tool during execution.
#[derive(Clone)]
pub struct ToolContext {
    /// Read-only runtime configuration.
    pub config: Arc<AervaConfig>,
    /// Reusable Ollama HTTP client (used by synthesis tools such as `research_web`).
    pub llm: OllamaClient,
    /// Persistent local JSON memory store.
    pub memory: Arc<MemoryStore>,
    /// Reusable HTTP client for web search & webpage fetching.
    pub http: reqwest::Client,
}

/// Structured tool invocation parsed from the agent's reasoning output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    /// Canonical tool identifier (e.g. `"open_app"`, `"search_web"`).
    pub tool: String,
    /// Tool-specific arguments as a JSON object.
    #[serde(default)]
    pub args: Value,
}

/// Outcome returned after executing a tool.
#[derive(Debug, Clone)]
pub struct ToolOutput {
    /// Plain-text observation fed back into the agent loop or shown to the user.
    pub content: String,
    /// If `true`, this tool's output is already a complete user-facing answer
    /// and the agent may return it directly without another LLM call.
    pub is_final: bool,
}

impl ToolOutput {
    /// Observation intended for further reasoning inside the ReAct loop.
    pub fn observation(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_final: false,
        }
    }

    /// Direct final answer ready to present to the user immediately.
    pub fn direct(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_final: true,
        }
    }
}

/// Uniform interface for all autonomous agent tools.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Unique canonical tool name (snake_case).
    fn name(&self) -> &'static str;

    /// Concise description shown in the agent's system prompt.
    fn description(&self) -> &'static str;

    /// Compact argument specification shown in the agent's system prompt.
    fn parameters_hint(&self) -> &'static str;

    /// Execute the tool asynchronously with validated JSON arguments.
    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput>;
}

/// Registry holding all enabled tools and enforcing per-call timeouts.
pub struct ToolRegistry {
    tools: BTreeMap<&'static str, Arc<dyn Tool>>,
}

impl ToolRegistry {
    /// Create a registry populated with all built-in Aerva tools.
    pub fn with_defaults() -> Self {
        let mut registry = Self {
            tools: BTreeMap::new(),
        };

        // macOS & system telemetry tools
        registry.register(system::OpenAppTool);
        registry.register(system::OpenUrlTool);
        registry.register(system::GetTimeTool);
        registry.register(system::SystemInfoTool);
        registry.register(system::CpuUsageTool);
        registry.register(system::MemoryUsageTool);
        registry.register(system::DiskUsageTool);
        registry.register(system::NetworkStatusTool);
        registry.register(system::NetworkQualityTool);

        // Web research tools
        registry.register(web::SearchWebTool);
        registry.register(web::ReadWebpageTool);

        // Screen perception & OCR tools
        registry.register(vision::CaptureScreenTool);
        registry.register(vision::ScreenOcrTool);

        // Autonomous filesystem, memory, and guarded shell tools
        registry.register(filesystem::ReadFileTool);
        registry.register(filesystem::WriteFileTool);
        registry.register(filesystem::ListDirTool);
        registry.register(filesystem::RunShellTool);
        registry.register(RememberTool);
        registry.register(RecallTool);

        registry
    }

    /// Register a new tool implementation.
    pub fn register<T: Tool + 'static>(&mut self, tool: T) {
        self.tools.insert(tool.name(), Arc::new(tool));
    }

    /// Return a formatted catalog of all tools for injection into the LLM system prompt.
    pub fn prompt_catalog(&self) -> String {
        self.tools
            .values()
            .map(|t| format!("- {}: {} Args: {}", t.name(), t.description(), t.parameters_hint()))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Return the number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Return `true` when no tools are registered.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Execute a named tool with the configured timeout.
    pub async fn execute(&self, ctx: &ToolContext, call: &ToolCall) -> Result<ToolOutput> {
        let tool = self.tools.get(call.tool.as_str()).ok_or_else(|| AervaError::Tool {
            tool: call.tool.clone(),
            message: format!("Unknown tool '{}'.", call.tool),
        })?;

        let timeout = Duration::from_secs(ctx.config.agent.tool_timeout_secs);
        debug!(tool = call.tool, args = %call.args, "Executing tool");

        match tokio::time::timeout(timeout, tool.execute(ctx, &call.args)).await {
            Ok(res) => res,
            Err(_) => {
                warn!(tool = call.tool, timeout_secs = timeout.as_secs(), "Tool timed out");
                Err(AervaError::Tool {
                    tool: call.tool.clone(),
                    message: format!("Timed out after {}s.", timeout.as_secs()),
                })
            }
        }
    }
}

/// Extract a required string field from a JSON argument object.
pub(crate) fn require_str<'a>(tool: &str, args: &'a Value, field: &str) -> Result<&'a str> {
    args.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AervaError::Tool {
            tool: tool.to_string(),
            message: format!("Missing or empty required string argument '{field}'."),
        })
}

/// Save a persistent fact or user preference to `~/.aerva/memory.json`.
pub struct RememberTool;

#[async_trait]
impl Tool for RememberTool {
    fn name(&self) -> &'static str {
        "remember"
    }

    fn description(&self) -> &'static str {
        "Save a persistent fact or preference in local long-term memory."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"key": "string", "value": "string"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let key = require_str(self.name(), args, "key")?;
        let value = require_str(self.name(), args, "value")?;
        ctx.memory.remember(key, value).await?;
        Ok(ToolOutput::observation(format!(
            "Saved memory '{key}' = '{value}'."
        )))
    }
}

/// Retrieve stored facts from `~/.aerva/memory.json`.
pub struct RecallTool;

#[async_trait]
impl Tool for RecallTool {
    fn name(&self) -> &'static str {
        "recall"
    }

    fn description(&self) -> &'static str {
        "Search or recall facts stored in local long-term memory."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"query": "optional string"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let query = args.get("query").and_then(Value::as_str).unwrap_or("");
        let matches = ctx.memory.search(query).await;
        if matches.is_empty() {
            return Ok(ToolOutput::observation("No matching memory entries found."));
        }
        let formatted = matches
            .into_iter()
            .map(|(k, v)| format!("- {k}: {}", v.value))
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolOutput::observation(formatted))
    }
}
