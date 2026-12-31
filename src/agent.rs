//! Autonomous ReAct (Reason -> Act -> Observe) agent engine for Aerva.
//!
//! Architecture highlights:
//! - **Fast-path deterministic router**: instant zero-LLM responses for core identity
//!   commands (`hello`, `status`, `version`, `help`, `exit`) and direct `open <site/url>`.
//! - **Bounded short-term memory**: keeps only the latest `max_history_turns` exchanges
//!   in a [`VecDeque`] so RAM usage remains flat during always-on operation.
//! - **Long-term memory injection**: pulls relevant facts from `~/.aerva/memory.json`
//!   into the system prompt so Aerva remembers your preferences across restarts.
//! - **Dual-format tool decision parser**: understands both structured JSON tool calls
//!   (`{"tool":"...","args":{...}}`) and legacy single-line commands (`OPEN_APP:Safari`,
//!   `SEARCH_WEB:...`, `GET_CPU_USAGE`, etc.), making small local models like `qwen3:1.7b`
//!   dramatically more reliable.

use std::collections::VecDeque;
use std::sync::Arc;

use serde_json::json;
use tracing::{debug, info, warn};

use crate::config::AervaConfig;
use crate::error::Result;
use crate::llm::{ChatMessage, OllamaClient};
use crate::memory::MemoryStore;
use crate::tools::system::resolve_website_alias;
use crate::tools::{ToolCall, ToolContext, ToolRegistry};

/// Current Aerva version string.
pub const AERVA_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Outcome of routing a user command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteOutcome {
    /// Reply text to print/speak to the user.
    Reply(String),
    /// User requested to exit the session.
    Exit,
}

/// Core stateful autonomous AI agent.
pub struct AervaAgent {
    config: Arc<AervaConfig>,
    llm: OllamaClient,
    registry: ToolRegistry,
    memory: Arc<MemoryStore>,
    ctx: ToolContext,
    history: VecDeque<ChatMessage>,
}

impl AervaAgent {
    /// Initialize a new [`AervaAgent`] with shared config, LLM client, tools, and memory.
    pub fn new(
        config: Arc<AervaConfig>,
        llm: OllamaClient,
        memory: Arc<MemoryStore>,
    ) -> Result<Self> {
        let http = reqwest::Client::builder()
            .pool_max_idle_per_host(6)
            .build()?;

        let ctx = ToolContext {
            config: Arc::clone(&config),
            llm: llm.clone(),
            memory: Arc::clone(&memory),
            http,
        };

        Ok(Self {
            config,
            llm,
            registry: ToolRegistry::with_defaults(),
            memory,
            ctx,
            history: VecDeque::new(),
        })
    }

    /// Access the underlying [`ToolContext`] (e.g. for CLI subcommands like `status` or `ocr`).
    pub fn tool_context(&self) -> &ToolContext {
        &self.ctx
    }

    /// Access the registered tools catalog.
    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    /// Route a command through fast-path rules first, falling back to the autonomous agent loop.
    pub async fn route_command(&mut self, raw_command: &str) -> Result<RouteOutcome> {
        let command = raw_command.trim();
        if command.is_empty() {
            return Ok(RouteOutcome::Reply("Please enter a command.".to_string()));
        }

        let lower = command.to_ascii_lowercase();

        // Instant zero-latency deterministic commands.
        match lower.as_str() {
            "hello" | "hi" | "hey" => {
                return Ok(RouteOutcome::Reply("Hello! How can I help you?".to_string()));
            }
            "name" | "what is your name" => {
                return Ok(RouteOutcome::Reply("I am Aerva.".to_string()));
            }
            "who are you" => {
                return Ok(RouteOutcome::Reply(
                    "I am your autonomous local AI assistant running in Rust.".to_string(),
                ));
            }
            "creator" | "who created you" => {
                return Ok(RouteOutcome::Reply(
                    "I was created by Priyanshu as a local AI assistant.".to_string(),
                ));
            }
            "status" => {
                return Ok(RouteOutcome::Reply(format!(
                    "All systems are running normally. {} tools loaded, model: {}.",
                    self.registry.len(),
                    self.llm.model()
                )));
            }
            "version" => {
                return Ok(RouteOutcome::Reply(format!(
                    "I am running Aerva v{AERVA_VERSION} (Rust)."
                )));
            }
            "help" => {
                return Ok(RouteOutcome::Reply(format!(
                    "Fast commands: hello, name, who are you, creator, status, version, help, exit.\n\
                     Ask me anything else and I'll autonomously plan & execute tools.\n\n\
                     Available tools:\n{}",
                    self.registry.prompt_catalog()
                )));
            }
            "exit" | "quit" | "stop" | "that's all" | "that is all" => {
                return Ok(RouteOutcome::Exit);
            }
            _ => {}
        }

        // Fast-path `open <known website or direct domain>` without paying LLM latency.
        if let Some(target) = lower.strip_prefix("open ").map(str::trim) {
            if let Some(url) = resolve_website_alias(target) {
                info!(tool = "open_url", url, "Fast-path website launch");
                let call = ToolCall {
                    tool: "open_url".to_string(),
                    args: json!({ "url": url }),
                };
                let out = self.registry.execute(&self.ctx, &call).await?;
                return Ok(RouteOutcome::Reply(out.content));
            }
            if target.contains('.') && !target.contains(' ') {
                info!(tool = "open_url", target, "Fast-path direct URL launch");
                let call = ToolCall {
                    tool: "open_url".to_string(),
                    args: json!({ "url": target }),
                };
                let out = self.registry.execute(&self.ctx, &call).await?;
                return Ok(RouteOutcome::Reply(out.content));
            }
        }

        // Otherwise engage the autonomous multi-step ReAct agent loop.
        let reply = self.run_autonomous_loop(command).await?;
        Ok(RouteOutcome::Reply(reply))
    }

    /// Execute the bounded ReAct (Reason -> Act -> Observe) loop for an arbitrary goal.
    async fn run_autonomous_loop(&mut self, goal: &str) -> Result<String> {
        let max_steps = self.config.agent.max_steps;
        let memory_summary = self.memory.format_for_prompt(20).await;
        let system_prompt = build_agent_system_prompt(&self.registry.prompt_catalog(), &memory_summary);

        // Build scratchpad for this single autonomous goal.
        let mut messages: Vec<ChatMessage> = Vec::with_capacity(self.history.len() + max_steps * 2 + 2);
        messages.push(ChatMessage::system(system_prompt));
        messages.extend(self.history.iter().cloned());
        messages.push(ChatMessage::user(goal));

        let mut final_answer: Option<String> = None;

        for step in 1..=max_steps {
            debug!(step, max_steps, "Agent reasoning step");

            let model_output = match self.llm.chat(&messages).await {
                Ok(text) => text,
                Err(err) => {
                    warn!(error = %err, "LLM unavailable during autonomous loop");
                    return Ok(format!(
                        "I couldn't reach my local AI model ({}). Error: {err}",
                        self.llm.model()
                    ));
                }
            };

            debug!(step, output = %model_output, "Model output");

            if let Some(call) = parse_tool_call(&model_output) {
                info!(step, tool = %call.tool, args = %call.args, "Agent selected tool");

                match self.registry.execute(&self.ctx, &call).await {
                    Ok(tool_out) if tool_out.is_final => {
                        final_answer = Some(tool_out.content);
                        break;
                    }
                    Ok(tool_out) => {
                        // Feed observation back so the agent can reason over the result next step.
                        messages.push(ChatMessage::assistant(model_output));
                        messages.push(ChatMessage::user(format!(
                            "OBSERVATION from {}:\n{}\n\n\
                             Use this observation to continue. Call another tool using JSON if needed, \
                             or reply directly to the user with the final answer.",
                            call.tool, tool_out.content
                        )));
                    }
                    Err(err) => {
                        warn!(step, tool = %call.tool, error = %err, "Tool execution error");
                        messages.push(ChatMessage::assistant(model_output));
                        messages.push(ChatMessage::user(format!(
                            "TOOL_ERROR from {}:\n{err}\n\n\
                             Either try a different approach or explain the issue clearly to the user.",
                            call.tool
                        )));
                    }
                }
            } else {
                // Model answered directly (or emitted NONE).
                let cleaned = strip_none_prefix(&model_output);
                final_answer = Some(cleaned);
                break;
            }
        }

        let answer = final_answer.unwrap_or_else(|| {
            "I reached my maximum autonomous reasoning steps before finishing. \
             Try breaking the task into smaller requests or increasing AERVA_MAX_STEPS."
                .to_string()
        });

        self.push_history(goal, &answer);
        Ok(answer)
    }

    /// Append a completed user/assistant exchange while keeping RAM bounded.
    fn push_history(&mut self, user_text: &str, assistant_text: &str) {
        self.history.push_back(ChatMessage::user(user_text));
        self.history.push_back(ChatMessage::assistant(assistant_text));

        let max_messages = self.config.agent.max_history_turns.saturating_mul(2);
        while self.history.len() > max_messages {
            self.history.pop_front();
        }
    }
}

/// Build the structured system prompt teaching the local model how to use Aerva's tools.
fn build_agent_system_prompt(tool_catalog: &str, memory_summary: &str) -> String {
    let mut prompt = format!(
        "You are Aerva, an autonomous local AI agent running in Rust on macOS (Mac mini M4).\n\
         You are fast, concise, accurate, and privacy-first.\n\n\
         AVAILABLE TOOLS:\n{tool_catalog}\n\n\
         HOW TO CALL A TOOL:\n\
         When you need a tool, respond with ONLY a single JSON object on one line (no markdown prose):\n\
         {{\"tool\": \"tool_name\", \"args\": {{\"key\": \"value\"}}}}\n\n\
         HOW TO ANSWER DIRECTLY:\n\
         When no tool is needed (or after you have received enough OBSERVATION data), \
         respond directly in clear, concise natural language."
    );

    if !memory_summary.is_empty() {
        prompt.push_str("\n\nLONG-TERM MEMORY ABOUT THE USER:\n");
        prompt.push_str(memory_summary);
    }

    prompt
}

/// Parse a tool invocation from either structured JSON or legacy Aerva single-line syntax.
pub fn parse_tool_call(raw: &str) -> Option<ToolCall> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("NONE") {
        return None;
    }

    // 1. Try direct JSON or fenced ```json { ... } ``` block first.
    if let Some(call) = try_parse_json_tool_call(trimmed) {
        return Some(call);
    }

    // 2. Fallback: parse legacy single-line commands emitted by small local models (qwen3:1.7b).
    let upper_check = trimmed.trim_start_matches("Tool:").trim();

    if let Some(rest) = upper_check
        .strip_prefix("OPEN_APP:")
        .or_else(|| upper_check.strip_prefix("OPEN_APP "))
    {
        return Some(ToolCall {
            tool: "open_app".to_string(),
            args: json!({ "app_name": rest.trim() }),
        });
    }

    if let Some(rest) = upper_check
        .strip_prefix("OPEN_URL:")
        .or_else(|| upper_check.strip_prefix("OPEN_URL "))
    {
        let url = rest.trim().trim_matches('"').trim_matches('\'');
        return Some(ToolCall {
            tool: "open_url".to_string(),
            args: json!({ "url": url }),
        });
    }

    if upper_check.starts_with("GET_TIME") {
        return Some(ToolCall {
            tool: "get_time".to_string(),
            args: json!({}),
        });
    }

    if upper_check.starts_with("GET_SYSTEM_INFO") {
        return Some(ToolCall {
            tool: "get_system_info".to_string(),
            args: json!({}),
        });
    }

    if upper_check.starts_with("GET_CPU_USAGE") {
        return Some(ToolCall {
            tool: "get_cpu_usage".to_string(),
            args: json!({}),
        });
    }

    if upper_check.starts_with("GET_MEMORY_USAGE") {
        return Some(ToolCall {
            tool: "get_memory_usage".to_string(),
            args: json!({}),
        });
    }

    if upper_check.starts_with("GET_DISK_USAGE") {
        return Some(ToolCall {
            tool: "get_disk_usage".to_string(),
            args: json!({}),
        });
    }

    if upper_check.starts_with("GET_NETWORK_QUALITY") {
        return Some(ToolCall {
            tool: "get_network_quality".to_string(),
            args: json!({}),
        });
    }

    if upper_check.starts_with("GET_NETWORK_STATUS") {
        return Some(ToolCall {
            tool: "get_network_status".to_string(),
            args: json!({}),
        });
    }

    if let Some(rest) = upper_check.strip_prefix("SEARCH_WEB:") {
        return Some(ToolCall {
            tool: "search_web".to_string(),
            args: json!({ "query": rest.trim() }),
        });
    }

    None
}

/// Attempt to extract and deserialize a JSON [`ToolCall`] object from model output.
fn try_parse_json_tool_call(text: &str) -> Option<ToolCall> {
    // Strip optional ```json ... ``` fences.
    let candidate = text
        .strip_prefix("```json")
        .or_else(|| text.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(text);

    // Only attempt extraction if the text looks like a JSON object.
    let start = candidate.find('{')?;
    let end = candidate.rfind('}')?;
    if end <= start {
        return None;
    }

    let slice = &candidate[start..=end];
    let parsed: ToolCall = serde_json::from_str(slice).ok()?;
    if parsed.tool.trim().is_empty() {
        return None;
    }
    Some(parsed)
}

/// Clean trivial `"NONE"` wrappers from direct answers.
fn strip_none_prefix(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("NONE") {
        "I didn't need a tool for that, but I don't have a specific answer yet.".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parses_json_tool_call_and_fenced_json() {
        let plain = r#"{"tool": "get_cpu_usage", "args": {}}"#;
        let call = parse_tool_call(plain).expect("should parse JSON tool call");
        assert_eq!(call.tool, "get_cpu_usage");

        let fenced = "```json\n{\"tool\": \"search_web\", \"args\": {\"query\": \"Rust 2026\"}}\n```";
        let call2 = parse_tool_call(fenced).expect("should parse fenced JSON tool call");
        assert_eq!(call2.tool, "search_web");
        assert_eq!(call2.args["query"], "Rust 2026");
    }

    #[test]
    fn parses_legacy_single_line_tool_decisions() {
        assert_eq!(
            parse_tool_call("OPEN_APP:Visual Studio Code").unwrap().args["app_name"],
            "Visual Studio Code"
        );
        assert_eq!(
            parse_tool_call("OPEN_URL:'https://github.com'").unwrap().args["url"],
            "https://github.com"
        );
        assert_eq!(parse_tool_call("GET_MEMORY_USAGE").unwrap().tool, "get_memory_usage");
        assert_eq!(
            parse_tool_call("Tool: SEARCH_WEB: latest macOS news")
                .unwrap()
                .args["query"],
            "latest macOS news"
        );
        assert!(parse_tool_call("NONE").is_none());
        assert!(parse_tool_call("Rust uses zero-cost abstractions.").is_none());
    }

    #[tokio::test]
    async fn fast_path_commands_respond_without_ollama() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = AervaConfig::default();
        cfg.paths.memory_file = dir.path().join("memory.json");
        let cfg = Arc::new(cfg);
        let llm = OllamaClient::new(&cfg.llm).expect("llm");
        let mem = Arc::new(MemoryStore::open(&cfg.paths.memory_file).expect("mem"));
        let mut agent = AervaAgent::new(cfg, llm, mem).expect("agent");

        match agent.route_command("hello").await.unwrap() {
            RouteOutcome::Reply(msg) => assert!(msg.contains("Hello")),
            RouteOutcome::Exit => panic!("unexpected exit"),
        }

        match agent.route_command("version").await.unwrap() {
            RouteOutcome::Reply(msg) => assert!(msg.contains("Rust")),
            RouteOutcome::Exit => panic!("unexpected exit"),
        }

        assert_eq!(agent.route_command("exit").await.unwrap(), RouteOutcome::Exit);
    }
}
