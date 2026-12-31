//! Workspace-sandboxed filesystem tools and opt-in shell execution.
//!
//! These tools empower Aerva to act as an **autonomous local agent** on your
//! Mac mini M4 while enforcing clear safety boundaries:
//! - Path traversal outside `workspace_dir` is blocked when `restrict_files_to_workspace` is enabled.
//! - Arbitrary shell execution (`run_shell`) is **disabled by default** and requires
//!   explicit opt-in (`AERVA_ALLOW_SHELL=true` or `allow_shell_tool = true` in `aerva.toml`).

use std::path::{Component, Path, PathBuf};

use async_trait::async_trait;
use serde_json::Value;
use tokio::process::Command;

use crate::error::{AervaError, Result};
use crate::tools::{require_str, Tool, ToolContext, ToolOutput};

/// Maximum characters returned by `read_file` to protect local LLM context windows.
const MAX_READ_CHARS: usize = 8_000;

/// Resolve a user/agent path relative to `workspace_dir` and optionally prevent escaping it.
pub fn resolve_safe_path(
    workspace_dir: &Path,
    requested: &str,
    restrict: bool,
) -> Result<PathBuf> {
    let raw = Path::new(requested.trim());

    if restrict {
        // Reject parent traversal segments (`..`) immediately.
        if raw.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(AervaError::SafetyBlocked(format!(
                "Path traversal ('..') is blocked: {requested}"
            )));
        }
    }

    let joined = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        workspace_dir.join(raw)
    };

    if restrict {
        let base = workspace_dir
            .canonicalize()
            .unwrap_or_else(|_| workspace_dir.to_path_buf());
        if let Ok(canon) = joined.canonicalize() {
            if !canon.starts_with(&base) {
                return Err(AervaError::SafetyBlocked(format!(
                    "Access outside workspace is blocked: {}",
                    canon.display()
                )));
            }
            return Ok(canon);
        } else if raw.is_absolute() && !joined.starts_with(&base) {
            return Err(AervaError::SafetyBlocked(format!(
                "Access outside workspace is blocked: {}",
                joined.display()
            )));
        }
    }

    Ok(joined)
}

/// Read the contents of a text file inside the workspace.
pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a text file inside the workspace."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"path": "relative/path.txt"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let requested = require_str(self.name(), args, "path")?;
        let path = resolve_safe_path(
            &ctx.config.paths.workspace_dir,
            requested,
            ctx.config.safety.restrict_files_to_workspace,
        )?;
        let content = tokio::fs::read_to_string(&path).await?;
        let truncated = if content.chars().count() > MAX_READ_CHARS {
            let mut s: String = content.chars().take(MAX_READ_CHARS).collect();
            s.push_str("\n...[truncated]");
            s
        } else {
            content
        };
        Ok(ToolOutput::observation(truncated))
    }
}

/// Write or overwrite a text file inside the workspace.
pub struct WriteFileTool;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Write text content to a file inside the workspace."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"path": "relative/path.txt", "content": "text"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let requested = require_str(self.name(), args, "path")?;
        let content = args
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| AervaError::Tool {
                tool: self.name().to_string(),
                message: "Missing string argument 'content'.".to_string(),
            })?;

        let path = resolve_safe_path(
            &ctx.config.paths.workspace_dir,
            requested,
            ctx.config.safety.restrict_files_to_workspace,
        )?;

        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&path, content).await?;
        Ok(ToolOutput::observation(format!(
            "Wrote {} bytes to {}.",
            content.len(),
            path.display()
        )))
    }
}

/// List files and directories inside a workspace path.
pub struct ListDirTool;

#[async_trait]
impl Tool for ListDirTool {
    fn name(&self) -> &'static str {
        "list_dir"
    }

    fn description(&self) -> &'static str {
        "List files and subdirectories in a workspace folder."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"path": "optional relative path (defaults to '.')"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let requested = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let path = resolve_safe_path(
            &ctx.config.paths.workspace_dir,
            requested,
            ctx.config.safety.restrict_files_to_workspace,
        )?;

        let mut entries = tokio::fs::read_dir(&path).await?;
        let mut names = Vec::new();
        while let Some(entry) = entries.next_entry().await? {
            let file_type = entry.file_type().await?;
            let suffix = if file_type.is_dir() { "/" } else { "" };
            names.push(format!("{}{suffix}", entry.file_name().to_string_lossy()));
        }
        names.sort();
        Ok(ToolOutput::observation(if names.is_empty() {
            "(empty directory)".to_string()
        } else {
            names.join("\n")
        }))
    }
}

/// Opt-in guarded shell command tool for autonomous macOS workflows.
pub struct RunShellTool;

#[async_trait]
impl Tool for RunShellTool {
    fn name(&self) -> &'static str {
        "run_shell"
    }

    fn description(&self) -> &'static str {
        "Execute a shell command (disabled unless AERVA_ALLOW_SHELL=true)."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"command": "ls -la"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        if !ctx.config.safety.allow_shell_tool {
            return Err(AervaError::SafetyBlocked(
                "run_shell is disabled by default. Set AERVA_ALLOW_SHELL=true or allow_shell_tool = true in aerva.toml to enable it.".to_string(),
            ));
        }

        let cmd = require_str(self.name(), args, "command")?;
        let output = Command::new("sh")
            .args(["-c", cmd])
            .current_dir(&ctx.config.paths.workspace_dir)
            .output()
            .await?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let status = output.status.code().unwrap_or(-1);

        Ok(ToolOutput::observation(format!(
            "exit_code={status}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn blocks_parent_directory_traversal() {
        let dir = tempdir().expect("tempdir");
        let err = resolve_safe_path(dir.path(), "../secret.txt", true);
        assert!(err.is_err());
    }

    #[test]
    fn allows_relative_path_inside_workspace() {
        let dir = tempdir().expect("tempdir");
        let ok = resolve_safe_path(dir.path(), "notes/todo.md", true).expect("safe path");
        assert!(ok.ends_with("notes/todo.md"));
    }
}
