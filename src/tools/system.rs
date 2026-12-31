//! macOS automation & system telemetry tools.
//!
//! Native macOS commands (`open`, `system_profiler`, `top`, `vm_stat`, `df`,
//! `networksetup`, `networkquality`) are invoked safely via argument vectors
//! (never through a shell), preventing command-injection vulnerabilities.
//! Lightweight Linux fallbacks are included so unit tests and development builds
//! run cleanly outside macOS as well.

use std::collections::HashMap;

use async_trait::async_trait;
use chrono::Local;
use serde_json::Value;
use tokio::process::Command;
use url::Url;

use crate::error::{AervaError, Result};
use crate::tools::{require_str, Tool, ToolContext, ToolOutput};

/// Apple Silicon page size in bytes (16 KiB on M1–M4 Macs).
const APPLE_SILICON_PAGE_SIZE: u64 = 16_384;

/// Resolve friendly website names into canonical HTTPS URLs.
pub fn resolve_website_alias(input: &str) -> Option<&'static str> {
    match input.trim().to_ascii_lowercase().as_str() {
        "youtube" => Some("https://www.youtube.com"),
        "google" => Some("https://www.google.com"),
        "gmail" => Some("https://mail.google.com"),
        "github" => Some("https://github.com"),
        "chatgpt" => Some("https://chatgpt.com"),
        "instagram" => Some("https://www.instagram.com"),
        _ => None,
    }
}

/// Resolve friendly application aliases into exact macOS `.app` bundle names.
pub fn resolve_app_alias(input: &str) -> String {
    match input.trim().to_ascii_lowercase().as_str() {
        "google_chrome" | "chrome" => "Google Chrome".to_string(),
        "safari" => "Safari".to_string(),
        "calculator" => "Calculator".to_string(),
        "visual_studio_code" | "vscode" | "vs code" => "Visual Studio Code".to_string(),
        "finder" => "Finder".to_string(),
        "terminal" => "Terminal".to_string(),
        "notes" => "Notes".to_string(),
        "music" => "Music".to_string(),
        _ => input.trim().to_string(),
    }
}

/// Validate a URL string and ensure its scheme is explicitly allowed by policy.
pub fn validate_url(raw: &str, allowed_schemes: &[String]) -> Result<Url> {
    let cleaned = raw.trim().trim_matches('"').trim_matches('\'');
    let candidate = if cleaned.contains("://") {
        cleaned.to_string()
    } else {
        format!("https://{cleaned}")
    };

    let parsed = Url::parse(&candidate)?;
    if !allowed_schemes
        .iter()
        .any(|s| s.eq_ignore_ascii_case(parsed.scheme()))
    {
        return Err(AervaError::SafetyBlocked(format!(
            "URL scheme '{}' is not permitted.",
            parsed.scheme()
        )));
    }
    Ok(parsed)
}

/// Launch an installed macOS application by name or alias.
pub struct OpenAppTool;

#[async_trait]
impl Tool for OpenAppTool {
    fn name(&self) -> &'static str {
        "open_app"
    }

    fn description(&self) -> &'static str {
        "Launch an installed macOS application."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"app_name": "Safari | Google Chrome | Visual Studio Code | Calculator | ..."}"#
    }

    async fn execute(&self, _ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let raw_name = require_str(self.name(), args, "app_name")?;
        let app_name = resolve_app_alias(raw_name);

        if cfg!(target_os = "macos") {
            let output = Command::new("open")
                .args(["-a", &app_name])
                .output()
                .await?;
            if output.status.success() {
                Ok(ToolOutput::direct(format!("Opening {app_name}.")))
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                let msg = if stderr.is_empty() {
                    format!("I couldn't open {app_name}.")
                } else {
                    format!("I couldn't open {app_name}: {stderr}")
                };
                Ok(ToolOutput::direct(msg))
            }
        } else {
            Ok(ToolOutput::direct(format!(
                "open_app is only supported on macOS (requested: {app_name})."
            )))
        }
    }
}

/// Open a website or validated URL in the default browser.
pub struct OpenUrlTool;

#[async_trait]
impl Tool for OpenUrlTool {
    fn name(&self) -> &'static str {
        "open_url"
    }

    fn description(&self) -> &'static str {
        "Open a validated website URL in the default browser."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"url": "https://example.com"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let raw = require_str(self.name(), args, "url")?;
        let target = resolve_website_alias(raw).unwrap_or(raw);
        let parsed = validate_url(target, &ctx.config.safety.allowed_url_schemes)?;

        let display_name = match parsed.as_str().trim_end_matches('/') {
            "https://www.instagram.com" => "Instagram",
            "https://www.youtube.com" => "YouTube",
            "https://www.google.com" => "Google",
            "https://mail.google.com" => "Gmail",
            "https://github.com" => "GitHub",
            "https://chatgpt.com" => "ChatGPT",
            other => other,
        };

        if cfg!(target_os = "macos") {
            let output = Command::new("open").arg(parsed.as_str()).output().await?;
            if output.status.success() {
                Ok(ToolOutput::direct(format!("Opening {display_name}.")))
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                let msg = if stderr.is_empty() {
                    format!("I couldn't open {}.", parsed.as_str())
                } else {
                    format!("I couldn't open {}: {stderr}", parsed.as_str())
                };
                Ok(ToolOutput::direct(msg))
            }
        } else {
            Ok(ToolOutput::direct(format!(
                "open_url is only supported on macOS (validated URL: {parsed})."
            )))
        }
    }
}

/// Return the current local time and date.
pub struct GetTimeTool;

#[async_trait]
impl Tool for GetTimeTool {
    fn name(&self) -> &'static str {
        "get_time"
    }

    fn description(&self) -> &'static str {
        "Get the current local time and date."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        let now = Local::now();
        Ok(ToolOutput::direct(format!(
            "The current time is {} ({}).",
            now.format("%I:%M %p"),
            now.format("%A, %B %-d, %Y")
        )))
    }
}

/// Retrieve Mac hardware details (model, chip, memory, core count).
pub struct SystemInfoTool;

#[async_trait]
impl Tool for SystemInfoTool {
    fn name(&self) -> &'static str {
        "get_system_info"
    }

    fn description(&self) -> &'static str {
        "Retrieve Mac hardware specifications (model, chip, RAM, CPU cores)."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        Ok(ToolOutput::direct(collect_system_info().await))
    }
}

/// Collect system hardware info on macOS (with a graceful fallback on non-macOS hosts).
pub async fn collect_system_info() -> String {
    if cfg!(target_os = "macos") {
        let Ok(output) = Command::new("system_profiler")
            .arg("SPHardwareDataType")
            .output()
            .await
        else {
            return "I couldn't retrieve the system information.".to_string();
        };

        if !output.status.success() {
            return "I couldn't retrieve the system information.".to_string();
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_system_profiler_hardware(&stdout)
    } else {
        format!(
            "Running Aerva on {} ({}). Native hardware profiling is optimized for macOS Apple Silicon.",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    }
}

/// Parse `system_profiler SPHardwareDataType` output into a human-friendly sentence.
pub fn parse_system_profiler_hardware(stdout: &str) -> String {
    let mut model = "Unknown";
    let mut chip = "Unknown";
    let mut memory = "Unknown";
    let mut cores = "Unknown";

    for line in stdout.lines().map(str::trim) {
        if let Some(v) = line.strip_prefix("Model Name:") {
            model = v.trim();
        } else if let Some(v) = line.strip_prefix("Chip:") {
            chip = v.trim();
        } else if let Some(v) = line.strip_prefix("Memory:") {
            memory = v.trim();
        } else if let Some(v) = line.strip_prefix("Total Number of Cores:") {
            cores = v.trim();
        }
    }

    format!(
        "You are using a {model} with a {chip} chip, {memory} of memory, and {cores} CPU cores."
    )
}

/// Measure current CPU usage.
pub struct CpuUsageTool;

#[async_trait]
impl Tool for CpuUsageTool {
    fn name(&self) -> &'static str {
        "get_cpu_usage"
    }

    fn description(&self) -> &'static str {
        "Check current CPU utilization / load."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        Ok(ToolOutput::direct(collect_cpu_usage().await))
    }
}

/// Collect CPU usage using `top` on macOS or `/proc/loadavg` on Linux.
pub async fn collect_cpu_usage() -> String {
    if cfg!(target_os = "macos") {
        let Ok(output) = Command::new("top")
            .args(["-l", "1", "-n", "0"])
            .output()
            .await
        else {
            return "I couldn't retrieve CPU usage.".to_string();
        };
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            if line.contains("CPU usage:") {
                return format!("Current {}", line.trim());
            }
        }
        "I couldn't determine the current CPU usage.".to_string()
    } else if let Ok(load) = tokio::fs::read_to_string("/proc/loadavg").await {
        let parts: Vec<&str> = load.split_whitespace().collect();
        if parts.len() >= 3 {
            format!(
                "System load average is {} (1m), {} (5m), {} (15m).",
                parts[0], parts[1], parts[2]
            )
        } else {
            "I couldn't determine the current CPU usage.".to_string()
        }
    } else {
        "CPU usage monitoring is unavailable on this platform.".to_string()
    }
}

/// Measure currently available RAM.
pub struct MemoryUsageTool;

#[async_trait]
impl Tool for MemoryUsageTool {
    fn name(&self) -> &'static str {
        "get_memory_usage"
    }

    fn description(&self) -> &'static str {
        "Check available system memory (RAM)."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        Ok(ToolOutput::direct(collect_memory_usage().await))
    }
}

/// Collect available memory via `vm_stat` on macOS or `/proc/meminfo` on Linux.
pub async fn collect_memory_usage() -> String {
    if cfg!(target_os = "macos") {
        let Ok(output) = Command::new("vm_stat").output().await else {
            return "I couldn't retrieve memory usage.".to_string();
        };
        if !output.status.success() {
            return "I couldn't retrieve memory usage.".to_string();
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_vm_stat(&stdout)
    } else if let Ok(meminfo) = tokio::fs::read_to_string("/proc/meminfo").await {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok())
                {
                    let gb = kb / (1024.0 * 1024.0);
                    return format!("Approximately {gb:.2} GB of memory is currently available.");
                }
            }
        }
        "I couldn't determine available memory.".to_string()
    } else {
        "Memory monitoring is unavailable on this platform.".to_string()
    }
}

/// Parse macOS `vm_stat` output using Apple Silicon's 16 KiB page size.
pub fn parse_vm_stat(stdout: &str) -> String {
    let mut stats: HashMap<&str, u64> = HashMap::new();
    for line in stdout.lines() {
        if let Some((key, val)) = line.split_once(':') {
            let cleaned = val.trim().trim_end_matches('.');
            if let Ok(pages) = cleaned.parse::<u64>() {
                stats.insert(key.trim(), pages);
            }
        }
    }

    let free_pages = stats.get("Pages free").copied().unwrap_or(0);
    let inactive_pages = stats.get("Pages inactive").copied().unwrap_or(0);
    let purgeable_pages = stats.get("Pages purgeable").copied().unwrap_or(0);

    let free_bytes = (free_pages + inactive_pages + purgeable_pages) * APPLE_SILICON_PAGE_SIZE;
    let free_gb = free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    format!("Approximately {free_gb:.2} GB of memory is currently available.")
}

/// Check root filesystem disk usage via `df -h /`.
pub struct DiskUsageTool;

#[async_trait]
impl Tool for DiskUsageTool {
    fn name(&self) -> &'static str {
        "get_disk_usage"
    }

    fn description(&self) -> &'static str {
        "Check total, used, and available disk storage."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        Ok(ToolOutput::direct(collect_disk_usage().await))
    }
}

/// Run `df -h /` and format disk utilization.
pub async fn collect_disk_usage() -> String {
    let Ok(output) = Command::new("df").args(["-h", "/"]).output().await else {
        return "I couldn't retrieve disk usage.".to_string();
    };
    if !output.status.success() {
        return "I couldn't retrieve disk usage.".to_string();
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_df_output(&stdout)
}

/// Parse `df -h /` output into a clear summary.
pub fn parse_df_output(stdout: &str) -> String {
    let lines: Vec<&str> = stdout.trim().lines().collect();
    if lines.len() < 2 {
        return "I couldn't determine disk usage.".to_string();
    }
    let parts: Vec<&str> = lines[1].split_whitespace().collect();
    if parts.len() < 5 {
        return "I couldn't determine disk usage.".to_string();
    }
    format!(
        "Your system has {} of total storage. {} is currently used and {} is available. Disk usage is {}.",
        parts[1], parts[2], parts[3], parts[4]
    )
}

/// Check Wi-Fi connection status, local IP address, and router.
pub struct NetworkStatusTool;

#[async_trait]
impl Tool for NetworkStatusTool {
    fn name(&self) -> &'static str {
        "get_network_status"
    }

    fn description(&self) -> &'static str {
        "Check Wi-Fi connectivity, local IP address, and router."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        Ok(ToolOutput::direct(collect_network_status().await))
    }
}

/// Collect Wi-Fi information via `networksetup` on macOS.
pub async fn collect_network_status() -> String {
    if cfg!(target_os = "macos") {
        let Ok(output) = Command::new("networksetup")
            .args(["-getinfo", "Wi-Fi"])
            .output()
            .await
        else {
            return "I couldn't retrieve network information.".to_string();
        };
        if !output.status.success() {
            return "I couldn't retrieve network information.".to_string();
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_networksetup(&stdout)
    } else {
        "Detailed Wi-Fi status uses macOS `networksetup` and is available on Mac mini M4.".to_string()
    }
}

/// Parse `networksetup -getinfo Wi-Fi` output.
pub fn parse_networksetup(stdout: &str) -> String {
    let mut info = HashMap::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.split_once(':') {
            info.insert(k.trim(), v.trim());
        }
    }
    let ip = info.get("IP address").copied().unwrap_or("Unknown");
    let router = info.get("Router").copied().unwrap_or("Unknown");

    if ip == "Unknown" || ip.eq_ignore_ascii_case("none") {
        "Wi-Fi is not currently connected.".to_string()
    } else {
        format!("Your Mac is connected to Wi-Fi. Your local IP address is {ip} and your router is {router}.")
    }
}

/// Measure internet bandwidth and responsiveness via macOS `networkquality`.
pub struct NetworkQualityTool;

#[async_trait]
impl Tool for NetworkQualityTool {
    fn name(&self) -> &'static str {
        "get_network_quality"
    }

    fn description(&self) -> &'static str {
        "Measure internet download/upload speed and responsiveness."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, _ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        if cfg!(target_os = "macos") {
            let Ok(output) = Command::new("networkquality").output().await else {
                return Ok(ToolOutput::direct("I couldn't check the network quality."));
            };
            if !output.status.success() {
                return Ok(ToolOutput::direct("I couldn't check the network quality."));
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            Ok(ToolOutput::direct(parse_network_quality(&stdout)))
        } else {
            Ok(ToolOutput::direct(
                "Internet quality testing uses macOS `networkquality`.",
            ))
        }
    }
}

/// Parse `networkquality` single-line summary output.
pub fn parse_network_quality(stdout: &str) -> String {
    let trimmed = stdout.trim();
    // Example: "Downlink: 6.550 Mbps, 60 RPM - Uplink: 50.337 Mbps, 60 RPM"
    let Some((down_part, up_part)) = trimmed.split_once(" - ") else {
        return "I checked the network, but I couldn't understand the results.".to_string();
    };

    fn parse_segment(seg: &str) -> Option<(&str, &str)> {
        let after_colon = seg.split_once(':')?.1;
        let (speed, rpm) = after_colon.split_once(',')?;
        Some((speed.trim(), rpm.trim()))
    }

    match (parse_segment(down_part), parse_segment(up_part)) {
        (Some((down_speed, down_rpm)), Some((up_speed, _up_rpm))) => format!(
            "Your download speed is {down_speed}, and your upload speed is {up_speed}. Network responsiveness is {down_rpm}."
        ),
        _ => "I checked the network, but I couldn't understand the results.".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_apple_silicon_vm_stat() {
        let sample = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               65536.
Pages inactive:                           65536.
Pages purgeable:                          16384.
";
        let result = parse_vm_stat(sample);
        // (65536 + 65536 + 16384) * 16384 bytes = 2.25 GiB
        assert!(result.contains("2.25 GB"), "got: {result}");
    }

    #[test]
    fn parses_df_output() {
        let sample = "\
Filesystem     Size   Used  Avail Capacity
/dev/disk3s1  460Gi  120Gi  340Gi    26%
";
        let result = parse_df_output(sample);
        assert!(result.contains("460Gi"));
        assert!(result.contains("340Gi"));
        assert!(result.contains("26%"));
    }

    #[test]
    fn parses_network_quality_output() {
        let sample = "Downlink: 120.500 Mbps, 450 RPM - Uplink: 45.200 Mbps, 410 RPM";
        let result = parse_network_quality(sample);
        assert!(result.contains("120.500 Mbps"));
        assert!(result.contains("45.200 Mbps"));
        assert!(result.contains("450 RPM"));
    }

    #[test]
    fn blocks_unsafe_url_schemes() {
        let allowed = vec!["http".to_string(), "https".to_string()];
        assert!(validate_url("https://github.com", &allowed).is_ok());
        assert!(validate_url("youtube.com", &allowed).is_ok());
        assert!(validate_url("javascript:alert(1)", &allowed).is_err());
        assert!(validate_url("file:///etc/passwd", &allowed).is_err());
    }
}
