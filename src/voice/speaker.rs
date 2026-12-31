//! Native macOS Text-to-Speech (TTS) speaker using `say`.
//!
//! Uses `tokio::process::Command` so speech synthesis never blocks the async runtime.
//! On non-macOS platforms, output is printed gracefully as a fallback.

use tokio::process::Command;

use crate::config::VoiceConfig;
use crate::error::Result;

/// Speak `text` aloud on macOS using the native `say` command.
pub async fn speak(text: &str, cfg: &VoiceConfig) -> Result<()> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    if cfg!(target_os = "macos") {
        let mut cmd = Command::new("say");
        if let Some(voice) = cfg.tts_voice.as_deref() {
            cmd.args(["-v", voice]);
        }
        if let Some(rate) = cfg.tts_rate {
            cmd.args(["-r", &rate.to_string()]);
        }
        cmd.arg(trimmed);
        let _ = cmd.status().await?;
    } else {
        println!("[TTS] {trimmed}");
    }

    Ok(())
}
