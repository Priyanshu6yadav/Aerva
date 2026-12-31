//! Voice mode orchestration loop for Aerva.
//!
//! Connects wake-word configuration, optional Whisper CLI transcription
//! (`whisper-cli` from `whisper.cpp`), autonomous agent routing, and native
//! macOS `say` speech output. Keeps default builds free of heavy C audio/ML
//! dependencies while integrating cleanly with Mac mini M4 tools.

use std::path::Path;

use tokio::io::{self, AsyncBufReadExt, BufReader};
use tokio::process::Command;

use crate::agent::{AervaAgent, RouteOutcome};
use crate::config::VoiceConfig;
use crate::error::{AervaError, Result};
use crate::voice::{is_exit_phrase, normalize_command, speaker};

/// Transcribe a WAV audio file using the locally installed Whisper CLI (`whisper-cli` or `whisper`).
pub async fn transcribe_wav_with_whisper(wav_path: &Path, cfg: &VoiceConfig) -> Result<String> {
    if !wav_path.is_file() {
        return Err(AervaError::Voice(format!(
            "Audio file not found: {}",
            wav_path.display()
        )));
    }

    let output = Command::new(&cfg.whisper_cmd)
        .args(["-m", &cfg.whisper_model, "-f"])
        .arg(wav_path)
        .arg("--no-timestamps")
        .output()
        .await
        .map_err(|e| {
            AervaError::Voice(format!(
                "Failed to invoke '{}': {e}. Install whisper.cpp (`brew install whisper-cpp`) on Mac mini M4.",
                cfg.whisper_cmd
            ))
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AervaError::Voice(format!(
            "Whisper transcription failed: {}",
            stderr.trim()
        )));
    }

    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Run the voice-oriented session loop.
///
/// Prints wake-word model status (`models/aerva.onnx`) and accepts spoken commands
/// via an optional WAV path (`--audio <file>`) or interactive prompt with macOS TTS
/// speech output on every reply.
pub async fn run_voice_loop(agent: &mut AervaAgent, cfg: &VoiceConfig, audio_file: Option<&Path>) -> Result<()> {
    let model_exists = agent.tool_context().config.paths.wake_word_model.is_file();
    println!(
        "Aerva Voice Mode ('{}') | ONNX model present: {}",
        cfg.wake_word_label,
        if model_exists { "yes" } else { "no" }
    );
    println!(
        "Config: {} Hz | wake chunk {} samples (80 ms) | threshold {:.2} | patience {} | debounce {} ms",
        cfg.sample_rate,
        cfg.wake_chunk_size,
        cfg.wake_threshold,
        cfg.wake_patience,
        cfg.wake_debounce_ms
    );

    if let Some(wav) = audio_file {
        let text = transcribe_wav_with_whisper(wav, cfg).await?;
        let cleaned = normalize_command(&text);
        println!("You (voice): {cleaned}");
        if is_exit_phrase(&cleaned) {
            speaker::speak("Goodbye!", cfg).await?;
            return Ok(());
        }
        if let RouteOutcome::Reply(reply) = agent.route_command(&cleaned).await? {
            println!("Aerva: {reply}");
            speaker::speak(&reply, cfg).await?;
        }
        return Ok(());
    }

    println!("Tip: Pass `aerva voice --audio input.wav` to transcribe via whisper.cpp.");
    println!("Entering spoken-reply conversation mode (type commands; Aerva replies aloud).");

    let stdin = BufReader::new(io::stdin());
    let mut lines = stdin.lines();

    loop {
        print!("You (voice): ");
        use std::io::Write;
        std::io::stdout().flush().ok();

        let Some(line) = lines.next_line().await? else {
            break;
        };
        let cleaned = normalize_command(&line);
        if cleaned.is_empty() {
            continue;
        }
        if is_exit_phrase(&cleaned) {
            println!("Aerva: Goodbye!");
            speaker::speak("Goodbye!", cfg).await?;
            break;
        }

        match agent.route_command(&cleaned).await? {
            RouteOutcome::Reply(reply) => {
                println!("Aerva: {reply}");
                speaker::speak(&reply, cfg).await?;
            }
            RouteOutcome::Exit => {
                println!("Aerva: Goodbye!");
                speaker::speak("Goodbye!", cfg).await?;
                break;
            }
        }
    }

    Ok(())
}
