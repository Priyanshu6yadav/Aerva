//! Voice pipeline for Aerva ("Hey Aerva").
//!
//! Organized into focused, low-overhead modules mirroring the original Python design:
//! - [`wake_word`]: Patience + debounce state machine for `models/aerva.onnx` (16 kHz, 80 ms chunks)
//! - [`vad`]: Streaming RMS energy Voice Activity Detector (zero external runtime deps)
//! - [`speaker`]: Native macOS `say` TTS (async, non-blocking)
//! - [`listener`]: Full hands-free voice loop + Whisper CLI transcription integration

pub mod listener;
pub mod speaker;
pub mod vad;
pub mod wake_word;

/// Normalize transcribed speech before routing (lowercase, trimmed, trailing punctuation stripped).
pub fn normalize_command(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .trim_end_matches(['.', ',', '!', '?'])
        .trim()
        .to_string()
}

/// Return `true` when the normalized phrase should end a conversation or exit voice mode.
pub fn is_exit_phrase(normalized: &str) -> bool {
    matches!(
        normalized,
        "exit" | "quit" | "quite" | "stop" | "that's all" | "that is all" | "goodbye"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_spoken_commands() {
        assert_eq!(normalize_command("  Open YouTube! "), "open youtube");
        assert_eq!(normalize_command("Exit."), "exit");
        assert!(is_exit_phrase(&normalize_command("That's all.")));
        assert!(!is_exit_phrase("what time is it"));
    }
}
