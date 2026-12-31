//! Lightweight streaming Voice Activity Detection (VAD) state machine.
//!
//! Computes root-mean-square (RMS) energy per 32 ms frame (512 samples @ 16 kHz)
//! with zero heap allocations per chunk. Transitions cleanly through:
//! `WaitingForSpeech` -> `Recording` -> `SpeechEnded` (or `TimedOut`).

use crate::config::VoiceConfig;

/// Current state emitted by [`VoiceActivityDetector::process_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEvent {
    /// Still waiting for the user to start speaking.
    WaitingForSpeech,
    /// Speech is currently active and frames should be buffered.
    Recording,
    /// Sufficient trailing silence elapsed after speech began.
    SpeechEnded,
    /// Maximum utterance duration reached before silence.
    TimedOut,
}

/// Stateful, allocation-free RMS energy VAD processor.
#[derive(Debug, Clone)]
pub struct VoiceActivityDetector {
    threshold: f32,
    silence_chunks_required: usize,
    max_chunks: usize,
    speech_started: bool,
    silence_chunks: usize,
    total_chunks: usize,
}

impl VoiceActivityDetector {
    /// Construct a new VAD instance from [`VoiceConfig`].
    pub fn from_config(cfg: &VoiceConfig) -> Self {
        let chunks_per_sec = cfg.sample_rate as f32 / cfg.vad_chunk_size as f32;
        Self {
            threshold: cfg.vad_threshold,
            silence_chunks_required: (cfg.silence_duration_secs * chunks_per_sec).ceil() as usize,
            max_chunks: (cfg.max_recording_secs * chunks_per_sec).ceil() as usize,
            speech_started: false,
            silence_chunks: 0,
            total_chunks: 0,
        }
    }

    /// Reset internal counters before capturing a fresh utterance.
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.speech_started = false;
        self.silence_chunks = 0;
        self.total_chunks = 0;
    }

    /// Evaluate a single normalized `f32` PCM chunk (`-1.0..=1.0`).
    pub fn process_chunk(&mut self, samples: &[f32]) -> VadEvent {
        let rms = compute_rms(samples);
        self.total_chunks += 1;

        if self.total_chunks >= self.max_chunks {
            return if self.speech_started {
                VadEvent::SpeechEnded
            } else {
                VadEvent::TimedOut
            };
        }

        if !self.speech_started {
            if rms >= self.threshold {
                self.speech_started = true;
                self.silence_chunks = 0;
                VadEvent::Recording
            } else {
                VadEvent::WaitingForSpeech
            }
        } else if rms >= self.threshold {
            self.silence_chunks = 0;
            VadEvent::Recording
        } else {
            self.silence_chunks += 1;
            if self.silence_chunks >= self.silence_chunks_required {
                VadEvent::SpeechEnded
            } else {
                VadEvent::Recording
            }
        }
    }
}

/// Compute the root-mean-square amplitude of a slice of PCM samples.
#[inline]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitions_waiting_recording_ended() {
        let mut cfg = VoiceConfig::default();
        cfg.vad_threshold = 0.05;
        cfg.silence_duration_secs = 0.096; // 3 chunks @ 32ms
        cfg.max_recording_secs = 5.0;

        let mut vad = VoiceActivityDetector::from_config(&cfg);
        let silence = vec![0.0_f32; 512];
        let speech = vec![0.2_f32; 512];

        assert_eq!(vad.process_chunk(&silence), VadEvent::WaitingForSpeech);
        assert_eq!(vad.process_chunk(&speech), VadEvent::Recording);
        assert_eq!(vad.process_chunk(&silence), VadEvent::Recording);
        assert_eq!(vad.process_chunk(&silence), VadEvent::Recording);
        assert_eq!(vad.process_chunk(&silence), VadEvent::SpeechEnded);
    }
}
