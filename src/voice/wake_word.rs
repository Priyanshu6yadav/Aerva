//! Custom wake-word trigger logic ("Hey Aerva") for `models/aerva.onnx`.
//!
//! Implements the **patience** and **debounce** filters documented in `WAKE_WORD.md`:
//! - **Patience**: requires `N` consecutive 80 ms inference frames above `threshold`
//!   to filter out transient clicks, keyboard taps, or mic pops.
//! - **Debounce**: ignores triggers within `wake_debounce_ms` of the previous activation
//!   to prevent double-firing on a single spoken phrase.

use std::time::{Duration, Instant};

use crate::config::VoiceConfig;

/// Stateful gate converting raw wake-word confidence scores `[0.0, 1.0]`
/// into clean, debounced trigger events.
#[derive(Debug)]
pub struct WakeWordGate {
    threshold: f32,
    patience: usize,
    debounce: Duration,
    consecutive_hits: usize,
    last_trigger: Option<Instant>,
}

impl WakeWordGate {
    /// Construct a [`WakeWordGate`] from [`VoiceConfig`].
    pub fn from_config(cfg: &VoiceConfig) -> Self {
        Self {
            threshold: cfg.wake_threshold,
            patience: cfg.wake_patience.max(1),
            debounce: Duration::from_millis(cfg.wake_debounce_ms),
            consecutive_hits: 0,
            last_trigger: None,
        }
    }

    /// Evaluate a single confidence score emitted for one 80 ms audio chunk.
    ///
    /// Returns `true` only when the score exceeds `threshold` for `patience`
    /// consecutive frames and the debounce cooldown has elapsed.
    pub fn update(&mut self, score: f32, now: Instant) -> bool {
        if let Some(last) = self.last_trigger {
            if now.duration_since(last) < self.debounce {
                self.consecutive_hits = 0;
                return false;
            }
        }

        if score >= self.threshold {
            self.consecutive_hits += 1;
            if self.consecutive_hits >= self.patience {
                self.consecutive_hits = 0;
                self.last_trigger = Some(now);
                return true;
            }
        } else {
            self.consecutive_hits = 0;
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_patience_and_debounce() {
        let mut cfg = VoiceConfig::default();
        cfg.wake_threshold = 0.75;
        cfg.wake_patience = 2;
        cfg.wake_debounce_ms = 1_000;

        let mut gate = WakeWordGate::from_config(&cfg);
        let t0 = Instant::now();

        // Single spike should NOT trigger.
        assert!(!gate.update(0.92, t0));
        assert!(!gate.update(0.10, t0 + Duration::from_millis(80)));

        // Two consecutive hits SHOULD trigger.
        assert!(!gate.update(0.85, t0 + Duration::from_millis(160)));
        assert!(gate.update(0.91, t0 + Duration::from_millis(240)));

        // Immediate follow-up within debounce window should NOT trigger.
        assert!(!gate.update(0.99, t0 + Duration::from_millis(400)));
        assert!(!gate.update(0.99, t0 + Duration::from_millis(480)));

        // After debounce expires, patience triggers again cleanly.
        assert!(!gate.update(0.88, t0 + Duration::from_millis(1_400)));
        assert!(gate.update(0.89, t0 + Duration::from_millis(1_480)));
    }
}
