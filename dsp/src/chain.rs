//! Per-direction PCM processing chain.
//!
//! A `Chain` owns an ordered list of `PcmStage`s and runs each 20 ms
//! frame through them in sequence.  Stages work on normalized f32
//! samples (`i16 / 2^15`, so full scale is `[-1, 1)`); the chain
//! converts from i16 once on entry and quantizes back once on exit
//! (round to nearest, saturate), so intermediate stages never lose
//! precision to repeated i16 truncation or clip between stages.

use std::time::Duration;

use crate::agc::AgcSummary;
use crate::db::dB;
use crate::limiter::LimiterSummary;

/// Sample rate of every PCM stream the chain carries (USRP and
/// vocoder PCM are both 8 kHz).
const SAMPLE_RATE_HZ: f32 = 8000.0;

/// 2^15 -- divide i16 by this to map i16::MIN onto -1.0 exactly.
pub(crate) const FULL_SCALE: f32 = 32768.0;

/// Largest frame the chain handles without allocating.  One USRP /
/// vocoder frame is 160 samples (20 ms at 8 kHz).
const MAX_FRAME_SAMPLES: usize = 160;

/// One processing step in a `Chain`.
pub trait PcmStage: Send {
    /// Process one frame of normalized samples in place.  State
    /// carries across calls so frame boundaries are seamless.
    fn process(&mut self, frame: &mut [f32]);

    /// Clear per-call state so the next call starts neutral.
    /// Per-call summaries survive; drain them with `take_summary`.
    fn reset(&mut self);

    /// Drain this stage's per-call summary, if it keeps one.
    fn take_summary(&mut self) -> Option<StageSummary> {
        None
    }
}

/// Per-call behavior summary of one stage.
#[derive(Debug, Clone, Copy)]
pub enum StageSummary {
    Agc(AgcSummary),
    Limiter(LimiterSummary),
}

/// Per-call summary of a whole chain.
#[derive(Debug, Clone, Default)]
pub struct ChainSummary {
    /// Samples processed.
    pub samples: u64,
    /// Samples the exit quantizer had to clamp to the i16 range.
    /// Non-zero means the stages produced over-full-scale output
    /// (e.g. positive static gain with no limiter after it).
    pub clipped_samples: u64,
    /// Summaries of the stages that keep one, in chain order.
    pub stages: Vec<StageSummary>,
}

/// Ordered list of stages applied to every frame.  An empty chain is
/// a bit-exact pass-through.
pub struct Chain {
    stages: Vec<Box<dyn PcmStage>>,
    /// Samples processed since the last `take_summary`.
    samples: u64,
    /// Exit-quantizer clamps since the last `take_summary`.
    clipped_samples: u64,
}

impl Chain {
    #[must_use]
    pub fn new(stages: Vec<Box<dyn PcmStage>>) -> Self {
        Self {
            stages,
            samples: 0,
            clipped_samples: 0,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Run one i16 frame through every stage in order.
    ///
    /// # Panics
    ///
    /// If `samples` is longer than one frame (160 samples).
    pub fn process(&mut self, samples: &mut [i16]) {
        if self.stages.is_empty() {
            return;
        }
        assert!(
            samples.len() <= MAX_FRAME_SAMPLES,
            "frame of {} samples exceeds {MAX_FRAME_SAMPLES}",
            samples.len()
        );
        let mut buf = [0.0_f32; MAX_FRAME_SAMPLES];
        let frame = &mut buf[..samples.len()];
        for (x, &s) in frame.iter_mut().zip(samples.iter()) {
            *x = f32::from(s) / FULL_SCALE;
        }
        for stage in &mut self.stages {
            stage.process(frame);
        }
        for (s, &y) in samples.iter_mut().zip(frame.iter()) {
            let (q, clipped) = quantize(y);
            *s = q;
            self.clipped_samples += u64::from(clipped);
        }
        self.samples += samples.len() as u64;
    }

    /// Reset every stage; see `PcmStage::reset`.
    pub fn reset(&mut self) {
        for stage in &mut self.stages {
            stage.reset();
        }
    }

    /// Drain the per-call summary and clear it for the next call.
    pub fn take_summary(&mut self) -> ChainSummary {
        let summary = ChainSummary {
            samples: self.samples,
            clipped_samples: self.clipped_samples,
            stages: self
                .stages
                .iter_mut()
                .filter_map(|s| s.take_summary())
                .collect(),
        };
        self.samples = 0;
        self.clipped_samples = 0;
        summary
    }
}

/// Normalized f32 -> i16, round to nearest, saturating.  Returns the
/// sample and whether it had to be clamped.
fn quantize(y: f32) -> (i16, bool) {
    let v = (y * FULL_SCALE).round();
    let lo = f32::from(i16::MIN);
    let hi = f32::from(i16::MAX);
    (v.clamp(lo, hi) as i16, !(lo..=hi).contains(&v))
}

/// One-pole smoothing coefficient for time constant `tau` at
/// `SAMPLE_RATE_HZ`: `alpha = 1 - exp(-T_sample / tau)`.  Smaller tau
/// -> larger alpha -> faster response; `tau = 0` gives 1
/// (instantaneous).
pub(crate) fn alpha_for(tau: Duration) -> f32 {
    let tau_secs = tau.as_secs_f32();
    if tau_secs <= 0.0 {
        return 1.0;
    }
    1.0 - (-1.0 / (SAMPLE_RATE_HZ * tau_secs)).exp()
}

/// Static gain stage.
pub struct Gain {
    /// Linear amplitude multiplier.
    linear: f32,
}

impl Gain {
    #[must_use]
    pub fn new(gain: dB) -> Self {
        Self {
            linear: gain.linear(),
        }
    }
}

impl PcmStage for Gain {
    fn process(&mut self, frame: &mut [f32]) {
        for x in frame {
            *x *= self.linear;
        }
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Appends `id` to a shared log on every `process` call so tests
    /// can observe stage order.
    struct Probe {
        id: u8,
        log: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    }

    impl PcmStage for Probe {
        fn process(&mut self, _frame: &mut [f32]) {
            self.log.lock().unwrap().push(self.id);
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn empty_chain_is_bit_exact() {
        let mut chain = Chain::new(Vec::new());
        let orig = [1i16, -1, i16::MIN, i16::MAX, 12345];
        let mut buf = orig;
        chain.process(&mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn stages_run_in_order() {
        const IDS: [u8; 3] = [1, 2, 3];
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut chain = Chain::new(
            IDS.iter()
                .map(|&id| {
                    Box::new(Probe {
                        id,
                        log: log.clone(),
                    }) as Box<dyn PcmStage>
                })
                .collect(),
        );
        chain.process(&mut [0i16; 4]);
        assert_eq!(*log.lock().unwrap(), IDS);
    }

    #[test]
    fn unity_gain_round_trips_exactly() {
        let mut chain = Chain::new(vec![Box::new(Gain::new(dB::UNITY))]);
        let orig = [1i16, -1, i16::MIN, i16::MAX, 12345, -27160];
        let mut buf = orig;
        chain.process(&mut buf);
        assert_eq!(buf, orig);
        assert_eq!(chain.take_summary().clipped_samples, 0);
    }

    #[test]
    fn quantizer_rounds_and_counts_clips() {
        // +6 dB doubles: 20000 clips, 3 -> 6 (exact), 1 -> 2.
        let mut chain = Chain::new(vec![Box::new(Gain::new(dB(20.0 * 2f32.log10())))]);
        let mut buf = [20000i16, -20000, 3, 1];
        chain.process(&mut buf);
        assert_eq!(buf, [i16::MAX, i16::MIN, 6, 2]);
        let s = chain.take_summary();
        assert_eq!(s.samples, 4);
        assert_eq!(s.clipped_samples, 2);
        assert_eq!(chain.take_summary().clipped_samples, 0);
    }

    #[test]
    fn quantizer_rounds_not_truncates() {
        // x0.9: 3 -> 2.7 rounds to 3 (truncation gives 2).
        let mut chain = Chain::new(vec![Box::new(Gain::new(dB(20.0 * 0.9f32.log10())))]);
        let mut buf = [3i16, -3];
        chain.process(&mut buf);
        assert_eq!(buf, [3, -3]);
    }
}
