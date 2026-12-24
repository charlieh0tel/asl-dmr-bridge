//! Look-ahead peak limiter: the chain's single output-ceiling stage.
//!
//! Input runs through a `LOOKAHEAD_SAMPLES` delay line.  Each sample,
//! the gain reduction (GR) needed to keep every sample in the window
//! at or below the ceiling is computed; GR ramps toward it with a
//! short attack, sized so it has (all but) converged by the time the
//! peak leaves the delay line, and recovers with a one-pole `release`.
//! A per-sample guard on the emitted sample removes the attack ramp's
//! small residual, so the ceiling holds exactly.  GR state carries
//! across frames, so frame boundaries add no gain steps.
//!
//! Output is delayed by `LOOKAHEAD_SAMPLES` (2 ms); the delay line
//! starts (and resets) full of silence.

use std::collections::VecDeque;
use std::time::Duration;

use crate::chain::PcmStage;
use crate::chain::StageSummary;
use crate::chain::alpha_for;
use crate::db::dB;

/// Look-ahead window: 16 samples = 2 ms at 8 kHz.  Short enough to
/// be inaudible as latency; long enough for a smooth attack.
const LOOKAHEAD_SAMPLES: usize = 16;

/// Attack time constants that fit in the look-ahead window.  Four
/// leaves e^-4 (~2%) of a GR step for the per-sample guard.
const ATTACK_TIME_CONSTANTS: f32 = 4.0;

/// Static configuration for one limiter.
#[derive(Debug, Clone, Copy)]
pub struct LimiterParams {
    /// Output ceiling in dBFS (at most 0).
    pub ceiling: dB,
    /// One-pole time constant for GR recovering toward unity.
    pub release: Duration,
}

/// Per-call limiter behavior summary.  Drained by `take_summary`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LimiterSummary {
    /// Samples processed.
    pub samples: u64,
    /// Samples emitted with gain reduction applied.
    pub limited_samples: u64,
    /// Deepest GR applied (linear, 1.0 = none).  `None` if the
    /// limiter never engaged.
    pub gr_min: Option<f32>,
    /// Peak output amplitude (linear).
    pub peak_out: f32,
}

pub struct Limiter {
    /// Linear amplitude ceiling, (0, 1].
    ceiling: f32,
    attack_alpha: f32,
    release_alpha: f32,
    /// Last `LOOKAHEAD_SAMPLES` inputs, oldest first.
    delay: VecDeque<f32>,
    /// Current smoothed GR (linear, (0, 1]).
    gr: f32,
    summary: LimiterSummary,
}

impl Limiter {
    #[must_use]
    pub fn new(params: LimiterParams) -> Self {
        Self {
            ceiling: params.ceiling.linear().min(1.0),
            attack_alpha: 1.0 - (-ATTACK_TIME_CONSTANTS / LOOKAHEAD_SAMPLES as f32).exp(),
            release_alpha: alpha_for(params.release),
            delay: VecDeque::from(vec![0.0; LOOKAHEAD_SAMPLES]),
            gr: 1.0,
            summary: LimiterSummary::default(),
        }
    }

    /// GR that brings `peak` down to the ceiling (1.0 if it fits).
    fn required_gr(&self, peak: f32) -> f32 {
        if peak > self.ceiling {
            self.ceiling / peak
        } else {
            1.0
        }
    }
}

impl PcmStage for Limiter {
    fn process(&mut self, frame: &mut [f32]) {
        for s in frame {
            self.delay.push_back(*s);
            let window_peak = self.delay.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let target = self.required_gr(window_peak);
            let alpha = if target < self.gr {
                self.attack_alpha
            } else {
                self.release_alpha
            };
            self.gr += alpha * (target - self.gr);
            let x = self.delay.pop_front().expect("delay line is non-empty");
            // Guard: the attack ramp may still be a hair short when
            // the peak emerges.
            let gr = self.gr.min(self.required_gr(x.abs()));
            let y = x * gr;
            *s = y;
            self.summary.samples += 1;
            self.summary.peak_out = self.summary.peak_out.max(y.abs());
            if gr < 1.0 {
                self.summary.limited_samples += 1;
                self.summary.gr_min = Some(self.summary.gr_min.map_or(gr, |m| m.min(gr)));
            }
        }
    }

    fn reset(&mut self) {
        self.delay.iter_mut().for_each(|v| *v = 0.0);
        self.gr = 1.0;
    }

    fn take_summary(&mut self) -> Option<StageSummary> {
        Some(StageSummary::Limiter(std::mem::take(&mut self.summary)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::Chain;

    const RELEASE: Duration = Duration::from_millis(50);
    const FRAME_SAMPLES: usize = 160;

    fn limiter(ceiling_dbfs: f32) -> Limiter {
        Limiter::new(LimiterParams {
            ceiling: dB(ceiling_dbfs),
            release: RELEASE,
        })
    }

    fn peak(buf: &[f32]) -> f32 {
        buf.iter().fold(0.0_f32, |m, v| m.max(v.abs()))
    }

    #[test]
    fn below_ceiling_is_delayed_pass_through() {
        let mut lim = limiter(-3.0);
        let input: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| 0.1 * (i as f32 * 0.3).sin())
            .collect();
        let mut buf = input.clone();
        lim.process(&mut buf);
        assert!(buf[..LOOKAHEAD_SAMPLES].iter().all(|&v| v == 0.0));
        assert_eq!(
            buf[LOOKAHEAD_SAMPLES..],
            input[..FRAME_SAMPLES - LOOKAHEAD_SAMPLES]
        );
        let Some(StageSummary::Limiter(s)) = lim.take_summary() else {
            panic!("limiter summary");
        };
        assert_eq!(s.limited_samples, 0);
        assert!(s.gr_min.is_none());
    }

    #[test]
    fn holds_ceiling_on_transient() {
        // Quiet tone with a single near-full-scale spike.
        let ceiling_dbfs = -6.0;
        let mut lim = limiter(ceiling_dbfs);
        let mut buf = [0.05_f32; FRAME_SAMPLES];
        buf[80] = 0.9;
        let mut tail = [0.05_f32; FRAME_SAMPLES];
        lim.process(&mut buf);
        lim.process(&mut tail);
        let ceiling = dB(ceiling_dbfs).linear();
        assert!(peak(&buf).max(peak(&tail)) <= ceiling + 1e-6);
        let Some(StageSummary::Limiter(s)) = lim.take_summary() else {
            panic!("limiter summary");
        };
        assert!(s.limited_samples > 0);
        assert!(s.gr_min.is_some_and(|gr| gr < 1.0));
    }

    #[test]
    fn no_gain_steps_at_frame_boundaries() {
        // A tone swelling from 0.4 to 1.0 against a 0.5 ceiling keeps
        // the limiter engaged across many frames.  The applied gain
        // (out / delayed in) must move smoothly: no frame-boundary
        // steps like a per-frame brick-wall's.
        const FRAMES: usize = 20;
        const MAX_GAIN_STEP: f32 = 0.01;
        let mut lim = limiter(20.0 * 0.5f32.log10());
        let n = FRAMES * FRAME_SAMPLES;
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let env = 0.4 + 0.6 * i as f32 / n as f32;
                env * (std::f32::consts::TAU * 1000.0 * i as f32 / 8000.0).sin()
            })
            .collect();
        let mut output = input.clone();
        for frame in output.chunks_mut(FRAME_SAMPLES) {
            lim.process(frame);
        }
        // Gain is only observable where the input is well away from
        // a zero crossing.
        let gains: Vec<f32> = (LOOKAHEAD_SAMPLES..n)
            .filter(|&i| input[i - LOOKAHEAD_SAMPLES].abs() > 0.2)
            .map(|i| output[i] / input[i - LOOKAHEAD_SAMPLES])
            .collect();
        let worst = gains
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst < MAX_GAIN_STEP, "gain step {worst}");
        assert!(peak(&output) <= 0.5 + 1e-6);
    }

    #[test]
    fn reset_clears_delay_line() {
        let mut lim = limiter(-1.0);
        let mut loud = [0.9_f32; FRAME_SAMPLES];
        lim.process(&mut loud);
        lim.reset();
        let mut silence = [0.0_f32; FRAME_SAMPLES];
        lim.process(&mut silence);
        assert!(silence.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn in_chain_never_clips() {
        let mut chain = Chain::new(vec![Box::new(limiter(0.0))]);
        let mut buf = [i16::MAX; FRAME_SAMPLES];
        for _ in 0..3 {
            chain.process(&mut buf);
            buf.fill(i16::MIN);
        }
        assert_eq!(chain.take_summary().clipped_samples, 0);
    }
}
