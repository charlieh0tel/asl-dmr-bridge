//! Per-call automatic gain control on the USRP-tx (digital -> analog)
//! path.
//!
//! Inbound DMR audio levels vary widely -- Brandmeister aggregates
//! many radios with different mic gains, codec versions, and on-air
//! signal strength.  AGC tracks a peak envelope and steers gain toward
//! a target dBFS so the FM listener hears consistent loudness.
//!
//! Two cascaded one-pole smoothers, each with asymmetric time
//! constants:
//!   - envelope follower on |x| (`attack` / `release`): rises fast on
//!     louder signals, falls slowly on quieter ones.
//!   - gain smoother toward `target / envelope` (`gain_attack` /
//!     `gain_release`): cuts gain fast when the envelope says louder,
//!     restores it slowly to avoid pumping on speech pauses.
//!
//! The cascade's effective response is slower than either stage
//! alone (with equal constants, roughly 2x the time constant).
//!
//! A noise gate on short-term RMS (with hysteresis) freezes the gain
//! during pauses and hiss so it does not climb toward `max_gain_db`.
//!
//! `reset()` zeros state at call boundaries so each new talker starts
//! from a clean baseline rather than inheriting the previous call's
//! gain.  Off by default.
//!
//! The AGC does not bound its output: transients the slow gain cannot
//! catch go over the target, and the `limiter` stage that always
//! follows an enabled AGC in the chain holds the ceiling.

use std::time::Duration;

use crate::chain::PcmStage;
use crate::chain::StageSummary;
use crate::chain::alpha_for;

/// Gate level must rise this far above `noise_gate_dbfs` to reopen a
/// closed gate, so a level hovering at the threshold doesn't chatter
/// the gate open and shut.
const GATE_HYSTERESIS_DB: f32 = 3.0;

/// Time constant of the gate's short-term mean-square detector.  Fast
/// enough that the gate closes within ~20 ms of a pause (before the
/// slow gain can climb), slow enough to average hiss peaks away.
const GATE_DETECTOR_TAU: Duration = Duration::from_millis(2);

/// Static configuration for one AGC instance.
#[derive(Debug, Clone, Copy)]
pub struct AgcParams {
    /// Target peak in dBFS (negative; e.g. -6 leaves 6 dB headroom).
    pub target_dbfs: f32,
    /// One-pole time constant for the envelope's rise on louder
    /// signals.  Smaller = faster attack = better peak control,
    /// audible if too aggressive.
    pub attack: Duration,
    /// One-pole time constant for the envelope's fall on quieter
    /// signals.  Larger = smoother, less pumping.
    pub release: Duration,
    /// One-pole time constant for the gain falling (signal louder
    /// than target).
    pub gain_attack: Duration,
    /// One-pole time constant for the gain rising (signal quieter
    /// than target).
    pub gain_release: Duration,
    /// Cap on how much we amplify a quiet signal.  Prevents the AGC
    /// from boosting hum / noise floor when the input is silence.
    pub max_gain_db: f32,
    /// Below this short-term RMS level, freeze gain and stop
    /// tracking; tracking resumes once the level is
    /// `GATE_HYSTERESIS_DB` above it.  Prevents the AGC from chasing the noise floor
    /// during pauses and ramping the gain up to `max_gain_db`, which
    /// would slam background noise into the listener when speech
    /// resumes.
    pub noise_gate_dbfs: f32,
}

#[cfg(test)]
impl AgcParams {
    /// Sane defaults for DMR voice on an FM-side listener: -6 dBFS
    /// target with 10 ms attack, 200 ms release, 30 dB max boost.
    /// Test-only -- production builds AgcParams directly from
    /// config fields, so this would otherwise be dead code.
    fn default_voice() -> Self {
        Self {
            target_dbfs: -6.0,
            attack: Duration::from_millis(10),
            release: Duration::from_millis(200),
            gain_attack: Duration::from_millis(10),
            gain_release: Duration::from_millis(200),
            max_gain_db: 12.0,
            noise_gate_dbfs: -50.0,
        }
    }
}

/// Per-call AGC behavior summary.  Populated as `process` runs;
/// drained + reset by `take_summary`.  All gains in linear units;
/// peaks in linear amplitude (`[0, 1]`) so the caller can format as
/// dB or raw.
#[derive(Debug, Clone, Copy, Default)]
pub struct AgcSummary {
    /// Total samples processed in this call.
    pub samples: u64,
    /// Samples where the noise-floor gate kept gain frozen.
    pub frozen_samples: u64,
    /// Min smoothed gain seen during the call (linear).  `None` if
    /// no samples processed.
    pub gain_min: Option<f32>,
    /// Max smoothed gain seen (linear).
    pub gain_max: Option<f32>,
    /// Sum of gains over all samples; divide by `samples` for mean.
    pub gain_sum: f32,
    /// Peak input amplitude (linear, in [0, 1]).
    pub peak_in: f32,
    /// Peak output amplitude (linear; may exceed 1.0, since the
    /// limiter after the AGC bounds it).
    pub peak_out: f32,
}

impl AgcSummary {
    /// Mean smoothed gain (linear).  Returns 1.0 (unity) if the
    /// summary is empty.
    #[must_use]
    pub fn gain_mean(&self) -> f32 {
        if self.samples == 0 {
            1.0
        } else {
            self.gain_sum / self.samples as f32
        }
    }
}

pub struct Agc {
    /// Target peak (linear).
    target: f32,
    /// Gain ceiling (linear).
    max_gain: f32,
    /// Mean square below which an open gate closes.
    gate_close_power: f32,
    /// Mean square at or above which a closed gate opens.
    gate_open_power: f32,
    /// One-pole alpha of the gate's mean-square detector.
    gate_alpha: f32,
    /// Short-term mean square of x, the gate's level detector.
    gate_power: f32,
    /// One-pole alphas for the envelope rising / falling.
    env_attack_alpha: f32,
    env_release_alpha: f32,
    /// One-pole alphas for the gain falling / rising.
    gain_attack_alpha: f32,
    gain_release_alpha: f32,
    /// Peak envelope of |x| (linear).
    envelope: f32,
    /// Smoothed gain applied to the output (linear).
    gain: f32,
    /// Whether the noise gate lets the gain track.  Starts closed:
    /// the level must clear `gate_open_power` first.
    gate_is_open: bool,
    summary: AgcSummary,
}

impl Agc {
    pub fn new(params: AgcParams) -> Self {
        Self {
            target: db_to_linear(params.target_dbfs),
            max_gain: db_to_linear(params.max_gain_db),
            gate_close_power: db_to_linear(params.noise_gate_dbfs).powi(2),
            gate_open_power: db_to_linear(params.noise_gate_dbfs + GATE_HYSTERESIS_DB).powi(2),
            gate_alpha: alpha_for(GATE_DETECTOR_TAU),
            gate_power: 0.0,
            env_attack_alpha: alpha_for(params.attack),
            env_release_alpha: alpha_for(params.release),
            gain_attack_alpha: alpha_for(params.gain_attack),
            gain_release_alpha: alpha_for(params.gain_release),
            envelope: 0.0,
            gain: 1.0,
            gate_is_open: false,
            summary: AgcSummary::default(),
        }
    }
}

impl PcmStage for Agc {
    /// Apply AGC in place to one frame: each sample feeds the
    /// envelope follower and gain smoother and is emitted with the
    /// smoothed gain applied.
    fn process(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            let x = *s;
            let abs_x = x.abs();
            self.summary.samples += 1;
            if abs_x > self.summary.peak_in {
                self.summary.peak_in = abs_x;
            }

            // Envelope follower: fast attack, slow release.
            let env_alpha = if abs_x > self.envelope {
                self.env_attack_alpha
            } else {
                self.env_release_alpha
            };
            self.envelope += env_alpha * (abs_x - self.envelope);

            // Noise gate on short-term RMS, not |x|: hiss whose peaks
            // poke above the threshold has an RMS below it, so the
            // gain stays frozen instead of creeping up.  Not on the
            // slow peak envelope either: that takes ~1 s to decay
            // through the gate after speech stops, while the gain
            // climbs.  The envelope keeps updating either way so it
            // stays current for the next syllable.
            self.gate_power += self.gate_alpha * (x * x - self.gate_power);
            self.gate_is_open = if self.gate_is_open {
                self.gate_power >= self.gate_close_power
            } else {
                self.gate_power >= self.gate_open_power
            };
            if self.gate_is_open {
                let target_gain = (self.target / self.envelope).min(self.max_gain);
                let gain_alpha = if target_gain < self.gain {
                    self.gain_attack_alpha
                } else {
                    self.gain_release_alpha
                };
                self.gain += gain_alpha * (target_gain - self.gain);
            } else {
                self.summary.frozen_samples += 1;
            }

            // Track gain stats AFTER any update on this sample so
            // we record what's actually applied.
            self.summary.gain_sum += self.gain;
            self.summary.gain_min = Some(match self.summary.gain_min {
                Some(m) => m.min(self.gain),
                None => self.gain,
            });
            self.summary.gain_max = Some(match self.summary.gain_max {
                Some(m) => m.max(self.gain),
                None => self.gain,
            });

            let y = x * self.gain;
            self.summary.peak_out = self.summary.peak_out.max(y.abs());
            *s = y;
        }
    }

    /// Clear envelope and gain so the next talker starts from a
    /// neutral state.
    fn reset(&mut self) {
        self.envelope = 0.0;
        self.gain = 1.0;
        self.gate_power = 0.0;
        self.gate_is_open = false;
    }

    fn take_summary(&mut self) -> Option<StageSummary> {
        Some(StageSummary::Agc(std::mem::take(&mut self.summary)))
    }
}

/// dB to linear amplitude.
fn db_to_linear(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::FULL_SCALE;

    /// Samples the envelope needs to rise past the gate's open
    /// threshold on speech-level input.
    const ONSET_SAMPLES: u64 = 8;

    /// Run one i16 frame through `agc` (normalize, process, round).
    fn process(agc: &mut Agc, buf: &mut [i16]) {
        let mut frame: Vec<f32> = buf.iter().map(|&s| f32::from(s) / FULL_SCALE).collect();
        PcmStage::process(agc, &mut frame);
        for (s, y) in buf.iter_mut().zip(frame) {
            *s = (y * FULL_SCALE)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        }
    }

    fn summary(agc: &mut Agc) -> AgcSummary {
        let Some(StageSummary::Agc(s)) = agc.take_summary() else {
            panic!("AGC must report an AGC summary");
        };
        s
    }

    /// Run a constant amplitude through the AGC long enough for it to
    /// converge and return the final per-sample peak.
    fn run_constant(agc: &mut Agc, level_dbfs: f32, frames: usize) -> f32 {
        let amp = (db_to_linear(level_dbfs) * FULL_SCALE) as i16;
        let mut buf = [amp; 160];
        let mut last_peak: u16 = 0;
        for _ in 0..frames {
            buf.fill(amp);
            process(agc, &mut buf);
            last_peak = buf
                .iter()
                .copied()
                .map(i16::unsigned_abs)
                .max()
                .unwrap_or(0);
        }
        f32::from(last_peak) / FULL_SCALE
    }

    #[test]
    fn convergence_brings_quiet_input_up_to_target() {
        // -12 dBFS input is within max_gain_db (12 dB) of the
        // target (-6 dBFS), so AGC can fully reach target.
        let mut agc = Agc::new(AgcParams::default_voice());
        // 200 frames * 20 ms = 4 s, plenty for 200 ms release to settle.
        let peak = run_constant(&mut agc, -12.0, 200);
        let peak_db = 20.0 * peak.log10();
        // Within 2 dB of target; the slow release means we approach
        // asymptotically.
        assert!(
            (peak_db - (-6.0)).abs() < 2.0,
            "expected ~-6 dBFS, got {peak_db:.2}"
        );
    }

    #[test]
    fn convergence_brings_loud_input_down_to_target() {
        // Loud input (-1 dBFS, near full-scale) should also converge
        // to target.
        let mut agc = Agc::new(AgcParams::default_voice());
        let peak = run_constant(&mut agc, -1.0, 50);
        let peak_db = 20.0 * peak.log10();
        // Loud input drives the attack path, faster convergence.
        assert!(
            (peak_db - (-6.0)).abs() < 2.0,
            "expected ~-6 dBFS, got {peak_db:.2}"
        );
    }

    #[test]
    fn silence_does_not_panic_or_overflow() {
        // All-zero input must be a no-op (no NaN, no boost-to-infinity).
        let mut agc = Agc::new(AgcParams::default_voice());
        let mut buf = [0i16; 160];
        for _ in 0..50 {
            process(&mut agc, &mut buf);
        }
        assert!(buf.iter().all(|&s| s == 0));
    }

    #[test]
    fn reset_returns_to_neutral_state() {
        let mut agc = Agc::new(AgcParams::default_voice());
        let _ = run_constant(&mut agc, -12.0, 200);
        // Gain should be well above 1.0 after pulling -12 to -6.
        assert!(agc.gain > 1.5);
        agc.reset();
        assert_eq!(agc.envelope, 0.0);
        assert_eq!(agc.gain, 1.0);
    }

    #[test]
    fn max_gain_caps_silence_amplification() {
        // With max_gain_db = 0, AGC must never amplify.  Run a quiet
        // input and verify peak stays at or below the input level.
        // noise_gate_dbfs = -200 effectively disables the gate so
        // this test isolates the max_gain cap.
        let mut agc = Agc::new(AgcParams {
            max_gain_db: 0.0,
            noise_gate_dbfs: -200.0,
            ..AgcParams::default_voice()
        });
        let peak = run_constant(&mut agc, -30.0, 200);
        let peak_db = 20.0 * peak.log10();
        // Input was -30 dBFS; output peak must not exceed -30.
        assert!(peak_db <= -29.0, "max_gain=0 amplified anyway: {peak_db}");
    }

    #[test]
    fn noise_gate_freezes_gain_below_threshold() {
        // Input below the gate (-55 dBFS, gate at -50) must not pull
        // gain up.  Without the gate the envelope follower would
        // ramp gain to max_gain to chase the noise; with the gate
        // enabled the gain stays at its starting value.
        let mut agc = Agc::new(AgcParams::default_voice());
        let _ = run_constant(&mut agc, -55.0, 200);
        assert!(
            (agc.gain - 1.0).abs() < 0.01,
            "gate failed: gain drifted in noise: {}",
            agc.gain
        );
    }

    #[test]
    fn noise_gate_freezes_gain_after_speech() {
        // Pull gain up with speech-level input, then drop to noise
        // below the gate.  Gain must stay at the speech-time value
        // rather than ramping up further toward max_gain.
        let mut agc = Agc::new(AgcParams::default_voice());
        let _ = run_constant(&mut agc, -12.0, 200);
        let speech_gain = agc.gain;
        let _ = run_constant(&mut agc, -55.0, 200);
        assert!(
            (agc.gain - speech_gain).abs() < 0.05,
            "gate failed: gain {} drifted from speech-time {}",
            agc.gain,
            speech_gain,
        );
    }

    #[test]
    fn noise_gate_holds_gain_on_hiss() {
        // Uniform hiss peaking at -46 dBFS: ~10% of samples are above
        // the gate's -47 dBFS open threshold, but its RMS (-51 dBFS)
        // is below the -50 dBFS gate.  An instantaneous-|x| gate would
        // let those samples pull gain toward max_gain.
        const HISS_PEAK_DBFS: f32 = -46.0;
        const FRAMES: usize = 200;
        let mut agc = Agc::new(AgcParams::default_voice());
        let amp = db_to_linear(HISS_PEAK_DBFS) * FULL_SCALE;
        let mut seed: u32 = 1;
        for _ in 0..FRAMES {
            let mut buf = [0i16; 160];
            for s in &mut buf {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let uniform = f32::from((seed >> 16) as u16) / f32::from(u16::MAX) * 2.0 - 1.0;
                *s = (amp * uniform).round() as i16;
            }
            process(&mut agc, &mut buf);
        }
        assert!(
            (agc.gain - 1.0).abs() < 0.01,
            "gain drifted on hiss: {}",
            agc.gain
        );
    }

    #[test]
    fn noise_gate_hysteresis_holds_open_just_below_threshold() {
        // Opened by speech, the gate stays open with the envelope
        // 1 dB above the threshold (inside the hysteresis band),
        // closes 1 dB below it, and does not reopen in the band.
        let mut agc = Agc::new(AgcParams::default_voice());
        let _ = run_constant(&mut agc, -12.0, 50);
        let _ = run_constant(&mut agc, -49.0, 200);
        assert!(agc.gate_is_open, "gate closed inside hysteresis band");
        let _ = run_constant(&mut agc, -51.0, 200);
        assert!(!agc.gate_is_open, "gate open below threshold");
        let _ = run_constant(&mut agc, -49.0, 200);
        assert!(!agc.gate_is_open, "gate reopened inside hysteresis band");
    }

    #[test]
    fn summary_tracks_gain_and_frozen_samples() {
        let mut agc = Agc::new(AgcParams::default_voice());
        // 100 frames of -12 dBFS converges gain above 1.0.
        let _ = run_constant(&mut agc, -12.0, 100);
        let s = summary(&mut agc);
        assert_eq!(s.samples, 100 * 160);
        // -12 dBFS is well above the gate; only the first samples,
        // while the envelope rises from zero, stay frozen.
        assert!(
            s.frozen_samples < ONSET_SAMPLES,
            "frozen {}",
            s.frozen_samples
        );
        let gmax = s.gain_max.unwrap();
        let gmin = s.gain_min.unwrap();
        assert!(gmax > 1.0 && gmin >= 1.0);
        assert!(s.gain_mean() > 1.0);
        // take_summary clears for next call.
        let s2 = summary(&mut agc);
        assert_eq!(s2.samples, 0);
        assert!(s2.gain_min.is_none());
    }

    #[test]
    fn summary_counts_gated_samples() {
        let mut agc = Agc::new(AgcParams::default_voice());
        // -55 dBFS is below the -50 dBFS gate.
        let _ = run_constant(&mut agc, -55.0, 50);
        let s = summary(&mut agc);
        assert_eq!(s.samples, 50 * 160);
        assert_eq!(s.frozen_samples, 50 * 160);
    }

    #[test]
    fn does_not_clip_full_scale_input() {
        // Full-scale input must not overflow i16 after AGC.  The
        // clamp before the i16 cast keeps the float in [-1, 1] so
        // the cast never saturate-overflows.  The actual assertion
        // is "didn't panic and produced non-trivial output".
        let mut agc = Agc::new(AgcParams::default_voice());
        let mut buf = [i16::MAX; 160];
        for _ in 0..10 {
            buf.fill(i16::MAX);
            process(&mut agc, &mut buf);
        }
        // After convergence, full-scale input is attenuated to
        // ~target (-6 dBFS).  Just sanity-check that the output is
        // non-zero so we know the pipeline ran end-to-end.
        assert!(buf.iter().any(|&s| s != 0));
    }
}
