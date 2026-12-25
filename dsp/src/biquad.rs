//! IIR biquad filter (transposed Direct Form II) and a small fixed-N
//! cascade.  Used as the FM->DMR pre-encode filter stage; coefficients
//! are caller-supplied so this crate stays free of any specific filter
//! design.

use crate::chain::PcmStage;

/// Single biquad section with normalized coefficients (a0 == 1).
/// `Biquad::new` divides through by a0 so callers can pass denormalized
/// coefficients directly from a filter design.
///
/// State is two floats per the transposed DF-II topology, which trades
/// one extra add per sample for better numerical stability than direct
/// DF-I at audio sample rates.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub fn new(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Fixed-N biquad cascade.  Sections run in order; output of section i
/// feeds section i+1.
#[derive(Debug, Clone, Copy)]
pub struct BiquadCascade<const N: usize> {
    sections: [Biquad; N],
}

impl<const N: usize> BiquadCascade<N> {
    pub fn new(sections: [Biquad; N]) -> Self {
        Self { sections }
    }

    pub fn reset(&mut self) {
        for s in &mut self.sections {
            s.reset();
        }
    }

    pub fn process(&mut self, x: f32) -> f32 {
        let mut y = x;
        for s in &mut self.sections {
            y = s.process(y);
        }
        y
    }
}

impl<const N: usize> PcmStage for BiquadCascade<N> {
    fn process(&mut self, frame: &mut [f32]) {
        for x in frame {
            *x = BiquadCascade::process(self, *x);
        }
    }

    fn reset(&mut self) {
        BiquadCascade::reset(self);
    }
}

/// 5-section voice-band filter for the FM->DMR pre-encode path, sample
/// rate 8000 Hz:
///
/// - High-pass: 6th-order elliptic, passband edge 300 Hz, 0.2 dB
///   passband ripple, 40 dB minimum stopband attenuation.  The
///   stopband edge lands at ~257 Hz, so the whole CTCSS band
///   (67.0-254.1 Hz) is down >= 40 dB while voice from 300 Hz up is
///   within 0.2 dB.  Group delay peaks at ~15 ms just above 300 Hz
///   (~0.2 ms at 1 kHz).
/// - Low-pass: 4th-order Butterworth at 3600 Hz: -0.35 dB at 3400 Hz
///   (top of the AMBE+2 speech band), -3 dB at 3600 Hz, -25 dB at
///   3800 Hz; bilinear zeros at Nyquist.
///
/// To regenerate (scipy; coefficients printed as shortest-round-trip
/// f32):
/// ```python
/// import numpy as np
/// from scipy.signal import butter, ellip
/// hp = ellip(6, 0.2, 40, 300, btype='high', fs=8000, output='sos')
/// lp = butter(4, 3600, btype='low', fs=8000, output='sos')
/// sos = np.vstack([hp, lp]).astype(np.float32)  # rows: b0 b1 b2 a0 a1 a2
/// ```
///
// [TODO] @charlieh0tel: add a narrow CTCSS-PL notch (single biquad,
// Q ~= 12) keyed on the operator's PL frequency.  Targets the PL
// carrier without disturbing the voice band -- a less invasive
// alternative to the HP/LP shaping above.
pub fn pre_encode_voice_8khz() -> BiquadCascade<5> {
    BiquadCascade::new([
        Biquad::new(
            0.68836075, -1.3734243, 0.68836075, 1.0, -1.4677655, 0.5736614,
        ),
        Biquad::new(1.0, -1.9731551, 1.0, 1.0, -1.8319447, 0.89443165),
        Biquad::new(1.0, -1.9607767, 1.0, 1.0, -1.927555, 0.9800219),
        Biquad::new(
            0.66201586, 1.3240317, 0.66201586, 1.0, 1.4796742, 0.55582154,
        ),
        Biquad::new(1.0, 2.0, 1.0, 1.0, 1.7009643, 0.7884997),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_biquad_preserves_signal() {
        let mut b = Biquad::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        for x in [0.0_f32, 0.5, -0.25, 1.0, -1.0] {
            assert!((b.process(x) - x).abs() < 1e-6);
        }
    }

    #[test]
    fn reset_zeroes_state() {
        let mut b = Biquad::new(1.0, 0.5, 0.25, 1.0, -0.3, 0.1);
        for _ in 0..10 {
            b.process(0.5);
        }
        assert_ne!(b.z1, 0.0);
        b.reset();
        assert_eq!(b.z1, 0.0);
        assert_eq!(b.z2, 0.0);
    }

    #[test]
    fn cascade_passes_through_three_unit_sections() {
        let unit = Biquad::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let mut c = BiquadCascade::new([unit; 3]);
        for x in [0.0_f32, 0.5, -0.25] {
            assert!((c.process(x) - x).abs() < 1e-6);
        }
    }

    #[test]
    fn stage_clamps_overflow_in_chain() {
        // b0=2 doubles the output; verify we clamp instead of wrapping.
        let c = BiquadCascade::new([Biquad::new(2.0, 0.0, 0.0, 1.0, 0.0, 0.0)]);
        let mut chain = crate::chain::Chain::new(vec![Box::new(c)]);
        let mut buf = [20000i16, -20000];
        chain.process(&mut buf);
        assert_eq!(buf[0], i16::MAX);
        assert_eq!(buf[1], i16::MIN);
    }

    const SAMPLE_RATE_HZ: f32 = 8000.0;

    /// Gain in dB of `pre_encode_voice_8khz` for a steady sine at
    /// `freq`: output RMS over input RMS, both over the last second of
    /// a 2 s run (the first second lets the high-pass ring-down settle).
    fn pre_encode_gain_db(freq: f32) -> f32 {
        let n = 2 * SAMPLE_RATE_HZ as usize;
        let amplitude = 0.5;
        let mut f = pre_encode_voice_8khz();
        let (sum_in, sum_out) = (0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE_HZ;
                let x = amplitude * (std::f32::consts::TAU * freq * t).sin();
                (i, x, f.process(x))
            })
            .filter(|&(i, _, _)| i >= n / 2)
            .fold((0.0_f64, 0.0_f64), |(si, so), (_, x, y)| {
                (si + f64::from(x * x), so + f64::from(y * y))
            });
        (10.0 * (sum_out / sum_in).log10()) as f32
    }

    #[test]
    fn pre_encode_rejects_ctcss_band() {
        // Spread of standard CTCSS tones, lowest (67.0) to highest (254.1).
        // Design floor is 40 dB; 2 dB slack for f32 and measurement.
        const MIN_REJECTION_DB: f32 = 38.0;
        for freq in [67.0, 100.0, 151.4, 203.5, 254.1] {
            let g = pre_encode_gain_db(freq);
            assert!(g < -MIN_REJECTION_DB, "{freq} Hz gain {g:.1} dB");
        }
    }

    #[test]
    fn pre_encode_passes_speech_band() {
        // (freq Hz, max droop dB).  Design: 0.2 dB HP ripple from
        // 300 Hz; LP -0.35 dB at 3400 Hz.
        for (freq, max_droop_db) in [(300.0, 0.5), (1000.0, 0.5), (3000.0, 0.5), (3400.0, 1.0)] {
            let g = pre_encode_gain_db(freq);
            assert!(
                g > -max_droop_db && g < max_droop_db,
                "{freq} Hz gain {g:.2} dB outside +/-{max_droop_db} dB"
            );
        }
    }

    #[test]
    fn pre_encode_rolls_off_near_nyquist() {
        // Design -25 dB at 3800 Hz.
        let g = pre_encode_gain_db(3800.0);
        assert!(g < -20.0, "3800 Hz gain {g:.1} dB not < -20 dB");
    }

    /// Long-run stability: feed a steady tone for a million samples
    /// (~2 minutes at 8 kHz) and assert the cascade never produces
    /// NaN/Inf and stays bounded.  Catches accidental regressions to
    /// a less-stable topology that would slowly accumulate error.
    #[test]
    fn pre_encode_long_run_stays_bounded() {
        let mut f = pre_encode_voice_8khz();
        let fs = SAMPLE_RATE_HZ;
        let freq = 1000.0_f32;
        let amp = 0.5_f32;
        let n = 1_000_000;
        let mut peak = 0.0_f32;
        for i in 0..n {
            let t = i as f32 / fs;
            let x = amp * (std::f32::consts::TAU * freq * t).sin();
            let y = f.process(x);
            assert!(y.is_finite(), "non-finite output at sample {i}: {y}");
            peak = peak.max(y.abs());
        }
        // Passband gain at 1 kHz is ~0 dB, so the peak should track the
        // input amplitude; the start-up transient overshoots ~14%.
        assert!(peak < 1.25 * amp, "peak {peak} suspiciously large");
    }
}
