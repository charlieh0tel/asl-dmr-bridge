//! Per-direction audio chains, built once from config at startup.
//!
//! Both directions run the same order: static trim (`[gain]`) ->
//! [FM->DMR only: voice-band HP/LP] -> AGC -> limiter.  Trim comes
//! first so it sets the level every later stage sees (and a positive
//! trim cannot push past the limiter); the HP runs before the AGC so
//! the AGC does not track CTCSS / DC the encoder never hears; the
//! limiter runs last so nothing after it can exceed its ceiling.
//! Static gain is applied here for every vocoder backend -- chips
//! included, whose own GAIN stays at 0 dB -- so `[gain]` means the
//! same thing regardless of backend.

use tracing::info;

use dsp::agc::Agc;
use dsp::agc::AgcParams;
use dsp::biquad::pre_encode_voice_8khz;
use dsp::chain::Chain;
use dsp::chain::Gain;
use dsp::chain::PcmStage;
use dsp::dB;
use dsp::limiter::Limiter;
use dsp::limiter::LimiterParams;

use crate::config;
use crate::config::RuntimeConfig;

/// FM->DMR chain: USRP rx PCM on its way to the encoder.
pub(crate) fn fm_to_dmr_chain(config: &RuntimeConfig) -> Chain {
    build_chain(
        "FM -> DMR",
        config.gain.fm_to_dmr_db,
        config.encode_filter.enabled,
        &config.agc.fm_to_dmr,
        &config.limiter.fm_to_dmr,
    )
}

/// DMR->FM chain: decoded PCM on its way to USRP tx.
pub(crate) fn dmr_to_fm_chain(config: &RuntimeConfig) -> Chain {
    build_chain(
        "DMR -> FM",
        config.gain.dmr_to_fm_db,
        false,
        &config.agc.dmr_to_fm,
        &config.limiter.dmr_to_fm,
    )
}

/// Assemble one direction's chain.  Disabled stages (and 0 dB trim)
/// are left out, so an all-off chain is a bit-exact pass-through.
/// Logs the chosen stages once at startup so the operator sees both
/// directions in the boot log.
fn build_chain(
    direction: &str,
    gain_db: f32,
    voice_filter: bool,
    agc: &config::AgcConfig,
    limiter: &config::LimiterConfig,
) -> Chain {
    info!(
        gain_db,
        voice_filter, "static gain + voice filter ({direction})"
    );
    let stages: Vec<Box<dyn PcmStage>> = [
        (gain_db != 0.0).then(|| Box::new(Gain::new(dB(gain_db))) as Box<dyn PcmStage>),
        voice_filter.then(|| Box::new(pre_encode_voice_8khz()) as Box<dyn PcmStage>),
        build_agc(agc, direction).map(|s| Box::new(s) as Box<dyn PcmStage>),
        build_limiter(limiter, agc.enabled, direction).map(|s| Box::new(s) as Box<dyn PcmStage>),
    ]
    .into_iter()
    .flatten()
    .collect();
    Chain::new(stages)
}

/// Build a limiter from its config block, or `None` when disabled.
/// An enabled AGC forces it on: the AGC does not bound its own
/// output.
fn build_limiter(
    cfg: &config::LimiterConfig,
    agc_enabled: bool,
    direction: &str,
) -> Option<Limiter> {
    if cfg.enabled || agc_enabled {
        info!(
            ceiling_dbfs = cfg.ceiling_dbfs,
            release = ?cfg.release,
            forced_by_agc = !cfg.enabled,
            "limiter enabled ({direction})"
        );
        Some(Limiter::new(LimiterParams {
            ceiling: dB(cfg.ceiling_dbfs),
            release: cfg.release,
        }))
    } else {
        info!("limiter disabled ({direction})");
        None
    }
}

/// Build an `Agc` from its config block, or `None` when disabled.
fn build_agc(cfg: &config::AgcConfig, direction: &str) -> Option<Agc> {
    if cfg.enabled {
        info!(
            target_dbfs = cfg.target_dbfs,
            attack = ?cfg.attack,
            release = ?cfg.release,
            gain_attack = ?cfg.gain_attack,
            gain_release = ?cfg.gain_release,
            max_gain_db = cfg.max_gain_db,
            noise_gate_dbfs = cfg.noise_gate_dbfs,
            "AGC enabled ({direction})",
        );
        Some(Agc::new(AgcParams {
            target_dbfs: cfg.target_dbfs,
            attack: cfg.attack,
            release: cfg.release,
            gain_attack: cfg.gain_attack,
            gain_release: cfg.gain_release,
            max_gain_db: cfg.max_gain_db,
            noise_gate_dbfs: cfg.noise_gate_dbfs,
        }))
    } else {
        info!("AGC disabled ({direction})");
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RATE_HZ: f32 = 8000.0;
    const FRAME_SAMPLES: usize = 160;
    /// Frames to run before measuring: 4 s, enough for every AGC time
    /// constant to settle.
    const SETTLE_FRAMES: usize = 200;
    /// Allowed distance from an expected level.
    const TOLERANCE_DB: f32 = 2.0;

    fn dbfs_to_linear(dbfs: f32) -> f32 {
        10f32.powf(dbfs / 20.0)
    }

    fn agc(target_dbfs: f32, max_gain_db: f32) -> config::AgcConfig {
        config::AgcConfig {
            enabled: true,
            target_dbfs,
            max_gain_db,
            ..config::AgcConfig::default()
        }
    }

    fn limiter(ceiling_dbfs: f32) -> config::LimiterConfig {
        config::LimiterConfig {
            enabled: true,
            ceiling_dbfs,
            ..config::LimiterConfig::default()
        }
    }

    fn off_agc() -> config::AgcConfig {
        config::AgcConfig::default()
    }

    fn off_limiter() -> config::LimiterConfig {
        config::LimiterConfig::default()
    }

    /// Drive a sum of `(freq_hz, dbfs)` tones through `chain` for
    /// `SETTLE_FRAMES` and return the last frame's peak in dBFS.
    fn settled_peak_dbfs(chain: &mut Chain, tones: &[(f32, f32)]) -> f32 {
        let mut peak = 0u16;
        for f in 0..SETTLE_FRAMES {
            let mut frame = [0i16; FRAME_SAMPLES];
            for (i, s) in frame.iter_mut().enumerate() {
                let t = (f * FRAME_SAMPLES + i) as f32 / SAMPLE_RATE_HZ;
                let x: f32 = tones
                    .iter()
                    .map(|&(hz, dbfs)| {
                        dbfs_to_linear(dbfs) * (std::f32::consts::TAU * hz * t).sin()
                    })
                    .sum();
                *s = (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            }
            chain.process(&mut frame);
            peak = frame.iter().map(|s| s.unsigned_abs()).max().unwrap();
        }
        20.0 * (f32::from(peak) / 32768.0).log10()
    }

    #[test]
    fn trim_runs_before_limiter() {
        // -6 dBFS + 12 dB trim would reach +6 dBFS; the limiter after
        // the trim holds it at its ceiling.
        const CEILING_DBFS: f32 = -3.0;
        let mut chain = build_chain("test", 12.0, false, &off_agc(), &limiter(CEILING_DBFS));
        let peak = settled_peak_dbfs(&mut chain, &[(1000.0, -6.0)]);
        assert!(peak <= CEILING_DBFS + 0.1, "peak {peak} over ceiling");
        assert_eq!(chain.take_summary().clipped_samples, 0);
    }

    #[test]
    fn trim_runs_before_agc() {
        // The AGC levels whatever the trim hands it, so a -10 dB trim
        // still lands on the AGC target (a trim after the AGC would
        // land 10 dB under it).
        const TARGET_DBFS: f32 = -6.0;
        let mut chain = build_chain(
            "test",
            -10.0,
            false,
            &agc(TARGET_DBFS, 24.0),
            &off_limiter(),
        );
        let peak = settled_peak_dbfs(&mut chain, &[(1000.0, -20.0)]);
        assert!(
            (peak - TARGET_DBFS).abs() < TOLERANCE_DB,
            "peak {peak} not at target"
        );
    }

    #[test]
    fn voice_filter_runs_before_agc() {
        // A loud sub-audible tone (CTCSS-like) under quiet voice: the
        // HP strips it before the AGC, so the AGC levels the voice to
        // target.  An AGC ahead of the HP would level on the tone and
        // leave the voice ~20 dB low.
        const TARGET_DBFS: f32 = -6.0;
        let mut chain = build_chain("test", 0.0, true, &agc(TARGET_DBFS, 24.0), &off_limiter());
        let peak = settled_peak_dbfs(&mut chain, &[(100.0, -6.0), (1000.0, -24.0)]);
        assert!(
            (peak - TARGET_DBFS).abs() < TOLERANCE_DB,
            "peak {peak} not at target"
        );
    }

    #[test]
    fn agc_runs_before_limiter() {
        // AGC pushes toward -1 dBFS; the limiter after it caps at -6.
        const CEILING_DBFS: f32 = -6.0;
        let mut chain = build_chain("test", 0.0, false, &agc(-1.0, 24.0), &limiter(CEILING_DBFS));
        let peak = settled_peak_dbfs(&mut chain, &[(1000.0, -20.0)]);
        assert!(peak <= CEILING_DBFS + 0.1, "peak {peak} over ceiling");
    }

    #[test]
    fn agc_brings_limiter() {
        // AGC alone still gets the default limiter after it.
        const CEILING_DBFS: f32 = -1.0;
        let mut chain = build_chain("test", 0.0, false, &agc(0.0, 24.0), &off_limiter());
        let peak = settled_peak_dbfs(&mut chain, &[(1000.0, -20.0)]);
        assert!(peak <= CEILING_DBFS + 0.1, "peak {peak} over ceiling");
    }

    #[test]
    fn all_off_is_empty() {
        assert!(build_chain("test", 0.0, false, &off_agc(), &off_limiter()).is_empty());
    }
}
