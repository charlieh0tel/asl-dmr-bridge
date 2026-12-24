//! Per-direction audio chains, built once from config at startup.

use tracing::info;

use dsp::agc::Agc;
use dsp::agc::AgcParams;
use dsp::chain::Chain;
use dsp::chain::PcmStage;
use dsp::limiter::Limiter;

use crate::config;

/// Build one direction's audio chain (AGC -> limiter) from its config
/// blocks.  Disabled stages are left out, so an all-off chain is a
/// bit-exact pass-through.
pub(crate) fn build_direction_chain(
    agc: &config::AgcConfig,
    limiter: &config::LimiterConfig,
    direction: &str,
) -> Chain {
    let stages: Vec<Box<dyn PcmStage>> = [
        build_direction_agc(agc, direction).map(|s| Box::new(s) as Box<dyn PcmStage>),
        build_direction_limiter(limiter, direction).map(|s| Box::new(s) as Box<dyn PcmStage>),
    ]
    .into_iter()
    .flatten()
    .collect();
    Chain::new(stages)
}

/// Build a limiter for one direction from its config block, or return
/// `None` when disabled.  Logs the chosen state once at startup so
/// the operator sees both directions in the boot log.
fn build_direction_limiter(cfg: &config::LimiterConfig, direction: &str) -> Option<Limiter> {
    if cfg.enabled {
        info!(
            ceiling_dbfs = cfg.ceiling_dbfs,
            "limiter enabled ({direction})"
        );
        Some(Limiter::new(cfg.ceiling_dbfs))
    } else {
        info!("limiter disabled ({direction})");
        None
    }
}

/// Build an `Agc` for one direction from its config block, or return
/// `None` when disabled; logs like `build_direction_limiter`.
fn build_direction_agc(cfg: &config::AgcConfig, direction: &str) -> Option<Agc> {
    if cfg.enabled {
        info!(
            target_dbfs = cfg.target_dbfs,
            attack = ?cfg.attack,
            release = ?cfg.release,
            max_gain_db = cfg.max_gain_db,
            noise_gate_dbfs = cfg.noise_gate_dbfs,
            "AGC enabled ({direction})",
        );
        Some(Agc::new(AgcParams {
            target_dbfs: cfg.target_dbfs,
            attack: cfg.attack,
            release: cfg.release,
            max_gain_db: cfg.max_gain_db,
            noise_gate_dbfs: cfg.noise_gate_dbfs,
        }))
    } else {
        info!("AGC disabled ({direction})");
        None
    }
}
