mod brandmeister_provision;
mod cli;
mod config;
mod homebrew_client;
mod network;
mod stats;
mod types;
mod usrp;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use clap::Parser;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::info;
use tracing::warn;
use tracing_subscriber::EnvFilter;

/// Upper bound on how long tokio runtime shutdown waits, after every
/// branch has returned, for leftover `spawn_blocking` work (e.g. a
/// subscriber CSV reload).  Independent of the drain budgets below,
/// which bound the branches themselves.  The codec runs on its own
/// detached thread, which is not waited for.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Post-cancel budget for voice_task's codec work in on_shutdown
/// (final partial burst, decoder / encoder flush); past it codec calls
/// return `Cancelled` (`VoiceConfig::shutdown_drain`).  Covers one
/// backend control-request timeout (ThumbDV serial / AMBEserver UDP,
/// 2 s; per-frame voice requests time out far sooner) plus slack.
const CODEC_SHUTDOWN_BUDGET: Duration = Duration::from_secs(3);

/// How much longer the outbound consumers keep draining than the
/// codec budget.  With a wedged backend, voice_task queues the
/// terminator / unkey only when the codec budget expires; the
/// consumers must still be forwarding then.  Covers queuing those
/// packets plus scheduling skew between where the two deadlines are
/// anchored (both at roughly cancel time).
const SHUTDOWN_DRAIN_MARGIN: Duration = Duration::from_millis(500);

/// Post-cancel budget for the outbound consumers (Homebrew session,
/// USRP tx), which keep forwarding so the terminator and unkey reach
/// the peers.  Normally ends early when voice_task drops its senders;
/// the bound only guards against a sender that never closes.
const SHUTDOWN_DRAIN: Duration = CODEC_SHUTDOWN_BUDGET.saturating_add(SHUTDOWN_DRAIN_MARGIN);

use crate::cli::Args;
use crate::config::Network;
use crate::config::VocoderBackend;
use crate::network::brandmeister::Brandmeister;
use dmr_events::CallsignLookup;
use dmr_subscriber::Subscribers;
use dsp::agc::Agc;
use dsp::agc::AgcParams;
use dsp::limiter::Limiter;

/// sysexits.h `EX_CONFIG`: config-file load/validation error.  The
/// systemd unit lists it in `RestartPreventExitStatus=`.
const EX_CONFIG: u8 = 78;

/// Any other error: generic failure, restarted by systemd.
const EX_FAILURE: u8 = 1;

const PASSWORD_ENV: &str = "BRANDMEISTER_PASSWORD";
const API_KEY_ENV: &str = "BRANDMEISTER_API_KEY";

fn make_profile(profile: &Network) -> Box<dyn network::NetworkProfile> {
    match profile {
        Network::Brandmeister => Box::new(Brandmeister),
    }
}

/// Open the non-neural backend behind one half (encoder or decoder) of
/// the neural backend; the caller keeps the half it needs.  `Neural`
/// is never passed here -- the caller handles that path.
#[cfg(feature = "neural")]
async fn make_neural_half(
    half: config::NeuralHalf,
    config: &config::VocoderConfig,
) -> anyhow::Result<ambe::Codec> {
    match half {
        config::NeuralHalf::Neural => unreachable!("neural half handled by caller"),
        config::NeuralHalf::Dynarmic => {
            #[cfg(feature = "dynarmic")]
            return Ok(ambe::open_dynarmic());
            #[cfg(not(feature = "dynarmic"))]
            anyhow::bail!("dynarmic requires the 'dynarmic' feature")
        }
        config::NeuralHalf::ThumbDV => {
            #[cfg(feature = "thumbdv")]
            {
                let tdc = config.thumbdv.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("[vocoder.neural] decoder = thumbdv requires [vocoder.thumbdv]")
                })?;
                Ok(ambe::open_thumbdv(&tdc.serial_port, tdc.serial_baud)?)
            }
            #[cfg(not(feature = "thumbdv"))]
            anyhow::bail!("thumbdv requires the 'thumbdv' feature")
        }
        config::NeuralHalf::Ambeserver => {
            let asc = config.ambeserver.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "[vocoder.neural] decoder = ambeserver requires [vocoder.ambeserver]"
                )
            })?;
            let port = asc.port.unwrap_or(2460);
            let addr = resolve_socket_addr(&asc.host, port).await?;
            Ok(ambe::open_ambeserver(addr)?)
        }
    }
}

async fn make_vocoder(config: &config::VocoderConfig) -> anyhow::Result<ambe::Codec> {
    match config.backend {
        #[cfg(feature = "thumbdv")]
        VocoderBackend::ThumbDV => {
            let tdc = config
                .thumbdv
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("backend = thumbdv requires [vocoder.thumbdv]"))?;
            Ok(ambe::open_thumbdv(&tdc.serial_port, tdc.serial_baud)?)
        }
        #[cfg(not(feature = "thumbdv"))]
        VocoderBackend::ThumbDV => {
            anyhow::bail!("thumbdv backend not compiled (enable the 'thumbdv' feature)")
        }
        VocoderBackend::Ambeserver => {
            let asc = config.ambeserver.as_ref().ok_or_else(|| {
                anyhow::anyhow!("backend = ambeserver requires [vocoder.ambeserver]")
            })?;
            let port = asc.port.unwrap_or(2460);
            let addr = resolve_socket_addr(&asc.host, port).await?;
            Ok(ambe::open_ambeserver(addr)?)
        }
        #[cfg(feature = "neural")]
        VocoderBackend::Neural => {
            let nc = config
                .neural
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("neural backend requires [vocoder.neural]"))?;
            let decoder: Box<dyn ambe::Decoder> = match nc.decoder_backend {
                config::NeuralHalf::Neural => {
                    let dc = nc.decoder.as_ref().ok_or_else(|| {
                        anyhow::anyhow!(
                            "decoder_backend = \"neural\" requires [vocoder.neural.decoder]"
                        )
                    })?;
                    let temperature = dc.sample_temperature.unwrap_or(0.7);
                    match dc.step {
                        config::NeuralDecoderStep::NativeGru => {
                            let weights_dir = dc.weights_dir.as_deref().ok_or_else(|| {
                                anyhow::anyhow!(
                                    "[vocoder.neural.decoder] weights_dir required \
                                     when step = \"native_gru\""
                                )
                            })?;
                            ambe::open_native_gru_decoder_from_dirs(
                                &dc.split_dir,
                                weights_dir,
                                temperature,
                            )?
                        }
                        config::NeuralDecoderStep::Onnx => {
                            ambe::open_neural_decoder_from_dir(&dc.split_dir, temperature)?
                        }
                    }
                }
                half => make_neural_half(half, config).await?.into_decoder(),
            };
            let encoder = match nc.encoder_backend {
                config::NeuralHalf::Neural => {
                    let path = nc.encoder_model_path.as_deref().ok_or_else(|| {
                        anyhow::anyhow!(
                            "[vocoder.neural] encoder_model_path required \
                             when encoder_backend = \"neural\""
                        )
                    })?;
                    ambe::open_neural_encoder(path)?
                }
                half => make_neural_half(half, config).await?.into_encoder(),
            };
            Ok(ambe::Codec::split(encoder, decoder))
        }
        #[cfg(not(feature = "neural"))]
        VocoderBackend::Neural => {
            anyhow::bail!("neural backend not compiled (enable the 'neural' feature)")
        }
        #[cfg(feature = "dynarmic")]
        VocoderBackend::Dynarmic => Ok(ambe::open_dynarmic()),
        #[cfg(not(feature = "dynarmic"))]
        VocoderBackend::Dynarmic => {
            anyhow::bail!("dynarmic backend not compiled (enable the 'dynarmic' feature)")
        }
    }
}

/// Resolve a `host:port` string (literal IP or hostname) to the
/// first `SocketAddr` returned by the OS resolver.  Mirrors the
/// hostname-friendly path the homebrew client uses for the BM
/// master so operators can put either form in `[usrp]`.
async fn resolve_socket_addr(host: &str, port: u16) -> anyhow::Result<SocketAddr> {
    let target = format!("{host}:{port}");
    tokio::net::lookup_host(&target)
        .await
        .with_context(|| format!("resolving {target}"))?
        .next()
        .ok_or_else(|| anyhow::anyhow!("no addresses resolved for {target}"))
}

/// Periodically re-load the subscriber CSV and swap the shared
/// `Arc<Subscribers>` atomically.  A failed reload is logged and the
/// prior table stays in place, so a transient bad CSV doesn't blank
/// out callsign enrichment.
///
/// Runs as a bridge branch (`spawn_branch`), so a panic -- including
/// one re-raised from the loader -- shuts the bridge down and is
/// re-raised from main (process exits, systemd restarts).
/// `Subscribers::load` is sync csv I/O, so it runs in `spawn_blocking`
/// rather than holding a runtime worker.
async fn subscriber_refresh(
    state: Arc<std::sync::RwLock<Arc<Subscribers>>>,
    path: PathBuf,
    interval: Duration,
    cancel: CancellationToken,
) {
    info!(path = %path.display(), interval = ?interval, "subscriber refresh enabled");
    let mut ticker = tokio::time::interval(interval);
    // Avoid back-to-back catch-up reloads if the runtime stalls.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            _ = ticker.tick() => {
                let path_for_load = path.clone();
                let load = tokio::task::spawn_blocking(
                    move || Subscribers::load(&path_for_load),
                ).await;
                match load {
                    Ok(Ok(new_subs)) => {
                        // Recover from poisoning: only op under the lock
                        // is an Arc swap, no torn state to protect.
                        let mut guard = state.write().unwrap_or_else(|e| e.into_inner());
                        *guard = Arc::new(new_subs);
                    }
                    Ok(Err(e)) => {
                        warn!(path = %path.display(), "subscriber reload failed: {e}");
                    }
                    Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
                    Err(_) => unreachable!("spawn_blocking task is never aborted"),
                }
            }
        }
    }
}

/// Cancels its token on drop, so a panic mid-handler still trips
/// cancel instead of stranding the bridge.  Cancel is idempotent.
struct CancelOnDrop(CancellationToken);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// One top-level bridge task; see `spawn_branch`.
type Branch = JoinHandle<anyhow::Result<()>>;

/// Spawn `branch` as its own task.  Its exit -- `Ok`, `Err` or panic
/// -- trips `cancel`, starting an orderly shutdown of the siblings.
fn spawn_branch(
    cancel: &CancellationToken,
    branch: impl Future<Output = anyhow::Result<()>> + Send + 'static,
) -> Branch {
    let guard = CancelOnDrop(cancel.clone());
    tokio::spawn(async move {
        let _guard = guard;
        branch.await
    })
}

/// Wait for every branch.  Reports the first error in `branches`
/// order; a panic wins over errors and is re-raised once all
/// branches have finished their shutdown.
async fn join_branches(branches: Vec<Branch>) -> anyhow::Result<()> {
    let mut first_err = None;
    let mut first_panic = None;
    for branch in branches {
        match branch.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                first_err.get_or_insert(e);
            }
            Err(e) if e.is_panic() => {
                first_panic.get_or_insert(e.into_panic());
            }
            Err(e) => {
                first_err.get_or_insert(e.into());
            }
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
    first_err.map_or(Ok(()), Err)
}

/// Spawn a task that cancels the token on SIGINT or SIGTERM.
/// SIGTERM registration can fail in restricted sandboxes (seccomp,
/// no rt_sigaction); fall through to SIGINT-only.
fn spawn_signal_handler(cancel: CancellationToken) {
    tokio::spawn(async move {
        let _guard = CancelOnDrop(cancel);
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => info!("SIGINT received"),
                    _ = sigterm.recv() => info!("SIGTERM received"),
                }
            }
            Err(e) => {
                warn!("SIGTERM handler unavailable ({e}); listening for SIGINT only");
                let _ = tokio::signal::ctrl_c().await;
                info!("SIGINT received");
            }
        }
    });
}

/// Build an `Agc` for one direction from its config block, or return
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

/// Exit status for a fatal error: `EX_CONFIG` for config errors (a
/// restart can't fix them), `EX_FAILURE` otherwise.
fn exit_status(error: &anyhow::Error) -> u8 {
    if error.is::<config::ConfigError>() {
        EX_CONFIG
    } else {
        EX_FAILURE
    }
}

fn main() -> ExitCode {
    let result = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(anyhow::Error::from)
        .and_then(|runtime| {
            let result = runtime.block_on(async_main());
            runtime.shutdown_timeout(SHUTDOWN_TIMEOUT);
            result
        });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // Same format `main() -> anyhow::Result` printed.
            eprintln!("Error: {error:?}");
            ExitCode::from(exit_status(&error))
        }
    }
}

async fn async_main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let args = Args::parse();

    let password_cli_file = match &args.password_file {
        Some(path) => config::read_password_file(path)?,
        None => None,
    };
    let password_env = std::env::var(PASSWORD_ENV)
        .ok()
        .map(secrecy::SecretString::from);
    let api_key_cli_file = match &args.api_key_file {
        Some(path) => config::read_api_key_file(path)?,
        None => None,
    };
    let api_key_env = std::env::var(API_KEY_ENV)
        .ok()
        .map(secrecy::SecretString::from);
    let config = config::RuntimeConfig::load(
        &args.config,
        password_cli_file,
        password_env,
        api_key_cli_file,
        api_key_env,
    )
    .await?;

    info!(
        callsign = %config.peer.callsign.as_str(),
        dmr_id = config.peer.dmr_id.as_u32(),
        tg = config.dmr.talkgroup.as_u32(),
        slot = ?config.dmr.slot,
        gateway = ?config.dmr.gateway,
        "config loaded"
    );
    tracing::debug!("config: {config:#?}");

    // Cancel token + signal handler installed before any blocking
    // startup work, so SIGINT during a slow `provision` (e.g., BM
    // API unreachable) bails cleanly.
    let cancel = CancellationToken::new();
    spawn_signal_handler(cancel.clone());

    // Brandmeister API: anonymous peer-profile log + optional static-TG
    // reconciliation.  Runs before BM master connect so any TG mutations
    // are visible to the master once we authenticate.  All failures are
    // non-fatal; the bridge still services voice traffic without it.
    tokio::select! {
        biased;
        _ = cancel.cancelled() => return Ok(()),
        () = brandmeister_provision::provision(&config) => {}
    }

    let dmr_to_fm_agc = build_direction_agc(&config.agc.dmr_to_fm, "DMR -> FM");
    let fm_to_dmr_agc = build_direction_agc(&config.agc.fm_to_dmr, "FM -> DMR");
    let dmr_to_fm_limiter = build_direction_limiter(&config.limiter.dmr_to_fm, "DMR -> FM");
    let fm_to_dmr_limiter = build_direction_limiter(&config.limiter.fm_to_dmr, "FM -> DMR");

    // Optional callsign-lookup wired into voice_task: enriches USRP
    // TEXT call metadata with `call`/`name` fields when an inbound
    // talker's DMR ID resolves in the configured RadioID CSV.  The
    // closure reads through a shared `RwLock<Arc<Subscribers>>` so a
    // background reload task (spawned below, after `cancel` exists)
    // can swap the table atomically without disturbing live calls.
    let subscribers_state: Option<Arc<std::sync::RwLock<Arc<Subscribers>>>> = config
        .peer
        .subscriber_file
        .as_deref()
        .map(|path| {
            // Initial load is tolerant: a missing or malformed file
            // logs a warn and starts with an empty table.  The
            // periodic refresh task (when configured) will pick the
            // file up on a later tick.
            let initial = match Subscribers::load(path) {
                Ok(subs) => {
                    info!(path = %path.display(), entries = subs.len(), "loaded DMR subscribers");
                    subs
                }
                Err(e) => {
                    warn!(path = %path.display(), "subscriber file load failed: {e}; starting with empty table");
                    Subscribers::default()
                }
            };
            Arc::new(std::sync::RwLock::new(Arc::new(initial)))
        });
    let callsign_lookup: Option<CallsignLookup> = subscribers_state.as_ref().map(|state| {
        let state = state.clone();
        Arc::new(move |id| {
            // Best-effort lookup: recover through poisoning.
            let snapshot = state.read().unwrap_or_else(|e| e.into_inner()).clone();
            snapshot
                .get(id)
                .map(|s| (s.callsign.clone(), s.first_name.clone()))
        }) as CallsignLookup
    });

    let local_addr = resolve_socket_addr(&config.usrp.local_host, config.usrp.local_port).await?;
    let remote_addr =
        resolve_socket_addr(&config.usrp.remote_host, config.usrp.remote_port).await?;

    let socket = Arc::new(UdpSocket::bind(local_addr).await?);
    info!("USRP listening on {local_addr}, sending to {remote_addr}");

    let byte_swap = config.usrp.byte_swap;

    // Voice-input channels (FM-side audio frames and BM DMRD packets
    // both carry real-time audio feeding voice_task).  Kept shallow
    // so a stalled consumer drops packets quickly rather than
    // buffering seconds of stale audio: 8 audio frames = 160 ms,
    // 8 DMRD packets = 480 ms.  If we can't process that much within
    // that window, dropping is the right failure mode.
    const VOICE_IN_DEPTH: usize = 8;

    // Paced USRP output channel.  voice_task emits 3 frames per
    // incoming DMRD burst (nearly simultaneously); usrp::tx_task
    // drains them at 20 ms pacing.  Steady-state depth hovers near
    // 3; 64 slots = 1.28 s of headroom absorbs occasional decoder
    // spikes without dropping bursts.
    const AUDIO_OUT_DEPTH: usize = 64;

    // Max DMRD voice bursts queued to the network (64 x 60 ms =
    // 3.84 s of audio); past that, voice bursts drop at the producer.
    // Control packets (header, terminator) do not count against it.
    const DMRD_OUT_VOICE_DEPTH: usize = 64;

    // FM-side rx -> voice task (USRP transport strips wire fields).
    let (audio_in_tx, audio_in_rx) = mpsc::channel(VOICE_IN_DEPTH);

    // DMRD inbound: homebrew_client -> voice task.
    let (dmrd_in_tx, dmrd_in_rx) = mpsc::channel(VOICE_IN_DEPTH);

    // DMRD outbound: voice task -> homebrew_client.  One FIFO so a
    // stream's header -> voice -> terminator order holds on the wire;
    // voice is budgeted (best-effort), control is never dropped.
    let (dmrd_out_tx, dmrd_out_rx) = dmr_wire::voice::outbound::channel(DMRD_OUT_VOICE_DEPTH);

    // Voice PCM: voice task -> USRP tx (paced drain).
    let (audio_out_tx, audio_out_rx) = mpsc::channel(AUDIO_OUT_DEPTH);

    // Transport lifecycle control into voice_task.  Tiny depth is
    // enough: only session-reset notifications flow here, and they
    // are ordered ahead of audio handling by the voice-task select.
    let (voice_ctl_tx, voice_ctl_rx) = mpsc::channel(4);

    // Out-of-band call metadata: voice task -> USRP tx.  Shallow:
    // metadata is best-effort and dropping is preferable to stalling.
    let (metadata_tx, metadata_rx) = mpsc::channel::<dmr_events::MetaEvent>(8);

    // Stats events: try_send, drop on full.  256 = ~5s headroom.
    let (stats_tx, stats_rx) = mpsc::channel::<dmr_events::StatsEvent>(256);
    let stats_tx_for_rx = stats_tx.clone();
    let stats_state = Arc::new(stats::Stats::new());

    let profile = make_profile(&config.network.profile);
    let mut vocoder = make_vocoder(&config.vocoder).await?;
    // Pay JIT init now rather than inside the first call, where it
    // delays the first frame.  Must follow make_vocoder: neural model
    // load has to precede dynarmic init.
    let mut vocoder = tokio::task::spawn_blocking(move || {
        vocoder.warm_cache();
        vocoder
    })
    .await?;
    vocoder.set_gain(
        dsp::dB(config.gain.fm_to_dmr_db),
        dsp::dB(config.gain.dmr_to_fm_db),
    )?;

    let voice_config = dmr_wire::voice::VoiceConfig {
        gateway: match config.dmr.gateway {
            config::GatewayMode::Both => dmr_wire::voice::Direction::Both,
            config::GatewayMode::DmrToFm => dmr_wire::voice::Direction::DmrToFm,
            config::GatewayMode::FmToDmr => dmr_wire::voice::Direction::FmToDmr,
        },
        slot: config.dmr.slot,
        talkgroup: config.dmr.talkgroup,
        call_type: match config.dmr.call_type {
            config::CallType::Group => dmr_wire::dmrd::CallType::Group,
            config::CallType::Private => dmr_wire::dmrd::CallType::Unit,
        },
        hang_time: config.dmr.hang_time,
        stream_timeout: config.dmr.stream_timeout,
        tx_timeout: config.dmr.tx_timeout,
        fm_idle_timeout: config.dmr.fm_idle_timeout,
        shutdown_drain: CODEC_SHUTDOWN_BUDGET,
        repeater_id: config.peer.dmr_id,
        src_id: config.peer.src_id,
        color_code: config.peer.color_code,
        callsign: config.peer.callsign.as_str().to_string(),
    };
    info!(
        fm_to_dmr_db = config.gain.fm_to_dmr_db,
        dmr_to_fm_db = config.gain.dmr_to_fm_db,
        "static gain applied via vocoder"
    );
    let voice_diagnostics = dmr_wire::voice::PttDiagnostics {
        pcm_record_dir: config.diagnostics.pcm_record_dir.clone(),
    };
    let voice_policy = dmr_wire::voice::PttPolicy {
        pre_encode_filter: config.encode_filter.enabled,
    };
    info!(
        enabled = config.encode_filter.enabled,
        "FM->DMR pre-encode filter"
    );

    // Each branch is its own task, so a slow branch (codec stall,
    // blocking reload) cannot starve the others' timers and sockets.
    // `spawn_branch` trips `cancel` when a branch exits (Ok, Err or
    // panic); the siblings then drain through their cancel-aware
    // paths -- voice_task runs on_shutdown (terminator + unkey to
    // peers) and the consumers forward it before exiting.
    let config = Arc::new(config);
    let voice = spawn_branch(&cancel, {
        let cancel = cancel.clone();
        async move {
            dmr_wire::voice::voice_task(
                dmrd_in_rx,
                audio_in_rx,
                voice_ctl_rx,
                audio_out_tx,
                dmrd_out_tx,
                metadata_tx,
                Some(stats_tx),
                callsign_lookup,
                vocoder,
                voice_config,
                voice_diagnostics,
                voice_policy,
                cancel,
            )
            .await?;
            Ok(())
        }
    });
    let homebrew = spawn_branch(&cancel, {
        let config = config.clone();
        let cancel = cancel.clone();
        async move {
            homebrew_client::run(
                &config,
                &config.network.password,
                profile.as_ref(),
                dmrd_in_tx,
                dmrd_out_rx,
                voice_ctl_tx,
                cancel,
            )
            .await?;
            Ok(())
        }
    });
    // No-op branches park on cancel so they don't trip shutdown at
    // startup.
    let subscriber = spawn_branch(&cancel, {
        let refresh = subscribers_state
            .zip(config.peer.subscriber_file.clone())
            .filter(|_| !config.peer.subscriber_refresh_interval.is_zero());
        let interval = config.peer.subscriber_refresh_interval;
        let cancel = cancel.clone();
        async move {
            match refresh {
                Some((state, path)) => subscriber_refresh(state, path, interval, cancel).await,
                None => cancel.cancelled().await,
            }
            Ok(())
        }
    });
    let brandmeister_reconcile = spawn_branch(&cancel, {
        let api_config = config
            .brandmeister_api
            .clone()
            .filter(|api| !api.reconcile_interval.is_zero());
        let dmr_id = config.peer.dmr_id;
        let cancel = cancel.clone();
        async move {
            match api_config {
                Some(api) => {
                    let interval = api.reconcile_interval;
                    brandmeister_provision::periodic_provision(dmr_id, api, interval, cancel).await;
                }
                None => cancel.cancelled().await,
            }
            Ok(())
        }
    });
    let stats_consumer = spawn_branch(&cancel, {
        let stats_state = stats_state.clone();
        let min = config.stats.min_call_log_duration;
        async move {
            stats::consume_events(stats_state, stats_rx, min).await;
            Ok(())
        }
    });
    let heartbeat = spawn_branch(&cancel, {
        let stats_state = stats_state.clone();
        let interval = config.stats.heartbeat_interval;
        let skip_idle = config.stats.skip_idle_heartbeat;
        let cancel = cancel.clone();
        async move {
            stats::heartbeat_task(stats_state, interval, skip_idle, cancel).await;
            Ok(())
        }
    });
    let summary = spawn_branch(&cancel, {
        let interval = config.stats.summary_interval;
        let cancel = cancel.clone();
        async move {
            stats::summary_task(stats_state, interval, cancel).await;
            Ok(())
        }
    });
    let rx = spawn_branch(
        &cancel,
        usrp::rx_task(
            socket.clone(),
            audio_in_tx,
            Some(stats_tx_for_rx),
            remote_addr,
            byte_swap,
            fm_to_dmr_agc,
            fm_to_dmr_limiter,
            cancel.clone(),
        ),
    );
    let tx = spawn_branch(
        &cancel,
        usrp::tx_task(
            socket,
            audio_out_rx,
            metadata_rx,
            remote_addr,
            config.dmr.talkgroup.as_u32(),
            byte_swap,
            dmr_to_fm_agc,
            dmr_to_fm_limiter,
            config.diagnostics.pcm_record_dir.clone(),
            SHUTDOWN_DRAIN,
            cancel.clone(),
        ),
    );
    join_branches(vec![
        rx,
        tx,
        homebrew,
        voice,
        subscriber,
        brandmeister_reconcile,
        stats_consumer,
        heartbeat,
        summary,
    ])
    .await?;

    info!("shutdown complete");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use tokio_util::sync::CancellationToken;

    use super::EX_CONFIG;
    use super::EX_FAILURE;
    use super::config::ConfigError;
    use super::exit_status;
    use super::join_branches;
    use super::spawn_branch;

    #[test]
    fn config_errors_exit_ex_config() {
        let error = anyhow::Error::from(ConfigError::PasswordMissing);
        assert_eq!(exit_status(&error), EX_CONFIG);
        assert_eq!(exit_status(&error.context("loading config")), EX_CONFIG);
        assert_eq!(exit_status(&anyhow::anyhow!("transient")), EX_FAILURE);
    }

    #[tokio::test]
    async fn branch_error_cancels_siblings_and_reports_first_in_order() {
        let cancel = CancellationToken::new();
        let parked = spawn_branch(&cancel, {
            let cancel = cancel.clone();
            async move {
                cancel.cancelled().await;
                anyhow::bail!("first")
            }
        });
        let failing = spawn_branch(&cancel, async { anyhow::bail!("second") });
        let err = join_branches(vec![parked, failing]).await.unwrap_err();
        assert_eq!(err.to_string(), "first");
        assert!(cancel.is_cancelled());
    }

    #[tokio::test]
    async fn branch_panic_reraised_after_siblings_drain() {
        let cancel = CancellationToken::new();
        let drained = Arc::new(AtomicBool::new(false));
        let panicking = spawn_branch(&cancel, async { panic!("boom") });
        let sibling = spawn_branch(&cancel, {
            let cancel = cancel.clone();
            let drained = drained.clone();
            async move {
                cancel.cancelled().await;
                drained.store(true, Ordering::SeqCst);
                Ok(())
            }
        });
        let joined = tokio::spawn(join_branches(vec![panicking, sibling])).await;
        assert!(joined.unwrap_err().is_panic());
        assert!(drained.load(Ordering::SeqCst));
    }
}
