//! DMR network client.
//!
//! Implements auth (RPTL/RPTK) and keepalive (RPTPING/MSTPONG) per the
//! BM Homebrew protocol, with RPTC config packet.  Auto-reconnects with
//! exponential backoff on network errors.  Sends RPTCL on graceful
//! shutdown.
//!
//! References:
//!   https://wiki.brandmeister.network/index.php/Homebrew/example/php2
//!   https://wiki.brandmeister.network/index.php/Homebrew_repeater_protocol/Spec

use std::sync::Arc;
use std::time::Duration;

use secrecy::ExposeSecret;
use secrecy::SecretString;
use sha2::Digest;
use sha2::Sha256;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio::time::interval;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::config::RuntimeConfig;
use crate::network::NetworkProfile;
use dmr_events::StatsEvent;
use dmr_types::DmrId;
use dmr_types::REPEATER_ID_WIRE_LEN;
use dmr_wire::dmrd::Dmrd;
use dmr_wire::dmrd::DmrdError;
use dmr_wire::voice::ControlEvent;
use dmr_wire::voice::outbound::DmrdOutReceiver;

#[derive(Debug, thiserror::Error)]
pub(crate) enum NetworkError {
    #[error("resolving {host}:{port}")]
    Resolve {
        host: String,
        port: u16,
        #[source]
        source: std::io::Error,
    },

    #[error("no addresses resolved for {host}:{port}")]
    NoAddress { host: String, port: u16 },

    #[error("UDP I/O")]
    Io(#[from] std::io::Error),

    #[error("auth cancelled")]
    AuthCancelled,

    #[error("auth timed out after {0:?}")]
    AuthTimeout(Duration),

    #[error("master rejected {stage} (MSTNAK)")]
    MasterNak { stage: &'static str },

    #[error("master sent MSTCL (disconnect)")]
    MasterDisconnect,

    #[error("unexpected response to {stage}: {preview:?}")]
    UnexpectedResponse {
        stage: &'static str,
        preview: Vec<u8>,
    },

    #[error("lost connection: {0} missed keepalives")]
    KeepaliveLost(u32),
}

/// Protocol tags.
const TAG_RPTL: &[u8] = b"RPTL";
const TAG_RPTK: &[u8] = b"RPTK";
const TAG_RPTPING: &[u8] = b"RPTPING";
const TAG_RPTCL: &[u8] = b"RPTCL";

/// Response tags.
const TAG_RPTACK: &[u8] = b"RPTACK";
const TAG_MSTNAK: &[u8] = b"MSTNAK";
const TAG_MSTPONG: &[u8] = b"MSTPONG";
const TAG_MSTCL: &[u8] = b"MSTCL";
const TAG_DMRD: &[u8] = b"DMRD";
const TAG_RPTSBKN: &[u8] = b"RPTSBKN";

const NONCE_LEN: usize = 4;
const DIGEST_LEN: usize = 32;
const RPTK_LEN: usize = TAG_RPTK.len() + REPEATER_ID_WIRE_LEN + DIGEST_LEN;

const MAX_RECV: usize = 512;
const AUTH_TIMEOUT: Duration = Duration::from_secs(10);
/// Resend interval for an unanswered auth-stage packet (RPTL, RPTK,
/// RPTC), within `AUTH_TIMEOUT`.  Without it, one lost UDP packet
/// costs the whole timeout plus reconnect backoff.
const AUTH_RETRANSMIT: Duration = Duration::from_secs(2);

/// Reconnect backoff: doubles each failure, capped.
const BACKOFF_INITIAL: Duration = Duration::from_secs(1);
const BACKOFF_MAX: Duration = Duration::from_secs(60);

/// At most one "DMRD parse error" warn per this interval; a
/// misbehaving peer can send malformed DMRD at the full packet rate.
const PARSE_ERROR_LOG_INTERVAL: Duration = Duration::from_secs(60);

/// Exponential reconnect-delay state machine.  `current()` is the
/// next sleep duration; `double()` advances after the failure;
/// `reset()` returns to the initial value (called when the prior
/// session reached `authed` so a transient drop doesn't drag the
/// backoff up to its cap on healthy peers).
#[derive(Debug)]
pub(crate) struct ReconnectBackoff {
    current: Duration,
}

impl ReconnectBackoff {
    pub(crate) fn new() -> Self {
        Self {
            current: BACKOFF_INITIAL,
        }
    }

    pub(crate) fn current(&self) -> Duration {
        self.current
    }

    pub(crate) fn double(&mut self) {
        self.current = (self.current * 2).min(BACKOFF_MAX);
    }

    pub(crate) fn reset(&mut self) {
        self.current = BACKOFF_INITIAL;
    }
}

/// Classified inbound packet in the keepalive loop.  Carves the
/// side-effect-free "what is this packet?" decision out of the
/// handler so it can be unit-tested with synthetic byte strings
/// instead of a live socket.
#[derive(Debug)]
pub(crate) enum InboundEvent {
    Pong,
    Dmrd(Dmrd),
    DmrdParseError(DmrdError),
    MasterNak,
    MasterDisconnect,
    RptAck,
    RptSbkn,
    Unknown,
}

pub(crate) fn classify(data: &[u8]) -> InboundEvent {
    if data.starts_with(TAG_MSTPONG) {
        InboundEvent::Pong
    } else if data.starts_with(TAG_DMRD) {
        match Dmrd::parse(data) {
            Ok(pkt) => InboundEvent::Dmrd(pkt),
            Err(e) => InboundEvent::DmrdParseError(e),
        }
    } else if data.starts_with(TAG_MSTNAK) {
        InboundEvent::MasterNak
    } else if data.starts_with(TAG_MSTCL) {
        InboundEvent::MasterDisconnect
    } else if data.starts_with(TAG_RPTACK) {
        InboundEvent::RptAck
    } else if data.starts_with(TAG_RPTSBKN) {
        InboundEvent::RptSbkn
    } else {
        InboundEvent::Unknown
    }
}

/// Per-connection keepalive state: tracks whether each ping was
/// answered before the next tick fires, and escalates to
/// `KeepaliveLost` after `missed_limit` consecutive misses.
/// Extracted so the missed-pong logic is unit-testable without
/// spinning up a socket + real timer.
pub(crate) struct KeepaliveTracker {
    last_ping: Option<Instant>,
    last_pong: Instant,
    missed: u32,
    missed_limit: u32,
}

impl KeepaliveTracker {
    pub(crate) fn new(missed_limit: u32) -> Self {
        Self {
            last_ping: None,
            last_pong: Instant::now(),
            missed: 0,
            missed_limit,
        }
    }

    /// Call when a tick fires.  Returns Err if we've hit the missed-
    /// pong limit; Ok otherwise.  The caller then sends the next
    /// ping and passes `Instant::now()` to `record_ping`.
    pub(crate) fn check_missed(&mut self) -> Result<(), NetworkError> {
        if let Some(prev) = self.last_ping
            && self.last_pong < prev
        {
            self.missed += 1;
            if self.missed >= self.missed_limit {
                return Err(NetworkError::KeepaliveLost(self.missed));
            }
        }
        Ok(())
    }

    pub(crate) fn record_ping(&mut self, at: Instant) {
        self.last_ping = Some(at);
    }

    pub(crate) fn record_pong(&mut self, at: Instant) {
        self.last_pong = at;
        self.missed = 0;
    }

    pub(crate) fn missed(&self) -> u32 {
        self.missed
    }
}

/// Build a tag + repeater_id packet.
fn build_tagged(tag: &[u8], dmr_id: DmrId) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(tag.len() + REPEATER_ID_WIRE_LEN);
    pkt.extend_from_slice(tag);
    pkt.extend_from_slice(&dmr_id.to_be_bytes());
    pkt
}

fn build_rptk(dmr_id: DmrId, nonce: &[u8], password: &str) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(nonce);
    hasher.update(password.as_bytes());
    let digest = hasher.finalize();

    let mut pkt = Vec::with_capacity(RPTK_LEN);
    pkt.extend_from_slice(TAG_RPTK);
    pkt.extend_from_slice(&dmr_id.to_be_bytes());
    pkt.extend_from_slice(&digest);
    pkt
}

/// Best-effort disconnect. Ignores errors.
async fn send_rptcl(socket: &UdpSocket, dmr_id: DmrId) {
    let _ = socket.send(&build_tagged(TAG_RPTCL, dmr_id)).await;
    info!("sent RPTCL disconnect");
}

/// Run the DMR network client with auto-reconnect.
///
/// Returns Ok(()) on graceful shutdown (token cancelled).
pub(crate) async fn run(
    config: &RuntimeConfig,
    password: &SecretString,
    profile: &dyn NetworkProfile,
    mut inbound: InboundDmrd,
    mut dmrd_out_rx: DmrdOutReceiver,
    control_tx: mpsc::Sender<ControlEvent>,
    cancel: CancellationToken,
) -> Result<(), NetworkError> {
    let mut backoff = ReconnectBackoff::new();

    loop {
        match connect_once(
            config,
            password,
            profile,
            &mut inbound,
            &mut dmrd_out_rx,
            &control_tx,
            cancel.clone(),
        )
        .await
        {
            Ok(_) => return Ok(()),
            Err(_) if cancel.is_cancelled() => return Ok(()),
            Err(ConnectError { authed, source }) => {
                if authed {
                    backoff.reset();
                }
                warn!(
                    "connection error: {source}; reconnecting in {:?}",
                    backoff.current()
                );
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(()),
                    _ = sleep(backoff.current()) => {}
                }
                backoff.double();
            }
        }
    }
}

/// Rate limit for a warn a peer can trigger per packet: the first
/// event logs, then at most one per `interval`, carrying the count
/// suppressed since the previous log.
struct LogThrottle {
    interval: Duration,
    /// When the last logged event was; `None` before the first.
    last_logged: Option<Instant>,
    /// Events suppressed since `last_logged`.
    suppressed: u64,
}

impl LogThrottle {
    fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_logged: None,
            suppressed: 0,
        }
    }

    /// Record one event.  `Some(n)` if it should be logged, `n` being
    /// the events suppressed before it; `None` to suppress it.
    fn hit(&mut self) -> Option<u64> {
        let now = Instant::now();
        match self.last_logged {
            Some(at) if now.duration_since(at) < self.interval => {
                self.suppressed += 1;
                None
            }
            _ => {
                self.last_logged = Some(now);
                Some(std::mem::take(&mut self.suppressed))
            }
        }
    }
}

/// Inbound DMRD hand-off to voice_task.  `try_send`, not
/// `send().await`: a stalled voice_task must not stall pong handling
/// and pings, or the session drops on missed pongs.  Drops are
/// counted in stats and warned once per run of consecutive drops.
/// Malformed packets are counted in stats and warned at most once
/// per `PARSE_ERROR_LOG_INTERVAL`.
pub(crate) struct InboundDmrd {
    tx: mpsc::Sender<Dmrd>,
    stats: Option<mpsc::Sender<StatsEvent>>,
    /// Packets dropped since the last successful hand-off.
    dropped: u64,
    parse_error_log: LogThrottle,
}

impl InboundDmrd {
    pub(crate) fn new(tx: mpsc::Sender<Dmrd>, stats: Option<mpsc::Sender<StatsEvent>>) -> Self {
        Self {
            tx,
            stats,
            dropped: 0,
            parse_error_log: LogThrottle::new(PARSE_ERROR_LOG_INTERVAL),
        }
    }

    /// Count a malformed inbound packet; warn, rate-limited.
    fn parse_error(&mut self, e: &DmrdError) {
        if let Some(stats) = &self.stats {
            let _ = stats.try_send(StatsEvent::DmrdParseError);
        }
        match self.parse_error_log.hit() {
            Some(0) => warn!("DMRD parse error: {e}"),
            Some(suppressed) => warn!(
                "DMRD parse error: {e} ({suppressed} more suppressed in the last {:?})",
                PARSE_ERROR_LOG_INTERVAL
            ),
            None => {}
        }
    }

    /// Hand `pkt` to voice_task, dropping it if the channel is full.
    /// `false` if voice_task is gone.
    fn forward(&mut self, pkt: Dmrd) -> bool {
        match self.tx.try_send(pkt) {
            Ok(()) => {
                if self.dropped > 0 {
                    warn!(
                        "DMRD rx: voice_task channel drained after {} dropped packets",
                        self.dropped
                    );
                    self.dropped = 0;
                }
                true
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                if self.dropped == 0 {
                    warn!("DMRD rx: voice_task channel full, dropping packets");
                }
                self.dropped += 1;
                if let Some(stats) = &self.stats {
                    let _ = stats.try_send(StatsEvent::DmrdInDrop);
                }
                true
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
    }
}

/// Error from a single connection attempt.  `authed` is true if auth
/// succeeded at least once before the failure (used to reset backoff
/// on transient drops after a healthy session).
struct ConnectError {
    authed: bool,
    source: NetworkError,
}

impl From<NetworkError> for ConnectError {
    fn from(source: NetworkError) -> Self {
        Self {
            authed: false,
            source,
        }
    }
}

/// Do one full auth+keepalive cycle.  Returns Ok(()) only on graceful
/// cancel; any network-level issue returns Err.
async fn connect_once(
    config: &RuntimeConfig,
    password: &SecretString,
    profile: &dyn NetworkProfile,
    inbound: &mut InboundDmrd,
    dmrd_out_rx: &mut DmrdOutReceiver,
    control_tx: &mpsc::Sender<ControlEvent>,
    cancel: CancellationToken,
) -> Result<(), ConnectError> {
    let host = &config.network.host;
    let port = config.network.port;

    // DNS lookup + bind + connect, cancel-aware.  Without this wrap,
    // a stalled DNS resolver could delay shutdown by up to the OS
    // resolver timeout (often 30 s).  authenticate() is separately
    // cancel-aware via its own select; keepalive_loop handles cancel
    // internally; so only the pre-auth setup needed this wrapper.
    let setup = async {
        let addr = tokio::net::lookup_host(format!("{host}:{port}"))
            .await
            .map_err(|source| NetworkError::Resolve {
                host: host.clone(),
                port,
                source,
            })?
            .next()
            .ok_or_else(|| NetworkError::NoAddress {
                host: host.clone(),
                port,
            })?;
        let socket = Arc::new(
            UdpSocket::bind("0.0.0.0:0")
                .await
                .map_err(NetworkError::Io)?,
        );
        socket.connect(addr).await.map_err(NetworkError::Io)?;
        Ok::<_, NetworkError>((addr, socket))
    };
    let (addr, socket) = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(NetworkError::AuthCancelled.into()),
        result = setup => result?,
    };
    info!("connecting to master at {addr}");

    authenticate(&socket, config, password, profile, &cancel).await?;
    info!("authenticated with master");

    // Drain stale outbound DMRD packets from a prior session.
    while dmrd_out_rx.try_recv().is_some() {}
    if control_tx.send(ControlEvent::NetworkReset).await.is_err() {
        return Ok(());
    }

    let result = keepalive_loop(&socket, config, inbound, dmrd_out_rx, cancel.clone()).await;

    end_session(
        &socket,
        config.peer.dmr_id,
        dmrd_out_rx,
        &cancel,
        crate::SHUTDOWN_DRAIN,
    )
    .await;

    result.map_err(|source| ConnectError {
        authed: true,
        source,
    })
}

async fn authenticate(
    socket: &UdpSocket,
    config: &RuntimeConfig,
    password: &SecretString,
    profile: &dyn NetworkProfile,
    cancel: &CancellationToken,
) -> Result<(), NetworkError> {
    // Overall deadline covers the whole auth sequence so a server sending
    // stale/irrelevant packets cannot keep resetting per-recv timeouts.
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(NetworkError::AuthCancelled),
        result = tokio::time::timeout(
            AUTH_TIMEOUT,
            authenticate_inner(socket, config, password, profile),
        ) => {
            match result {
                Ok(inner) => inner,
                Err(_) => Err(NetworkError::AuthTimeout(AUTH_TIMEOUT)),
            }
        }
    }
}

/// Send an auth-stage `pkt`, resending it every `AUTH_RETRANSMIT`
/// until `reply` resolves a received packet.  `reply` returns `None`
/// to skip a packet and keep waiting.
async fn auth_exchange<T>(
    socket: &UdpSocket,
    buf: &mut [u8],
    stage: &'static str,
    pkt: &[u8],
    mut reply: impl FnMut(&[u8]) -> Option<Result<T, NetworkError>>,
) -> Result<T, NetworkError> {
    loop {
        socket.send(pkt).await?;
        debug!("sent {stage} ({} bytes)", pkt.len());
        let wait = async {
            loop {
                let len = socket.recv(buf).await?;
                if let Some(result) = reply(&buf[..len]) {
                    return result;
                }
            }
        };
        match tokio::time::timeout(AUTH_RETRANSMIT, wait).await {
            Ok(result) => return result,
            Err(_) => debug!("no reply to {stage} in {AUTH_RETRANSMIT:?}; resending"),
        }
    }
}

/// Reply to RPTK or RPTC: RPTACK accepts, MSTNAK rejects, anything
/// else is unexpected.
fn expect_rptack(
    data: &[u8],
    stage: &'static str,
    nak_stage: &'static str,
) -> Option<Result<(), NetworkError>> {
    if data.starts_with(TAG_MSTNAK) {
        return Some(Err(NetworkError::MasterNak { stage: nak_stage }));
    }
    if !data.starts_with(TAG_RPTACK) {
        return Some(Err(NetworkError::UnexpectedResponse {
            stage,
            preview: data[..data.len().min(10)].to_vec(),
        }));
    }
    Some(Ok(()))
}

async fn authenticate_inner(
    socket: &UdpSocket,
    config: &RuntimeConfig,
    password: &SecretString,
    profile: &dyn NetworkProfile,
) -> Result<(), NetworkError> {
    let mut buf = [0u8; MAX_RECV];
    let dmr_id = config.peer.dmr_id;

    // Step 1: RPTL; skip anything but MSTNAK or RPTACK + nonce.
    let nonce = auth_exchange(
        socket,
        &mut buf,
        "RPTL",
        &build_tagged(TAG_RPTL, dmr_id),
        |data| {
            if data.starts_with(TAG_MSTNAK) {
                return Some(Err(NetworkError::MasterNak { stage: "login" }));
            }
            let nonce = data.strip_prefix(TAG_RPTACK)?.first_chunk::<NONCE_LEN>()?;
            Some(Ok(*nonce))
        },
    )
    .await?;

    // Step 2: RPTK
    auth_exchange(
        socket,
        &mut buf,
        "RPTK",
        &build_rptk(dmr_id, &nonce, password.expose_secret()),
        |data| expect_rptack(data, "RPTK", "auth (incorrect password)"),
    )
    .await?;

    // Step 3: RPTC config
    auth_exchange(
        socket,
        &mut buf,
        "RPTC",
        &profile.config_packet(config),
        |data| expect_rptack(data, "RPTC", "config"),
    )
    .await?;
    debug!("RPTC accepted");

    Ok(())
}

async fn keepalive_loop(
    socket: &UdpSocket,
    config: &RuntimeConfig,
    inbound: &mut InboundDmrd,
    dmrd_out_rx: &mut DmrdOutReceiver,
    cancel: CancellationToken,
) -> Result<(), NetworkError> {
    let mut buf = [0u8; MAX_RECV];
    let ping = build_tagged(TAG_RPTPING, config.peer.dmr_id);
    let mut ticker = interval(config.network.keepalive_interval);
    // If the select loop stalls (e.g. a slow socket.send), the default
    // MissedTickBehavior::Burst would fire catch-up pings back-to-back
    // once we resumed.  Delay re-anchors the next tick to now + period
    // instead, which is what we want for a heartbeat.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut tracker = KeepaliveTracker::new(config.network.keepalive_missed_limit);

    // Skip first immediate tick.
    ticker.tick().await;

    loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(()),
            _ = ticker.tick() => {
                if let Err(e) = tracker.check_missed() {
                    warn!(
                        "missed pong ({}/{})",
                        tracker.missed(), config.network.keepalive_missed_limit,
                    );
                    return Err(e);
                }
                if tracker.missed() > 0 {
                    warn!(
                        "missed pong ({}/{})",
                        tracker.missed(), config.network.keepalive_missed_limit,
                    );
                }
                socket.send(&ping).await?;
                tracker.record_ping(Instant::now());
                debug!("sent RPTPING");
            }
            result = socket.recv(&mut buf) => {
                let len = result?;
                let data = &buf[..len];
                match classify(data) {
                    InboundEvent::Pong => {
                        tracker.record_pong(Instant::now());
                        debug!("got MSTPONG");
                    }
                    InboundEvent::Dmrd(pkt) => {
                        debug!(
                            seq = pkt.seq,
                            src_id = pkt.src_id.as_u32(),
                            dst_id = pkt.destination.as_u32(),
                            stream_id = %pkt.stream_id,
                            slot = ?pkt.slot,
                            burst = ?pkt.burst,
                            "DMRD rx"
                        );
                        if !inbound.forward(pkt) {
                            return Ok(());
                        }
                    }
                    InboundEvent::DmrdParseError(e) => inbound.parse_error(&e),
                    InboundEvent::MasterNak => {
                        return Err(NetworkError::MasterNak { stage: "keepalive" });
                    }
                    InboundEvent::MasterDisconnect => {
                        return Err(NetworkError::MasterDisconnect);
                    }
                    InboundEvent::RptAck => debug!("got RPTACK"),
                    InboundEvent::RptSbkn => debug!("got RPTSBKN (beacon request)"),
                    InboundEvent::Unknown => {
                        warn!(
                            "unknown packet ({len} bytes): {:?}",
                            String::from_utf8_lossy(&data[..data.len().min(8)])
                        );
                    }
                }
            }
            // One FIFO for voice and control keeps each stream's
            // header -> voice -> terminator order on the wire.
            out = dmrd_out_rx.recv() => {
                let Some(out) = out else { return Ok(()) };
                let (kind, pkt) = (out.kind(), out.packet());
                // Log-and-continue on send errors rather than tear
                // down the session.  Most UDP send errors here are
                // transient (route flap, kernel buffer full); the
                // keepalive tracker is the authoritative signal for
                // a genuinely dead session.  Dropping one packet is
                // strictly better than triggering a reconnect (and
                // its backoff sleep) for every late-network voice
                // burst.
                if let Err(e) = socket.send(pkt).await {
                    warn!("DMRD tx {kind} error ({} bytes): {e}", pkt.len());
                } else {
                    debug!("DMRD tx {kind} ({} bytes)", pkt.len());
                }
            }
        }
    }
}

/// Close out an authenticated session.  On shutdown, first forward
/// voice_task's on_shutdown terminator (otherwise BM never sees the
/// call end), then best-effort RPTCL on any disconnect (clean or
/// error).
async fn end_session(
    socket: &UdpSocket,
    dmr_id: DmrId,
    dmrd_out_rx: &mut DmrdOutReceiver,
    cancel: &CancellationToken,
    drain_budget: Duration,
) {
    if cancel.is_cancelled() {
        drain_outbound(socket, dmrd_out_rx, drain_budget).await;
    }
    send_rptcl(socket, dmr_id).await;
}

/// Forward DMRD packets still queued (or about to be) by voice_task
/// after cancel, in queue order.  Ends when the queue closes
/// (voice_task returned and dropped its sender) or after `budget`,
/// whichever is first.
async fn drain_outbound(socket: &UdpSocket, dmrd_out_rx: &mut DmrdOutReceiver, budget: Duration) {
    let deadline = sleep(budget);
    tokio::pin!(deadline);
    loop {
        let out = tokio::select! {
            biased;
            out = dmrd_out_rx.recv() => out,
            _ = &mut deadline => {
                warn!("DMRD shutdown drain timed out after {budget:?}");
                return;
            }
        };
        let Some(out) = out else { return };
        let pkt = out.packet();
        let kind = out.kind();
        match socket.send(pkt).await {
            Ok(_) => debug!("DMRD tx shutdown drain {kind} ({} bytes)", pkt.len()),
            Err(e) => warn!(
                "DMRD tx shutdown drain {kind} error ({} bytes): {e}",
                pkt.len()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dmr_wire::dmrd::PACKET_SIZE as DMRD_PACKET_SIZE;
    use dmr_wire::voice::outbound;

    use crate::network::brandmeister::Brandmeister;

    const TEST_ID_BYTES: [u8; 4] = [0x00, 0x12, 0xD6, 0x87];

    fn test_dmr_id() -> DmrId {
        DmrId::try_from(1234567).unwrap()
    }

    #[test]
    fn rptl_format() {
        let pkt = build_tagged(TAG_RPTL, test_dmr_id());
        assert_eq!(&pkt[..TAG_RPTL.len()], TAG_RPTL);
        assert_eq!(&pkt[TAG_RPTL.len()..], &TEST_ID_BYTES);
    }

    #[test]
    fn rptk_format() {
        let nonce = [0x01, 0x02, 0x03, 0x04];
        let pkt = build_rptk(test_dmr_id(), &nonce, "secret");
        assert_eq!(pkt.len(), RPTK_LEN);
        assert_eq!(&pkt[..TAG_RPTK.len()], TAG_RPTK);

        let mut hasher = Sha256::new();
        hasher.update(nonce);
        hasher.update(b"secret");
        let expected = hasher.finalize();
        assert_eq!(&pkt[TAG_RPTK.len() + REPEATER_ID_WIRE_LEN..], &expected[..]);
    }

    #[test]
    fn rptping_format() {
        let pkt = build_tagged(TAG_RPTPING, test_dmr_id());
        assert_eq!(&pkt[..TAG_RPTPING.len()], TAG_RPTPING);
        assert_eq!(&pkt[TAG_RPTPING.len()..], &TEST_ID_BYTES);
    }

    #[test]
    fn rptcl_format() {
        let pkt = build_tagged(TAG_RPTCL, test_dmr_id());
        assert_eq!(&pkt[..TAG_RPTCL.len()], TAG_RPTCL);
        assert_eq!(&pkt[TAG_RPTCL.len()..], &TEST_ID_BYTES);
    }

    // --- classify ---

    #[test]
    fn classify_pong() {
        assert!(matches!(classify(b"MSTPONG"), InboundEvent::Pong));
        assert!(matches!(
            classify(b"MSTPONG\x00\x12\xD6\x87"),
            InboundEvent::Pong
        ));
    }

    #[test]
    fn classify_mstnak() {
        assert!(matches!(classify(b"MSTNAK"), InboundEvent::MasterNak));
    }

    #[test]
    fn classify_mstcl() {
        assert!(matches!(classify(b"MSTCL"), InboundEvent::MasterDisconnect));
    }

    #[test]
    fn classify_rptack() {
        assert!(matches!(
            classify(b"RPTACK\x01\x02\x03\x04"),
            InboundEvent::RptAck
        ));
    }

    #[test]
    fn classify_rptsbkn() {
        assert!(matches!(classify(b"RPTSBKN"), InboundEvent::RptSbkn));
    }

    #[test]
    fn classify_unknown() {
        assert!(matches!(classify(b""), InboundEvent::Unknown));
        assert!(matches!(classify(b"GARBAGE"), InboundEvent::Unknown));
    }

    /// Minimal 53-byte DMRD: 4-byte tag + 49-byte payload.
    fn minimal_dmrd() -> Vec<u8> {
        let mut pkt = Vec::with_capacity(DMRD_PACKET_SIZE);
        pkt.extend_from_slice(b"DMRD");
        pkt.push(0); // seq
        pkt.extend_from_slice(&[0, 0, 1]); // src_id
        pkt.extend_from_slice(&[0, 0, 9]); // dst_id
        pkt.extend_from_slice(&[0, 0, 0, 2]); // repeater_id
        pkt.push(0); // flags
        pkt.extend_from_slice(&[0, 0, 0, 0]); // stream_id
        pkt.extend_from_slice(&[0u8; 33]); // dmr_data
        pkt
    }

    #[test]
    fn classify_dmrd_valid() {
        assert!(matches!(classify(&minimal_dmrd()), InboundEvent::Dmrd(_)));
    }

    #[test]
    fn classify_dmrd_too_short_is_parse_error() {
        // Correct tag but truncated body -> DmrdError::TooShort.
        assert!(matches!(
            classify(b"DMRD\x00\x01\x02"),
            InboundEvent::DmrdParseError(_)
        ));
    }

    // --- KeepaliveTracker ---

    #[test]
    fn tracker_first_tick_does_not_count_as_miss() {
        // Before any ping has been sent, check_missed is a no-op;
        // catches the first-iteration false-positive the inline
        // code's Option<last_ping> guarded against.
        let mut t = KeepaliveTracker::new(3);
        t.check_missed().expect("first tick should not miss");
        assert_eq!(t.missed(), 0);
    }

    #[test]
    fn tracker_ping_then_pong_no_miss() {
        let mut t = KeepaliveTracker::new(3);
        let t0 = Instant::now();
        t.record_ping(t0);
        t.record_pong(t0 + Duration::from_millis(50));
        t.check_missed().expect("answered ping should not miss");
        assert_eq!(t.missed(), 0);
    }

    #[test]
    fn tracker_unanswered_ping_increments_miss() {
        let mut t = KeepaliveTracker::new(3);
        let t0 = Instant::now();
        t.record_ping(t0);
        // No pong before the next check.
        t.check_missed().expect("one miss is below limit");
        assert_eq!(t.missed(), 1);
    }

    #[test]
    fn tracker_reaches_limit_returns_keepalive_lost() {
        let mut t = KeepaliveTracker::new(3);
        let t0 = Instant::now();
        for i in 0..3 {
            t.record_ping(t0 + Duration::from_millis(i * 10));
            if i < 2 {
                t.check_missed().expect("not yet at limit");
            } else {
                let err = t.check_missed().expect_err("should hit limit");
                assert!(matches!(err, NetworkError::KeepaliveLost(3)));
            }
        }
    }

    #[test]
    fn tracker_pong_clears_miss_counter() {
        // Ping 1 is unanswered -> miss count 1.  A pong clears the
        // counter.  Subsequent ping+pong pair stays at zero.
        let mut t = KeepaliveTracker::new(3);
        let t0 = Instant::now();
        t.record_ping(t0);
        t.check_missed().unwrap();
        assert_eq!(t.missed(), 1);
        t.record_pong(t0 + Duration::from_secs(1));
        assert_eq!(t.missed(), 0);
        let t1 = t0 + Duration::from_secs(2);
        t.record_ping(t1);
        t.record_pong(t1 + Duration::from_millis(50));
        t.check_missed().unwrap();
        assert_eq!(t.missed(), 0, "answered ping keeps counter at zero");
    }

    // --- ReconnectBackoff ---

    #[test]
    fn backoff_starts_at_initial() {
        let b = ReconnectBackoff::new();
        assert_eq!(b.current(), BACKOFF_INITIAL);
    }

    #[test]
    fn backoff_doubles_until_cap() {
        // Walk the schedule from 1s until we see two consecutive
        // BACKOFF_MAX values, which proves both the doubling and the
        // .min(BACKOFF_MAX) clamp.
        let mut b = ReconnectBackoff::new();
        let mut prev = b.current();
        let mut hit_cap = false;
        for _ in 0..16 {
            b.double();
            let now = b.current();
            if hit_cap {
                assert_eq!(now, BACKOFF_MAX, "must stay at cap once reached");
            } else if now == BACKOFF_MAX {
                hit_cap = true;
            } else {
                assert_eq!(now, prev * 2, "must double exactly until cap");
            }
            prev = now;
        }
        assert!(hit_cap, "backoff must reach BACKOFF_MAX within 16 steps");
    }

    #[test]
    fn backoff_reset_returns_to_initial() {
        let mut b = ReconnectBackoff::new();
        b.double();
        b.double();
        b.double();
        assert_ne!(b.current(), BACKOFF_INITIAL, "precondition: not at start");
        b.reset();
        assert_eq!(b.current(), BACKOFF_INITIAL);
    }

    #[test]
    fn backoff_double_after_cap_stays_at_cap() {
        let mut b = ReconnectBackoff::new();
        // Walk to the cap.
        while b.current() < BACKOFF_MAX {
            b.double();
        }
        assert_eq!(b.current(), BACKOFF_MAX);
        // Further doubles must not overflow or exceed the cap.
        for _ in 0..8 {
            b.double();
            assert_eq!(b.current(), BACKOFF_MAX);
        }
    }

    // --- LogThrottle / parse errors ---

    #[tokio::test(start_paused = true)]
    async fn log_throttle_logs_first_then_one_per_interval_with_count() {
        let mut t = LogThrottle::new(PARSE_ERROR_LOG_INTERVAL);
        assert_eq!(t.hit(), Some(0));
        for _ in 0..3 {
            tokio::time::advance(PARSE_ERROR_LOG_INTERVAL / 4).await;
            assert_eq!(t.hit(), None);
        }
        tokio::time::advance(PARSE_ERROR_LOG_INTERVAL / 4).await;
        assert_eq!(t.hit(), Some(3));
        // Window re-anchors on each logged event.
        tokio::time::advance(PARSE_ERROR_LOG_INTERVAL - Duration::from_millis(1)).await;
        assert_eq!(t.hit(), None);
        tokio::time::advance(PARSE_ERROR_LOG_INTERVAL).await;
        assert_eq!(t.hit(), Some(1));
    }

    #[tokio::test(start_paused = true)]
    async fn parse_error_counts_every_packet_in_stats() {
        let (dmrd_tx, _dmrd_rx) = mpsc::channel(1);
        let (stats_tx, mut stats_rx) = mpsc::channel(8);
        let mut inbound = InboundDmrd::new(dmrd_tx, Some(stats_tx));
        let InboundEvent::DmrdParseError(e) = classify(b"DMRD\x00\x01\x02") else {
            panic!("expected a parse error");
        };
        for _ in 0..3 {
            inbound.parse_error(&e);
        }
        for _ in 0..3 {
            assert!(matches!(
                stats_rx.try_recv(),
                Ok(StatsEvent::DmrdParseError)
            ));
        }
        assert!(stats_rx.try_recv().is_err());
        assert_eq!(inbound.parse_error_log.suppressed, 2);
    }

    // --- keepalive_loop ---
    //
    // 1h interval keeps the ticker quiet so the test doesn't race a
    // ping send before recv classifies the master's reply.

    const KEEPALIVE_TEST_CONFIG: &str = r#"
        [peer]
        callsign = "N0CALL"
        dmr_id = 1234567
        src_id = 1234567
        rx_freq = 434000000
        tx_freq = 439000000

        [usrp]
        local_host = "127.0.0.1"
        local_port = 34001
        remote_host = "127.0.0.1"
        remote_port = 34002

        [vocoder]
        backend = "dynarmic"

        [dmr]
        slot = 1
        talkgroup = 9
        call_type = "group"
        hang_time = "500ms"
        stream_timeout = "5s"

        [network]
        profile = "brandmeister"
        host = "test.local"
        port = 62031
        password = "pw"
        keepalive_interval = "1h"
        keepalive_missed_limit = 3
    "#;

    /// Test config plus a connected (master, bridge) UDP socket pair.
    async fn keepalive_rig() -> (RuntimeConfig, UdpSocket, UdpSocket) {
        use crate::config::Config;
        let parsed: Config = toml::from_str(KEEPALIVE_TEST_CONFIG).unwrap();
        let config = parsed.resolve(SecretString::from("test"), None);
        let master = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let bridge = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        bridge.connect(master.local_addr().unwrap()).await.unwrap();
        (config, master, bridge)
    }

    async fn run_keepalive_with_response(response: &[u8]) -> Result<(), NetworkError> {
        let (config, master, bridge) = keepalive_rig().await;
        master
            .send_to(response, bridge.local_addr().unwrap())
            .await
            .unwrap();

        let (dmrd_tx, _dmrd_rx) = mpsc::channel(8);
        // Bind, don't drop: a dropped sender closes the channel and the
        // loop exits via the `None` arm before reading from the socket.
        let (_dmrd_out_tx, mut dmrd_out_rx) = outbound::channel(8);
        let cancel = CancellationToken::new();

        let mut inbound = InboundDmrd::new(dmrd_tx, None);
        keepalive_loop(&bridge, &config, &mut inbound, &mut dmrd_out_rx, cancel).await
    }

    #[tokio::test]
    async fn keepalive_loop_sends_dmrd_out_in_queue_order() {
        const VOICE_DEPTH: usize = 8;
        let (config, master, bridge) = keepalive_rig().await;
        let (dmrd_tx, _dmrd_rx) = mpsc::channel(8);
        let mut inbound = InboundDmrd::new(dmrd_tx, None);
        let (dmrd_out_tx, mut dmrd_out_rx) = outbound::channel(VOICE_DEPTH);
        let header = [1u8; DMRD_PACKET_SIZE];
        let voice = [[2u8; DMRD_PACKET_SIZE], [3u8; DMRD_PACKET_SIZE]];
        let terminator = [4u8; DMRD_PACKET_SIZE];
        dmrd_out_tx.send_control(header).unwrap();
        for v in voice {
            dmrd_out_tx.try_send_voice(v).unwrap();
        }
        dmrd_out_tx.send_control(terminator).unwrap();
        // Closing the queue makes the loop return once it is drained.
        drop(dmrd_out_tx);

        keepalive_loop(
            &bridge,
            &config,
            &mut inbound,
            &mut dmrd_out_rx,
            CancellationToken::new(),
        )
        .await
        .unwrap();

        let mut buf = [0u8; MAX_RECV];
        let mut received = Vec::new();
        for _ in 0..4 {
            let (len, _) = master.recv_from(&mut buf).await.unwrap();
            received.push(buf[..len].to_vec());
        }
        let expected: Vec<Vec<u8>> = [header, voice[0], voice[1], terminator]
            .iter()
            .map(|p| p.to_vec())
            .collect();
        assert_eq!(received, expected);
    }

    #[tokio::test]
    async fn keepalive_loop_drops_dmrd_when_voice_channel_full() {
        // A full voice_task channel must not block the loop: the
        // MSTNAK behind the DMRD packets is still handled.
        let (config, master, bridge) = keepalive_rig().await;
        let to = bridge.local_addr().unwrap();
        for _ in 0..2 {
            master.send_to(&minimal_dmrd(), to).await.unwrap();
        }
        master.send_to(b"MSTNAK\x00\x12\xD6\x87", to).await.unwrap();
        // Capacity 1, never drained: the second DMRD finds it full.
        let (dmrd_tx, _dmrd_rx) = mpsc::channel(1);
        let (stats_tx, mut stats_rx) = mpsc::channel(8);
        let mut inbound = InboundDmrd::new(dmrd_tx, Some(stats_tx));
        let (_dmrd_out_tx, mut dmrd_out_rx) = outbound::channel(8);

        let result = tokio::time::timeout(
            END_SESSION_RECV_TIMEOUT,
            keepalive_loop(
                &bridge,
                &config,
                &mut inbound,
                &mut dmrd_out_rx,
                CancellationToken::new(),
            ),
        )
        .await
        .expect("keepalive_loop blocked on a full DMRD channel");
        assert!(
            matches!(result, Err(NetworkError::MasterNak { stage: "keepalive" })),
            "got {result:?}"
        );
        assert!(matches!(stats_rx.try_recv(), Ok(StatsEvent::DmrdInDrop)));
        assert!(stats_rx.try_recv().is_err());
        assert_eq!(inbound.dropped, 1);
    }

    #[tokio::test]
    async fn keepalive_loop_returns_master_nak_on_mstnak() {
        let result = run_keepalive_with_response(b"MSTNAK\x00\x12\xD6\x87").await;
        assert!(
            matches!(result, Err(NetworkError::MasterNak { stage: "keepalive" })),
            "expected MasterNak{{stage:keepalive}}, got {result:?}"
        );
    }

    #[tokio::test]
    async fn keepalive_loop_returns_disconnect_on_mstcl() {
        let result = run_keepalive_with_response(b"MSTCL\x00\x12\xD6\x87").await;
        assert!(
            matches!(result, Err(NetworkError::MasterDisconnect)),
            "expected MasterDisconnect, got {result:?}"
        );
    }

    // --- authenticate ---

    #[tokio::test]
    async fn authenticate_resends_lost_rptl() {
        // The fake master ignores the first RPTL, as if it were lost.
        let (config, master, bridge) = keepalive_rig().await;
        let fake_master = async {
            let mut buf = [0u8; MAX_RECV];
            let mut rptl_seen = 0;
            loop {
                let (len, from) = master.recv_from(&mut buf).await.unwrap();
                let data = &buf[..len];
                let reply: &[u8] = if data.starts_with(TAG_RPTL) {
                    rptl_seen += 1;
                    if rptl_seen == 1 {
                        continue;
                    }
                    b"RPTACK\x01\x02\x03\x04"
                } else if data.starts_with(TAG_RPTK) {
                    TAG_RPTACK
                } else {
                    // RPTC: the last stage.
                    master.send_to(TAG_RPTACK, from).await.unwrap();
                    return rptl_seen;
                };
                master.send_to(reply, from).await.unwrap();
            }
        };
        let password = SecretString::from("pw");
        let cancel = CancellationToken::new();
        let (auth, rptl_seen) = tokio::join!(
            authenticate(&bridge, &config, &password, &Brandmeister, &cancel),
            fake_master,
        );
        auth.expect("auth should survive one lost RPTL");
        assert_eq!(rptl_seen, 2);
    }

    // --- end_session ---

    /// Generous recv bound so a hung drain fails the test instead of
    /// hanging it.
    const END_SESSION_RECV_TIMEOUT: Duration = Duration::from_secs(5);

    /// Connected (master, bridge) loopback pair.
    async fn socket_pair() -> (UdpSocket, UdpSocket) {
        let master = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let bridge = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        bridge.connect(master.local_addr().unwrap()).await.unwrap();
        (master, bridge)
    }

    async fn recv_packet(master: &UdpSocket) -> Vec<u8> {
        let mut buf = [0u8; MAX_RECV];
        let (len, _) = tokio::time::timeout(END_SESSION_RECV_TIMEOUT, master.recv_from(&mut buf))
            .await
            .expect("master recv timed out")
            .unwrap();
        buf[..len].to_vec()
    }

    #[tokio::test]
    async fn end_session_on_cancel_sends_queued_dmrd_before_rptcl() {
        let (master, bridge) = socket_pair().await;
        let (out_tx, mut out_rx) = outbound::channel(8);
        let voice_pkt = [0x11u8; DMRD_PACKET_SIZE];
        let term_pkt = [0x22u8; DMRD_PACKET_SIZE];
        out_tx.try_send_voice(voice_pkt).unwrap();
        out_tx.send_control(term_pkt).unwrap();
        // voice_task drops its sender after on_shutdown.
        drop(out_tx);
        let cancel = CancellationToken::new();
        cancel.cancel();

        end_session(
            &bridge,
            test_dmr_id(),
            &mut out_rx,
            &cancel,
            END_SESSION_RECV_TIMEOUT,
        )
        .await;

        assert_eq!(recv_packet(&master).await, voice_pkt);
        assert_eq!(recv_packet(&master).await, term_pkt);
        assert_eq!(
            recv_packet(&master).await,
            build_tagged(TAG_RPTCL, test_dmr_id())
        );
    }

    #[tokio::test]
    async fn end_session_drain_bounded_when_sender_held() {
        const SHORT_BUDGET: Duration = Duration::from_millis(50);
        let (master, bridge) = socket_pair().await;
        // A held sender never closes: only the budget ends the drain.
        let (out_tx, mut out_rx) = outbound::channel(8);
        let term_pkt = [0x22u8; DMRD_PACKET_SIZE];
        out_tx.send_control(term_pkt).unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();

        tokio::time::timeout(
            END_SESSION_RECV_TIMEOUT,
            end_session(&bridge, test_dmr_id(), &mut out_rx, &cancel, SHORT_BUDGET),
        )
        .await
        .expect("drain must honor its budget");

        assert_eq!(recv_packet(&master).await, term_pkt);
        assert_eq!(
            recv_packet(&master).await,
            build_tagged(TAG_RPTCL, test_dmr_id())
        );
    }
}
