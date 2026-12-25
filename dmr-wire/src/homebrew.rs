//! Homebrew repeater protocol framing: the login / config /
//! keepalive / disconnect packets a repeater sends and the
//! classification of packets the master sends back.  Pure and sync;
//! the session loop (sockets, retransmit, keepalive timing) belongs to
//! the caller.  DMRD voice packets are in `dmrd`.
//!
//! References:
//!   https://wiki.brandmeister.network/index.php/Homebrew_repeater_protocol/Spec
//!   G4KLX DMRGateway `DMRNetwork.cpp` (`getConfig()` for RPTC)

use std::fmt::Write as _;

use dmr_types::Callsign;
use dmr_types::ColorCode;
use dmr_types::DmrId;
use dmr_types::Frequency;
use dmr_types::Latitude;
use dmr_types::Longitude;
use dmr_types::REPEATER_ID_WIRE_LEN;
use dmr_types::Slot;
use sha2::Digest;
use sha2::Sha256;

use crate::dmrd::Dmrd;
use crate::dmrd::DmrdError;

/// Repeater -> master tags.
pub const TAG_RPTL: &[u8] = b"RPTL";
pub const TAG_RPTK: &[u8] = b"RPTK";
pub const TAG_RPTC: &[u8] = b"RPTC";
pub const TAG_RPTPING: &[u8] = b"RPTPING";
pub const TAG_RPTCL: &[u8] = b"RPTCL";

/// Master -> repeater tags.
pub const TAG_RPTACK: &[u8] = b"RPTACK";
pub const TAG_MSTNAK: &[u8] = b"MSTNAK";
pub const TAG_MSTPONG: &[u8] = b"MSTPONG";
pub const TAG_MSTCL: &[u8] = b"MSTCL";
pub const TAG_DMRD: &[u8] = b"DMRD";
pub const TAG_RPTSBKN: &[u8] = b"RPTSBKN";

const NONCE_LEN: usize = 4;
const DIGEST_LEN: usize = 32;
const RPTK_LEN: usize = TAG_RPTK.len() + REPEATER_ID_WIRE_LEN + DIGEST_LEN;

/// Login challenge the master returns in its RPTACK to RPTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nonce([u8; NONCE_LEN]);

/// Classified packet from the master.
#[derive(Debug)]
pub enum MasterPacket {
    Pong,
    Dmrd(Dmrd),
    DmrdParseError(DmrdError),
    MasterNak,
    MasterDisconnect,
    /// RPTACK; carries the login nonce when the body has one.
    RptAck(Option<Nonce>),
    RptSbkn,
    Unknown,
}

/// What `data`, one packet from the master, is.
pub fn classify(data: &[u8]) -> MasterPacket {
    if data.starts_with(TAG_MSTPONG) {
        MasterPacket::Pong
    } else if data.starts_with(TAG_DMRD) {
        match Dmrd::parse(data) {
            Ok(pkt) => MasterPacket::Dmrd(pkt),
            Err(e) => MasterPacket::DmrdParseError(e),
        }
    } else if data.starts_with(TAG_MSTNAK) {
        MasterPacket::MasterNak
    } else if data.starts_with(TAG_MSTCL) {
        MasterPacket::MasterDisconnect
    } else if let Some(body) = data.strip_prefix(TAG_RPTACK) {
        MasterPacket::RptAck(body.first_chunk::<NONCE_LEN>().copied().map(Nonce))
    } else if data.starts_with(TAG_RPTSBKN) {
        MasterPacket::RptSbkn
    } else {
        MasterPacket::Unknown
    }
}

/// Build a tag + repeater_id packet.
fn build_tagged(tag: &[u8], repeater_id: DmrId) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(tag.len() + REPEATER_ID_WIRE_LEN);
    pkt.extend_from_slice(tag);
    pkt.extend_from_slice(&repeater_id.to_be_bytes());
    pkt
}

/// RPTL login request.
pub fn rptl(repeater_id: DmrId) -> Vec<u8> {
    build_tagged(TAG_RPTL, repeater_id)
}

/// RPTK login response: SHA-256 of the master's nonce + password.
pub fn rptk(repeater_id: DmrId, nonce: &Nonce, password: &str) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(nonce.0);
    hasher.update(password.as_bytes());
    let digest = hasher.finalize();

    let mut pkt = Vec::with_capacity(RPTK_LEN);
    pkt.extend_from_slice(TAG_RPTK);
    pkt.extend_from_slice(&repeater_id.to_be_bytes());
    pkt.extend_from_slice(&digest);
    pkt
}

/// RPTPING keepalive.
pub fn rptping(repeater_id: DmrId) -> Vec<u8> {
    build_tagged(TAG_RPTPING, repeater_id)
}

/// RPTCL disconnect.
pub fn rptcl(repeater_id: DmrId) -> Vec<u8> {
    build_tagged(TAG_RPTCL, repeater_id)
}

/// Latitude bounds that fit the LATITUDE_WIDTH field (`+NN.NNNN`).
const MAX_LATITUDE: f64 = 89.9999;
/// Longitude bounds that fit the LONGITUDE_WIDTH field (`+NNN.NNNN`).
const MAX_LONGITUDE: f64 = 179.9999;
/// Largest height that fits the HEIGHT_WIDTH field.
const MAX_HEIGHT: u32 = 999;

/// RPTC config field widths per DMRGateway getConfig() sprintf format:
/// `%8.8s%9.9s%9.9s%2.2s%2.2s%+08.4f%+09.4f%03d%-20.20s%-19.19s%c%-124.124s%40.40s%40.40s`
const CALLSIGN_WIDTH: usize = 8;
const RX_FREQ_WIDTH: usize = 9;
const TX_FREQ_WIDTH: usize = 9;
const TX_POWER_WIDTH: usize = 2;
const COLOR_CODE_WIDTH: usize = 2;
const LATITUDE_WIDTH: usize = 8;
const LONGITUDE_WIDTH: usize = 9;
const HEIGHT_WIDTH: usize = 3;
const LOCATION_WIDTH: usize = 20;
const DESCRIPTION_WIDTH: usize = 19;
const SLOTS_WIDTH: usize = 1;
const URL_WIDTH: usize = 124;
const SOFTWARE_ID_WIDTH: usize = 40;
const PACKAGE_ID_WIDTH: usize = 40;

const CONFIG_STRING_LEN: usize = CALLSIGN_WIDTH
    + RX_FREQ_WIDTH
    + TX_FREQ_WIDTH
    + TX_POWER_WIDTH
    + COLOR_CODE_WIDTH
    + LATITUDE_WIDTH
    + LONGITUDE_WIDTH
    + HEIGHT_WIDTH
    + LOCATION_WIDTH
    + DESCRIPTION_WIDTH
    + SLOTS_WIDTH
    + URL_WIDTH
    + SOFTWARE_ID_WIDTH
    + PACKAGE_ID_WIDTH;

/// Repeater configuration advertised in RPTC.  String fields are
/// written as given (space-padded, truncated to the field width);
/// callers apply their own defaults.
#[derive(Debug, Clone)]
pub struct RptcConfig<'a> {
    pub repeater_id: DmrId,
    pub callsign: &'a Callsign,
    pub rx_freq: Frequency,
    pub tx_freq: Frequency,
    /// Two-character power field.
    pub tx_power: &'a str,
    pub color_code: ColorCode,
    /// Unset wires as 0.
    pub latitude: Option<Latitude>,
    /// Unset wires as 0.
    pub longitude: Option<Longitude>,
    /// Antenna height in meters; unset wires as 0, clamped to
    /// `MAX_HEIGHT`.
    pub height: Option<u32>,
    pub location: &'a str,
    pub description: &'a str,
    /// The single slot this repeater serves.
    pub slot: Slot,
    pub url: &'a str,
    pub software_id: &'a str,
    pub package_id: &'a str,
}

/// Format a string field: left-aligned, space-padded, byte-truncated
/// to width on a UTF-8 boundary.
fn fmt_str(value: &str, width: usize) -> String {
    // Find the largest char-boundary byte offset <= width.
    let cut = value.len().min(width);
    let cut = (0..=cut)
        .rev()
        .find(|&i| value.is_char_boundary(i))
        .unwrap_or(0);
    let mut s = String::with_capacity(width);
    s.push_str(&value[..cut]);
    // ASCII space padding is always a valid char boundary.
    for _ in s.len()..width {
        s.push(' ');
    }
    debug_assert_eq!(s.len(), width);
    s
}

/// Format a lat/lon field with sign, zero-padded to width, 4 decimal
/// places.  Clamps out-of-range values to what fits; a non-finite
/// value (config rejects these) wires as 0.
fn fmt_latlon(value: f64, width: usize, limit: f64) -> String {
    let v = if value.is_finite() {
        value.clamp(-limit, limit)
    } else {
        0.0
    };
    let s = format!("{v:+0width$.4}");
    debug_assert_eq!(
        s.len(),
        width,
        "lat/lon width mismatch: expected {width}, got {}",
        s.len()
    );
    s
}

/// Build the RPTC config packet (tag + repeater_id + payload).
///
/// Format matches DMRGateway's getConfig() sprintf.
pub fn rptc(config: &RptcConfig<'_>) -> Vec<u8> {
    let cc = config.color_code.value();
    let height = config.height.unwrap_or(0).min(MAX_HEIGHT);
    let rx_freq = config.rx_freq.hz();
    let tx_freq = config.tx_freq.hz();

    let mut payload = String::with_capacity(CONFIG_STRING_LEN);
    payload.push_str(&fmt_str(config.callsign.as_str(), CALLSIGN_WIDTH));
    // Numeric fields format to fixed-width ASCII via the std width
    // specifier; no fmt_str padding pass needed.  write! into String
    // never fails.
    write!(payload, "{rx_freq:0RX_FREQ_WIDTH$}").expect("String::write_str is infallible");
    write!(payload, "{tx_freq:0TX_FREQ_WIDTH$}").expect("String::write_str is infallible");
    payload.push_str(&fmt_str(config.tx_power, TX_POWER_WIDTH));
    write!(payload, "{cc:0COLOR_CODE_WIDTH$}").expect("String::write_str is infallible");
    payload.push_str(&fmt_latlon(
        config.latitude.map_or(0.0, Latitude::degrees),
        LATITUDE_WIDTH,
        MAX_LATITUDE,
    ));
    payload.push_str(&fmt_latlon(
        config.longitude.map_or(0.0, Longitude::degrees),
        LONGITUDE_WIDTH,
        MAX_LONGITUDE,
    ));
    write!(payload, "{height:0HEIGHT_WIDTH$}").expect("String::write_str is infallible");
    payload.push_str(&fmt_str(config.location, LOCATION_WIDTH));
    payload.push_str(&fmt_str(config.description, DESCRIPTION_WIDTH));
    payload.push(match config.slot {
        Slot::One => '1',
        Slot::Two => '2',
    });
    payload.push_str(&fmt_str(config.url, URL_WIDTH));
    payload.push_str(&fmt_str(config.software_id, SOFTWARE_ID_WIDTH));
    payload.push_str(&fmt_str(config.package_id, PACKAGE_ID_WIDTH));

    // Every field above is fixed-width by construction.
    debug_assert_eq!(payload.len(), CONFIG_STRING_LEN);

    let mut pkt = Vec::with_capacity(TAG_RPTC.len() + REPEATER_ID_WIRE_LEN + CONFIG_STRING_LEN);
    pkt.extend_from_slice(TAG_RPTC);
    pkt.extend_from_slice(&config.repeater_id.to_be_bytes());
    pkt.extend_from_slice(payload.as_bytes());

    pkt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dmrd::PACKET_SIZE as DMRD_PACKET_SIZE;

    const TEST_ID_BYTES: [u8; 4] = [0x00, 0x12, 0xD6, 0x87];

    fn test_dmr_id() -> DmrId {
        DmrId::try_from(1234567).unwrap()
    }

    fn callsign() -> Callsign {
        Callsign::try_from("N0CALL".to_owned()).unwrap()
    }

    fn test_config(callsign: &Callsign) -> RptcConfig<'_> {
        RptcConfig {
            repeater_id: test_dmr_id(),
            callsign,
            rx_freq: Frequency::try_from(434_000_000).unwrap(),
            tx_freq: Frequency::try_from(439_000_000).unwrap(),
            tx_power: "01",
            color_code: ColorCode::default(),
            latitude: None,
            longitude: None,
            height: None,
            location: "",
            description: "asl-dmr-bridge",
            slot: Slot::One,
            url: "",
            software_id: "20260412_asl-dmr-bridge",
            package_id: "MMDVM_asl-dmr-bridge",
        }
    }

    #[test]
    fn rptl_format() {
        let pkt = rptl(test_dmr_id());
        assert_eq!(&pkt[..TAG_RPTL.len()], TAG_RPTL);
        assert_eq!(&pkt[TAG_RPTL.len()..], &TEST_ID_BYTES);
    }

    #[test]
    fn rptk_format() {
        let nonce = [0x01, 0x02, 0x03, 0x04];
        let pkt = rptk(test_dmr_id(), &Nonce(nonce), "secret");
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
        let pkt = rptping(test_dmr_id());
        assert_eq!(&pkt[..TAG_RPTPING.len()], TAG_RPTPING);
        assert_eq!(&pkt[TAG_RPTPING.len()..], &TEST_ID_BYTES);
    }

    #[test]
    fn rptcl_format() {
        let pkt = rptcl(test_dmr_id());
        assert_eq!(&pkt[..TAG_RPTCL.len()], TAG_RPTCL);
        assert_eq!(&pkt[TAG_RPTCL.len()..], &TEST_ID_BYTES);
    }

    // --- classify ---

    #[test]
    fn classify_pong() {
        assert!(matches!(classify(b"MSTPONG"), MasterPacket::Pong));
        assert!(matches!(
            classify(b"MSTPONG\x00\x12\xD6\x87"),
            MasterPacket::Pong
        ));
    }

    #[test]
    fn classify_mstnak() {
        assert!(matches!(classify(b"MSTNAK"), MasterPacket::MasterNak));
    }

    #[test]
    fn classify_mstcl() {
        assert!(matches!(classify(b"MSTCL"), MasterPacket::MasterDisconnect));
    }

    #[test]
    fn classify_rptack() {
        assert!(matches!(
            classify(b"RPTACK\x01\x02\x03\x04"),
            MasterPacket::RptAck(Some(Nonce([0x01, 0x02, 0x03, 0x04])))
        ));
        assert!(matches!(classify(b"RPTACK"), MasterPacket::RptAck(None)));
    }

    #[test]
    fn classify_rptsbkn() {
        assert!(matches!(classify(b"RPTSBKN"), MasterPacket::RptSbkn));
    }

    #[test]
    fn classify_unknown() {
        assert!(matches!(classify(b""), MasterPacket::Unknown));
        assert!(matches!(classify(b"GARBAGE"), MasterPacket::Unknown));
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
        assert!(matches!(classify(&minimal_dmrd()), MasterPacket::Dmrd(_)));
    }

    #[test]
    fn classify_dmrd_too_short_is_parse_error() {
        // Correct tag but truncated body -> DmrdError::TooShort.
        assert!(matches!(
            classify(b"DMRD\x00\x01\x02"),
            MasterPacket::DmrdParseError(_)
        ));
    }

    // --- rptc ---

    #[test]
    fn config_packet_length() {
        let pkt = rptc(&test_config(&callsign()));
        assert_eq!(
            pkt.len(),
            TAG_RPTC.len() + REPEATER_ID_WIRE_LEN + CONFIG_STRING_LEN
        );
    }

    #[test]
    fn config_packet_tag() {
        let pkt = rptc(&test_config(&callsign()));
        assert_eq!(&pkt[..4], TAG_RPTC);
    }

    #[test]
    fn config_packet_repeater_id() {
        let pkt = rptc(&test_config(&callsign()));
        assert_eq!(&pkt[4..8], &TEST_ID_BYTES);
    }

    #[test]
    fn config_packet_callsign() {
        let pkt = rptc(&test_config(&callsign()));
        let start = TAG_RPTC.len() + REPEATER_ID_WIRE_LEN;
        assert_eq!(&pkt[start..start + CALLSIGN_WIDTH], b"N0CALL  ");
    }

    #[test]
    fn config_packet_slot_byte_tracks_dmr_slot() {
        // Both slot values must produce the corresponding ASCII digit
        // in the slots field.  Locks the dmr.slot -> RPTC-byte mapping
        // so a future "always-3" regression (which the original 2026-04
        // bisection mistakenly suggested) fails loudly.
        let slot_offset = TAG_RPTC.len()
            + REPEATER_ID_WIRE_LEN
            + CALLSIGN_WIDTH
            + RX_FREQ_WIDTH
            + TX_FREQ_WIDTH
            + TX_POWER_WIDTH
            + COLOR_CODE_WIDTH
            + LATITUDE_WIDTH
            + LONGITUDE_WIDTH
            + HEIGHT_WIDTH
            + LOCATION_WIDTH
            + DESCRIPTION_WIDTH;

        let callsign = callsign();
        let mut cfg = test_config(&callsign);
        cfg.slot = Slot::One;
        let pkt = rptc(&cfg);
        assert_eq!(&pkt[slot_offset..slot_offset + SLOTS_WIDTH], b"1");

        cfg.slot = Slot::Two;
        let pkt = rptc(&cfg);
        assert_eq!(&pkt[slot_offset..slot_offset + SLOTS_WIDTH], b"2");
    }

    #[test]
    fn config_packet_lat_lon() {
        let pkt = rptc(&test_config(&callsign()));
        let lat_start = TAG_RPTC.len()
            + REPEATER_ID_WIRE_LEN
            + CALLSIGN_WIDTH
            + RX_FREQ_WIDTH
            + TX_FREQ_WIDTH
            + TX_POWER_WIDTH
            + COLOR_CODE_WIDTH;
        let lat = std::str::from_utf8(&pkt[lat_start..lat_start + LATITUDE_WIDTH]).unwrap();
        let lon = std::str::from_utf8(
            &pkt[lat_start + LATITUDE_WIDTH..lat_start + LATITUDE_WIDTH + LONGITUDE_WIDTH],
        )
        .unwrap();
        assert_eq!(lat, "+00.0000");
        assert_eq!(lon, "+000.0000");
    }

    // --- fmt_str ---

    #[test]
    fn fmt_str_pads_short_input() {
        assert_eq!(fmt_str("ab", 5), "ab   ");
    }

    #[test]
    fn fmt_str_passes_exact_width() {
        assert_eq!(fmt_str("abcde", 5), "abcde");
    }

    #[test]
    fn fmt_str_truncates_long_input() {
        assert_eq!(fmt_str("abcdefgh", 5), "abcde");
    }

    #[test]
    fn fmt_str_empty_input_pads_full_width() {
        assert_eq!(fmt_str("", 4), "    ");
    }

    #[test]
    fn fmt_str_zero_width_returns_empty() {
        assert_eq!(fmt_str("anything", 0), "");
    }

    #[test]
    fn fmt_str_truncates_at_utf8_boundary() {
        // "ab" + 'é' (U+00E9, two bytes 0xC3 0xA9) + "f"
        // = 5 bytes total, char at byte index 2 spans bytes [2..4].
        // Truncating to width 3 must drop the multibyte 'é' rather
        // than splitting it -- the result is "ab " (last byte padded).
        let s = "abéf";
        assert_eq!(fmt_str(s, 3), "ab ");
    }

    #[test]
    fn fmt_str_truncates_inside_multibyte_char_pads_remainder() {
        // 4-byte char at the start: "🎵" (U+1F3B5).  Truncating to
        // width 2 must yield two ASCII spaces, never bytes 0..2 of
        // the codepoint.
        let s = "\u{1F3B5}xyz";
        let out = fmt_str(s, 2);
        assert_eq!(out, "  ");
        assert!(out.is_ascii(), "must not emit partial UTF-8 bytes");
    }

    #[test]
    fn fmt_str_keeps_full_multibyte_char_when_room_exists() {
        // "abéf" is 5 bytes (a, b, 0xC3, 0xA9, f).  width=6 should
        // keep the whole thing and pad with a trailing ASCII space.
        let s = "abéf";
        let out = fmt_str(s, 6);
        assert_eq!(out, "abéf ");
        assert_eq!(out.len(), 6);
    }

    // --- fmt_latlon ---

    #[test]
    fn fmt_latlon_zero_formats_with_sign() {
        // Format: "+NN.NNNN" (latitude, width 8) -- always emits the
        // sign character so the field is fixed-width.
        assert_eq!(fmt_latlon(0.0, LATITUDE_WIDTH, MAX_LATITUDE), "+00.0000");
    }

    #[test]
    fn fmt_latlon_positive_in_range() {
        assert_eq!(
            fmt_latlon(37.7749, LATITUDE_WIDTH, MAX_LATITUDE),
            "+37.7749"
        );
    }

    #[test]
    fn fmt_latlon_negative_in_range() {
        assert_eq!(
            fmt_latlon(-37.7749, LATITUDE_WIDTH, MAX_LATITUDE),
            "-37.7749"
        );
    }

    #[test]
    fn fmt_latlon_clamps_above_limit() {
        // 95.0 > MAX_LATITUDE (89.9999); must clamp.
        let out = fmt_latlon(95.0, LATITUDE_WIDTH, MAX_LATITUDE);
        assert_eq!(out, "+89.9999");
        assert_eq!(out.len(), LATITUDE_WIDTH);
    }

    #[test]
    fn fmt_latlon_clamps_below_negative_limit() {
        let out = fmt_latlon(-100.0, LATITUDE_WIDTH, MAX_LATITUDE);
        assert_eq!(out, "-89.9999");
        assert_eq!(out.len(), LATITUDE_WIDTH);
    }

    #[test]
    fn fmt_latlon_at_positive_boundary_fits_field() {
        // Boundary value: must serialize without overflowing the
        // fixed-width field.
        let out = fmt_latlon(MAX_LATITUDE, LATITUDE_WIDTH, MAX_LATITUDE);
        assert_eq!(out.len(), LATITUDE_WIDTH);
        assert_eq!(out, "+89.9999");
    }

    #[test]
    fn fmt_latlon_at_negative_boundary_fits_field() {
        let out = fmt_latlon(-MAX_LATITUDE, LATITUDE_WIDTH, MAX_LATITUDE);
        assert_eq!(out.len(), LATITUDE_WIDTH);
        assert_eq!(out, "-89.9999");
    }

    #[test]
    fn fmt_latlon_non_finite_wires_as_zero() {
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(fmt_latlon(v, LATITUDE_WIDTH, MAX_LATITUDE), "+00.0000");
        }
    }

    #[test]
    fn fmt_latlon_longitude_field_is_one_byte_wider() {
        // Longitudes need an extra digit (+NNN.NNNN).  Boundary
        // values must still fit LONGITUDE_WIDTH bytes.
        let out = fmt_latlon(MAX_LONGITUDE, LONGITUDE_WIDTH, MAX_LONGITUDE);
        assert_eq!(out.len(), LONGITUDE_WIDTH);
        assert_eq!(out, "+179.9999");
        let neg = fmt_latlon(-MAX_LONGITUDE, LONGITUDE_WIDTH, MAX_LONGITUDE);
        assert_eq!(neg, "-179.9999");
    }
}
