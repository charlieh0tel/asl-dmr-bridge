//! Shared on-air DMR ID newtypes and repeater-identity values.
//!
//! Foundational layer underneath dmr-wire (L2/burst/FEC, Homebrew
//! framing) and dmr-events (call-metadata events): the IDs that cross
//! every layer's boundaries, plus the validated repeater fields
//! (`Frequency`, `Callsign`, `Latitude`, `Longitude`) the bridge config
//! loads and `dmr_wire::homebrew` writes into RPTC.  Each type
//! validates its range via `TryFrom`; `Deserialize` delegates to
//! `TryFrom` so config-load and programmatic construction share one
//! source of truth.

use std::fmt;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use thiserror::Error;

/// Wire length of the Homebrew protocol's repeater_id field.
pub const REPEATER_ID_WIRE_LEN: usize = 4;

/// Maximum value that fits in the 24-bit DMRD src_id/dst_id wire fields.
const MAX_24BIT: u32 = 0x00FF_FFFF;
const MAX_COLOR_CODE: u8 = 15;
const DEFAULT_COLOR_CODE: u8 = 1;
/// Decimal digits of the RPTC frequency fields.
const FREQ_DIGITS: usize = 9;
const MAX_FREQ_HZ: u32 = 999_999_999;
/// Longest callsign the RPTC callsign field holds.
const MAX_CALLSIGN_LEN: usize = 8;
const MAX_LATITUDE_DEGREES: f64 = 90.0;
const MAX_LONGITUDE_DEGREES: f64 = 180.0;

/// Low 3 bytes of `v`, big-endian.  Callers pass values whose range
/// was checked against `MAX_24BIT` at construction.
fn to_be_bytes_24(v: u32) -> [u8; 3] {
    let b = v.to_be_bytes();
    [b[1], b[2], b[3]]
}

/// Validation errors from `TryFrom` and `Deserialize` on this crate's
/// newtypes.  One enum across types so callers can match without
/// importing per-type error names.
#[derive(Debug, Error, PartialEq)]
pub enum InvalidValue {
    #[error("DMR ID must be non-zero")]
    DmrIdZero,
    #[error("subscriber_id must be non-zero")]
    SubscriberIdZero,
    #[error("subscriber_id must fit in 24 bits, got {0}")]
    SubscriberIdTooLarge(u32),
    #[error("talkgroup must be non-zero")]
    TalkgroupZero,
    #[error("talkgroup must fit in 24 bits, got {0}")]
    TalkgroupTooLarge(u32),
    #[error("color code must be 0-{MAX_COLOR_CODE}, got {0}")]
    ColorCodeTooLarge(u8),
    #[error("slot must be 1 or 2, got {0}")]
    SlotInvalid(u8),
    #[error("frequency must be non-zero")]
    FrequencyZero,
    #[error("frequency must fit in {FREQ_DIGITS} digits (max {MAX_FREQ_HZ})")]
    FrequencyTooLarge,
    #[error("callsign must not be empty")]
    CallsignEmpty,
    #[error("callsign must be at most {MAX_CALLSIGN_LEN} chars, got {0}")]
    CallsignTooLong(usize),
    #[error("callsign must be ASCII alphanumeric only")]
    CallsignNotAlphanumeric,
    #[error(
        "latitude must be a finite number of degrees in -{MAX_LATITUDE_DEGREES}..={MAX_LATITUDE_DEGREES}, got {0}"
    )]
    LatitudeOutOfRange(f64),
    #[error(
        "longitude must be a finite number of degrees in -{MAX_LONGITUDE_DEGREES}..={MAX_LONGITUDE_DEGREES}, got {0}"
    )]
    LongitudeOutOfRange(f64),
}

/// DMR Homebrew repeater identity (32-bit).
///
/// Carries the full 32-bit range because the Homebrew protocol's
/// `repeater_id` header field is 4 bytes wide and Brandmeister hotspot
/// IDs (the 9-digit form, e.g. country-code 310 + suffix) legitimately
/// exceed 24 bits.
///
/// The 24-bit on-air `src_id`/`dst_id` fields (DMRD body, voice LC)
/// are a DIFFERENT logical quantity -- use `SubscriberId` there.  For
/// hotspots with `repeater_id > 2^24`, the TX path must source the
/// 24-bit subscriber ID from a separately registered subscriber ID;
/// truncating `repeater_id` would alias onto an unrelated DMR user,
/// so `DmrId` has no 24-bit encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmrId(u32);

impl DmrId {
    pub fn as_u32(self) -> u32 {
        self.0
    }

    pub fn to_be_bytes(self) -> [u8; REPEATER_ID_WIRE_LEN] {
        self.0.to_be_bytes()
    }
}

impl TryFrom<u32> for DmrId {
    type Error = InvalidValue;
    fn try_from(v: u32) -> Result<Self, InvalidValue> {
        if v == 0 {
            Err(InvalidValue::DmrIdZero)
        } else {
            Ok(DmrId(v))
        }
    }
}

impl fmt::Display for DmrId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for DmrId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(u32::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Serialize for DmrId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(self.0)
    }
}

/// On-air DMR subscriber ID (24-bit), used as the `src_id` in the
/// DMRD wire body and the embedded LC.  Distinct from `DmrId`
/// (32-bit Homebrew repeater identity): 9-digit BM hotspot IDs
/// exceed 24 bits and would alias onto an unrelated subscriber if
/// used here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubscriberId(u32);

impl SubscriberId {
    pub fn as_u32(self) -> u32 {
        self.0
    }

    pub fn to_be_bytes_3(self) -> [u8; 3] {
        to_be_bytes_24(self.0)
    }
}

impl TryFrom<u32> for SubscriberId {
    type Error = InvalidValue;
    fn try_from(v: u32) -> Result<Self, InvalidValue> {
        if v == 0 {
            Err(InvalidValue::SubscriberIdZero)
        } else if v > MAX_24BIT {
            Err(InvalidValue::SubscriberIdTooLarge(v))
        } else {
            Ok(SubscriberId(v))
        }
    }
}

impl fmt::Display for SubscriberId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for SubscriberId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(u32::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Serialize for SubscriberId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(self.0)
    }
}

/// DMR talkgroup ID.  Non-zero, fits in 24 bits (DMRD dst_id width).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Talkgroup(u32);

impl Talkgroup {
    pub fn as_u32(self) -> u32 {
        self.0
    }

    pub fn to_be_bytes_3(self) -> [u8; 3] {
        to_be_bytes_24(self.0)
    }
}

impl TryFrom<u32> for Talkgroup {
    type Error = InvalidValue;
    fn try_from(v: u32) -> Result<Self, InvalidValue> {
        if v == 0 {
            Err(InvalidValue::TalkgroupZero)
        } else if v > MAX_24BIT {
            Err(InvalidValue::TalkgroupTooLarge(v))
        } else {
            Ok(Talkgroup(v))
        }
    }
}

impl fmt::Display for Talkgroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for Talkgroup {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(u32::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Serialize for Talkgroup {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(self.0)
    }
}

/// Group vs unit (private) call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallType {
    Group,
    Unit,
}

/// Addressee of a DMR call: the 24-bit on-air `dst_id` together with
/// the call type that gives it meaning (DMRD flag bit 6, voice LC
/// FLCO).  A group call targets a talkgroup, a unit (private) call a
/// subscriber; both IDs are range-checked at construction, so the
/// 3-byte wire encoding cannot fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Destination {
    Group(Talkgroup),
    Unit(SubscriberId),
}

impl Destination {
    /// Validate a wire `dst_id` for `call_type`.
    pub fn new(call_type: CallType, id: u32) -> Result<Self, InvalidValue> {
        Ok(match call_type {
            CallType::Group => Destination::Group(Talkgroup::try_from(id)?),
            CallType::Unit => Destination::Unit(SubscriberId::try_from(id)?),
        })
    }

    pub fn call_type(self) -> CallType {
        match self {
            Destination::Group(_) => CallType::Group,
            Destination::Unit(_) => CallType::Unit,
        }
    }

    /// The bare 24-bit ID (talkgroup or subscriber).
    pub fn as_u32(self) -> u32 {
        match self {
            Destination::Group(tg) => tg.as_u32(),
            Destination::Unit(id) => id.as_u32(),
        }
    }

    pub fn to_be_bytes_3(self) -> [u8; 3] {
        to_be_bytes_24(self.as_u32())
    }
}

/// The bare ID, like the wire `dst_id`; the call type is not shown.
impl fmt::Display for Destination {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_u32())
    }
}

/// DMR color code (0-15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorCode(u8);

impl ColorCode {
    pub fn value(self) -> u8 {
        self.0
    }
}

impl Default for ColorCode {
    fn default() -> Self {
        ColorCode(DEFAULT_COLOR_CODE)
    }
}

impl TryFrom<u8> for ColorCode {
    type Error = InvalidValue;
    fn try_from(v: u8) -> Result<Self, InvalidValue> {
        if v > MAX_COLOR_CODE {
            Err(InvalidValue::ColorCodeTooLarge(v))
        } else {
            Ok(ColorCode(v))
        }
    }
}

impl fmt::Display for ColorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for ColorCode {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(u8::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Serialize for ColorCode {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u8(self.0)
    }
}

/// DMR timeslot (TS1 or TS2).  Wire-format helpers (flag-byte
/// packing) live in `dmr-wire`; this enum is the cross-crate
/// identifier shared by config, metadata, and protocol layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    One,
    Two,
}

impl Slot {
    /// Wire/Display value: 1 for TS1, 2 for TS2.
    pub fn as_u8(self) -> u8 {
        match self {
            Slot::One => 1,
            Slot::Two => 2,
        }
    }

    /// Zero-indexed slot number for protocol flags.
    pub fn index(self) -> u8 {
        match self {
            Slot::One => 0,
            Slot::Two => 1,
        }
    }
}

impl TryFrom<u8> for Slot {
    type Error = InvalidValue;
    fn try_from(v: u8) -> Result<Self, InvalidValue> {
        match v {
            1 => Ok(Slot::One),
            2 => Ok(Slot::Two),
            _ => Err(InvalidValue::SlotInvalid(v)),
        }
    }
}

impl fmt::Display for Slot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_u8())
    }
}

impl<'de> Deserialize<'de> for Slot {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(u8::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl Serialize for Slot {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u8(self.as_u8())
    }
}

/// Repeater RX / TX frequency in Hz: non-zero and at most
/// `FREQ_DIGITS` decimal digits, the RPTC field width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frequency(u32);

impl Frequency {
    pub fn hz(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for Frequency {
    type Error = InvalidValue;
    fn try_from(v: u32) -> Result<Self, InvalidValue> {
        if v == 0 {
            Err(InvalidValue::FrequencyZero)
        } else if v > MAX_FREQ_HZ {
            Err(InvalidValue::FrequencyTooLarge)
        } else {
            Ok(Frequency(v))
        }
    }
}

impl fmt::Display for Frequency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for Frequency {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(u32::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

/// Amateur radio callsign: ASCII alphanumeric, 1 to
/// `MAX_CALLSIGN_LEN` chars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Callsign(String);

impl Callsign {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for Callsign {
    type Error = InvalidValue;
    fn try_from(s: String) -> Result<Self, InvalidValue> {
        if s.is_empty() {
            Err(InvalidValue::CallsignEmpty)
        } else if s.len() > MAX_CALLSIGN_LEN {
            Err(InvalidValue::CallsignTooLong(s.len()))
        } else if !s.bytes().all(|b| b.is_ascii_alphanumeric()) {
            Err(InvalidValue::CallsignNotAlphanumeric)
        } else {
            Ok(Callsign(s))
        }
    }
}

impl fmt::Display for Callsign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for Callsign {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(String::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

/// `v` if finite and within `-max..=max` degrees.
fn checked_degrees(v: f64, max: f64) -> Option<f64> {
    (v.is_finite() && v.abs() <= max).then_some(v)
}

/// Latitude in decimal degrees: finite, within -90..=90.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Latitude(f64);

impl Latitude {
    pub fn degrees(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for Latitude {
    type Error = InvalidValue;
    fn try_from(v: f64) -> Result<Self, InvalidValue> {
        checked_degrees(v, MAX_LATITUDE_DEGREES)
            .map(Latitude)
            .ok_or(InvalidValue::LatitudeOutOfRange(v))
    }
}

impl<'de> Deserialize<'de> for Latitude {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(f64::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

/// Longitude in decimal degrees: finite, within -180..=180.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Longitude(f64);

impl Longitude {
    pub fn degrees(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for Longitude {
    type Error = InvalidValue;
    fn try_from(v: f64) -> Result<Self, InvalidValue> {
        checked_degrees(v, MAX_LONGITUDE_DEGREES)
            .map(Longitude)
            .ok_or(InvalidValue::LongitudeOutOfRange(v))
    }
}

impl<'de> Deserialize<'de> for Longitude {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(f64::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

/// Homebrew DMRD `stream_id`: opaque per-call identifier (any 32-bit
/// value, zero included) shared by every packet of one voice call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamId(u32);

impl StreamId {
    pub fn as_u32(self) -> u32 {
        self.0
    }
}

impl From<u32> for StreamId {
    fn from(v: u32) -> Self {
        StreamId(v)
    }
}

impl fmt::Display for StreamId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// PCM samples per DMR voice frame: 160 samples = 20 ms at 8 kHz
/// (ETSI TS 102 361-2; matches the AMBE-3000R RATEP_DMR encode/
/// decode unit).
pub const PCM_SAMPLES: usize = 160;

/// AMBE+2 channel-coded frame at the DMR rate (3600 b/s, RATEP idx
/// 33): 9 bytes (72 bits).  ETSI TS 102 361-2 sec. 6.1.1.1.
pub const AMBE_FRAME_SIZE: usize = 9;

/// One DMR voice frame's worth of i16 PCM at 8 kHz.
pub type PcmFrame = [i16; PCM_SAMPLES];

/// One channel-coded AMBE+2 frame at the DMR rate.
pub type AmbeFrame = [u8; AMBE_FRAME_SIZE];

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct W<T> {
        v: T,
    }

    fn parse<T: serde::de::DeserializeOwned>(toml: &str) -> Result<T, toml::de::Error> {
        toml::from_str::<W<T>>(toml).map(|w| w.v)
    }

    #[test]
    fn dmr_id_valid() {
        let id = DmrId::try_from(1234567).unwrap();
        assert_eq!(id.to_be_bytes(), [0x00, 0x12, 0xD6, 0x87]);
    }

    #[test]
    fn dmr_id_zero_rejected() {
        assert_eq!(DmrId::try_from(0), Err(InvalidValue::DmrIdZero));
        assert!(parse::<DmrId>("v = 0").is_err());
    }

    #[test]
    fn dmr_id_large_accepted() {
        // 9-digit hotspot IDs exceed 24-bit but are valid for the
        // 4-byte repeater_id wire field.
        let id = DmrId::try_from(100000001).unwrap();
        assert_eq!(id.to_be_bytes(), 100000001u32.to_be_bytes());
    }

    #[test]
    fn subscriber_id_zero_rejected() {
        assert_eq!(
            SubscriberId::try_from(0),
            Err(InvalidValue::SubscriberIdZero)
        );
    }

    #[test]
    fn subscriber_id_too_large_rejected() {
        assert_eq!(
            SubscriberId::try_from(MAX_24BIT + 1),
            Err(InvalidValue::SubscriberIdTooLarge(MAX_24BIT + 1))
        );
    }

    #[test]
    fn talkgroup_valid() {
        let tg = Talkgroup::try_from(3100).unwrap();
        assert_eq!(tg.to_be_bytes_3(), [0x00, 0x0C, 0x1C]);
    }

    #[test]
    fn talkgroup_zero_rejected() {
        assert_eq!(Talkgroup::try_from(0), Err(InvalidValue::TalkgroupZero));
    }

    #[test]
    fn talkgroup_too_large_rejected() {
        assert!(matches!(
            Talkgroup::try_from(MAX_24BIT + 1),
            Err(InvalidValue::TalkgroupTooLarge(_))
        ));
    }

    #[test]
    fn destination_new_by_call_type() {
        assert_eq!(
            Destination::new(CallType::Group, 91),
            Ok(Destination::Group(Talkgroup::try_from(91).unwrap()))
        );
        let unit = Destination::new(CallType::Unit, 1234567).unwrap();
        assert_eq!(
            unit,
            Destination::Unit(SubscriberId::try_from(1234567).unwrap())
        );
        assert_eq!(unit.call_type(), CallType::Unit);
        assert_eq!(unit.to_be_bytes_3(), [0x12, 0xD6, 0x87]);
    }

    #[test]
    fn destination_new_rejects_out_of_range() {
        assert_eq!(
            Destination::new(CallType::Group, 0),
            Err(InvalidValue::TalkgroupZero)
        );
        assert_eq!(
            Destination::new(CallType::Unit, MAX_24BIT + 1),
            Err(InvalidValue::SubscriberIdTooLarge(MAX_24BIT + 1))
        );
    }

    #[test]
    fn color_code_valid() {
        let cc = ColorCode::try_from(15).unwrap();
        assert_eq!(cc.value(), 15);
    }

    #[test]
    fn color_code_too_large_rejected() {
        assert_eq!(
            ColorCode::try_from(16),
            Err(InvalidValue::ColorCodeTooLarge(16))
        );
    }

    #[test]
    fn slot_valid() {
        assert_eq!(Slot::try_from(1).unwrap().index(), 0);
        assert_eq!(Slot::try_from(2).unwrap().index(), 1);
    }

    #[test]
    fn slot_invalid_rejected() {
        assert!(matches!(
            Slot::try_from(0),
            Err(InvalidValue::SlotInvalid(_))
        ));
        assert!(matches!(
            Slot::try_from(3),
            Err(InvalidValue::SlotInvalid(_))
        ));
    }
}
