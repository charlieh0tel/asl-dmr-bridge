//! Config durations in jiff's friendly format ("500ms", "1h 30m"),
//! with days and weeks accepted as fixed 24 h / 7 d.  jiff's own
//! `std::time::Duration` serde helper rejects calendar units, but
//! humantime (used before) accepted "1d", so existing configs do.

use std::time::Duration;

use jiff::Span;
use jiff::SpanRelativeTo;
use serde::Deserialize;
use serde::Deserializer;
use serde::de::Error;

/// `deserialize_with` target for config `Duration` fields.
pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Duration, D::Error> {
    let text = String::deserialize(deserializer)?;
    parse(&text).map_err(D::Error::custom)
}

fn parse(text: &str) -> Result<Duration, String> {
    let span: Span = text
        .parse()
        .map_err(|e| format!("invalid duration {text:?}: {e}"))?;
    let signed = span
        .to_duration(SpanRelativeTo::days_are_24_hours())
        .map_err(|e| format!("invalid duration {text:?}: {e}"))?;
    Duration::try_from(signed).map_err(|e| format!("invalid duration {text:?}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECS_PER_DAY: u64 = 24 * 3600;

    #[test]
    fn accepts_days_and_weeks() {
        assert_eq!(parse("1d"), Ok(Duration::from_secs(SECS_PER_DAY)));
        assert_eq!(parse("1w"), Ok(Duration::from_secs(7 * SECS_PER_DAY)));
        assert_eq!(
            parse("1d 12h"),
            Ok(Duration::from_secs(SECS_PER_DAY + 12 * 3600))
        );
    }

    #[test]
    fn rejects_negative_and_calendar_units() {
        assert!(parse("-5s").is_err());
        assert!(parse("1mo").is_err());
        assert!(parse("1y").is_err());
        assert!(parse("soon").is_err());
    }
}
