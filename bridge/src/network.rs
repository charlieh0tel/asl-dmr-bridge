//! Per-network Homebrew session details: the RPTC config packet each
//! `[network] profile` sends.

use crate::config::Network;
use crate::config::RuntimeConfig;
use dmr_wire::homebrew::RptcConfig;
use dmr_wire::homebrew::rptc;

// BM validates specific RPTC fields (empirically determined):
//   software_id:  must match /YYYYMMDD_*/
//   package_id:   must start with "MMDVM"
//   slots:        '1' or '2', derived from [dmr] slot (single-slot daemon)
//   longitude:    must include sign prefix
//   rx_freq/tx_freq: must be non-zero (required by Frequency type at
//                    deserialization time)
// Description, location, url, power, color_code, height are unchecked.
const SOFTWARE_ID: &str = "20260412_asl-dmr-bridge";
const PACKAGE_ID: &str = "MMDVM_asl-dmr-bridge";
const DEFAULT_TX_POWER: &str = "01";
const DEFAULT_LOCATION: &str = "";
const DEFAULT_DESCRIPTION: &str = "asl-dmr-bridge";

/// Return `value` if non-empty, otherwise `default`.
fn or_default<'a>(value: &'a str, default: &'a str) -> &'a str {
    if value.is_empty() { default } else { value }
}

/// Build the RPTC config packet (tag + payload) for `config`'s
/// network profile.
pub(crate) fn config_packet(config: &RuntimeConfig) -> Vec<u8> {
    match config.network.profile {
        Network::Brandmeister => brandmeister_config_packet(config),
    }
}

fn brandmeister_config_packet(config: &RuntimeConfig) -> Vec<u8> {
    let r = &config.peer;
    rptc(&RptcConfig {
        repeater_id: r.dmr_id,
        callsign: &r.callsign,
        rx_freq: r.rx_freq,
        tx_freq: r.tx_freq,
        tx_power: or_default(&r.tx_power, DEFAULT_TX_POWER),
        color_code: r.color_code,
        latitude: r.latitude,
        longitude: r.longitude,
        height: r.height,
        location: or_default(&r.location, DEFAULT_LOCATION),
        description: or_default(&r.description, DEFAULT_DESCRIPTION),
        slot: config.dmr.slot,
        url: &r.url,
        software_id: SOFTWARE_ID,
        package_id: PACKAGE_ID,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use secrecy::SecretString;

    fn resolved(cfg: Config) -> RuntimeConfig {
        cfg.resolve(SecretString::from("test"), None)
    }

    fn full_config() -> RuntimeConfig {
        toml::from_str(
            r#"
            [peer]
            callsign = "N0CALL"
            dmr_id = 1234567
            src_id = 1234567
            rx_freq = 434000000
            tx_freq = 439000000
            tx_power = "25"
            color_code = 7
            latitude = 0.0
            longitude = 0.0
            height = 50
            location = "Anywhere"
            description = "Test bridge"
            url = "http://example.org"

            [usrp]
            local_host = "127.0.0.1"
            local_port = 34001
            remote_host = "127.0.0.1"
            remote_port = 34002

            [vocoder]
            backend = "ambeserver"

            [vocoder.ambeserver]
            host = "127.0.0.1"
            port = 2460

            [dmr]
            slot = 1
            talkgroup = 91
            call_type = "group"
            hang_time = "500ms"
            stream_timeout = "5s"

            [network]
            profile = "brandmeister"
            host = "test.master.brandmeister.network"
            port = 62031
            password = "test"
            keepalive_interval = "5s"
            keepalive_missed_limit = 3
            "#,
        )
        .map(resolved)
        .unwrap()
    }

    #[test]
    fn config_packet_full_layout() {
        // Locks the byte-exact RPTC field layout: any reorder, width
        // change, or per-field formatting drift will fail this test.
        // Each ASCII span below is a single field (callsign, rx_freq,
        // tx_freq, tx_power, color_code, lat, lon, height, location,
        // description, slots, url, software_id, package_id).
        let pkt = config_packet(&full_config());
        let mut expected: Vec<u8> = Vec::new();
        expected.extend_from_slice(b"RPTC");
        expected.extend_from_slice(&[0x00, 0x12, 0xD6, 0x87]); // dmr_id 1234567 BE
        expected.extend_from_slice(b"N0CALL  "); // callsign (8)
        expected.extend_from_slice(b"434000000"); // rx_freq (9)
        expected.extend_from_slice(b"439000000"); // tx_freq (9)
        expected.extend_from_slice(b"25"); // tx_power (2)
        expected.extend_from_slice(b"07"); // color_code (2)
        expected.extend_from_slice(b"+00.0000"); // latitude (8)
        expected.extend_from_slice(b"+000.0000"); // longitude (9)
        expected.extend_from_slice(b"050"); // height (3)
        expected.extend_from_slice(b"Anywhere            "); // location (20)
        expected.extend_from_slice(b"Test bridge        "); // description (19)
        expected.extend_from_slice(b"1"); // slots (1)
        let mut url = b"http://example.org".to_vec();
        url.resize(124, b' ');
        expected.extend_from_slice(&url); // url (124)
        let mut sw = b"20260412_asl-dmr-bridge".to_vec();
        sw.resize(40, b' ');
        expected.extend_from_slice(&sw); // software_id (40)
        let mut pkg = b"MMDVM_asl-dmr-bridge".to_vec();
        pkg.resize(40, b' ');
        expected.extend_from_slice(&pkg); // package_id (40)
        assert_eq!(
            pkt,
            expected,
            "RPTC byte layout drift: got {} expected {}",
            String::from_utf8_lossy(&pkt),
            String::from_utf8_lossy(&expected)
        );
    }
}
