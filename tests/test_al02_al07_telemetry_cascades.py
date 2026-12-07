"""Offline unit tests for AL-07 Causal Telemetry and AL-02 Crypto Liquidation Cascades."""

from __future__ import annotations

import json
import math
import unittest

from edge_finder.causal_telemetry_and_cascades import (
    AIRPORT_RUNWAY_GPS,
    ALLOWED_FAA_HOSTS,
    CausalTelemetryAsyncPoller,
    CertTransparencyLaunchWatcher,
    CftcSelfCertFilingWatcher,
    CryptoLiquidationCascadeEngine,
    FaaAtcsccGroundStopParser,
    ForcedLiquidationPrint,
    GoesIrradianceSample,
    NoaaGoesIrradiancePeakDetector,
    _default_hardened_https_fetch,
    build_default_telemetry_and_cascade_snapshot,
    parse_binance_force_order,
    parse_hyperliquid_liquidation_bands,
)


class TestAl07FaaAtcsccParser(unittest.TestCase):
    """Tests for AL-07(1) FAA ATCSCC Hub Ground-Stop XML Parser."""

    SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
    <AIRPORT_STATUS_INFORMATION>
      <Update_Time>2026-12-07T16:45:00Z</Update_Time>
      <Delay_type>
        <Name>Ground Stop Programs</Name>
        <Ground_Stop_List>
          <Program><ARPT>ATL</ARPT><Reason>thunderstorms</Reason><End_Time>7:00 pm EST</End_Time></Program>
          <Program><ARPT>EWR</ARPT><Reason>low ceilings</Reason><End_Time>6:30 pm EST</End_Time></Program>
        </Ground_Stop_List>
      </Delay_type>
      <Delay_type>
        <Name>Ground Delay Programs</Name>
        <Ground_Delay_List>
          <Ground_Delay><ARPT>ORD</ARPT><Reason>wind</Reason><Avg>1 hour and 15 minutes</Avg><Max>2 hours and 30 minutes</Max></Ground_Delay>
        </Ground_Delay_List>
      </Delay_type>
      <Delay_type>
        <Name>General Arrival/Departure Delay Info</Name>
        <Arrival_Departure_Delay_List>
          <Delay>
            <ARPT>JFK</ARPT>
            <Reason>volume</Reason>
            <Arrival_Departure Type="Arrival">
              <Min>30 minutes</Min>
              <Max>1 hour</Max>
              <Trend>Increasing</Trend>
            </Arrival_Departure>
          </Delay>
        </Arrival_Departure_Delay_List>
      </Delay_type>
      <Delay_type>
        <Name>Airport Closures</Name>
        <Airport_Closure_List>
          <Airport><ARPT>BOS</ARPT><Reason>blizzard</Reason><Reopen>Tomorrow 08:00</Reopen></Airport>
        </Airport_Closure_List>
      </Delay_type>
    </AIRPORT_STATUS_INFORMATION>
    """

    def test_duration_parsing(self) -> None:
        self.assertEqual(FaaAtcsccGroundStopParser.parse_duration_minutes("45 minutes"), 45.0)
        self.assertEqual(FaaAtcsccGroundStopParser.parse_duration_minutes("1 hour and 15 minutes"), 75.0)
        self.assertEqual(FaaAtcsccGroundStopParser.parse_duration_minutes("2 hours"), 120.0)
        self.assertEqual(FaaAtcsccGroundStopParser.parse_duration_minutes(""), 0.0)

    def test_parses_all_disruption_types_and_computes_tsa_drop(self) -> None:
        sig = FaaAtcsccGroundStopParser.parse_xml(self.SAMPLE_XML, baseline_tsa_passengers=2_500_000.0)
        self.assertEqual(sig.update_time, "2026-12-07T16:45:00Z")
        self.assertEqual(sig.total_disruptions, 5)
        self.assertEqual(sig.ground_stop_airports, ("ATL", "EWR"))
        self.assertEqual(sig.ground_delay_airports, ("ORD",))
        self.assertEqual(sig.closure_airports, ("BOS",))
        self.assertEqual(sig.lead_time_hours, 18.0)
        self.assertGreater(sig.hub_severity_score, 20.0)
        self.assertGreater(sig.predicted_passenger_drop_pct, 0.05)
        self.assertEqual(sig.adjusted_tsa_passengers, 2_500_000 - sig.predicted_passenger_drop_count)
        self.assertIn(sig.severity_tier, ("MODERATE", "HIGH", "EXTREME"))

    def test_quiet_nas_returns_zero_drop(self) -> None:
        quiet_xml = "<AIRPORT_STATUS_INFORMATION><Update_Time>2026-12-07T12:00:00Z</Update_Time></AIRPORT_STATUS_INFORMATION>"
        sig = FaaAtcsccGroundStopParser.parse_xml(quiet_xml, baseline_tsa_passengers=2_400_000.0)
        self.assertEqual(sig.total_disruptions, 0)
        self.assertEqual(sig.predicted_passenger_drop_pct, 0.0)
        self.assertEqual(sig.adjusted_tsa_passengers, 2_400_000)
        self.assertEqual(sig.severity_tier, "NONE")

    def test_rejects_xxe_and_invalid_baseline(self) -> None:
        xxe_xml = '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><AIRPORT_STATUS_INFORMATION/>'
        with self.assertRaises(ValueError):
            FaaAtcsccGroundStopParser.parse_xml(xxe_xml)
        for bad in (float("nan"), float("inf"), True, False, -100.0):
            with self.assertRaises(ValueError):
                FaaAtcsccGroundStopParser.parse_xml(self.SAMPLE_XML, baseline_tsa_passengers=bad)  # type: ignore[arg-type]


class TestAl07NoaaGoesIrradianceDetector(unittest.TestCase):
    """Tests for AL-07(2) NOAA GOES-East 5-Min Cloud-Shadow / Irradiance Peak Detector."""

    def test_all_five_kxhigh_runway_stations_registered(self) -> None:
        for icao in ("KMDW", "KNYC", "KMIA", "KAUS", "KLAX"):
            self.assertIn(icao, AIRPORT_RUNWAY_GPS)

    def test_detects_cloud_shadow_early_peak_stall(self) -> None:
        samples = [
            GoesIrradianceSample("2026-07-15T17:40:00Z", 1.0, 880.0, 845.0, 88.0),
            GoesIrradianceSample("2026-07-15T17:45:00Z", 1.4, 885.0, 840.0, 88.6),
            GoesIrradianceSample("2026-07-15T17:50:00Z", 10.5, 890.0, 420.0, 88.8),
            GoesIrradianceSample("2026-07-15T17:55:00Z", 16.2, 892.0, 290.0, 88.8),
        ]
        sig = NoaaGoesIrradiancePeakDetector.detect_early_peak_stall("KNYC", samples)
        self.assertTrue(sig.stall_detected)
        self.assertEqual(sig.station_icao, "KNYC")
        self.assertEqual(sig.lead_time_minutes, 25.0)
        self.assertGreater(sig.irradiance_drop_pct, 0.50)
        self.assertGreater(sig.clear_sky_deficit_wm2, 500.0)
        self.assertLess(sig.early_peak_prob_shift, 0.0)
        self.assertEqual(sig.recommended_kxhigh_bias, "FADE_UPPER_STRIKES_EARLY_PEAK")
        self.assertIsNotNone(sig.heating_slope_f_per_hr)

    def test_clear_sky_remains_intact(self) -> None:
        samples = [
            {"timestamp_iso": "2026-07-15T17:45:00Z", "cloud_optical_depth": 0.6, "clear_sky_irradiance_wm2": 900.0, "observed_irradiance_wm2": 875.0, "surface_temp_f": 91.0},
            {"timestamp_iso": "2026-07-15T17:50:00Z", "cloud_optical_depth": 0.8, "clear_sky_irradiance_wm2": 905.0, "observed_irradiance_wm2": 880.0, "surface_temp_f": 91.5},
            {"timestamp_iso": "2026-07-15T17:55:00Z", "cloud_optical_depth": 0.9, "clear_sky_irradiance_wm2": 910.0, "observed_irradiance_wm2": 882.0, "surface_temp_f": 92.1},
        ]
        sig = NoaaGoesIrradiancePeakDetector.detect_early_peak_stall("KAUS", samples)
        self.assertFalse(sig.stall_detected)
        self.assertEqual(sig.early_peak_prob_shift, 0.0)
        self.assertEqual(sig.recommended_kxhigh_bias, "CLEAR_HEATING_INTACT")

    def test_invalid_inputs_rejected(self) -> None:
        good = GoesIrradianceSample("2026-07-15T17:45:00Z", 1.0, 800.0, 750.0)
        with self.assertRaises(ValueError):
            NoaaGoesIrradiancePeakDetector.detect_early_peak_stall("KMDW", [good])
        with self.assertRaises(ValueError):
            NoaaGoesIrradiancePeakDetector.detect_early_peak_stall("ZZZZ", [good, good])
        for bad in (float("nan"), float("inf"), True, -1.0):
            bad_sample = {
                "timestamp_iso": "2026-07-15T17:50:00Z",
                "cloud_optical_depth": bad,
                "clear_sky_irradiance_wm2": 800.0,
                "observed_irradiance_wm2": 500.0,
            }
            with self.assertRaises(ValueError):
                NoaaGoesIrradiancePeakDetector.detect_early_peak_stall("KMIA", [good, bad_sample])


class TestAl07CertTransparencyAndRegistryWatcher(unittest.TestCase):
    """Tests for AL-07(3) crt.sh & Package Registry Launch Watcher."""

    def test_deduplicates_wildcards_noise_and_emits_imminent_launch(self) -> None:
        crt_entries = [
            {
                "id": 1001,
                "name_value": "*.openai.com\nopenai.com\nmail.openai.com\nvpn.openai.com",
                "issuer_name": "Let's Encrypt",
                "not_before": "2026-12-07T08:00:00",
                "not_after": "2027-03-07T08:00:00",
            },
            {
                "id": 1002,
                "name_value": "gpt5-launch-preview.openai.com\nknown-app.openai.com",
                "issuer_name": "Google Trust Services",
                "not_before": "2026-12-07T10:00:00",
                "not_after": "2027-03-07T10:00:00",
            },
            {
                "id": 1003,
                "name_value": "gpt5-launch-preview.openai.com",
                "issuer_name": "Google Trust Services",
                "not_before": "2026-12-07T11:00:00",
                "not_after": "2027-04-07T11:00:00",
            },
            {
                "id": 1004,
                "name_value": "claude-opus-beta.anthropic.com",
                "issuer_name": "DigiCert",
                "not_before": "2026-12-07T12:00:00",
                "not_after": "2027-03-07T12:00:00",
            },
        ]
        pkgs = [
            {
                "registry": "pypi",
                "package_name": "anthropic-agent-preview",
                "version": "1.5.0rc1",
                "upload_time": "2026-12-07T12:30:00Z",
            }
        ]
        sig = CertTransparencyLaunchWatcher.parse_crt_sh_and_packages(
            crt_entries,
            target_domains=("openai.com", "anthropic.com", "apple.com"),
            known_subdomains=("known-app.openai.com",),
            package_entries=pkgs,
        )
        self.assertEqual(sig.raw_cert_count, 4)
        self.assertEqual(sig.filtered_wildcard_count, 1)
        self.assertGreaterEqual(sig.filtered_noise_count, 4)
        self.assertEqual(sig.deduplicated_subdomain_count, 2)
        self.assertEqual(sig.alert_level, "IMMINENT_LAUNCH")
        self.assertGreaterEqual(sig.overall_readiness_score, 0.85)
        subdomains = {c.subdomain: c for c in sig.cert_candidates}
        self.assertEqual(subdomains["gpt5-launch-preview.openai.com"].cert_ids, (1002, 1003))
        self.assertIn("launch", subdomains["gpt5-launch-preview.openai.com"].matched_keywords)
        self.assertTrue(sig.package_candidates[0].is_prerelease)

    def test_invalid_domain_and_bool_cert_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CertTransparencyLaunchWatcher.parse_crt_sh_and_packages([], target_domains=("not a domain",))
        with self.assertRaises(ValueError):
            CertTransparencyLaunchWatcher.parse_crt_sh_and_packages(
                [{"id": True, "name_value": "beta.openai.com"}],
                target_domains=("openai.com",),
            )


class TestAl07CftcSelfCertWatcher(unittest.TestCase):
    """Tests for AL-07(4) CFTC Rule 40.2 Self-Certification Filing Watcher."""

    def test_rss_parsing_triggers_day_one_new_category_alert(self) -> None:
        rss = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
          <channel>
            <item>
              <title>KalshiEX LLC - Rule 40.2 Self-Certification: OpenAI GPT Release Date Contract</title>
              <guid>CFTC-402-101</guid>
              <pubDate>Mon, 07 Dec 2026 15:00:00 GMT</pubDate>
              <link>https://www.cftc.gov/filings/101</link>
            </item>
            <item>
              <title>KalshiEX LLC - Rule 40.2: Monthly CPI Inflation Range</title>
              <guid>CFTC-402-102</guid>
              <pubDate>Mon, 07 Dec 2026 14:00:00 GMT</pubDate>
            </item>
            <item>
              <title>CME Inc. - Rule 40.2: Micro Corn Futures Amendment</title>
              <guid>CFTC-402-103</guid>
              <pubDate>Mon, 07 Dec 2026 13:00:00 GMT</pubDate>
            </item>
          </channel>
        </rss>
        """
        report = CftcSelfCertFilingWatcher.parse_rss_xml(
            rss,
            known_categories=("ECONOMICS", "WEATHER"),
            known_filing_ids=("CFTC-402-102",),
        )
        self.assertEqual(report.total_filings_parsed, 3)
        self.assertEqual(report.kalshi_filings_count, 2)
        self.assertEqual(report.novel_kalshi_filings_count, 1)
        self.assertEqual(len(report.new_category_alerts), 1)
        self.assertEqual(report.new_category_alerts[0].category, "TECH_AI")
        self.assertEqual(report.alert_level, "DAY_ONE_NEW_CATEGORY")

    def test_html_table_parsing_identifies_kalshi_rule402(self) -> None:
        html = """
        <table>
          <tr><th>Filing ID</th><th>Organization</th><th>Rule</th><th>Product</th><th>Filing Date</th><th>Effective</th></tr>
          <tr>
            <td>26-0412</td>
            <td>KalshiEX LLC</td>
            <td>40.2(a)</td>
            <td><a href="/filings/26-0412">Arctic Sea Ice Minimum Extent Contract</a></td>
            <td>2026-12-07</td>
            <td>2026-12-08</td>
          </tr>
          <tr>
            <td>26-0413</td>
            <td>ICE Futures US</td>
            <td>40.2(a)</td>
            <td>Sugar No. 11 Weekly Option</td>
            <td>2026-12-07</td>
            <td>2026-12-08</td>
          </tr>
        </table>
        """
        report = CftcSelfCertFilingWatcher.parse_html_table(
            html, known_categories=("ECONOMICS", "WEATHER")
        )
        self.assertEqual(report.total_filings_parsed, 2)
        self.assertEqual(report.kalshi_filings_count, 1)
        self.assertEqual(report.alert_level, "DAY_ONE_NEW_CATEGORY")
        self.assertEqual(report.new_category_alerts[0].category, "CLIMATE")
        self.assertEqual(report.new_category_alerts[0].link, "/filings/26-0412")


class TestAl02CryptoLiquidationCascadeEngine(unittest.TestCase):
    """Tests for AL-02 Binance @forceOrder + Hyperliquid Liquidation Cascade Telemetry."""

    def test_parse_binance_force_order_raw_and_wrapped(self) -> None:
        raw_short_liq = {
            "e": "forceOrder",
            "E": 1_765_130_000_000,
            "o": {"s": "BTCUSDT", "S": "BUY", "q": "2.5", "ap": "95000.0", "T": 1_765_130_000_123},
        }
        p1 = parse_binance_force_order(raw_short_liq)
        self.assertEqual(p1.liquidated_side, "SHORT")
        self.assertEqual(p1.notional_usd, 237_500.0)

        wrapped_long_liq = {
            "stream": "!forceOrder@arr",
            "data": {
                "e": "forceOrder",
                "E": 1_765_130_001_000,
                "o": {"s": "BTCUSDT", "S": "SELL", "l": "1.0", "p": "94500.0", "T": 1_765_130_001_000},
            },
        }
        p2 = parse_binance_force_order(wrapped_long_liq)
        self.assertEqual(p2.liquidated_side, "LONG")
        self.assertEqual(p2.notional_usd, 94_500.0)

    def test_short_squeeze_triggers_up_signal_and_pull_quotes(self) -> None:
        engine = CryptoLiquidationCascadeEngine(symbol="BTCUSDT")
        base_ms = 1_765_130_000_000
        for dt_ms, qty in ((0, 8.0), (1_500, 9.5), (3_000, 7.5)):
            engine.ingest_force_order(
                {
                    "o": {
                        "s": "BTCUSDT",
                        "S": "BUY",
                        "q": str(qty),
                        "ap": "96000.0",
                        "T": base_ms + dt_ms,
                    }
                }
            )
        sig = engine.evaluate(spot_price=96_000.0, now_ms=base_ms + 4_000)
        self.assertEqual(sig.kxbtc15m_direction, "UP_SHORT_SQUEEZE")
        self.assertGreater(sig.kxbtc15m_prob_shift, 0.0)
        self.assertEqual(sig.short_liq_usd, 2_400_000.0)
        self.assertEqual(sig.long_liq_usd, 0.0)
        self.assertTrue(sig.pull_quotes)
        self.assertEqual(sig.maker_action, "PULL_QUOTES")
        self.assertEqual(sig.spread_multiplier, 4.0)

    def test_long_cascade_triggers_down_signal_and_prunes_stale_prints(self) -> None:
        engine = CryptoLiquidationCascadeEngine(symbol="BTCUSDT", window_sec=30.0)
        base_ms = 1_765_130_000_000
        # Stale short liquidation (will be pruned when evaluating at base_ms + 40_000)
        engine.ingest_force_order(
            {"o": {"s": "BTCUSDT", "S": "BUY", "q": "50.0", "ap": "96000.0", "T": base_ms}}
        )
        # Fresh long liquidations (forced SELLs -> bearish cascade)
        engine.ingest_force_order(
            {"o": {"s": "BTCUSDT", "S": "SELL", "q": "11.0", "ap": "95000.0", "T": base_ms + 38_000}}
        )
        sig = engine.evaluate(spot_price=95_000.0, now_ms=base_ms + 40_000)
        self.assertEqual(sig.event_count, 1)
        self.assertEqual(sig.short_liq_usd, 0.0)
        self.assertEqual(sig.long_liq_usd, 1_045_000.0)
        self.assertEqual(sig.kxbtc15m_direction, "DOWN_LONG_CASCADE")
        self.assertLess(sig.kxbtc15m_prob_shift, 0.0)
        self.assertFalse(sig.pull_quotes)
        self.assertEqual(sig.maker_action, "WIDEN_SPREAD")
        self.assertGreater(sig.spread_multiplier, 1.25)

    def test_preemptive_pull_quotes_from_nearby_hyperliquid_cluster(self) -> None:
        engine = CryptoLiquidationCascadeEngine(symbol="BTCUSDT")
        engine.update_hyperliquid_bands(
            {
                "bands": [
                    {"coin": "BTC", "price": 94_850.0, "notional_usd": 7_500_000.0, "side": "LONG"},
                    {"coin": "BTC", "price": 97_500.0, "notional_usd": 6_000_000.0, "side": "SHORT"},
                    {"coin": "ETH", "price": 3_400.0, "notional_usd": 9_000_000.0, "side": "LONG"},
                ]
            }
        )
        # Spot is ~15.8 bps above a $7.5M Hyperliquid LONG liquidation wall -> pre-emptive PULL_QUOTES
        sig = engine.evaluate(spot_price=95_000.0, now_ms=1_765_130_000_000)
        self.assertEqual(sig.kxbtc15m_direction, "NEUTRAL")
        self.assertIsNotNone(sig.nearest_long_band_bps)
        self.assertLess(sig.nearest_long_band_bps or 999.0, 20.0)
        self.assertTrue(sig.pull_quotes)
        self.assertEqual(sig.maker_action, "PULL_QUOTES")

    def test_invalid_inputs_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), True, False, -5.0):
            with self.assertRaises(ValueError):
                parse_binance_force_order(
                    {"o": {"s": "BTCUSDT", "S": "BUY", "q": bad, "ap": "95000.0", "T": 1_765_130_000_000}}
                )
            with self.assertRaises(ValueError):
                parse_hyperliquid_liquidation_bands(
                    [{"symbol": "BTC", "price": bad, "notional_usd": 1_000_000.0, "side": "LONG"}]
                )
        engine = CryptoLiquidationCascadeEngine()
        with self.assertRaises(ValueError):
            engine.evaluate(spot_price=float("nan"))
        with self.assertRaises(ValueError):
            engine.evaluate(spot_price=True)  # type: ignore[arg-type]

    def test_ignores_foreign_symbol_validates_direct_print_and_prunes_out_of_order(self) -> None:
        engine = CryptoLiquidationCascadeEngine(symbol="BTCUSDT", window_sec=30.0)
        base_ms = 1_765_130_000_000
        # Foreign symbol must be ignored
        engine.ingest_force_order(
            {"o": {"s": "ETHUSDT", "S": "BUY", "q": "100.0", "ap": "3500.0", "T": base_ms + 30_000}}
        )
        sig_empty = engine.evaluate(spot_price=95_000.0, now_ms=base_ms + 30_000)
        self.assertEqual(sig_empty.event_count, 0)
        self.assertEqual(sig_empty.total_liq_usd, 0.0)

        # Direct ForcedLiquidationPrint with NaN must be rejected
        with self.assertRaises(ValueError):
            engine.ingest_force_order(
                ForcedLiquidationPrint(
                    symbol="BTCUSDT",
                    timestamp_ms=base_ms + 30_000,
                    liquidated_side="LONG",
                    order_side="SELL",
                    price=float("nan"),
                    quantity=1.0,
                    notional_usd=95_000.0,
                )
            )

        # Out-of-order ingestion: newer print first, then stale print -> stale print pruned by full-deque filter
        engine.ingest_force_order(
            {"o": {"s": "BTCUSDT", "S": "SELL", "q": "2.0", "ap": "95000.0", "T": base_ms + 50_000}}
        )
        engine.ingest_force_order(
            {"o": {"s": "BTCUSDT", "S": "BUY", "q": "5.0", "ap": "96000.0", "T": base_ms}}
        )
        sig = engine.evaluate(spot_price=95_000.0, now_ms=base_ms + 50_000)
        self.assertEqual(sig.event_count, 1)
        self.assertEqual(sig.long_liq_usd, 190_000.0)
        self.assertEqual(sig.short_liq_usd, 0.0)


class TestAsyncPollersAndSnapshot(unittest.IsolatedAsyncioTestCase):
    """Tests for SSRF/TLS-hardened async pollers and default snapshot builder."""

    async def test_poller_with_mock_fetcher_all_feeds(self) -> None:
        responses = {
            "nasstatus.faa.gov": b"<AIRPORT_STATUS_INFORMATION><Update_Time>2026-12-07T18:00:00Z</Update_Time><Delay_type><Ground_Stop_List><Program><ARPT>ORD</ARPT><Reason>snow</Reason></Program></Ground_Stop_List></Delay_type></AIRPORT_STATUS_INFORMATION>",
            "crt.sh": json.dumps([{"id": 42, "name_value": "sora-launch.openai.com"}]).encode("utf-8"),
            "www.cftc.gov": b"<rss><channel><item><title>KalshiEX LLC - Rule 40.2: Crypto BTC ETF Flow</title><guid>F1</guid></item></channel></rss>",
            "api.hyperliquid.xyz": json.dumps([{"symbol": "BTC", "price": 94000.0, "notional_usd": 6000000.0, "side": "LONG"}]).encode("utf-8"),
        }

        async def mock_fetcher(url: str, allowed_hosts: frozenset[str], timeout_sec: float, body: bytes | None) -> bytes:
            for host, payload in responses.items():
                if host in url:
                    return payload
            raise AssertionError(f"Unexpected URL: {url}")

        poller = CausalTelemetryAsyncPoller(fetcher=mock_fetcher)
        faa = await poller.poll_faa_ground_stops()
        self.assertEqual(faa.ground_stop_airports, ("ORD",))

        crt = await poller.poll_crt_sh_domain("openai.com")
        self.assertEqual(crt.deduplicated_subdomain_count, 1)

        cftc = await poller.poll_cftc_filings(is_rss=True, known_categories=("WEATHER",))
        self.assertEqual(cftc.alert_level, "DAY_ONE_NEW_CATEGORY")

        bands = await poller.poll_hyperliquid_bands(symbol="BTC")
        self.assertEqual(len(bands), 1)
        self.assertEqual(bands[0].price, 94000.0)

    async def test_ssrf_and_host_pinning_blocked_before_network(self) -> None:
        for bad_url in (
            "http://nasstatus.faa.gov/api/airport-status-information",
            "https://127.0.0.1/api",
            "https://169.254.169.254/latest/meta-data/",
            "https://evil.example.com/api",
        ):
            with self.assertRaises(PermissionError):
                await _default_hardened_https_fetch(bad_url, ALLOWED_FAA_HOSTS)

    def test_build_default_telemetry_and_cascade_snapshot(self) -> None:
        snap = build_default_telemetry_and_cascade_snapshot()
        encoded = json.dumps(snap, allow_nan=False)
        self.assertTrue(len(encoded) > 200)
        self.assertTrue(snap["keyless"])
        self.assertGreater(snap["al07_faa_atcscc_tsa_drop"]["hub_severity_score"], 0.0)
        self.assertTrue(snap["al07_noaa_goes_irradiance_stall"]["stall_detected"])
        self.assertEqual(snap["al07_crt_sh_launch_readiness"]["alert_level"], "IMMINENT_LAUNCH")
        self.assertEqual(snap["al07_cftc_rule402_day1_alerts"]["alert_level"], "DAY_ONE_NEW_CATEGORY")
        self.assertEqual(snap["al02_crypto_liquidation_cascade"]["kxbtc15m_direction"], "UP_SHORT_SQUEEZE")
        self.assertTrue(snap["al02_crypto_liquidation_cascade"]["pull_quotes"])
        self.assertTrue(math.isfinite(snap["al02_crypto_liquidation_cascade"]["toxicity_score"]))


if __name__ == "__main__":
    unittest.main()
