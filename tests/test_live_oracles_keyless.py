# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // KEYLESS PUBLIC ORACLES & PARSERS SUITE    ·░▒▓ ║
# ║ ──── OR-01 (TSA/RT/XTracker) · OR-02 (Torvik) · OR-04 (P1-16..24)   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Offline Unit, Security & E2E Integration Tests for Keyless Public Upstream Parsers
and `LiveOraclePoller` methods (`edge_finder/live_oracles.py`).

Covers:
  1. Pure HTML/JSON/text parsers (valid + malformed/empty/non-finite/bool inputs):
     - `OR-01`: `parse_tsa_passenger_html`, `parse_rotten_tomatoes_html`, `parse_xtracker_payload`
     - `OR-02`: `parse_barttorvik_ratings_payload`
     - `OR-04`: `parse_faa_tfr_list`, `parse_cameron_county_closures_html`, `parse_nhc_recon_vdm`,
       `parse_nhc_hdob_packet`, `parse_eia_crude_v2_payload`, `parse_eia_wpsr_text`,
       `parse_aaa_gas_html`, `parse_gasbuddy_payload`, `parse_mnd_or_pmms_rates`,
       `parse_cdc_measles_socrata_or_html`, `parse_espn_pga_scoreboard_payload`,
       `parse_kworb_charts_html`
  2. SSRF, DNS-rebinding, TLS, `follow_redirects=False` (3xx refusal), `4 MiB` byte cap,
     non-finite/`bool` parameter rejection, `sanitize_json_payload`, and `clamp_zero_lookahead`.
  3. `httpx.MockTransport` E2E dispatch through `UnifiedEventBus` -> `Pod1CounterSlateStrategy`,
     `Pod2NcaabPortalMakerStrategy`, and `Pod6AltDataAndCliffMaker` -> `RiskGuardian` -> `SimulatedBroker`.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import httpx

from edge_finder.bus import UnifiedEventBus
from edge_finder.live_oracles import (
    AAA_GAS_PRICES_URL,
    BARTTORVIK_TEAM_RESULTS_URL,
    CAMERON_COUNTY_SPACEX_URL,
    CDC_MEASLES_CASES_URL,
    EIA_V2_PETROLEUM_SUM_URL,
    ESPN_PGA_SCOREBOARD_URL,
    FAA_TFR_LIST_URL,
    GASBUDDY_AVG_URL,
    KWORB_CHARTS_URL,
    LiveOraclePoller,
    MND_MORTGAGE_RATES_URL,
    NHC_RECON_ARCHIVE_INDEX_URL,
    ROTTEN_TOMATOES_BASE_URL,
    TSA_PASSENGER_VOLUMES_URL,
    XTRACKER_DEFAULT_URL_TEMPLATE,
    parse_aaa_gas_html,
    parse_barttorvik_ratings_payload,
    parse_cameron_county_closures_html,
    parse_cdc_measles_socrata_or_html,
    parse_eia_crude_v2_payload,
    parse_eia_wpsr_text,
    parse_espn_pga_scoreboard_payload,
    parse_faa_tfr_list,
    parse_gasbuddy_payload,
    parse_kworb_charts_html,
    parse_mnd_or_pmms_rates,
    parse_nhc_hdob_packet,
    parse_nhc_recon_vdm,
    parse_rotten_tomatoes_html,
    parse_tsa_passenger_html,
    parse_xtracker_payload,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.models import L2SnapshotEvent, MarketInstrument, Venue
from edge_finder.orderbook import EventSlateState, SingleMarketState
from edge_finder.pod_runners import (
    Pod1CounterSlateStrategy,
    Pod2NcaabPortalMakerStrategy,
    Pod6AltDataAndCliffMaker,
)
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.storage import LedgerStore, PortfolioLedger


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES (100% OFFLINE)
# ══════════════════════════════════════════════════════════════════════════════

_TSA_HTML_FIXTURE = """
<html><body>
<table class="views-table">
  <thead><tr><th>Date</th><th>Numbers</th><th>2025 Travel Numbers</th></tr></thead>
  <tbody>
    <tr><td>11/27/2026</td><td>2,410,500</td><td>2,300,100</td></tr>
    <tr><td>11/28/2026</td><td>2,895,412</td><td>2,701,200</td></tr>
    <tr><td>bad-date</td><td>not-a-num</td><td>-</td></tr>
  </tbody>
</table>
</body></html>
"""

_RT_HTML_FIXTURE = """
<html>
<head>
  <title>Test Odyssey | Rotten Tomatoes</title>
  <script id="score-details-json" type="application/json">
    {"scoreboard":{"tomatometer":{"score":88,"reviewCount":50,"likedCount":44,"notLikedCount":6}}}
  </script>
</head>
<body><h1 slot="title">Test Odyssey</h1></body>
</html>
"""

_RT_FALLBACK_HTML = """
<html><body>
  <h1>Fallback Film</h1>
  <score-board tomatometerscore="72"></score-board>
  <rt-link slot="criticsReviews">25 Reviews</rt-link>
</body></html>
"""

_BARTTORVIK_ARRAY_FIXTURE = [
    [1, "Duke", "ACC", "6-0", 124.5, 1, 91.2, 3, 0.962],
    [14, "Michigan St.", "B10", "5-1", 114.0, 18, 96.5, 15, 0.875],
]

_FAA_TFR_FIXTURE = [
    {
        "notam_id": "FDC 6/1234",
        "type": "SPACE OPERATIONS",
        "state": "TX",
        "facility": "ZHU",
        "description": "14 CFR 91.143 Space Operations Boca Chica / Starbase Starship Launch",
        "mod_date": "2026-11-28",
    },
    {
        "notam_id": "FDC 6/9999",
        "type": "VIP",
        "state": "FL",
        "facility": "ZMA",
        "description": "VIP movement Palm Beach",
        "mod_date": "2026-11-28",
    },
]

_CAMERON_ACTIVE_HTML = """
<html><body>
<table>
  <tr><th>Notice</th><th>Primary Date</th><th>Status</th></tr>
  <tr><td>Highway 4 &amp; Boca Chica Beach Road Closure - SpaceX Launch</td><td>11/29/2026</td><td>Scheduled Closure</td></tr>
</table>
</body></html>
"""

_CAMERON_NONE_HTML = """
<html><body><p>There are no upcoming road closures scheduled for Highway 4 or Boca Chica Beach.</p></body></html>
"""

_NHC_VDM_FIXTURE = """
URNT12 KNHC 091423
VORTEX DATA MESSAGE AL142024
A. 09/14:04:00Z
B. 24 deg 52 min N  084 deg 31 min W
C. 700 mb 2742 m
D. 98 kt
E. 235 deg 14 nm
F. 325 deg 118 kt
G. 235 deg 016 nm
H. 956 mb
MAX FL WIND 120 KT NW QUAD 14:01Z
REMARKS: SFMR PEAK 104 KT IN NE EYEWALL
"""

_NHC_HDOB_FIXTURE = """
URNT15 KNHC 091400
NOAA2 1414A MILTON HDOB 28 20241009
140100 2450N 08430W 7000 2745 9582 +120 +090 245112 118 /// 002 00
140130 2451N 08431W 7000 2744 9574 +122 +092 250116 122 103 004 00
140200 2452N 08432W 7000 2743 //// +124 /// ////// /// /// /// 03
"""

_EIA_V2_FIXTURE = {
    "response": {
        "data": [
            {"period": "2026-11-21", "value": "431200", "units": "MBBL"},
            {"period": "2026-11-14", "value": "428000", "units": "MBBL"},
        ]
    }
}

_EIA_WPSR_FIXTURE = (
    "U.S. commercial crude oil inventories (excluding those in the Strategic Petroleum Reserve) "
    "increased by 3.2 million barrels from the previous week. At 431.2 million barrels, "
    "U.S. crude oil inventories are about 4% below the five year average."
)

_AAA_HTML_FIXTURE = """
<html><body>
  <div class="price-text">Today's AAA National Average</div>
  <p class="numb">$3.144</p>
</body></html>
"""

_GASBUDDY_HTML_FIXTURE = """
<html><body><span>U.S. Average Today</span><strong>$3.185</strong></body></html>
"""

_MND_HTML_FIXTURE = """
<html><body><div>30 Yr. Fixed</div><div class="rate">6.58%</div></body></html>
"""

_PMMS_CSV_FIXTURE = "date,pmms30\n11/12/2026,6.44\n11/19/2026,6.48\n11/26/2026,6.52\n"

_CDC_SOCRATA_FIXTURE = [
    {"state": "TX", "cases": 24},
    {"state": "NM", "cases": -2},
    {"state": "KS", "cases": 5},
]

_ESPN_PGA_FIXTURE = {
    "events": [
        {
            "name": "Pebble Beach Pro-Am",
            "cutLine": 1.0,
            "competitions": [
                {
                    "competitors": [
                        {
                            "athlete": {"displayName": "Scottie Scheffler"},
                            "score": "-6",
                            "order": 1,
                            "status": {"thru": 18, "period": 2},
                        },
                        {
                            "athlete": {"displayName": "AM Clubhouse Finisher"},
                            "score": "+2",
                            "order": 68,
                            "status": {"thru": 18, "period": 2},
                            "gusty_wave": False,
                        },
                        {
                            "athlete": {"displayName": "PM Wind Golfer"},
                            "score": "E",
                            "order": 40,
                            "status": {"thru": 4, "period": 2},
                            "gusty_wave": True,
                        },
                        {
                            "athlete": {"displayName": "Withdrawn Player"},
                            "score": "WD",
                            "order": 99,
                            "status": {"thru": 9, "period": 1},
                        },
                    ]
                }
            ],
        }
    ]
}

_KWORB_HTML_FIXTURE = """
<html><body>
<table>
  <tr><th>Pos</th><th>Artist and Title</th><th>Paid</th><th>Free</th><th>Radio</th><th>Sales</th><th>Points</th></tr>
  <tr><td>1</td><td>Artist One - Hit Alpha</td><td>22,500,000</td><td>9,000,000</td><td>48.0</td><td>8,500</td><td>450</td></tr>
  <tr><td>2</td><td>Artist Two - Challenger Beta</td><td>24,000,000</td><td>11,000,000</td><td>12.0</td><td>3,000</td><td>390</td></tr>
</table>
</body></html>
"""


class KeylessParsersUnitTests(unittest.TestCase):
    """Tier 1 unit tests for all 16 pure HTML/JSON/text parsers (valid & malformed)."""

    def test_or01_tsa_rt_xtracker_parsers(self) -> None:
        tsa_rows = parse_tsa_passenger_html(_TSA_HTML_FIXTURE)
        self.assertEqual(len(tsa_rows), 2)
        self.assertEqual(tsa_rows[0]["date"], "2026-11-28")
        self.assertEqual(tsa_rows[0]["passengers"], 2_895_412)
        self.assertEqual(tsa_rows[0]["prior_year_passengers"], 2_701_200)
        # 2-column table works with prior_year_passengers=None
        tsa_2col = parse_tsa_passenger_html("<table><tr><td>12/01/2026</td><td>2,450,000</td></tr></table>")
        self.assertEqual(len(tsa_2col), 1)
        self.assertEqual(tsa_2col[0]["passengers"], 2_450_000)
        self.assertIsNone(tsa_2col[0]["prior_year_passengers"])
        # Negative / zero / invalid col-1 MUST NOT promote col-2 prior-year count
        self.assertEqual(
            parse_tsa_passenger_html(
                "<table><tr><td>12/01/2026</td><td>-2,500,000</td><td>2,400,000</td></tr>"
                "<tr><td>12/02/2026</td><td>0</td><td>2,410,000</td></tr>"
                "<tr><td>12/03/2026</td><td>-</td><td>2,420,000</td></tr></table>"
            ),
            [],
        )
        self.assertEqual(parse_tsa_passenger_html(""), [])
        self.assertEqual(parse_tsa_passenger_html("<html><body>no table</body></html>"), [])

        rt = parse_rotten_tomatoes_html(_RT_HTML_FIXTURE)
        self.assertEqual(rt["movie_title"], "Test Odyssey")
        self.assertEqual(rt["tomatometer_pct"], 88)
        self.assertEqual(rt["current_total"], 50)
        self.assertEqual(rt["current_fresh"], 44)

        rt_fb = parse_rotten_tomatoes_html(_RT_FALLBACK_HTML)
        self.assertEqual(rt_fb["tomatometer_pct"], 72)
        self.assertEqual(rt_fb["current_total"], 25)
        self.assertEqual(rt_fb["current_fresh"], 18)
        with self.assertRaises(ValueError):
            parse_rotten_tomatoes_html("<html><body>empty page</body></html>")

        xt = parse_xtracker_payload(
            {
                "data": {
                    "handle": "@elonmusk",
                    "postCount": 145,
                    "window_hours_remaining": 8.5,
                    "updatedAt": "2026-11-28T15:00:00Z",
                }
            }
        )
        self.assertEqual(xt["handle"], "elonmusk")
        self.assertEqual(xt["current_count"], 145)
        self.assertAlmostEqual(xt["window_hours_remaining"], 8.5, places=4)
        self.assertIsNotNone(xt["observed_ts_ms"])
        for bad_xt in (
            {"current_count": True},
            {"current_count": -3},
            {"current_count": 10, "window_hours_remaining": float("nan")},
            "not-json",
        ):
            with self.assertRaises(Exception):
                parse_xtracker_payload(bad_xt)

    def test_or02_barttorvik_parser_array_and_dict(self) -> None:
        parsed_arr = parse_barttorvik_ratings_payload(_BARTTORVIK_ARRAY_FIXTURE, "Duke", "Michigan St.")
        self.assertAlmostEqual(parsed_arr["team_a_torvik_em"], 33.3, places=2)
        self.assertAlmostEqual(parsed_arr["team_b_adj_oe"], 114.0, places=2)
        self.assertAlmostEqual(parsed_arr["team_b_adj_de"], 96.5, places=2)

        parsed_dict = parse_barttorvik_ratings_payload(
            {
                "teams": [
                    {"team": "Villanova", "adjoe": 116.2, "adjde": 98.0},
                    {"team": "Michigan", "adjoe": 112.0, "adjde": 99.5},
                ]
            },
            "Villanova",
            "Michigan",
        )
        self.assertAlmostEqual(parsed_dict["team_a_torvik_em"], 18.2, places=2)
        with self.assertRaises(ValueError):
            parse_barttorvik_ratings_payload(_BARTTORVIK_ARRAY_FIXTURE, "Duke", "Unknown State")
        with self.assertRaises(ValueError):
            parse_barttorvik_ratings_payload([["Duke", float("nan"), 90.0]], "Duke", "Duke")

    def test_or04_spacex_nhc_eia_gas_pmms_cdc_pga_kworb_parsers(self) -> None:
        # P1-24 FAA TFR & Cameron County
        tfrs = parse_faa_tfr_list(_FAA_TFR_FIXTURE)
        self.assertEqual(len(tfrs), 2)
        self.assertTrue(tfrs[0]["is_91_143_space_ops"])
        self.assertTrue(tfrs[0]["is_boca_chica"])
        self.assertFalse(tfrs[1]["is_91_143_space_ops"])
        self.assertEqual(parse_faa_tfr_list("bad-json"), [])

        cam_active = parse_cameron_county_closures_html(_CAMERON_ACTIVE_HTML)
        self.assertTrue(cam_active["cameron_county_closure_posted"])
        self.assertEqual(cam_active["closures_count"], 1)
        cam_none = parse_cameron_county_closures_html(_CAMERON_NONE_HTML)
        self.assertFalse(cam_none["cameron_county_closure_posted"])

        # P1-21 NHC VDM + HDOB (`///` missing slots)
        vdm = parse_nhc_recon_vdm(_NHC_VDM_FIXTURE)
        self.assertEqual(vdm["packet_type"], "VDM")
        self.assertEqual(vdm["flight_level_mb"], 700)
        self.assertEqual(vdm["peak_fl_wind_kt"], 120.0)
        self.assertEqual(vdm["sfmr_surface_wind_kt"], 104.0)
        self.assertEqual(vdm["pressure_mb"], 956.0)
        with self.assertRaises(ValueError):
            parse_nhc_recon_vdm("Random weather bulletin without vortex header")

        hdob = parse_nhc_hdob_packet(_NHC_HDOB_FIXTURE)
        self.assertEqual(hdob["packet_type"], "HDOB")
        self.assertEqual(hdob["valid_lines_count"], 3)
        self.assertEqual(hdob["missing_sfmr_count"], 2)
        self.assertEqual(hdob["peak_fl_wind_kt"], 122.0)
        self.assertEqual(hdob["sfmr_surface_wind_kt"], 103.0)
        self.assertAlmostEqual(hdob["pressure_mb"], 957.4, places=1)
        with self.assertRaises(ValueError):
            parse_nhc_hdob_packet("not an hdob packet")

        # P1-22 EIA v2 & WPSR
        eia_v2 = parse_eia_crude_v2_payload(_EIA_V2_FIXTURE)
        self.assertAlmostEqual(eia_v2["prior_eia_stocks_mbbl"], 431.2, places=2)
        self.assertAlmostEqual(eia_v2["weekly_change_mbbl"], 3.2, places=2)
        eia_txt = parse_eia_wpsr_text(_EIA_WPSR_FIXTURE)
        self.assertAlmostEqual(eia_txt["prior_eia_stocks_mbbl"], 431.2, places=2)
        self.assertAlmostEqual(eia_txt["weekly_change_mbbl"], 3.2, places=2)
        with self.assertRaises(ValueError):
            parse_eia_crude_v2_payload({"response": {"data": [{"period": "2026-11-21", "value": float("nan")}]}})
        with self.assertRaises(ValueError):
            parse_eia_wpsr_text("no crude figures here")

        # P1-19 AAA & GasBuddy
        aaa = parse_aaa_gas_html(_AAA_HTML_FIXTURE)
        self.assertAlmostEqual(aaa["today_aaa_usd"], 3.144, places=3)
        gb_html = parse_gasbuddy_payload(_GASBUDDY_HTML_FIXTURE)
        self.assertAlmostEqual(gb_html["gasbuddy_2200_et_usd"], 3.185, places=3)
        gb_json = parse_gasbuddy_payload({"nationalAverage": 3.17})
        self.assertAlmostEqual(gb_json["gasbuddy_2200_et_usd"], 3.17, places=3)
        with self.assertRaises(ValueError):
            parse_aaa_gas_html("<html><body>no prices</body></html>")
        with self.assertRaises(ValueError):
            parse_gasbuddy_payload({"nationalAverage": True})

        # P1-18 MND / PMMS
        mnd = parse_mnd_or_pmms_rates(_MND_HTML_FIXTURE)
        self.assertAlmostEqual(mnd["mnd_wednesday_rate_pct"], 6.58, places=2)
        pmms = parse_mnd_or_pmms_rates(_PMMS_CSV_FIXTURE)
        self.assertAlmostEqual(pmms["mnd_wednesday_rate_pct"], 6.52, places=2)
        with self.assertRaises(ValueError):
            parse_mnd_or_pmms_rates("<html>no rate</html>")

        # P1-23 CDC Measles
        cdc = parse_cdc_measles_socrata_or_html(_CDC_SOCRATA_FIXTURE)
        self.assertEqual(cdc["state_incremental_deltas"], {"TX": 24, "NM": -2, "KS": 5})
        self.assertEqual(cdc["total_delta_cases"], 27)
        with self.assertRaises(ValueError):
            parse_cdc_measles_socrata_or_html([{"state": "TX", "cases": True}])

        # P1-16 ESPN PGA
        pga = parse_espn_pga_scoreboard_payload(_ESPN_PGA_FIXTURE)
        self.assertEqual(len(pga["players"]), 3)  # WD skipped
        self.assertAlmostEqual(pga["projected_cut_to_par"], 1.0, places=2)
        am = next(p for p in pga["players"] if "Clubhouse" in p["player_name"])
        self.assertEqual(am["current_score_to_par"], 2.0)
        self.assertEqual(am["holes_remaining_to_36"], 0)

        # P1-20 Kworb
        kw = parse_kworb_charts_html(_KWORB_HTML_FIXTURE)
        self.assertEqual(len(kw), 2)
        self.assertEqual(kw[0]["title"], "Hit Alpha")
        self.assertEqual(kw[0]["paid_streams"], 22_500_000.0)
        self.assertEqual(parse_kworb_charts_html("<html></html>"), [])


class KeylessOraclesSecurityAndE2eTests(unittest.IsolatedAsyncioTestCase):
    """Tier 2-4 tests: SSRF/redirect/4MiB/lookahead guards & E2E Pod1/Pod2/Pod6 execution."""

    async def test_ssrf_redirect_4mib_nonfinite_and_zero_lookahead_guards(self) -> None:
        bus = UnifiedEventBus()

        # 1. SSRF & non-HTTPS URLs rejected even with injected client OR with http_client=None
        def _ok_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=_TSA_HTML_FIXTURE)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as client:
            poller_inj = LiveOraclePoller(bus, http_client=client)
            for bad_url in (
                "http://www.tsa.gov/travel/passenger-volumes",
                "https://169.254.169.254/latest/meta-data/",
                "https://10.0.0.1/admin",
                "https://metadata.google.internal/computeMetadata/v1/",
                "https://127.0.0.1/local",
            ):
                with self.assertRaises(PermissionError):
                    await poller_inj.poll_tsa_passengers_once("KXTSA", url=bad_url)

            # Loopback override allowed explicitly for localhost testing
            evs_local = await poller_inj.poll_tsa_passengers_once(
                "KXTSA",
                url="http://127.0.0.1:8999/tsa",
                now_ms=1_764_400_000_000,
                allow_loopback_override=True,
            )
            self.assertEqual(len(evs_local), 1)

            # Non-finite & bool kwargs rejected
            with self.assertRaises(ValueError):
                await poller_inj.poll_tsa_passengers_once(
                    "KXTSA", baseline_remaining=float("nan")
                )
            with self.assertRaises(ValueError):
                await poller_inj.poll_tsa_passengers_once(
                    "KXTSA", baseline_remaining=True  # type: ignore[arg-type]
                )

        # 2. DNS rebinding check with http_client=None (`resolve_dns=True`)
        poller_live = LiveOraclePoller(bus, http_client=None)
        with patch(
            "socket.getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))],
        ):
            with self.assertRaises(PermissionError):
                await poller_live.poll_tsa_passengers_once("KXTSA")

        # 3. Redirect 302 refused (`follow_redirects=False` + explicit 3xx block)
        def _redirect_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"Location": "https://169.254.169.254/latest"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_redirect_handler)) as redir_client:
            poller_redir = LiveOraclePoller(bus, http_client=redir_client)
            with self.assertRaises(PermissionError):
                await poller_redir.poll_tsa_passengers_once("KXTSA")

        # 4. > 4 MiB response cap enforced
        oversized = b"<html>" + (b"A" * 4_200_000) + b"</html>"

        def _huge_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=oversized)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_huge_handler)) as huge_client:
            poller_huge = LiveOraclePoller(bus, http_client=huge_client)
            with self.assertRaises(ValueError):
                await poller_huge.poll_tsa_passengers_once("KXTSA")

        # 5. Zero-lookahead clamp: future upstream observed_ts_ms clamps published_ts_ms >= observed_ts_ms
        now_ms = 1_764_400_000_000
        future_ms = now_ms + 120_000

        def _xtracker_future(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"handle": "elonmusk", "current_count": 50, "observed_ts_ms": future_ms},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_xtracker_future)) as xt_client:
            poller_xt = LiveOraclePoller(bus, http_client=xt_client)
            evs_xt = await poller_xt.poll_xtracker_once("KXPOSTS", "elonmusk", now_ms=now_ms)
            self.assertEqual(len(evs_xt), 1)
            self.assertEqual(evs_xt[0].observed_ts_ms, future_ms)
            self.assertGreaterEqual(evs_xt[0].published_ts_ms, evs_xt[0].observed_ts_ms)
            json.dumps(evs_xt[0].payload, allow_nan=False)

    async def test_e2e_mock_transport_or01_pod1_and_or02_pod2_to_simulated_broker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pod12.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=5_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                guardian = RiskGuardian(sim, bus, portfolio, limits=RiskLimits.for_bankroll(5_000.0))
                guardian.attach_to_bus()

                pod1 = Pod1CounterSlateStrategy(guardian, portfolio, base_clip_contracts=10)
                pod2 = Pod2NcaabPortalMakerStrategy(guardian, portfolio, quote_contracts=12)
                bus.subscribe_universal(pod1.on_event)
                bus.subscribe_universal(pod2.on_event)

                # Pod1 Slate 1: XTracker counter (`current_count=145` makes [100,120] dead NO)
                xt_slate = EventSlateState("KXPOST-ELON", "Elon Posts", category="OTHER", mutually_exclusive=True)
                xt_slate.add_leg(
                    MarketInstrument("ELON-100-120", "KXELON-100", "100-120", category="OTHER", slate_id="KXPOST-ELON", strike_floor=100.0, strike_cap=120.0)
                )
                xt_slate.add_leg(
                    MarketInstrument("ELON-150-180", "KXELON-150", "150-180", category="OTHER", slate_id="KXPOST-ELON", strike_floor=150.0, strike_cap=180.0)
                )
                bus.register_slate(xt_slate)

                # Pod1 Slate 2: TSA checkpoint volumes (`current_count=2,895,412` makes [2.0M,2.5M] dead NO)
                tsa_slate = EventSlateState("KXTSA-SLATE", "TSA Weekly", category="MACRO", mutually_exclusive=True)
                tsa_slate.add_leg(
                    MarketInstrument("TSA-LO", "KXTSA-LO", "2.0-2.5M", category="MACRO", slate_id="KXTSA-SLATE", strike_floor=2_000_000.0, strike_cap=2_500_000.0)
                )
                tsa_slate.add_leg(
                    MarketInstrument("TSA-HI", "KXTSA-HI", "2.8-3.0M", category="MACRO", slate_id="KXTSA-SLATE", strike_floor=2_800_000.0, strike_cap=3_000_000.0)
                )
                bus.register_slate(tsa_slate)

                # Pod1 Slate 3: Rotten Tomatoes dilution (`44/50 = 88%` now, 100 wide reviews Beta(6.5,5.5) -> K=80 fades YES!)
                rt_slate = EventSlateState("KXRT-ODYSSEY", "RT Odyssey", category="OTHER", mutually_exclusive=True)
                rt_slate.add_leg(
                    MarketInstrument("RT-80", "KXRT-T80", "> 80%", category="OTHER", slate_id="KXRT-ODYSSEY", strike_floor=80.0)
                )
                bus.register_slate(rt_slate)

                # Pod2 Market: NCAAB Duke vs Michigan St.
                ncaab_mkt = SingleMarketState(
                    MarketInstrument("NCAAB-DUKE-MSU", "KXNCAAMBGAME-DUKE", "Duke vs Michigan St.", category="NCAAB")
                )
                bus.register_market(ncaab_mkt)

                t0_ms = 1_764_400_000_000
                for idx, (pid, bid, ask) in enumerate(
                    (
                        ("ELON-100-120", 14.0, 16.0),
                        ("ELON-150-180", 25.0, 30.0),
                        ("TSA-LO", 12.0, 15.0),
                        ("TSA-HI", 30.0, 35.0),
                        ("RT-80", 40.0, 44.0),
                        ("NCAAB-DUKE-MSU", 55.0, 58.0),
                    )
                ):
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id=pid,
                            venue=Venue.KALSHI,
                            yes_bids=((bid, 40.0),),
                            yes_asks=((ask, 40.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=(t0_ms + idx) * 1_000_000,
                            seq=1,
                        )
                    )

                def _router(request: httpx.Request) -> httpx.Response:
                    u = str(request.url)
                    if u == TSA_PASSENGER_VOLUMES_URL:
                        return httpx.Response(200, text=_TSA_HTML_FIXTURE)
                    if u.startswith(ROTTEN_TOMATOES_BASE_URL):
                        return httpx.Response(200, text=_RT_HTML_FIXTURE)
                    if "xtracker.polymarket.com" in u:
                        return httpx.Response(
                            200,
                            json={"handle": "elonmusk", "current_count": 145, "window_hours_remaining": 10.0},
                        )
                    if "barttorvik.com" in u:
                        return httpx.Response(200, json=_BARTTORVIK_ARRAY_FIXTURE)
                    return httpx.Response(404)

                async with httpx.AsyncClient(transport=httpx.MockTransport(_router)) as client:
                    poller = LiveOraclePoller(bus, http_client=client)
                    await poller.poll_xtracker_once(
                        "KXPOST-ELON", "elonmusk", baseline_remaining=12.0, now_ms=t0_ms + 1_000
                    )
                    await poller.poll_tsa_passengers_once(
                        "KXTSA-SLATE", baseline_remaining=0.0, hours_remaining=0.0, now_ms=t0_ms + 2_000
                    )
                    await poller.poll_rotten_tomatoes_once(
                        "KXRT-ODYSSEY", "test_odyssey", expected_remaining_reviews=120, now_ms=t0_ms + 3_000
                    )
                    await poller.poll_barttorvik_ratings_once(
                        "NCAAB-DUKE-MSU", "Duke", "Michigan St.", days_since_tipoff=10, now_ms=t0_ms + 4_000
                    )

                self.assertEqual(pod1.dead_no_sweeps, 2)
                self.assertEqual(pod1.rt_dilution_trades, 1)
                self.assertGreaterEqual(pod2.maker_quotes_posted, 1)
                self.assertGreaterEqual(len(portfolio.orders), 4)
            finally:
                store.close()

    async def test_e2e_mock_transport_or04_p1_16_to_24_into_pod6_and_simulated_broker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pod6_or04.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=5_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus, portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                guardian = RiskGuardian(
                    sim,
                    bus,
                    portfolio,
                    limits=RiskLimits.for_bankroll(5_000.0, max_single_market_frac=0.10),
                )
                guardian.attach_to_bus()

                pod6 = Pod6AltDataAndCliffMaker(
                    broker=guardian,
                    portfolio=portfolio,
                    max_clip_contracts=20,
                    min_maker_edge_cents=2.0,
                )
                bus.subscribe_universal(pod6.on_event)

                markets = [
                    ("KXSPACEX-STARSHIP", "MACRO", 40.0, 44.0),  # Closed gates <72h -> FADE BUY NO
                    ("KXHURCAT-AL14", "WEATHER", 25.0, 29.0),   # SFMR 104kt -> Cat3 high prob -> BUY YES
                    ("KXEIACRUDEW-430", "MACRO", 42.0, 46.0),   # 431.2 + API +3.0 > 430 -> BUY YES
                    ("KXAAAGAS-315", "MACRO", 30.0, 34.0),      # AAA 3.144 + GB 3.185 -> >3.15 -> BUY YES
                    ("KXMORTGAGE-645", "MACRO", 40.0, 44.0),    # MND 6.58% > 6.45% -> BUY YES
                    ("KXMEASLES-450", "MACRO", 35.0, 39.0),     # 438 + 27 = 465 > 450 -> BUY YES
                    ("KXPGA-CUT-AM", "SPORTS", 26.0, 30.0),     # +2 AM finisher + PM wind -> BUY YES
                    ("KXBILLBOARD-NO1", "OTHER", 38.0, 42.0),   # Song A > Song B -> BUY YES
                ]
                t0_ms = 1_764_400_000_000
                for idx, (pid, cat, bid, ask) in enumerate(markets):
                    st = SingleMarketState(
                        MarketInstrument(pid, pid, pid, category=cat, kalshi_multiplier=0.0)
                    )
                    bus.register_market(st)
                    portfolio.register_fee_pair(st.instrument.as_matched_pair())
                    await bus.publish(
                        L2SnapshotEvent(
                            pair_id=pid,
                            venue=Venue.KALSHI,
                            yes_bids=((bid, 30.0),),
                            yes_asks=((ask, 30.0),),
                            exchange_ts_ms=t0_ms,
                            recv_ns=(t0_ms + idx) * 1_000_000,
                            seq=1,
                        )
                    )

                def _or04_router(request: httpx.Request) -> httpx.Response:
                    u = str(request.url)
                    if u.startswith(FAA_TFR_LIST_URL):
                        return httpx.Response(200, json=_FAA_TFR_FIXTURE)
                    if u.startswith(CAMERON_COUNTY_SPACEX_URL):
                        return httpx.Response(200, text=_CAMERON_NONE_HTML)
                    if u.startswith(NHC_RECON_ARCHIVE_INDEX_URL):
                        return httpx.Response(200, text=_NHC_VDM_FIXTURE)
                    if u.startswith(EIA_V2_PETROLEUM_SUM_URL):
                        return httpx.Response(200, json=_EIA_V2_FIXTURE)
                    if u.startswith(AAA_GAS_PRICES_URL):
                        return httpx.Response(200, text=_AAA_HTML_FIXTURE)
                    if u.startswith(GASBUDDY_AVG_URL):
                        return httpx.Response(200, text=_GASBUDDY_HTML_FIXTURE)
                    if u.startswith(MND_MORTGAGE_RATES_URL):
                        return httpx.Response(200, text=_MND_HTML_FIXTURE)
                    if u.startswith(CDC_MEASLES_CASES_URL):
                        return httpx.Response(200, json=_CDC_SOCRATA_FIXTURE)
                    if u.startswith(ESPN_PGA_SCOREBOARD_URL):
                        return httpx.Response(200, json=_ESPN_PGA_FIXTURE)
                    if u.startswith(KWORB_CHARTS_URL):
                        return httpx.Response(200, text=_KWORB_HTML_FIXTURE)
                    return httpx.Response(404)

                async with httpx.AsyncClient(transport=httpx.MockTransport(_or04_router)) as client:
                    poller = LiveOraclePoller(bus, http_client=client)
                    await poller.poll_spacex_regulatory_gates_once(
                        "KXSPACEX-STARSHIP", hours_to_deadline=24.0, now_ms=t0_ms + 1_000
                    )
                    await poller.poll_nhc_recon_once(
                        "KXHURCAT-AL14", target_category=3, now_ms=t0_ms + 2_000
                    )
                    await poller.poll_eia_crude_stocks_once(
                        "KXEIACRUDEW-430",
                        consensus_change_mbbl=0.5,
                        api_tuesday_change_mbbl=3.0,
                        strike_stocks_mbbl=430.0,
                        now_ms=t0_ms + 3_000,
                    )
                    await poller.poll_gas_prices_once(
                        "KXAAAGAS-315",
                        rbob_5d_delta_usd_per_gal=0.05,
                        strike_usd=3.15,
                        now_ms=t0_ms + 4_000,
                    )
                    await poller.poll_mortgage_rates_once(
                        "KXMORTGAGE-645",
                        strike_pct=6.45,
                        obmmi_thu_to_tue_rates_pct=[6.58, 6.58, 6.58, 6.58],
                        obmmi_tuesday_rate_pct=6.58,
                        now_ms=t0_ms + 5_000,
                    )
                    await poller.poll_cdc_measles_once(
                        "KXMEASLES-450",
                        prior_cdc_national_cases=438,
                        strike_cases=450,
                        now_ms=t0_ms + 6_000,
                    )
                    await poller.poll_pga_cut_once(
                        "KXPGA-CUT-AM",
                        "AM Clubhouse Finisher",
                        wind_penalty_strokes_per_18=2.4,
                        now_ms=t0_ms + 7_000,
                    )
                    await poller.poll_kworb_billboard_once(
                        "KXBILLBOARD-NO1",
                        "Hit Alpha",
                        "Challenger Beta",
                        as_of_date_iso="2026-11-28",
                        now_ms=t0_ms + 8_000,
                    )

                self.assertEqual(pod6.quotes_submitted, 8)
                self.assertEqual(sim.post_only_rejects, 0)
                for pid, _, _, _ in markets:
                    active = sim.active_orders(pair_id=pid)
                    self.assertEqual(len(active), 1, f"Expected 1 resting quote on {pid}")
                    self.assertTrue(active[0].post_only)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
