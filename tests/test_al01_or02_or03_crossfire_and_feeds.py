"""
Offline unit tests for:
  * AL-01: `edge_finder.polymarket_whale_crossfire`
  * OR-02 & OR-03: `edge_finder.ncaab_and_transcript_feeds`
  * CI invariant: `len(edge_finder.__all__) == 227`
"""

from __future__ import annotations

import asyncio
import json
import math
import unittest

import edge_finder
from edge_finder.models import MatchedPair
from edge_finder.ncaab_and_transcript_feeds import (
    ESPN_NCAAB_SCOREBOARD_URL,
    EarningsBaseRateStore,
    EarningsTranscriptChunker,
    KeylessNcaabScoreboardPoller,
    build_default_ncaab_and_transcript_snapshot,
    parse_espn_ncaab_scoreboard,
)
from edge_finder.pair_matcher import PairMatcher
from edge_finder.polymarket_whale_crossfire import (
    DEFAULT_POLYGON_RPC_URL,
    DEFAULT_POLY_DATA_TRADES_URL,
    ERC20_TRANSFER_TOPIC0,
    PolymarketWhaleCrossfirePoller,
    build_default_whale_crossfire_snapshot,
    compute_kalshi_crossfire_alerts,
    parse_polygon_rpc_usdc_funding,
    parse_polymarket_whale_sweeps,
)


class TestPublicExportInvariant(unittest.TestCase):
    def test_edge_finder_all_length_pinned_at_227(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)


class TestAl01PolymarketWhaleCrossfire(unittest.TestCase):
    def setUp(self) -> None:
        self.now_ms = 1_764_000_000_000
        self.fresh_wallet = "0x111111111111111111111111111111111111aaaa"
        self.old_wallet = "0x222222222222222222222222222222222222bbbb"
        self.small_wallet = "0x333333333333333333333333333333333333cccc"

    def _make_rpc_transfer_log(self, to_wallet: str, usdc_amount: float, age_hours: float) -> dict:
        ts_sec = int((self.now_ms - int(age_hours * 3_600_000)) // 1000)
        return {
            "topics": [
                ERC20_TRANSFER_TOPIC0,
                "0x" + "0" * 24 + "9999999999999999999999999999999999999999",
                "0x" + "0" * 24 + to_wallet[2:],
            ],
            "data": hex(int(round(usdc_amount * 1_000_000))),
            "blockTimestamp": hex(ts_sec),
        }

    def test_polygon_rpc_funding_parser_and_thresholds(self) -> None:
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": [
                self._make_rpc_transfer_log(self.fresh_wallet, 15_000.0, age_hours=12.0),
                self._make_rpc_transfer_log(self.old_wallet, 50_000.0, age_hours=72.0),
                self._make_rpc_transfer_log(self.small_wallet, 4_500.0, age_hours=3.0),
            ],
        }
        profiles = parse_polygon_rpc_usdc_funding(rpc_payload, now_ts_ms=self.now_ms)
        self.assertEqual(len(profiles), 3)
        self.assertTrue(profiles[self.fresh_wallet].is_fresh_whale)
        self.assertAlmostEqual(profiles[self.fresh_wallet].funded_usdc, 15_000.0, places=2)
        self.assertLess(profiles[self.fresh_wallet].age_hours, 48.0)

        # Old wallet (>= 48h) and underfunded wallet (< $10k) are NOT fresh whales
        self.assertFalse(profiles[self.old_wallet].is_fresh_whale)
        self.assertFalse(profiles[self.small_wallet].is_fresh_whale)

    def test_parse_polymarket_whale_sweeps_aggregates_fills_and_filters_nan(self) -> None:
        rpc_payload = {
            "jsonrpc": "2.0",
            "result": [
                self._make_rpc_transfer_log(self.fresh_wallet, 25_000.0, age_hours=5.0),
                self._make_rpc_transfer_log(self.old_wallet, 40_000.0, age_hours=96.0),
            ],
        }
        trades = [
            # Two split fills by fresh wallet sweeping a thin book -> aggregated to $6,000
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_cpi",
                "asset": "tok_cpi_yes",
                "title": "CPI YoY > 2.9%?",
                "outcome": "YES",
                "side": "BUY",
                "price": 0.60,
                "usdcSize": 3_500.0,
                "timestamp": self.now_ms - 5_000,
                "book_depth_usdc": 12_000.0,
            },
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_cpi",
                "asset": "tok_cpi_yes",
                "title": "CPI YoY > 2.9%?",
                "outcome": "YES",
                "side": "BUY",
                "price": 0.62,
                "usdcSize": 2_500.0,
                "timestamp": self.now_ms - 4_000,
                "book_depth_usdc": 12_000.0,
            },
            # Aged wallet should NOT be flagged
            {
                "proxyWallet": self.old_wallet,
                "conditionId": "0xcond_cpi",
                "asset": "tok_cpi_yes",
                "outcome": "YES",
                "side": "BUY",
                "price": 0.61,
                "usdcSize": 8_000.0,
                "timestamp": self.now_ms - 3_000,
                "book_depth_usdc": 12_000.0,
            },
            # Malformed NaN / Inf rows must be safely skipped
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_bad",
                "asset": "tok_bad",
                "side": "BUY",
                "price": float("nan"),
                "usdcSize": 10_000.0,
            },
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_inf",
                "asset": "tok_inf",
                "side": "BUY",
                "price": 0.50,
                "usdcSize": float("inf"),
            },
        ]

        sweeps = parse_polymarket_whale_sweeps(
            trades,
            polygon_rpc_payload=rpc_payload,
            now_ts_ms=self.now_ms,
        )
        self.assertEqual(len(sweeps), 2)
        flagged = [s for s in sweeps if s.flagged]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0].wallet, self.fresh_wallet)
        self.assertEqual(flagged[0].fill_count, 2)
        self.assertAlmostEqual(flagged[0].notional_usdc, 6_000.0, places=2)
        self.assertTrue(flagged[0].is_fresh_whale)
        self.assertTrue(flagged[0].is_thin_or_sleepy_book)

    def test_nan_threshold_guards_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_polymarket_whale_sweeps([], max_wallet_age_hours=float("nan"))
        with self.assertRaises(ValueError):
            parse_polymarket_whale_sweeps([], min_fresh_funding_usdc=float("inf"))
        with self.assertRaises(ValueError):
            compute_kalshi_crossfire_alerts([], min_edge_cents=float("nan"))

    def test_mi_sports_injunction_blocks_kalshi_sports_buy_via_pair_matcher(self) -> None:
        # Build matching Kalshi + Polymarket Gamma payloads for PairMatcher
        kalshi_events = [
            {
                "event_ticker": "KXNCAAMBGAME-26NOV21MICHVILL",
                "series_ticker": "KXNCAAMBGAME",
                "title": "Michigan at Villanova",
                "markets": [
                    {
                        "ticker": "KXNCAAMBGAME-26NOV21MICHVILL-MICH",
                        "title": "Michigan at Villanova Winner?",
                        "yes_sub_title": "Michigan",
                        "yes_bid": 54,
                        "yes_ask": 56,
                        "rules_primary": "Settled on official NCAA final score including overtime.",
                    }
                ],
            }
        ]
        gamma_events = [
            {
                "title": "Michigan at Villanova",
                "markets": [
                    {
                        "conditionId": "0xcond_mich_vill",
                        "question": "Michigan vs. Villanova",
                        "gameStartTime": "2026-11-22T01:00:00Z",
                        "outcomes": json.dumps(["Villanova", "Michigan"]),
                        "clobTokenIds": json.dumps(["tok_vill", "tok_mich"]),
                        "outcomePrices": json.dumps(["0.40", "0.60"]),
                        "sportsMarketType": "moneyline",
                        "description": "Includes overtime.",
                        "negRisk": False,
                    }
                ],
            }
        ]

        rpc_payload = {
            "jsonrpc": "2.0",
            "result": [self._make_rpc_transfer_log(self.fresh_wallet, 30_000.0, age_hours=6.0)],
        }
        trades = [
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_mich_vill",
                "asset": "tok_mich",
                "outcome": "Michigan",
                "side": "BUY",
                "price": 0.62,
                "usdcSize": 9_000.0,
                "timestamp": self.now_ms - 2_000,
                "book_depth_usdc": 15_000.0,
            }
        ]
        sweeps = parse_polymarket_whale_sweeps(
            trades, polygon_rpc_payload=rpc_payload, now_ts_ms=self.now_ms
        )

        # Inside Michigan: MUST NEVER emit Kalshi sports buy signal
        alerts_mi = compute_kalshi_crossfire_alerts(
            sweeps,
            pair_matcher=PairMatcher(),
            kalshi_events_payload=kalshi_events,
            gamma_events_payload=gamma_events,
            kalshi_mids_cents={"KXNCAAMBGAME-26NOV21MICHVILL-MICH": 55.0},
            michigan_resident=True,
        )
        self.assertEqual(len(alerts_mi), 1)
        self.assertFalse(alerts_mi[0].kalshi_buy_allowed)
        self.assertTrue(alerts_mi[0].mi_sports_blocked)
        self.assertEqual(alerts_mi[0].alert_type, "OBSERVE_ONLY_MI_INJUNCTION")
        self.assertEqual(alerts_mi[0].recommended_action, "BLOCKED_MI_SPORTS_INJUNCTION")

        # Outside Michigan: allowed to emit CROSSFIRE_BUY_SIGNAL
        alerts_non_mi = compute_kalshi_crossfire_alerts(
            sweeps,
            pair_matcher=PairMatcher(),
            kalshi_events_payload=kalshi_events,
            gamma_events_payload=gamma_events,
            kalshi_mids_cents={"KXNCAAMBGAME-26NOV21MICHVILL-MICH": 55.0},
            michigan_resident=False,
        )
        self.assertEqual(len(alerts_non_mi), 1)
        self.assertTrue(alerts_non_mi[0].kalshi_buy_allowed)
        self.assertFalse(alerts_non_mi[0].mi_sports_blocked)
        self.assertEqual(alerts_non_mi[0].alert_type, "CROSSFIRE_BUY_SIGNAL")
        self.assertEqual(alerts_non_mi[0].recommended_action, "BUY_YES")

    def test_non_sports_no_leg_polarity_and_unverified_rules_quarantine(self) -> None:
        rpc_payload = {
            "jsonrpc": "2.0",
            "result": [self._make_rpc_transfer_log(self.fresh_wallet, 20_000.0, age_hours=8.0)],
        }
        # Buying NO token at 68c => implied YES = 32c; Kalshi YES mid is 40c => 8c edge on BUY_NO
        trades = [
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_fed",
                "asset": "tok_fed_no",
                "outcome": "NO",
                "side": "BUY",
                "price": 0.68,
                "usdcSize": 7_500.0,
                "timestamp": self.now_ms - 1_000,
                "book_depth_usdc": 10_000.0,
            },
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_wx",
                "asset": "tok_wx_yes",
                "outcome": "YES",
                "side": "BUY",
                "price": 0.70,
                "usdcSize": 5_000.0,
                "timestamp": self.now_ms - 1_000,
                "book_depth_usdc": 9_000.0,
            },
        ]
        pairs = [
            MatchedPair(
                pair_id="MACRO-FED-HOLD",
                title="Fed Hold in Dec",
                category="ECONOMICS",
                kalshi_ticker="KXFED-26DEC-HOLD",
                poly_condition_id="0xcond_fed",
                poly_yes_token_id="tok_fed_yes",
                poly_no_token_id="tok_fed_no",
                rule_verified=True,
            ),
            MatchedPair(
                pair_id="WX-CHI-50F",
                title="Chicago High > 50F",
                category="WEATHER",
                kalshi_ticker="KXHIGHCHI-26NOV21-T50",
                poly_condition_id="0xcond_wx",
                poly_yes_token_id="tok_wx_yes",
                poly_no_token_id="tok_wx_no",
                rule_verified=False,
            ),
        ]
        sweeps = parse_polymarket_whale_sweeps(
            trades, polygon_rpc_payload=rpc_payload, now_ts_ms=self.now_ms
        )
        alerts = compute_kalshi_crossfire_alerts(
            sweeps,
            matched_pairs=pairs,
            kalshi_mids_cents={"KXFED-26DEC-HOLD": 40.0, "KXHIGHCHI-26NOV21-T50": 55.0},
            michigan_resident=True,
        )
        by_ticker = {a.kalshi_ticker: a for a in alerts}
        fed_alert = by_ticker["KXFED-26DEC-HOLD"]
        self.assertTrue(fed_alert.kalshi_buy_allowed)
        self.assertEqual(fed_alert.recommended_action, "BUY_NO")
        self.assertAlmostEqual(fed_alert.poly_implied_yes_cents, 32.0, places=2)
        self.assertAlmostEqual(fed_alert.cross_venue_edge_cents or 0.0, 8.0, places=2)

        wx_alert = by_ticker["KXHIGHCHI-26NOV21-T50"]
        self.assertFalse(wx_alert.kalshi_buy_allowed)
        self.assertEqual(wx_alert.alert_type, "OBSERVE_ONLY_UNVERIFIED_RULES")

    def test_ssrf_guards_and_async_poller_mock(self) -> None:
        for bad_url in (
            "http://data-api.polymarket.com/trades",
            "https://169.254.169.254/latest/meta-data/",
            "https://127.0.0.1/trades",
            "https://metadata.google.internal/computeMetadata/v1/",
            "https://evil.example.com/trades",
        ):
            with self.assertRaises(PermissionError):
                PolymarketWhaleCrossfirePoller(trades_url=bad_url)

        async def mock_fetcher(url: str, headers: object, body: object) -> object:
            if "publicnode" in url:
                return {
                    "jsonrpc": "2.0",
                    "result": [self._make_rpc_transfer_log(self.fresh_wallet, 18_000.0, age_hours=3.0)],
                }
            return [
                {
                    "proxyWallet": self.fresh_wallet,
                    "conditionId": "0xcond_fed",
                    "asset": "tok_fed_yes",
                    "outcome": "YES",
                    "side": "BUY",
                    "price": 0.65,
                    "usdcSize": 6_000.0,
                    "timestamp": self.now_ms - 1_000,
                    "book_depth_usdc": 10_000.0,
                }
            ]

        poller = PolymarketWhaleCrossfirePoller(
            trades_url=DEFAULT_POLY_DATA_TRADES_URL,
            polygon_rpc_url=DEFAULT_POLYGON_RPC_URL,
            michigan_resident=True,
            http_fetcher=mock_fetcher,
        )
        pair = MatchedPair(
            pair_id="MACRO-FED-CUT",
            title="Fed Cut",
            category="ECONOMICS",
            kalshi_ticker="KXFED-26DEC-CUT",
            poly_condition_id="0xcond_fed",
            poly_yes_token_id="tok_fed_yes",
            poly_no_token_id="tok_fed_no",
            rule_verified=True,
        )
        res = asyncio.run(
            poller.poll_once(
                matched_pairs=[pair],
                kalshi_mids_cents={"KXFED-26DEC-CUT": 58.0},
                now_ts_ms=self.now_ms,
            )
        )
        self.assertEqual(res["flagged_sweep_count"], 1)
        self.assertEqual(res["kalshi_buy_signal_count"], 1)
        self.assertEqual(res["mi_sports_blocked_count"], 0)

    def test_default_whale_crossfire_snapshot(self) -> None:
        snap = build_default_whale_crossfire_snapshot(michigan_resident=True)
        # Verify strictly JSON-serializable
        encoded = json.dumps(snap)
        self.assertIn("AL-01_POLYMARKET_WHALE_CROSSFIRE", encoded)
        self.assertEqual(snap["flagged_sweep_count"], 2)
        self.assertEqual(snap["kalshi_buy_signal_count"], 1)
        self.assertEqual(snap["mi_sports_blocked_count"], 1)

    def test_crossfire_blocks_sports_via_poly_slug_or_title_and_zero_depth_ratio(self) -> None:
        rpc_payload = {
            "jsonrpc": "2.0",
            "result": [self._make_rpc_transfer_log(self.fresh_wallet, 20_000.0, age_hours=4.0)],
        }
        # Unknown book depth (0.0) -> ratio must be 0.0 (not 1.0); sleepy idle triggers flag
        trades = [
            {
                "proxyWallet": self.fresh_wallet,
                "conditionId": "0xcond_wnba",
                "asset": "tok_wnba_yes",
                "slug": "wnba-finals-2026",
                "title": "WNBA Finals Champion",
                "outcome": "YES",
                "side": "BUY",
                "price": 0.65,
                "usdcSize": 5_000.0,
                "timestamp": self.now_ms - 1_000,
                "book_depth_usdc": 0.0,
                "book_idle_minutes": 45.0,
            }
        ]
        sweeps = parse_polymarket_whale_sweeps(
            trades, polygon_rpc_payload=rpc_payload, now_ts_ms=self.now_ms
        )
        self.assertEqual(len(sweeps), 1)
        self.assertTrue(sweeps[0].flagged)
        self.assertEqual(sweeps[0].sweep_to_book_ratio, 0.0)

        # Even if Kalshi pair metadata is generic, sports Polymarket slug/title blocks MI buy
        generic_pair = MatchedPair(
            pair_id="GENERIC-01",
            title="Event Winner",
            category="OTHER",
            kalshi_ticker="KXEVENT-26",
            poly_condition_id="0xcond_wnba",
            poly_yes_token_id="tok_wnba_yes",
            poly_no_token_id="tok_wnba_no",
            rule_verified=True,
        )
        alerts = compute_kalshi_crossfire_alerts(
            sweeps,
            matched_pairs=[generic_pair],
            kalshi_mids_cents={"KXEVENT-26": 50.0},
            michigan_resident=True,
        )
        self.assertEqual(len(alerts), 1)
        self.assertFalse(alerts[0].kalshi_buy_allowed)
        self.assertTrue(alerts[0].mi_sports_blocked)
        self.assertEqual(alerts[0].alert_type, "OBSERVE_ONLY_MI_INJUNCTION")


class TestOr02NcaabKeylessFeed(unittest.TestCase):
    def test_parse_espn_ncaab_scoreboard_and_telemetry(self) -> None:
        obs_ms = 1_764_000_000_000
        payload = {
            "events": [
                {
                    "id": "401700555",
                    "date": "2026-11-22T01:00:00Z",
                    "competitions": [
                        {
                            "competitors": [
                                {
                                    "id": "130",
                                    "homeAway": "home",
                                    "score": "41",
                                    "team": {"id": "130", "displayName": "Michigan Wolverines", "abbreviation": "MICH"},
                                },
                                {
                                    "id": "222",
                                    "homeAway": "away",
                                    "score": "36",
                                    "team": {"id": "222", "displayName": "Villanova Wildcats", "abbreviation": "VILL"},
                                },
                            ],
                            "status": {
                                "clock": 180.0,
                                "displayClock": "3:00",
                                "period": 1,
                                "type": {"state": "in", "shortDetail": "3:00 - 1st"},
                            },
                            "situation": {"possession": "222", "homeBonus": False, "awayBonus": True},
                        }
                    ],
                },
                {
                    "id": "401700556",
                    "date": "2026-11-22T02:00:00Z",
                    "competitions": [
                        {
                            "competitors": [
                                {
                                    "id": "150",
                                    "homeAway": "home",
                                    "score": "78",
                                    "team": {"id": "150", "displayName": "Duke Blue Devils", "abbreviation": "DUKE"},
                                },
                                {
                                    "id": "153",
                                    "homeAway": "away",
                                    "score": "75",
                                    "team": {"id": "153", "displayName": "North Carolina Tar Heels", "abbreviation": "UNC"},
                                },
                            ],
                            "status": {
                                "clock": 0.0,
                                "displayClock": "0:00",
                                "period": 2,
                                "type": {"state": "post", "completed": True, "shortDetail": "Final"},
                            },
                        }
                    ],
                },
            ]
        }

        games = parse_espn_ncaab_scoreboard(payload, observed_ts_ms=obs_ms, michigan_resident=True)
        self.assertEqual(len(games), 2)

        g1 = games[0]
        self.assertEqual(g1.home_team_canonical, "MICHIGAN")
        self.assertEqual(g1.away_team_canonical, "VILLANOVA")
        self.assertEqual(g1.home_lead, 5)
        self.assertAlmostEqual(g1.minutes_remaining, 23.0, places=3)  # 20 min 2nd half + 3 min left in 1st
        self.assertEqual(g1.possession_team, "VILLANOVA")
        self.assertTrue(g1.bonus_away)
        self.assertTrue(g1.read_only_oracle)
        self.assertTrue(g1.kalshi_ticker_hint.startswith("KXNCAAMBGAME-26NOV21"))

        tel = g1.to_telemetry_event()
        self.assertEqual(tel.source, "NCAAB_CLOCK")
        self.assertTrue(tel.payload["read_only_oracle"])
        self.assertEqual(tel.payload["minutes_remaining"], 23.0)

        g2 = games[1]
        self.assertEqual(g2.status_state, "post")
        self.assertEqual(g2.minutes_remaining, 0.0)

    def test_parse_ncaa_casablanca_format_and_ssrf_poller(self) -> None:
        ncaa_payload = {
            "games": [
                {
                    "game": {
                        "gameID": "998877",
                        "gameState": "live",
                        "currentPeriod": "2nd",
                        "contestClock": "02:15",
                        "startTimeEpoch": 1764000000,
                        "home": {"score": "62", "names": {"full": "Purdue Boilermakers", "char6": "PUR"}},
                        "away": {"score": "60", "names": {"full": "Indiana Hoosiers", "char6": "IND"}},
                    }
                }
            ]
        }
        games = parse_espn_ncaab_scoreboard(ncaa_payload, observed_ts_ms=1_764_000_000_000)
        self.assertEqual(len(games), 1)
        self.assertEqual(games[0].home_team_canonical, "PURDUE")
        self.assertEqual(games[0].away_team_canonical, "INDIANA")
        self.assertAlmostEqual(games[0].minutes_remaining, 2.25, places=3)
        self.assertTrue(games[0].read_only_oracle)

        # SSRF blocks
        with self.assertRaises(PermissionError):
            KeylessNcaabScoreboardPoller(scoreboard_url="http://site.api.espn.com/scoreboard")
        with self.assertRaises(PermissionError):
            KeylessNcaabScoreboardPoller(scoreboard_url="https://169.254.169.254/latest/meta-data/")
        with self.assertRaises(PermissionError):
            KeylessNcaabScoreboardPoller(scoreboard_url="https://evil.example.org/scoreboard")

        poller = KeylessNcaabScoreboardPoller(
            scoreboard_url=ESPN_NCAAB_SCOREBOARD_URL,
            michigan_resident=True,
            http_fetcher=lambda url, hdrs: ncaa_payload,
        )
        polled = asyncio.run(poller.poll_once(observed_ts_ms=1_764_000_000_000))
        self.assertEqual(len(polled), 1)
        self.assertTrue(polled[0].read_only_oracle)


class TestOr03EarningsBaseRateAndChunker(unittest.TestCase):
    def test_sqlite_12_quarter_window_empirical_and_laplace_priors(self) -> None:
        with EarningsBaseRateStore(":memory:") as store:
            # Insert 14 quarters; oldest 2 (2022Q3, 2022Q4) must fall outside the 12Q window
            rows = [
                ("2022Q3", 0, 0, 0),
                ("2022Q4", 0, 0, 0),
                ("2023Q1", 1, 0, 0),
                ("2023Q2", 1, 0, 0),
                ("2023Q3", 0, 0, 2),  # Analyst-only FP
                ("2023Q4", 1, 1, 0),
                ("2024Q1", 0, 1, 1),  # Exec Q&A only
                ("2024Q2", 2, 0, 0),
                ("2024Q3", 1, 0, 0),
                ("2024Q4", 0, 0, 1),  # Analyst-only FP
                ("2025Q1", 1, 0, 0),
                ("2025Q2", 1, 0, 0),
                ("2025Q3", 0, 0, 0),
                ("2025Q4", 2, 1, 0),
            ]
            for qtr, ep, eq, aq in rows:
                store.record_quarter(
                    "NVDA",
                    "Blackwell",
                    qtr,
                    exec_prepared_count=ep,
                    exec_qa_count=eq,
                    analyst_qa_count=aq,
                )

            est = store.get_base_rate("nvda", "  blackwell ", window_quarters=12)
            self.assertEqual(est.quarters_observed, 12)
            self.assertEqual(est.quarters_mentioned, 9)
            self.assertAlmostEqual(est.empirical_rate, 9 / 12, places=5)
            # Default Laplace Beta(1, 1): (9 + 1) / (12 + 2) = 10 / 14
            self.assertAlmostEqual(est.laplace_prior, 10 / 14, places=5)
            self.assertEqual(est.analyst_only_false_positive_quarters, 2)
            self.assertAlmostEqual(est.prepared_remarks_rate, 8 / 12, places=5)
            self.assertAlmostEqual(est.exec_qa_only_rate, 1 / 12, places=5)
            self.assertNotIn("2022Q3", est.recent_quarters)
            self.assertIn("2025Q4", est.recent_quarters)

            # Empty/unseen phrase returns 0.0 empirical and 0.5 Laplace prior
            unseen = store.get_base_rate("AAPL", "quantum", window_quarters=12)
            self.assertEqual(unseen.quarters_observed, 0)
            self.assertEqual(unseen.empirical_rate, 0.0)
            self.assertAlmostEqual(unseen.laplace_prior, 0.5, places=5)

            # NaN/invalid guards
            with self.assertRaises(ValueError):
                store.get_base_rate("NVDA", "blackwell", laplace_alpha=float("nan"))
            with self.assertRaises(ValueError):
                store.record_quarter("NVDA", "blackwell", "BAD_QTR")

    def test_transcript_chunker_distinguishes_exec_prepared_vs_analyst_qa(self) -> None:
        obs_ms = 1_764_000_000_000
        chunker = EarningsTranscriptChunker(
            pair_id="KXEARNINGSMENTIONAAPL-26Q1-TARIFF",
            ticker="AAPL",
            target_phrases=("tariff", "ai"),
            executive_names=("Tim Cook", "Kevan Parekh"),
            analyst_names=("Amit Daryanani",),
        )

        # 1. Prepared remarks: word-boundary check ("said" must NOT match "ai"!)
        c0 = chunker.process_chunk(
            "As we said last quarter, services revenue reached an all-time high.",
            speaker="Tim Cook, CEO",
            observed_ts_ms=obs_ms,
        )
        self.assertEqual(c0.section, "PREPARED_REMARKS")
        self.assertEqual(c0.speaker_role, "EXECUTIVE")
        self.assertEqual(c0.matched_phrases, ())
        self.assertFalse(c0.counts_as_executive_mention)

        # 2. Prepared remarks executive mention
        c1 = chunker.process_chunk(
            "Apple Intelligence and AI features are driving iPhone upgrade intent.",
            speaker="Tim Cook, CEO",
            observed_ts_ms=obs_ms + 5_000,
        )
        self.assertEqual(c1.mention_bucket, "EXEC_PREPARED")
        self.assertTrue(c1.counts_as_executive_mention)
        self.assertEqual(c1.matched_phrases, ("ai",))
        self.assertIn("AI", c1.telemetry_event.payload["snippet"])

        # 3. Operator triggers transition to QA
        c2 = chunker.process_chunk(
            "We will now open the call for questions. First question comes from Amit Daryanani.",
            speaker="Operator",
            observed_ts_ms=obs_ms + 60_000,
        )
        self.assertEqual(c2.section, "QA")
        self.assertEqual(c2.speaker_role, "OPERATOR")

        # 4. Analyst mentions "tariff" -> MUST NOT count as executive mention & Pod3 snippet scrubbed!
        c3 = chunker.process_chunk(
            "Hi Tim, how should we model tariff impacts on gross margin?",
            speaker="Amit Daryanani, Evercore ISI",
            observed_ts_ms=obs_ms + 70_000,
        )
        self.assertEqual(c3.section, "QA")
        self.assertEqual(c3.speaker_role, "ANALYST")
        self.assertEqual(c3.matched_phrases, ("tariff",))
        self.assertEqual(c3.mention_bucket, "ANALYST_QA")
        self.assertFalse(c3.counts_as_executive_mention)
        self.assertEqual(c3.telemetry_event.payload["snippet"], "")
        self.assertEqual(c3.qa_questions_elapsed, 1)

        # 5. Executive answers in Q&A mentioning "tariff" -> counts as EXEC_QA
        c4 = chunker.process_chunk(
            "We have diversified our supply chain to mitigate tariff exposure.",
            speaker="Kevan Parekh, CFO",
            observed_ts_ms=obs_ms + 85_000,
        )
        self.assertEqual(c4.speaker_role, "EXECUTIVE")
        self.assertEqual(c4.mention_bucket, "EXEC_QA")
        self.assertTrue(c4.counts_as_executive_mention)
        self.assertIn("tariff", c4.telemetry_event.payload["snippet"])

        # Commit chunker session to SQLite store and verify persistence
        with EarningsBaseRateStore(":memory:") as store:
            summary = chunker.commit_to_store(store, "2026Q1", call_date="2026-01-30")
            self.assertEqual(summary["ai"]["exec_prepared_count"], 1)
            self.assertEqual(summary["tariff"]["exec_prepared_count"], 0)
            self.assertEqual(summary["tariff"]["exec_qa_count"], 1)
            self.assertEqual(summary["tariff"]["analyst_qa_count"], 1)
            est = store.get_base_rate("AAPL", "tariff")
            self.assertEqual(est.quarters_observed, 1)
            self.assertEqual(est.quarters_mentioned, 1)
            self.assertEqual(est.exec_qa_only_rate, 1.0)

    def test_default_ncaab_and_transcript_snapshot(self) -> None:
        snap = build_default_ncaab_and_transcript_snapshot(michigan_resident=True)
        encoded = json.dumps(snap)
        self.assertIn("OR-02_OR-03_NCAAB_AND_TRANSCRIPT_FEEDS", encoded)
        self.assertTrue(snap["or02_ncaab_clock"]["all_read_only_oracle"])
        self.assertEqual(snap["or03_earnings_base_rate"]["quarters_observed"], 12)
        self.assertEqual(snap["or03_transcript_stream"]["analyst_qa_counts"]["tariff"], 1)
        self.assertEqual(snap["or03_transcript_stream"]["exec_qa_counts"]["tariff"], 1)
        self.assertTrue(math.isfinite(snap["or03_earnings_base_rate"]["laplace_prior"]))

    def test_record_many_rejects_bool_counts(self) -> None:
        with EarningsBaseRateStore(":memory:") as store:
            with self.assertRaises(ValueError):
                store.record_many(
                    [
                        {
                            "ticker": "AAPL",
                            "phrase": "tariff",
                            "quarter": "2026Q1",
                            "exec_prepared_count": True,
                        }
                    ]
                )


if __name__ == "__main__":
    unittest.main()
