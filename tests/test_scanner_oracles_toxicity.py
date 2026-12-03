# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // SCANNER, ORACLES, VPIN & RISK SUITE       ·░▒▓ ║
# ║ ──── Rule Traps · METAR/BRTI Oracles · VPIN/Slate/Dispersion/ZQ     ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Comprehensive 4-Tier Unit, Boundary, Integration & E2E Test Suite for Wave 2:
  1. `MarketScannerTests` (`edge_finder/market_scanner.py`):
     `RuleTrapAuditor` weights/thresholds/UMA invariants, Kalshi V2 `*_dollars`/`*_fp`/MVE/`/events`
     join & `"1.0000" -> 100.0`, Polymarket Gamma JSON-string fields & `negRisk`/`umaResolutionStatus`,
     all 4 `StrategyFamily` classifications, velocity ranking, `httpx.MockTransport`, JSON-safety.
  2. `LiveOraclesTests` (`edge_finder/live_oracles.py` + `Pod2–4` + `ParquetTickRecorder`):
     `MetarAsosDecoder` (`T`-group, 6h/24h, `DSM`, `F->C->F` artifact), `SyntheticBrtiAggregator`
     (Coinbase `l2update` delete, Binance `aggTrade.m` sign, Stoikov OBI `0.00 bps` parity, 1Hz
     bucketing, `0.5%` outlier filter, RBV/RJ), `TranscriptAndNcaabNormalizer`, anti-lookahead
     (`published_ts_ms >= observed_ts_ms`), and end-to-end `Pod2`/`Pod3`/`Pod4` consumption.
  3. `MicrostructureToxicityAndRiskTests` (`edge_finder/microstructure_toxicity.py` + `RiskGuardian` + `Pod5`):
     `VpinToxicityEngine` (BVC, `direct_aggressor`, `blended`, `spread_multiplier` exact curve),
     `MultiStrikeCompletenessScanner` (long/short completeness, butterfly & monotonicity),
     `SpilloverDispersionAndFomcEngine` (Cboe `rho_imp` & `sigma_idio^2`, CME `ZQ` FOMC jumps),
     `RiskGuardian` (`vpin_guard_enabled=False` vs `True`, `"VPIN_TOXIC_FLOW_PULL"`, closing bypass),
     and full E2E BRTI -> `Pod5` -> VPIN spike -> `RiskGuardian` resting quote pull.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import tempfile
import unittest
from typing import AsyncIterator, List

import httpx

from edge_finder.alpha_models import BinaryMakerQuote
from edge_finder.bus import UnifiedEventBus
from edge_finder.crypto_futures_equities import Btc15mExactKernelPricer
from edge_finder.live_oracles import (
    LiveOraclePoller,
    MetarAsosDecoder,
    SyntheticBrtiAggregator,
    TranscriptAndNcaabNormalizer,
)
from edge_finder.maker_sim import SimulatedBroker
from edge_finder.market_scanner import (
    MarketAutoDiscoveryScanner,
    RuleHazardBreakdown,
    RuleTrapAuditor,
    ScannedMarketOpportunity,
    StrategyFamily,
    build_default_scanner_snapshot,
)
from edge_finder.microstructure_toxicity import (
    MultiStrikeCompletenessScanner,
    SpilloverDispersionAndFomcEngine,
    VpinBucket,
    VpinEvaluation,
    VpinToxicityEngine,
    build_default_toxicity_snapshot,
)
from edge_finder.models import (
    L2SnapshotEvent,
    MarketInstrument,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderSide,
    OrderStatus,
    TelemetryEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)
from edge_finder.orderbook import EventSlateState, SingleMarketState
from edge_finder.pod_runners import (
    Pod2NcaabPortalMakerStrategy,
    Pod3EarningsMentionStrategy,
    Pod4WeatherAsosStrategy,
    Pod5TwapAndLadderLagStrategy,
)
from edge_finder.risk_guardian import RiskGuardian, RiskLimits
from edge_finder.storage import (
    LedgerStore,
    ParquetReplayReader,
    ParquetTickRecorder,
    PortfolioLedger,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1. MARKET SCANNER & RULE-TRAP AUDITOR TESTS
# ══════════════════════════════════════════════════════════════════════════════


class MarketScannerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.auditor = RuleTrapAuditor()
        self.scanner = MarketAutoDiscoveryScanner()

    def test_rule_trap_auditor_exact_weights_and_thresholds(self) -> None:
        """Verifies all 5 deterministic rule-trap flags, weights, caps, actions, and UMA invariants."""
        # RT-CLEAN: 0.00 -> ALLOW
        clean = self.auditor.score_rules(
            title="NYC High Temp",
            rules_primary="Official NWS Daily Climate Report for Central Park NYC.",
            venue="kalshi",
        )
        self.assertIsInstance(clean, RuleHazardBreakdown)
        self.assertAlmostEqual(clean.hazard_score, 0.0, places=6)
        self.assertFalse(clean.timezone_mismatch_flag)
        self.assertFalse(clean.strict_vs_inclusive_flag)
        self.assertFalse(clean.oracle_twap_mismatch_flag)
        self.assertFalse(clean.uma_dispute_exposure_flag)
        self.assertFalse(clean.non_stemming_mention_flag)
        self.assertEqual(clean.recommended_action, "ALLOW")

        # RT-NONSTEM: +0.15 -> ALLOW
        nonstem = self.auditor.score_rules(
            title="NVDA Earnings Mention",
            rules_primary="Exact literal word match; plurals and possessives only; Q&A vs prepared remarks.",
            venue="kalshi",
        )
        self.assertTrue(nonstem.non_stemming_mention_flag)
        self.assertAlmostEqual(nonstem.hazard_score, 0.15, places=6)
        self.assertEqual(nonstem.recommended_action, "ALLOW")

        # RT-STRICT: +0.20 -> ALLOW
        strict_b = self.auditor.score_rules(
            title="High Temp Above 75",
            rules_primary="Resolves Yes if strictly above 75 (> 75) vs 75+ at or above boundary.",
            venue="kalshi",
        )
        self.assertTrue(strict_b.strict_vs_inclusive_flag)
        self.assertAlmostEqual(strict_b.hazard_score, 0.20, places=6)
        self.assertEqual(strict_b.recommended_action, "ALLOW")

        # RT-TZ: +0.25 -> CAUTION_WIDEN (exact 0.25 boundary)
        tz = self.auditor.score_rules(
            title="Daily Cutoff",
            rules_primary="Cutoff 11:59 PM EST/EDT vs 00:00 UTC midnight.",
            venue="kalshi",
        )
        self.assertTrue(tz.timezone_mismatch_flag)
        self.assertAlmostEqual(tz.hazard_score, 0.25, places=6)
        self.assertEqual(tz.recommended_action, "CAUTION_WIDEN")

        # RT-TWAP: +0.25 -> CAUTION_WIDEN
        twap = self.auditor.score_rules(
            title="BTC 15m",
            rules_primary="CF Benchmarks BRTI 60s TWAP vs single-exchange 1m close.",
            venue="kalshi",
        )
        self.assertTrue(twap.oracle_twap_mismatch_flag)
        self.assertAlmostEqual(twap.hazard_score, 0.25, places=6)
        self.assertEqual(twap.recommended_action, "CAUTION_WIDEN")

        # RT-TWO-CAP: +0.50 -> CAUTION_WIDEN (< 0.55)
        two_cap = self.auditor.score_rules(
            title="Crypto Cutoff",
            rules_primary="11:59 PM EST vs 00:00 UTC midnight; CF BRTI 60s TWAP vs single-exchange 1m close.",
            venue="kalshi",
        )
        self.assertTrue(two_cap.timezone_mismatch_flag)
        self.assertTrue(two_cap.oracle_twap_mismatch_flag)
        self.assertAlmostEqual(two_cap.hazard_score, 0.50, places=6)
        self.assertEqual(two_cap.recommended_action, "CAUTION_WIDEN")

        # RT-UMA-BASE: baseline UMA exposure (+0.18 or +0.30; assert invariant without brittle action lock)
        uma_base = self.auditor.score_rules(
            title="Polymarket Fed Question",
            rules_primary="Resolves based on official Federal Reserve release.",
            resolution_source="UMA Optimistic Oracle",
            venue="polymarket",
            uma_resolution_status="proposed",
        )
        self.assertTrue(uma_base.uma_dispute_exposure_flag)
        self.assertGreater(uma_base.hazard_score, 0.0)
        self.assertIn(round(uma_base.penalties["uma_dispute_exposure"], 2), (0.18, 0.30))

        # RT-UMA-ACTIVE-TZ: disputed UMA + timezone -> >= 0.55 -> REJECT_TRAP
        uma_active_tz = self.auditor.score_rules(
            title="Polymarket Disputed Cutoff",
            rules_primary="Disputed at UMA; 11:59 PM EST vs UTC midnight cutoff.",
            resolution_source="UMA Optimistic Oracle",
            venue="polymarket",
            uma_resolution_status="disputed",
        )
        self.assertTrue(uma_active_tz.uma_dispute_exposure_flag)
        self.assertTrue(uma_active_tz.timezone_mismatch_flag)
        self.assertGreaterEqual(uma_active_tz.hazard_score, 0.55)
        self.assertEqual(uma_active_tz.recommended_action, "REJECT_TRAP")

        # RT-THREE-KALSHI: 0.25 + 0.20 + 0.15 = 0.60 -> REJECT_TRAP
        three = self.auditor.score_rules(
            title="Triple Trap",
            rules_primary=(
                "Cutoff 11:59 PM EST vs UTC; strictly above 50 (> 50) vs 50+; "
                "exact literal word match, plurals only, Q&A vs prepared remarks."
            ),
            venue="kalshi",
        )
        self.assertAlmostEqual(three.hazard_score, 0.60, places=6)
        self.assertEqual(three.recommended_action, "REJECT_TRAP")

        # RT-SATURATED: all 5 triggers capped at 1.00 -> REJECT_TRAP
        sat = self.auditor.score_rules(
            title="All Traps",
            rules_primary=(
                "11:59 PM EST vs UTC; strictly above 100 (> 100); CF BRTI 60s TWAP vs 1m close; "
                "UMA disputed oracle; exact literal non-stemming word match."
            ),
            resolution_source="UMA Optimistic Oracle",
            venue="polymarket",
            uma_resolution_status="disputed",
        )
        self.assertTrue(sat.timezone_mismatch_flag)
        self.assertTrue(sat.strict_vs_inclusive_flag)
        self.assertTrue(sat.oracle_twap_mismatch_flag)
        self.assertTrue(sat.uma_dispute_exposure_flag)
        self.assertTrue(sat.non_stemming_mention_flag)
        self.assertAlmostEqual(sat.hazard_score, 1.0, places=6)
        self.assertEqual(sat.recommended_action, "REJECT_TRAP")
        json.dumps(dataclasses.asdict(sat), allow_nan=False)

    def test_kalshi_v2_dollars_fp_mve_and_events_join(self) -> None:
        """Verifies Kalshi V2 `*_dollars`/`*_fp`, `"1.0000" -> 100.0`, legacy ints, `mve_*`, and `/events` join."""
        events_payload = {
            "events": [
                {
                    "event_ticker": "KXHIGHNY-26NOV29",
                    "series_ticker": "KXHIGHNY",
                    "mutually_exclusive": True,
                    "category": "WEATHER",
                    "title": "NYC High Temp Nov 29",
                },
                {
                    "event_ticker": "KXBTC15M-26NOV29",
                    "series_ticker": "KXBTC15M",
                    "mutually_exclusive": False,
                    "category": "CRYPTO_15M",
                    "title": "BTC 15m",
                },
            ]
        }
        markets_payload = {
            "markets": [
                {
                    "ticker": "KXHIGHNY-26NOV29-B76",
                    "event_ticker": "KXHIGHNY-26NOV29",
                    "title": "NYC High Temp 75-76F",
                    "yes_bid_dollars": "0.4400",
                    "yes_ask_dollars": "0.4800",
                    "no_bid_dollars": "0.5200",
                    "no_ask_dollars": "0.5600",
                    "volume_fp": "3200.00",
                    "open_interest_fp": "850.00",
                    "rules_primary": "Official NWS Daily Climate Report for Central Park NYC.",
                },
                {
                    "ticker": "KXBTC15M-26NOV29-T95000",
                    "event_ticker": "KXBTC15M-26NOV29",
                    "title": "BTC 15m >= $95,000",
                    "yes_bid_dollars": "0.9800",
                    "yes_ask_dollars": "1.0000",
                    "volume_fp": "15000.00",
                    "open_interest_fp": "1200.00",
                    "rules_primary": "CF Benchmarks BRTI 60s TWAP settlement.",
                },
                {
                    "ticker": "KXMVESPORTS-26NOV29-COMBO1",
                    "event_ticker": "KXMVESPORTS-26NOV29",
                    "title": "MVE Sports Combo",
                    "yes_bid_dollars": "0.2400",
                    "yes_ask_dollars": "0.2800",
                    "volume_fp": "900.00",
                    "open_interest_fp": "300.00",
                    "mve_collection_ticker": "KXMVESPORTS-COLL",
                    "mve_selected_legs": [
                        {"event_ticker": "E1", "market_ticker": "M1", "side": "yes", "yes_settlement_value_dollars": "0.5000"},
                        {"event_ticker": "E2", "market_ticker": "M2", "side": "yes", "yes_settlement_value_dollars": "0.5000"},
                    ],
                    "rules_primary": "Combo settles Yes if both legs hit.",
                },
                {
                    "ticker": "KXNCAAMBGAME-LEGACY-1",
                    "event_ticker": "KXNCAAMBGAME-LEGACY",
                    "title": "Legacy Int Cents Market",
                    "category": "NCAAB",
                    "yes_bid": 31,
                    "yes_ask": 35,
                    "volume": 400,
                    "open_interest": 120,
                    "rules_primary": "Winner including overtime.",
                },
            ]
        }

        norm = self.scanner.parse_kalshi_markets_payload(markets_payload, events_payload)
        self.assertEqual(len(norm), 4)

        opps = self.scanner.scan_payloads(
            kalshi_markets_payload=markets_payload,
            kalshi_events_payload=events_payload,
            min_hazard_filter=1.0,
        )
        by_id = {o.market_id: o for o in opps}

        wx = by_id["KXHIGHNY-26NOV29-B76"]
        self.assertAlmostEqual(wx.yes_bid_cents, 44.0, places=4)
        self.assertAlmostEqual(wx.yes_ask_cents, 48.0, places=4)
        self.assertAlmostEqual(wx.spread_cents, 4.0, places=4)
        self.assertAlmostEqual(wx.volume_contracts, 3200.0, places=2)
        self.assertAlmostEqual(wx.open_interest, 850.0, places=2)
        self.assertTrue(wx.mutually_exclusive_slate)
        self.assertEqual(wx.strategy_family, StrategyFamily.KALSHI_NICHE_MAKER.value)

        btc = by_id["KXBTC15M-26NOV29-T95000"]
        self.assertAlmostEqual(btc.yes_bid_cents, 98.0, places=4)
        # Critical boundary: "1.0000" MUST normalize to 100.0c, NEVER 1.0c
        self.assertAlmostEqual(btc.yes_ask_cents, 100.0, places=4)
        self.assertAlmostEqual(btc.spread_cents, 2.0, places=4)
        self.assertEqual(btc.strategy_family, StrategyFamily.CRYPTO_15M_MAKER_TWAP.value)

        mve = by_id["KXMVESPORTS-26NOV29-COMBO1"]
        self.assertTrue(mve.is_combo_or_negrisk)
        self.assertEqual(mve.strategy_family, StrategyFamily.PARLAY_COMBO_NEGRISK.value)

        legacy = by_id["KXNCAAMBGAME-LEGACY-1"]
        self.assertAlmostEqual(legacy.yes_bid_cents, 31.0, places=4)
        self.assertAlmostEqual(legacy.yes_ask_cents, 35.0, places=4)
        self.assertAlmostEqual(legacy.spread_cents, 4.0, places=4)
        self.assertAlmostEqual(legacy.volume_contracts, 400.0, places=2)

    def test_polymarket_gamma_json_strings_negrisk_and_tick_size(self) -> None:
        """Verifies Polymarket Gamma JSON-string vs native-list parsing, `negRisk`, `umaResolutionStatus`, and malformed resilience."""
        gamma_payload = [
            {
                "id": "evt-poly-1",
                "title": "FOMC Rate Slate",
                "negRisk": True,
                "negRiskMarketID": "0xabc123",
                "markets": [
                    {
                        "conditionId": "0xcond_negrisk_1",
                        "question": "25 bps cut in Dec?",
                        "clobTokenIds": '["1001", "1002"]',
                        "outcomes": '["Yes", "No"]',
                        "outcomePrices": '["0.35", "0.65"]',
                        "orderPriceMinTickSize": 0.005,
                        "umaResolutionStatus": "disputed",
                        "bestBid": 0.34,
                        "bestAsk": 0.36,
                        "volumeNum": 25000,
                        "liquidityNum": 4200,
                        "description": "Resolves via UMA Optimistic Oracle.",
                    }
                ],
            },
            {
                "conditionId": "0xcond_native_2",
                "question": "Bitcoin above $95k in 15m?",
                "clobTokenIds": ["2001", "2002"],
                "outcomes": ["Yes", "No"],
                "outcomePrices": ["0.52", "0.48"],
                "negRisk": False,
                "orderPriceMinTickSize": 0.01,
                "umaResolutionStatus": "resolved",
                "bestBid": 0.51,
                "bestAsk": 0.53,
                "volumeNum": 18000,
                "liquidityNum": 3100,
                "description": "15 minute candle close.",
            },
            {
                "conditionId": "0xcond_malformed_3",
                "question": "Malformed empty token strings",
                "clobTokenIds": "",
                "outcomes": "[]",
                "outcomePrices": "not-valid-json",
                "negRisk": False,
                "bestBid": 0.48,
                "bestAsk": 0.52,
                "volumeNum": 100,
                "description": "Clean fallback.",
            },
        ]

        parsed = self.scanner.parse_polymarket_gamma_payload(gamma_payload)
        self.assertEqual(len(parsed), 3)

        opps = self.scanner.scan_payloads(poly_payload=gamma_payload, min_hazard_filter=1.0)
        by_id = {o.market_id: o for o in opps}

        nr = by_id["0xcond_negrisk_1"]
        self.assertTrue(nr.is_combo_or_negrisk)
        self.assertTrue(nr.hazard.uma_dispute_exposure_flag)
        self.assertEqual(nr.strategy_family, StrategyFamily.PARLAY_COMBO_NEGRISK.value)

        nat = by_id["0xcond_native_2"]
        self.assertFalse(nat.is_combo_or_negrisk)
        self.assertAlmostEqual(nat.yes_bid_cents, 51.0, places=4)
        self.assertAlmostEqual(nat.yes_ask_cents, 53.0, places=4)

        self.assertIn("0xcond_malformed_3", by_id)

    def test_strategy_family_classification_all_four_families(self) -> None:
        """Verifies all 4 `StrategyFamily` enum values including `MatchedPair` cross-venue override."""
        kalshi_payload = {
            "markets": [
                {
                    "ticker": "KXHIGHNY-26NOV29-B76",
                    "event_ticker": "KXHIGHNY-26NOV29",
                    "series_ticker": "KXHIGHNY",
                    "category": "WEATHER",
                    "title": "NYC High Temp",
                    "yes_bid_dollars": "0.4400",
                    "yes_ask_dollars": "0.4800",
                    "volume_fp": "1200.00",
                },
                {
                    "ticker": "KXBTC15M-26NOV29-T95000",
                    "event_ticker": "KXBTC15M-26NOV29",
                    "series_ticker": "KXBTC15M",
                    "category": "CRYPTO_15M",
                    "title": "BTC 15m",
                    "yes_bid_dollars": "0.5000",
                    "yes_ask_dollars": "0.5400",
                    "volume_fp": "8000.00",
                },
                {
                    "ticker": "KXMVESPORTS-26NOV29-C1",
                    "event_ticker": "KXMVESPORTS-26NOV29",
                    "title": "Parlay Combo",
                    "mve_collection_ticker": "COLL1",
                    "yes_bid_dollars": "0.3000",
                    "yes_ask_dollars": "0.3400",
                    "volume_fp": "500.00",
                },
                {
                    "ticker": "KXNCAAMBGAME-26NOV29-DUKE",
                    "event_ticker": "KXNCAAMBGAME-26NOV29",
                    "series_ticker": "KXNCAAMBGAME",
                    "category": "NCAAB",
                    "title": "Duke Winner",
                    "yes_bid_dollars": "0.5500",
                    "yes_ask_dollars": "0.5800",
                    "volume_fp": "5000.00",
                },
            ]
        }
        norm = self.scanner.parse_kalshi_markets_payload(kalshi_payload)
        matched = [
            MatchedPair(
                pair_id="DUKE-PAIR",
                title="Duke Winner",
                category="NCAAB",
                kalshi_ticker="KXNCAAMBGAME-26NOV29-DUKE",
                poly_condition_id="0xcond_duke",
                poly_yes_token_id="1",
                poly_no_token_id="2",
            )
        ]
        fams = {
            m.get("market_id") or m.get("ticker"): self.scanner.classify_strategy_family(m, matched)
            for m in norm
        }
        self.assertEqual(fams["KXHIGHNY-26NOV29-B76"], StrategyFamily.KALSHI_NICHE_MAKER)
        self.assertEqual(fams["KXBTC15M-26NOV29-T95000"], StrategyFamily.CRYPTO_15M_MAKER_TWAP)
        self.assertEqual(fams["KXMVESPORTS-26NOV29-C1"], StrategyFamily.PARLAY_COMBO_NEGRISK)
        self.assertEqual(fams["KXNCAAMBGAME-26NOV29-DUKE"], StrategyFamily.CROSS_VENUE_ARB)

    def test_scan_payloads_velocity_ranking_and_hazard_filter(self) -> None:
        """Verifies descending `rank_score`, `min_hazard_filter`, bankroll sizing sensitivity, and empty payloads."""
        self.assertEqual(self.scanner.scan_payloads(None, None, None), [])

        kalshi_payload = {
            "markets": [
                {
                    "ticker": "KXHIGH-CLEAN",
                    "series_ticker": "KXHIGH",
                    "category": "WEATHER",
                    "title": "Clean Wide Niche",
                    "yes_bid_dollars": "0.4200",
                    "yes_ask_dollars": "0.4800",
                    "volume_fp": "4500.00",
                    "open_interest_fp": "1200.00",
                    "rules_primary": "Official NWS Daily Climate Report.",
                },
                {
                    "ticker": "KXEARN-NONSTEM",
                    "series_ticker": "KXEARNINGS",
                    "category": "OTHER",
                    "title": "Mention Mild Trap",
                    "yes_bid_dollars": "0.4500",
                    "yes_ask_dollars": "0.4900",
                    "volume_fp": "3000.00",
                    "open_interest_fp": "800.00",
                    "rules_primary": "Exact literal word match, plurals only, Q&A vs prepared remarks.",
                },
                {
                    "ticker": "KXTRAP-TRIPLE",
                    "series_ticker": "KXOTHER",
                    "category": "OTHER",
                    "title": "Triple Rule Trap",
                    "yes_bid_dollars": "0.3500",
                    "yes_ask_dollars": "0.4500",
                    "volume_fp": "5000.00",
                    "open_interest_fp": "1000.00",
                    "rules_primary": (
                        "11:59 PM EST vs UTC cutoff; strictly above 50 (> 50); "
                        "exact literal non-stemming word match."
                    ),
                },
            ]
        }

        filtered = self.scanner.scan_payloads(
            kalshi_markets_payload=kalshi_payload,
            bankroll_usd=2_500.0,
            min_hazard_filter=0.40,
        )
        ids = [o.market_id for o in filtered]
        self.assertIn("KXHIGH-CLEAN", ids)
        self.assertIn("KXEARN-NONSTEM", ids)
        self.assertNotIn("KXTRAP-TRIPLE", ids)
        self.assertEqual(
            [o.rank_score for o in filtered],
            sorted([o.rank_score for o in filtered], reverse=True),
        )

        opps_small = self.scanner.scan_payloads(
            kalshi_markets_payload=kalshi_payload, bankroll_usd=2_500.0, min_hazard_filter=1.0
        )
        opps_large = self.scanner.scan_payloads(
            kalshi_markets_payload=kalshi_payload, bankroll_usd=100_000.0, min_hazard_filter=1.0
        )
        self.assertTrue(all(isinstance(o, ScannedMarketOpportunity) for o in opps_small))
        self.assertEqual(len(opps_small), 3)
        self.assertEqual(len(opps_large), 3)

        small_by_id = {o.market_id: o for o in opps_small}
        large_by_id = {o.market_id: o for o in opps_large}
        for mid in ("KXHIGH-CLEAN", "KXEARN-NONSTEM"):
            self.assertLess(large_by_id[mid].queue_decay_factor, small_by_id[mid].queue_decay_factor)
            self.assertLess(
                large_by_id[mid].adjusted_velocity_annual_pct,
                small_by_id[mid].adjusted_velocity_annual_pct,
            )
            self.assertLess(large_by_id[mid].rank_score, small_by_id[mid].rank_score)
        self.assertEqual(large_by_id["KXTRAP-TRIPLE"].adjusted_velocity_annual_pct, 0.0)
        self.assertEqual(small_by_id["KXTRAP-TRIPLE"].adjusted_velocity_annual_pct, 0.0)
        self.assertAlmostEqual(
            large_by_id["KXTRAP-TRIPLE"].rank_score,
            small_by_id["KXTRAP-TRIPLE"].rank_score,
            places=6,
        )

    async def test_scanner_live_mock_transport_and_e2e_trap_filtering(self) -> None:
        """
        Tier 3 & 4 Scenario 1: Uses `httpx.MockTransport` for 200 OK discovery and HTTP 500
        resilience, verifying clean Kalshi niche opportunities rank above `EST`/`UTC` & `UMA` traps.
        """
        def _handler_ok(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "kalshi" in url and "/events" in url:
                return httpx.Response(
                    200,
                    json={
                        "events": [
                            {
                                "event_ticker": "KXHIGHNY-26NOV29",
                                "series_ticker": "KXHIGHNY",
                                "mutually_exclusive": True,
                                "category": "WEATHER",
                            }
                        ]
                    },
                )
            if "kalshi" in url and "/markets" in url:
                return httpx.Response(
                    200,
                    json={
                        "markets": [
                            {
                                "ticker": "KXHIGHNY-26NOV29-B76",
                                "event_ticker": "KXHIGHNY-26NOV29",
                                "title": "NYC High Temp 75-76F",
                                "yes_bid_dollars": "0.4400",
                                "yes_ask_dollars": "0.4900",
                                "volume_fp": "4200.00",
                                "open_interest_fp": "950.00",
                                "rules_primary": "Official NWS Daily Climate Report for Central Park NYC.",
                            },
                            {
                                "ticker": "KXTRAP-EST-TWAP",
                                "event_ticker": "KXTRAP-26NOV29",
                                "title": "Trap EST vs UTC + TWAP",
                                "yes_bid_dollars": "0.4000",
                                "yes_ask_dollars": "0.5000",
                                "volume_fp": "4200.00",
                                "open_interest_fp": "950.00",
                                "rules_primary": (
                                    "Cutoff 11:59 PM EST vs 00:00 UTC midnight; "
                                    "CF BRTI 60s TWAP vs single-exchange 1m close; strictly above 50 (> 50)."
                                ),
                            },
                        ]
                    },
                )
            if "gamma-api.polymarket.com" in url:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": "poly-uma-trap",
                            "title": "Polymarket UMA Disputed",
                            "negRisk": True,
                            "negRiskMarketID": "0xnr",
                            "markets": [
                                {
                                    "conditionId": "0xpoly_disputed",
                                    "question": "Disputed cutoff 11:59 PM EST vs UTC?",
                                    "clobTokenIds": '["9101", "9102"]',
                                    "outcomes": '["Yes", "No"]',
                                    "outcomePrices": '["0.45", "0.55"]',
                                    "bestBid": 0.43,
                                    "bestAsk": 0.47,
                                    "volumeNum": 10000,
                                    "umaResolutionStatus": "disputed",
                                    "description": "UMA Optimistic Oracle; 11:59 PM EST vs UTC.",
                                }
                            ],
                        }
                    ],
                )
            return httpx.Response(404, json={"error": "not found"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_ok)) as client:
            res = await self.scanner.fetch_and_scan_live(bankroll_usd=2_500.0, limit=50, client=client)

        json.dumps(res, allow_nan=False)
        opps = res["opportunities"]
        self.assertGreaterEqual(len(opps), 2)
        clean_idx = next(i for i, o in enumerate(opps) if o["market_id"] == "KXHIGHNY-26NOV29-B76")
        uma_idx = next(i for i, o in enumerate(opps) if o["market_id"] == "0xpoly_disputed")
        self.assertLess(clean_idx, uma_idx)

        # HTTP 500 error resilience (partial or all-500 fails cleanly without unhandled exception)
        def _handler_500(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "upstream unavailable"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_500)) as err_client:
            err_res = await self.scanner.fetch_and_scan_live(bankroll_usd=2_500.0, limit=25, client=err_client)
        self.assertIsInstance(err_res, dict)
        self.assertEqual(err_res.get("opportunities", []), [])
        json.dumps(err_res, allow_nan=False)

        snap = build_default_scanner_snapshot(bankroll_usd=2_500.0)
        json.dumps(snap, allow_nan=False)
        self.assertEqual(snap["source"], "default_offline_snapshot")
        self.assertEqual(snap["errors"], [])
        self.assertIn("opportunities", snap)
        summary = snap["summary"]
        self.assertEqual(summary["total_markets"], 12)
        self.assertEqual(len(snap["opportunities"]), 12)
        self.assertGreaterEqual(summary["cross_venue_pairs"], 1)
        self.assertEqual(set(summary["by_strategy_family"].keys()), {f.value for f in StrategyFamily})
        self.assertTrue(all(cnt >= 1 for cnt in summary["by_strategy_family"].values()))
        self.assertEqual(set(summary["by_recommended_action"].keys()), {"ALLOW", "CAUTION_WIDEN", "REJECT_TRAP"})
        self.assertTrue(all(cnt >= 1 for cnt in summary["by_recommended_action"].values()))
        self.assertEqual(summary["top_market_id"], snap["opportunities"][0]["market_id"])
        self.assertAlmostEqual(summary["top_rank_score"], snap["opportunities"][0]["rank_score"], places=4)


# ══════════════════════════════════════════════════════════════════════════════
# 2. LIVE ORACLES & POD2-4 E2E TELEMETRY TESTS
# ══════════════════════════════════════════════════════════════════════════════


class LiveOraclesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.wx_decoder = MetarAsosDecoder()
        self.brti_agg = SyntheticBrtiAggregator()
        self.txt_norm = TranscriptAndNcaabNormalizer()

    def test_metar_asos_t_group_6h_24h_dsm_and_fcf_artifact(self) -> None:
        """
        Verifies exact METAR `T`-group tenth-Celsius decoding (`T02440117`, `T10150100`, `T10151042`,
        `T00001005`), 6h (`10261`, `20117`) & 24h (`402670111`) groups, `M02/M08` fallback,
        `DSM` `MAX`/`MIN`, and `74->73`, `69->70`, `76->75` `F->C->F` double-rounding artifacts.
        """
        t_obs = 1_764_400_000_000
        t_pub = 1_764_400_120_000

        # 1. Positive T02440117 + 10261 + 20117 + 402670111
        metar_pos = (
            "KJFK 291851Z 21012KT 10SM FEW050 24/12 A3002 "
            "RMK AO2 SLP165 T02440117 10261 20117 402670111"
        )
        d_pos = self.wx_decoder.decode_metar(metar_pos, observed_ts_ms=t_obs, published_ts_ms=t_pub)
        self.assertAlmostEqual(d_pos["temp_c"], 24.4, places=3)
        self.assertAlmostEqual(d_pos["temp_f"], 75.92, places=3)
        self.assertEqual(d_pos["temp_f_rounded"], 76)
        self.assertEqual(d_pos["fcf_displayed_f"], 75)
        self.assertEqual(d_pos["nws_fcf_artifact_f"], 75)
        self.assertEqual(d_pos["nws_fcf_delta_f"], -1)
        self.assertEqual(MetarAsosDecoder.nws_fcf_artifact_f(76), -1)
        self.assertAlmostEqual(d_pos["dewpoint_c"], 11.7, places=3)
        self.assertAlmostEqual(d_pos["dewpoint_f"], 53.06, places=3)
        self.assertAlmostEqual(d_pos["max_6h_f"], 78.98, places=2)
        self.assertAlmostEqual(d_pos["min_6h_f"], 53.06, places=2)
        self.assertAlmostEqual(d_pos["max_24h_f"], 80.06, places=2)
        self.assertAlmostEqual(d_pos["min_24h_f"], 51.98, places=2)

        # 2. Negative T10150100 + negative 6h 11005 / 21089
        metar_neg = (
            "KORD 290651Z 33018G25KT 10SM OVC025 M02/M08 A2985 "
            "RMK AO2 T10150100 11005 21089 410051089"
        )
        d_neg = self.wx_decoder.decode_metar(metar_neg, observed_ts_ms=t_obs, published_ts_ms=t_pub)
        self.assertAlmostEqual(d_neg["temp_c"], -1.5, places=3)
        self.assertAlmostEqual(d_neg["temp_f"], 29.30, places=3)
        self.assertEqual(d_neg["temp_f_rounded"], 29)
        self.assertAlmostEqual(d_neg["max_6h_f"], 31.10, places=2)
        self.assertAlmostEqual(d_neg["min_6h_f"], 15.98, places=2)

        # 3. Negative dewpoint T10151042 and zero boundary T00001005
        d_neg_dp = self.wx_decoder.decode_metar(
            "KORD 290751Z 33010KT 10SM CLR M02/M04 A2990 RMK AO2 T10151042",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertAlmostEqual(d_neg_dp["temp_c"], -1.5, places=3)
        self.assertAlmostEqual(d_neg_dp["dewpoint_c"], -4.2, places=3)
        self.assertAlmostEqual(d_neg_dp["dewpoint_f"], 24.44, places=2)

        d_zero = self.wx_decoder.decode_metar(
            "KORD 290851Z 33010KT 10SM CLR 00/M01 A2990 RMK AO2 T00001005",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertAlmostEqual(d_zero["temp_c"], 0.0, places=3)
        self.assertAlmostEqual(d_zero["temp_f"], 32.0, places=3)
        self.assertAlmostEqual(d_zero["dewpoint_c"], -0.5, places=3)
        self.assertAlmostEqual(d_zero["dewpoint_f"], 31.1, places=3)

        # 4. Partial METAR without RMK falls back to main-body M02/M08
        d_fallback = self.wx_decoder.decode_metar(
            "KORD 290951Z 33010KT 10SM SCT030 M02/M08 A2995",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertAlmostEqual(d_fallback["temp_c"], -2.0, places=3)
        self.assertAlmostEqual(d_fallback["temp_f"], 28.4, places=2)

        # 5. F -> C -> F double-rounding artifacts (74->73, 69->70, 76->75)
        for true_f, expected_disp in ((74, 73), (69, 70), (76, 75)):
            c_approx = (true_f - 32.0) * 5.0 / 9.0
            # Encode tenths Celsius near true_f
            sign_digit = "1" if c_approx < 0 else "0"
            ttt = f"{int(round(abs(c_approx) * 10)):03d}"
            raw_m = f"KJFK 291851Z 21010KT 10SM CLR 23/12 A3000 RMK AO2 T{sign_digit}{ttt}0120"
            dec = self.wx_decoder.decode_metar(raw_m, observed_ts_ms=t_obs, published_ts_ms=t_pub)
            self.assertEqual(dec["temp_f_rounded"], true_f)
            self.assertEqual(dec["fcf_displayed_f"], expected_disp)
            self.assertEqual(dec["nws_fcf_artifact_f"], expected_disp)
            self.assertEqual(dec["nws_fcf_delta_f"], expected_disp - true_f)
            self.assertEqual(MetarAsosDecoder.nws_fcf_artifact_f(true_f), expected_disp - true_f)

        # 6. DSM decode (text + wire format)
        dsm = self.wx_decoder.decode_dsm("DSM KJFK 2911 MAX 79 AT 1430 LST MIN 53 AT 0555 LST")
        self.assertEqual(dsm["max_temp_f"], 79)
        self.assertEqual(dsm["min_temp_f"], 53)
        self.assertEqual(dsm["max_time_lst"], "1430")
        self.assertEqual(dsm["min_time_lst"], "0555")

    def test_metar_m00_speci_wire_dsm_and_missing_dewpoint(self) -> None:
        """Verifies FMH-1 `M00` (-0.3°C & body-only), `SPECI`, wire `DSM`, and missing dewpoint `//` & `////`."""
        t_obs = 1_764_400_000_000
        t_pub = 1_764_400_060_000

        # 1. M00 with RMK T10031048 (-0.3°C) and body-only M00 (0.0°C, subzero flag preserved)
        d_m00 = self.wx_decoder.decode_metar(
            "KORD 291051Z 33010KT 10SM CLR M00/M05 A2995 RMK AO2 T10031048",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertEqual(d_m00["body_temp_c"], 0)
        self.assertTrue(d_m00["main_temp_is_subzero_m00"])
        self.assertEqual(d_m00["fmh1_body_code"], "M00")
        self.assertAlmostEqual(d_m00["temp_c"], -0.3, places=3)
        self.assertAlmostEqual(d_m00["temp_f"], 31.46, places=2)
        self.assertEqual(d_m00["temp_f_rounded"], 31)

        d_m00_body = self.wx_decoder.decode_metar(
            "KORD 291051Z 33010KT 10SM CLR M00/M05 A2995",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertEqual(d_m00_body["body_temp_c"], 0)
        self.assertTrue(d_m00_body["main_temp_is_subzero_m00"])
        self.assertAlmostEqual(d_m00_body["temp_c"], 0.0, places=3)

        # 2. SPECI special report header
        d_speci = self.wx_decoder.decode_metar(
            "SPECI KJFK 291915Z 22015G22KT 3SM -RA BKN012 25/22 A2998 RMK AO2 T02500220",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertEqual(d_speci["report_type"], "SPECI")
        self.assertEqual(d_speci["station_id"], "KJFK")
        self.assertEqual(d_speci["obs_hour_z"], 19)
        self.assertEqual(d_speci["obs_min_z"], 15)
        self.assertEqual(d_speci["temp_f_rounded"], 77)
        self.assertTrue(d_speci["has_t_group"])

        # 3. Wire-format DSM
        dsm_wire = self.wx_decoder.decode_dsm(
            "KJFK DS 2359 29/11 791430/ 530555/",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertEqual(dsm_wire["station_id"], "KJFK")
        self.assertEqual(dsm_wire["dsm_time_lst"], "2359")
        self.assertEqual(dsm_wire["dsm_date_dd_mm"], "29/11")
        self.assertEqual(dsm_wire["max_temp_f"], 79)
        self.assertEqual(dsm_wire["max_time_lst"], "1430")
        self.assertEqual(dsm_wire["min_temp_f"], 53)
        self.assertEqual(dsm_wire["min_time_lst"], "0555")
        dsm_evs = self.wx_decoder.to_telemetry_events(dsm_wire, pair_id="WX-JFK")
        self.assertEqual(len(dsm_evs), 1)
        self.assertEqual(dsm_evs[0].source, "ASOS_METAR")
        self.assertEqual(dsm_evs[0].payload["exact_running_high_f"], 79)

        # 4. Missing dewpoint `//` in body & `////` in T-group
        d_miss = self.wx_decoder.decode_metar(
            "KJFK 291951Z 21010KT 10SM CLR 18/// A3000",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertEqual(d_miss["body_temp_c"], 18)
        self.assertIsNone(d_miss["body_dewpoint_c"])
        self.assertIsNone(d_miss["dewpoint_c"])
        self.assertIsNone(d_miss["dewpoint_f"])

        d_miss_t = self.wx_decoder.decode_metar(
            "KJFK 291951Z 21010KT 10SM CLR 18/// A3000 RMK AO2 T0183////",
            observed_ts_ms=t_obs,
            published_ts_ms=t_pub,
        )
        self.assertAlmostEqual(d_miss_t["temp_c"], 18.3, places=3)
        self.assertIsNone(d_miss_t["dewpoint_c"])
        self.assertTrue(d_miss_t["has_t_group"])

    def test_coinbase_and_binance_perp_normalization(self) -> None:
        """Verifies Coinbase `ticker`/`l2update` `"0"` delete and Binance `bookTicker`/`aggTrade` `m` sign."""
        cb_ticker = self.brti_agg.normalize_coinbase_frame(
            {
                "type": "ticker",
                "product_id": "BTC-USD",
                "price": "95005.00",
                "best_bid": "95000.00",
                "best_bid_size": "3.0",
                "best_ask": "95010.00",
                "best_ask_size": "1.0",
                "time": "2026-11-29T07:00:00.000Z",
            }
        )
        self.assertAlmostEqual(cb_ticker["best_bid"], 95000.0, places=2)
        self.assertAlmostEqual(cb_ticker["best_ask"], 95010.0, places=2)

        # Feed an initial snapshot so spot_books["coinbase"] is populated, then apply l2update
        # where size="0" removes 95000.00, deleting nonexistent 94000.00 is a no-op, and 94995.00 becomes best_bid.
        self.brti_agg.normalize_coinbase_frame(
            {
                "type": "snapshot",
                "product_id": "BTC-USD",
                "ts_ms": 1_764_400_000_100,
                "bids": [["95000.00", "3.0"], ["94990.00", "2.0"]],
                "asks": [["95010.00", "1.0"]],
            }
        )
        cb_l2 = self.brti_agg.normalize_coinbase_frame(
            {
                "type": "l2update",
                "product_id": "BTC-USD",
                "time": "2026-11-29T07:00:00.250Z",
                "changes": [
                    ["buy", "95000.00", "0"],
                    ["buy", "94000.00", "0"],
                    ["buy", "94995.00", "2.0"],
                ],
            }
        )
        self.assertEqual(cb_l2["type"], "l2update")
        self.assertTrue(cb_l2["changes"][0]["delete"])
        bids_map, _ = self.brti_agg.spot_books["coinbase"]
        self.assertNotIn(95000.0, bids_map)
        self.assertNotIn(94000.0, bids_map)
        self.assertAlmostEqual(max(bids_map.keys()), 94995.0, places=2)
        self.assertAlmostEqual(
            self.brti_agg.compute_brti_proxy_tick(observed_ts_ms=cb_l2["observed_ts_ms"])["best_bid"],
            94995.0,
            places=2,
        )

        bn_book = self.brti_agg.normalize_binance_perp_frame(
            {
                "e": "bookTicker",
                "s": "BTCUSDT",
                "b": "95010.00",
                "B": "4.00",
                "a": "95014.00",
                "A": "1.00",
                "T": 1_764_400_000_095,
                "E": 1_764_400_000_100,
            }
        )
        self.assertAlmostEqual(bn_book["perp_mid"], 95012.0, places=4)
        self.assertAlmostEqual(bn_book["perp_obi_signed"], 0.60, places=6)

        bn_sell = self.brti_agg.normalize_binance_perp_frame(
            {
                "e": "aggTrade",
                "s": "BTCUSDT",
                "p": "95010.00",
                "q": "2.50",
                "m": True,
                "T": 1_764_400_000_200,
                "E": 1_764_400_000_205,
            }
        )
        self.assertEqual(bn_sell["taker_side"], "SELL")
        self.assertEqual(bn_sell["sign"], -1)
        self.assertAlmostEqual(bn_sell["qty"], 2.50, places=4)
        self.assertAlmostEqual(bn_sell["signed_qty"], -2.50, places=4)

        bn_buy = self.brti_agg.normalize_binance_perp_frame(
            {
                "e": "aggTrade",
                "s": "BTCUSDT",
                "p": "95014.00",
                "q": "1.25",
                "m": False,
                "T": 1_764_400_000_300,
                "E": 1_764_400_000_305,
            }
        )
        self.assertEqual(bn_buy["taker_side"], "BUY")
        self.assertEqual(bn_buy["sign"], 1)
        self.assertAlmostEqual(bn_buy["qty"], 1.25, places=4)
        self.assertAlmostEqual(bn_buy["signed_qty"], 1.25, places=4)

    def test_synthetic_brti_1hz_obi_microprice_and_rbv_parity(self) -> None:
        """
        Verifies `0.00 bps` Stoikov OBI parity (`S_eff == 95010.8000`), 1Hz integer-second
        bucketing, `0.5%` outlier quote exclusion, RBV/RJ decomposition, and single-tick safety.
        """
        expected_s_eff = Btc15mExactKernelPricer.stoikov_perp_spot_microprice(
            spot_bid=95000.0,
            spot_ask=95010.0,
            spot_bid_size=3.0,
            spot_ask_size=1.0,
            perp_mid=95012.0,
            perp_obi_signed=0.60,
            perp_lead_weight=0.30,
        )
        self.assertAlmostEqual(expected_s_eff, 95010.8000, places=4)

        agg = SyntheticBrtiAggregator()
        # Use Coinbase snapshot with >=1.0 BTC depth & +1.04% outlier ask (96000.00) to exercise 0.5% outlier exclusion
        agg.normalize_coinbase_frame(
            {
                "type": "snapshot",
                "product_id": "BTC-USD",
                "ts_ms": 1_764_400_000_000,
                "bids": [["95000.00", "3.0"], ["94995.00", "2.0"]],
                "asks": [["95010.00", "1.0"], ["96000.00", "5.0"]],
            }
        )
        agg.normalize_binance_perp_frame(
            {
                "e": "bookTicker",
                "s": "BTCUSDT",
                "b": "95010.00",
                "B": "4.00",
                "a": "95014.00",
                "A": "1.00",
                "T": 1_764_400_000_000,
                "E": 1_764_400_000_005,
            }
        )

        # Single-tick window must not raise ZeroDivisionError and must exclude 96000.00 outlier ask
        tick0 = agg.compute_brti_proxy_tick(
            observed_ts_ms=1_764_400_000_500,
            published_ts_ms=1_764_400_000_505,
        )
        self.assertAlmostEqual(tick0["obi_microprice"], 95010.8000, places=4)
        self.assertAlmostEqual(tick0["utilized_depth_btc"], 1.0, places=4)
        self.assertAlmostEqual(tick0["brti_proxy_price"], 95005.0, places=4)
        self.assertLess(tick0["brti_proxy_price"], 95100.0)

        # Multi-print ticks inside seconds 1000, 1001 -> 1Hz buckets keep latest per second
        for sub_ms, px in (
            (1_764_400_000_100, 95000.0),
            (1_764_400_000_900, 95010.0),
            (1_764_400_001_200, 95020.0),
            (1_764_400_001_800, 95030.0),
        ):
            agg.normalize_coinbase_frame(
                {
                    "type": "snapshot",
                    "product_id": "BTC-USD",
                    "ts_ms": sub_ms,
                    "bids": [[f"{px - 2.0:.2f}", "2.0"]],
                    "asks": [[f"{px + 2.0:.2f}", "2.0"]],
                }
            )
            agg.normalize_binance_perp_frame(
                {
                    "e": "bookTicker",
                    "s": "BTCUSDT",
                    "b": f"{px:.2f}",
                    "B": "2.00",
                    "a": f"{px:.2f}",
                    "A": "2.00",
                    "T": sub_ms,
                    "E": sub_ms + 2,
                }
            )
            agg.compute_brti_proxy_tick(observed_ts_ms=sub_ms)

        # 3rd second (1002): update books once and emit TelemetryEvent (calls compute_brti_proxy_tick internally)
        agg.normalize_coinbase_frame(
            {
                "type": "snapshot",
                "product_id": "BTC-USD",
                "ts_ms": 1_764_400_002_500,
                "bids": [["95038.00", "2.0"]],
                "asks": [["95042.00", "2.0"]],
            }
        )
        agg.normalize_binance_perp_frame(
            {
                "e": "bookTicker",
                "s": "BTCUSDT",
                "b": "95040.00",
                "B": "2.00",
                "a": "95040.00",
                "A": "2.00",
                "T": 1_764_400_002_500,
                "E": 1_764_400_002_502,
            }
        )
        ev = agg.to_telemetry_event(
            pair_id="KXBTC15M-95000",
            strike=95_000.0,
            observed_ts_ms=1_764_400_002_500,
            published_ts_ms=1_764_400_002_520,
            recv_ns=1_764_400_002_520_000_000,
        )
        self.assertEqual(ev.source, "CF_BRTI_TICK")
        self.assertGreaterEqual(ev.published_ts_ms, ev.observed_ts_ms)
        self.assertEqual(ev.payload["prints_1hz_count"], 3)
        self.assertEqual(len(agg.brti_ticks_ns), 6)
        self.assertGreater(ev.payload["rv_total"], 0.0)
        self.assertGreater(ev.payload["bv_continuous"], 0.0)
        for k in ("spot_price", "strike", "sigma_per_sqrt_sec", "obi_microprice", "jump_ratio", "rv_total", "bv_continuous"):
            self.assertIn(k, ev.payload)

    def test_transcript_and_ncaab_normalizers_and_anti_lookahead(self) -> None:
        """Verifies `EARNINGS_TRANSCRIPT`, `NCAAB_RATINGS`, `NCAAB_CLOCK`, `TelemetryEvent` `ValueError`, and decoder clamp."""
        # Raw TelemetryEvent anti-lookahead invariant
        with self.assertRaises(ValueError):
            TelemetryEvent(
                pair_id="WX-TEST",
                source="ASOS_METAR",
                observed_ts_ms=2_000,
                published_ts_ms=1_999,
                recv_ns=2_000_000_000,
            )

        # Decoder anti-lookahead clamping when caller supplies published_ts_ms < observed_ts_ms
        clamped = self.wx_decoder.decode_metar(
            "KJFK 291851Z 21010KT 10SM CLR 24/12 A3002 RMK AO2 T02440117",
            observed_ts_ms=1_764_400_000_000,
            published_ts_ms=1_764_399_990_000,
        )
        self.assertGreaterEqual(clamped["published_ts_ms"], clamped["observed_ts_ms"])
        self.assertEqual(clamped["published_ts_ms"], 1_764_400_000_000)

        tr_ev = self.txt_norm.normalize_earnings_transcript_chunk(
            pair_id="KXEARN-NVDA",
            observed_ts_ms=1_764_400_000_000,
            published_ts_ms=1_764_400_000_400,
            recv_ns=1_764_400_000_400_000_000,
            snippet="New tariffs could weigh on margins.",
            prepared_remarks_prob=0.60,
            prepared_fraction_elapsed=0.50,
            qa_expected_questions=10.0,
            qa_per_question_prob=0.02,
            qa_questions_elapsed=0.0,
        )
        self.assertEqual(tr_ev.source, "EARNINGS_TRANSCRIPT")
        self.assertEqual(tr_ev.payload["snippet"], "New tariffs could weigh on margins.")
        self.assertAlmostEqual(tr_ev.payload["prepared_remarks_prob"], 0.60, places=4)

        rat_ev = self.txt_norm.normalize_ncaab_ratings(
            pair_id="NCAAB-MICH-VILL",
            observed_ts_ms=1_764_400_000_000,
            published_ts_ms=1_764_400_000_200,
            recv_ns=1_764_400_000_200_000_000,
            days_since_tipoff=7,
            team_a_evanmiya_em=18.0,
            team_a_kenpom_em=8.0,
            team_a_torvik_em=17.0,
            portal_turnover_frac=0.75,
            team_b_adj_oe=105.0,
            team_b_adj_de=102.0,
        )
        self.assertEqual(rat_ev.source, "NCAAB_RATINGS")
        self.assertEqual(rat_ev.payload["days_since_tipoff"], 7)

        clk_ev = self.txt_norm.normalize_ncaab_clock(
            pair_id="NCAAB-MICH-VILL",
            observed_ts_ms=1_764_400_010_000,
            published_ts_ms=1_764_400_010_100,
            recv_ns=1_764_400_010_100_000_000,
            minutes_remaining=4.0,
            lead_a=-10.0,
        )
        self.assertEqual(clk_ev.source, "NCAAB_CLOCK")
        self.assertAlmostEqual(clk_ev.payload["minutes_remaining"], 4.0, places=4)

    async def test_e2e_weather_metar_dsm_to_pod4_and_parquet_replay(self) -> None:
        """
        Tier 4 Scenario 2: JFK METAR (`T02440117` + `10261` -> `79F`) + NWS `75F` -> `UnifiedEventBus`
        -> `Pod4WeatherAsosStrategy` (`dead_temp_no_sweeps >= 1`) + `ParquetTickRecorder` roundtrip.
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "wx.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                guardian = RiskGuardian(sim, bus, portfolio)
                guardian.attach_to_bus()

                slate = EventSlateState("KXHIGH-JFK", "NYC High Temp", category="WEATHER", mutually_exclusive=True)
                leg_lo = slate.add_leg(
                    MarketInstrument("WX-LE73", "KXHIGHNY-B73", "<= 73F", category="WEATHER", slate_id="KXHIGH-JFK", strike_floor=None, strike_cap=73.0)
                )
                leg_mid = slate.add_leg(
                    MarketInstrument("WX-74-76", "KXHIGHNY-B75", "74-76F", category="WEATHER", slate_id="KXHIGH-JFK", strike_floor=74.0, strike_cap=76.0)
                )
                leg_hi = slate.add_leg(
                    MarketInstrument("WX-GE77", "KXHIGHNY-T77", ">= 77F", category="WEATHER", slate_id="KXHIGH-JFK", strike_floor=77.0, strike_cap=None)
                )
                bus.register_slate(slate)

                pod4 = Pod4WeatherAsosStrategy(guardian, portfolio, clip_contracts=15)
                bus.subscribe_universal(pod4.on_event)

                rec = ParquetTickRecorder(Path(tmp) / "wx_ticks", flush_every=50)
                t0_ms = 1_764_400_000_000
                snaps = [
                    L2SnapshotEvent("WX-LE73", Venue.KALSHI, ((15.0, 50.0),), ((18.0, 50.0),), t0_ms, t0_ms * 1_000_000, seq=1),
                    L2SnapshotEvent("WX-74-76", Venue.KALSHI, ((45.0, 50.0),), ((48.0, 50.0),), t0_ms, (t0_ms + 1) * 1_000_000, seq=1),
                    L2SnapshotEvent("WX-GE77", Venue.KALSHI, ((34.0, 50.0),), ((37.0, 50.0),), t0_ms, (t0_ms + 2) * 1_000_000, seq=1),
                ]
                for s in snaps:
                    rec.record(s)
                    await bus.publish(s)
                self.assertTrue(slate.all_synced())

                raw_metar = "KJFK 291851Z 24010KT 10SM FEW050 24/12 A3012 RMK AO2 T02440117 10261"
                decoded_metar = self.wx_decoder.decode_metar(
                    raw_metar,
                    observed_ts_ms=t0_ms + 5_000,
                    published_ts_ms=t0_ms + 10_000,
                    pair_id="KXHIGH-JFK",
                    remaining_peak_mean_f=75.0,
                    remaining_peak_sd_f=1.2,
                )
                tel_events = self.wx_decoder.to_telemetry_events(
                    decoded_metar,
                    pair_id="KXHIGH-JFK",
                    recv_ns=(t0_ms + 10_000) * 1_000_000,
                    emit_nws_5min_mirror=True,
                )
                self.assertEqual(len(tel_events), 2)
                self.assertEqual([tev.source for tev in tel_events], ["ASOS_METAR", "NWS_5MIN"])
                for tev in tel_events:
                    rec.record(tev)
                    await bus.publish(tev)

                self.assertGreaterEqual(pod4.dead_temp_no_sweeps, 1)
                self.assertIsNotNone(leg_lo.latest_telemetry.get("ASOS_METAR"))
                self.assertIsNotNone(leg_mid.latest_telemetry.get("ASOS_METAR"))
                self.assertIsNotNone(leg_hi.latest_telemetry.get("ASOS_METAR"))
                self.assertIsNotNone(leg_lo.latest_telemetry.get("NWS_5MIN"))
                self.assertIsNotNone(leg_mid.latest_telemetry.get("NWS_5MIN"))
                self.assertIsNotNone(leg_hi.latest_telemetry.get("NWS_5MIN"))

                rec.flush()
                replayed = list(ParquetReplayReader(Path(tmp) / "wx_ticks").iter_events())
                self.assertEqual(len(replayed), len(snaps) + len(tel_events))
            finally:
                store.close()

    async def test_e2e_transcript_and_ncaab_to_pod3_pod2(self) -> None:
        """Tier 3 E2E: `TranscriptAndNcaabNormalizer` drives `Pod3EarningsMentionStrategy` and `Pod2NcaabPortalMakerStrategy`."""
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "pods.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                guardian = RiskGuardian(sim, bus, portfolio)
                guardian.attach_to_bus()

                # Pod3 setup
                sm_earn = SingleMarketState(
                    MarketInstrument("KXEARN-NVDA-INF", "KXEARN-NVDA-INFL", "NVDA inflation", category="OTHER")
                )
                bus.register_market(sm_earn)
                pod3 = Pod3EarningsMentionStrategy(guardian, portfolio, target_words={"KXEARN-NVDA-INF": "inflation"}, clip_contracts=20)
                bus.subscribe_universal(pod3.on_event)

                # Pod2 setup
                sm_cbb = SingleMarketState(
                    MarketInstrument("NCAAB-MICH-VILL", "KXNCAAMBGAME-TEST", "Michigan vs Villanova", category="NCAAB")
                )
                bus.register_market(sm_cbb)
                pod2 = Pod2NcaabPortalMakerStrategy(guardian, portfolio, quote_contracts=15)
                bus.subscribe_universal(pod2.on_event)

                t0_ms = 1_764_400_000_000
                await bus.publish(
                    L2SnapshotEvent("KXEARN-NVDA-INF", Venue.KALSHI, ((36.0, 90.0),), ((39.0, 90.0),), t0_ms, t0_ms * 1_000_000, seq=1)
                )
                await bus.publish(
                    L2SnapshotEvent("NCAAB-MICH-VILL", Venue.KALSHI, ((20.0, 100.0),), ((22.0, 100.0),), t0_ms, (t0_ms + 1) * 1_000_000, seq=1)
                )

                # Pod3: False morphology ("inflationary") blocked, then exact ("inflation") sniped
                ev_false = self.txt_norm.normalize_earnings_transcript_chunk(
                    pair_id="KXEARN-NVDA-INF",
                    observed_ts_ms=t0_ms + 1_000,
                    published_ts_ms=t0_ms + 1_100,
                    recv_ns=(t0_ms + 1_100) * 1_000_000,
                    snippet="Macro inflationary pressures remain mild.",
                    prepared_remarks_prob=0.60,
                    prepared_fraction_elapsed=0.50,
                    qa_expected_questions=10.0,
                    qa_per_question_prob=0.02,
                    qa_questions_elapsed=0.0,
                )
                await bus.publish(ev_false)
                self.assertEqual(pod3.false_morphology_blocks, 1)
                self.assertEqual(pod3.verified_yes_snipes, 0)
                self.assertGreaterEqual(pod3.silence_decay_quotes, 1)

                ev_hit = self.txt_norm.normalize_earnings_transcript_chunk(
                    pair_id="KXEARN-NVDA-INF",
                    observed_ts_ms=t0_ms + 2_000,
                    published_ts_ms=t0_ms + 2_100,
                    recv_ns=(t0_ms + 2_100) * 1_000_000,
                    snippet="Supply chain inflation is zero.",
                    prepared_remarks_prob=0.60,
                    prepared_fraction_elapsed=0.70,
                    qa_expected_questions=10.0,
                    qa_per_question_prob=0.02,
                    qa_questions_elapsed=0.0,
                )
                await bus.publish(ev_hit)
                self.assertEqual(pod3.verified_yes_snipes, 1)

                # Pod2: ratings + early clock -> maker quotes; late clock -> Prelec fade
                ev_rat = self.txt_norm.normalize_ncaab_ratings(
                    pair_id="NCAAB-MICH-VILL",
                    observed_ts_ms=t0_ms + 3_000,
                    published_ts_ms=t0_ms + 3_100,
                    recv_ns=(t0_ms + 3_100) * 1_000_000,
                    days_since_tipoff=7,
                    team_a_evanmiya_em=18.0,
                    team_a_kenpom_em=8.0,
                    team_a_torvik_em=17.0,
                    portal_turnover_frac=0.75,
                    team_b_adj_oe=105.0,
                    team_b_adj_de=102.0,
                )
                ev_clk_early = self.txt_norm.normalize_ncaab_clock(
                    pair_id="NCAAB-MICH-VILL",
                    observed_ts_ms=t0_ms + 3_200,
                    published_ts_ms=t0_ms + 3_300,
                    recv_ns=(t0_ms + 3_300) * 1_000_000,
                    minutes_remaining=25.0,
                    lead_a=4.0,
                )
                await bus.publish(ev_rat)
                await bus.publish(ev_clk_early)
                self.assertGreaterEqual(pod2.maker_quotes_posted, 1)

                ev_clk_late = self.txt_norm.normalize_ncaab_clock(
                    pair_id="NCAAB-MICH-VILL",
                    observed_ts_ms=t0_ms + 4_000,
                    published_ts_ms=t0_ms + 4_100,
                    recv_ns=(t0_ms + 4_100) * 1_000_000,
                    minutes_remaining=3.5,
                    lead_a=-12.0,
                )
                await bus.publish(ev_clk_late)
                self.assertEqual(pod2.late_game_fades, 1)
            finally:
                store.close()

    async def test_live_oracle_poller_metar_and_crypto_streams(self) -> None:
        """
        Verifies `LiveOraclePoller` (`poll_metar_once` JSON/text + anti-lookahead clamp +
        station filter + HTTP 500, `ingest_coinbase_stream`, `ingest_binance_perp_stream`)
        with `UnifiedEventBus` and `ParquetTickRecorder` / `ParquetReplayReader` count parity.
        """
        async def _iter_dict_frames(frames: List[dict]) -> AsyncIterator[dict]:
            for item in frames:
                yield item

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp) / "poller_ticks"
            bus = UnifiedEventBus()
            slate = EventSlateState("KXHIGH-JFK", "NYC High Temp", category="WEATHER", mutually_exclusive=True)
            slate.add_leg(MarketInstrument("WX-76", "KXHIGHNY-B76", "76F", category="WEATHER", slate_id="KXHIGH-JFK"))
            bus.register_slate(slate)
            bus.register_market(
                SingleMarketState(
                    MarketInstrument("KXBTC15M-95K", "KXBTC15M-95K", "BTC >= 95k", category="CRYPTO_15M")
                )
            )
            rec = ParquetTickRecorder(rec_dir, flush_every=100)

            now_ms = 1_764_400_000_000
            seen_params: List[dict] = []

            def _metar_json_handler(request: httpx.Request) -> httpx.Response:
                seen_params.append(dict(request.url.params))
                return httpx.Response(
                    200,
                    json=[
                        {
                            "icaoId": "KJFK",
                            # Future obsTime > now_ms exercises anti-lookahead clamp published_ts_ms >= observed_ts_ms
                            "obsTime": now_ms + 60_000,
                            "rawOb": "KJFK 291851Z 21010KT 10SM CLR 24/12 A3000 RMK AO2 T02440117",
                        },
                        {
                            "icaoId": "KLAX",
                            "obsTime": now_ms,
                            "rawOb": "KLAX 291851Z 25008KT 10SM CLR 22/10 A3000 RMK AO2 T02200100",
                        },
                    ],
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(_metar_json_handler)) as client:
                poller = LiveOraclePoller(bus, recorder=rec, http_client=client)
                evs_json = await poller.poll_metar_once({"KJFK": "KXHIGH-JFK"}, now_ms=now_ms)

            self.assertEqual(len(seen_params), 1)
            self.assertEqual(seen_params[0]["ids"], "KJFK")
            self.assertEqual(seen_params[0]["format"], "json")
            self.assertEqual(len(evs_json), 1)
            self.assertEqual(evs_json[0].source, "ASOS_METAR")
            self.assertEqual(evs_json[0].pair_id, "KXHIGH-JFK")
            self.assertEqual(evs_json[0].observed_ts_ms, now_ms + 60_000)
            self.assertGreaterEqual(evs_json[0].published_ts_ms, evs_json[0].observed_ts_ms)
            self.assertIsNotNone(slate.latest_telemetry.get("ASOS_METAR"))

            # Plain-text METAR response fallback
            def _metar_txt_handler(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    text="KJFK 291951Z 21010KT 10SM CLR 24/12 A3000 RMK AO2 T02440117\n",
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(_metar_txt_handler)) as client_txt:
                poller_txt = LiveOraclePoller(bus, recorder=rec, http_client=client_txt)
                evs_txt = await poller_txt.poll_metar_once({"KJFK": "KXHIGH-JFK"}, now_ms=now_ms + 120_000)
            self.assertEqual(len(evs_txt), 1)
            self.assertEqual(evs_txt[0].source, "ASOS_METAR")

            # HTTP 500 raises httpx.HTTPStatusError
            def _metar_500_handler(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(500, json={"error": "upstream down"})

            async with httpx.AsyncClient(transport=httpx.MockTransport(_metar_500_handler)) as client_500:
                poller_500 = LiveOraclePoller(bus, recorder=rec, http_client=client_500)
                with self.assertRaises(httpx.HTTPStatusError):
                    await poller_500.poll_metar_once({"KJFK": "KXHIGH-JFK"}, now_ms=now_ms)

            # Coinbase stream: emit_only_on_new_second=True deduplicates same-second frames while mutating book
            cb_frames = [
                {
                    "type": "snapshot",
                    "product_id": "BTC-USD",
                    "ts_ms": now_ms + 100,
                    "bids": [["95000.00", "2.0"]],
                    "asks": [["95004.00", "2.0"]],
                },
                {
                    "type": "l2update",
                    "product_id": "BTC-USD",
                    "ts_ms": now_ms + 700,
                    "changes": [["buy", "95001.00", "2.5"]],
                },
                {
                    "type": "l2update",
                    "product_id": "BTC-USD",
                    "ts_ms": now_ms + 1_200,
                    "changes": [["buy", "95002.00", "2.5"]],
                },
            ]
            cb_evs = await poller.ingest_coinbase_stream(
                _iter_dict_frames(cb_frames),
                pair_id="KXBTC15M-95K",
                strike=95_000.0,
                emit_only_on_new_second=True,
            )
            self.assertEqual(len(cb_evs), 2)
            self.assertTrue(all(ev.source == "CF_BRTI_TICK" and ev.pair_id == "KXBTC15M-95K" for ev in cb_evs))
            self.assertIn(95001.0, poller.brti_aggregator.spot_books["coinbase"][0])

            # emit_only_on_new_second=False emits every frame in the same second
            cb_same_sec = [
                {
                    "type": "l2update",
                    "product_id": "BTC-USD",
                    "ts_ms": now_ms + 2_100,
                    "changes": [["buy", "95003.00", "2.5"]],
                },
                {
                    "type": "l2update",
                    "product_id": "BTC-USD",
                    "ts_ms": now_ms + 2_600,
                    "changes": [["sell", "95005.00", "2.5"]],
                },
            ]
            cb_evs_all = await poller.ingest_coinbase_stream(
                _iter_dict_frames(cb_same_sec),
                pair_id="KXBTC15M-95K",
                strike=95_000.0,
                emit_only_on_new_second=False,
            )
            self.assertEqual(len(cb_evs_all), 2)

            # Binance perp stream: emit_on_book=False updates state quietly; emit_on_book=True emits CF_BRTI_TICK
            bn_silent = await poller.ingest_binance_perp_stream(
                _iter_dict_frames(
                    [
                        {
                            "e": "bookTicker",
                            "s": "BTCUSDT",
                            "b": "95000.00",
                            "B": "3.0",
                            "a": "95004.00",
                            "A": "1.0",
                            "T": now_ms + 3_000,
                            "E": now_ms + 3_002,
                        },
                        {
                            "e": "aggTrade",
                            "s": "BTCUSDT",
                            "p": "95000.00",
                            "q": "1.5",
                            "m": True,
                            "T": now_ms + 3_050,
                            "E": now_ms + 3_052,
                        },
                    ]
                ),
                pair_id="KXBTC15M-95K",
                strike=95_000.0,
                emit_on_book=False,
            )
            self.assertEqual(bn_silent, [])
            self.assertAlmostEqual(poller.brti_aggregator.perp_mid or 0.0, 95002.0, places=4)
            self.assertAlmostEqual(poller.brti_aggregator.perp_obi_signed, 0.50, places=6)
            self.assertAlmostEqual(poller.brti_aggregator.perp_signed_trade_flow, -1.5, places=6)

            bn_emit = await poller.ingest_binance_perp_stream(
                _iter_dict_frames(
                    [
                        {
                            "e": "bookTicker",
                            "s": "BTCUSDT",
                            "b": "95002.00",
                            "B": "4.0",
                            "a": "95006.00",
                            "A": "1.0",
                            "T": now_ms + 3_100,
                            "E": now_ms + 3_102,
                        }
                    ]
                ),
                pair_id="KXBTC15M-95K",
                strike=95_000.0,
                emit_on_book=True,
            )
            self.assertEqual(len(bn_emit), 1)
            self.assertEqual(bn_emit[0].source, "CF_BRTI_TICK")
            self.assertAlmostEqual(bn_emit[0].payload["perp_obi_signed"], 0.60, places=6)

            rec.flush()
            replayed = list(ParquetReplayReader(rec_dir).iter_events())
            total_emitted = len(evs_json) + len(evs_txt) + len(cb_evs) + len(cb_evs_all) + len(bn_emit)
            self.assertEqual(len(replayed), total_emitted)


# ══════════════════════════════════════════════════════════════════════════════
# 3. VPIN TOXICITY, SLATE COMPLETENESS, DISPERSION/ZQ & RISK GUARDIAN TESTS
# ══════════════════════════════════════════════════════════════════════════════


class MicrostructureToxicityAndRiskTests(unittest.IsolatedAsyncioTestCase):
    def test_vpin_bvc_direct_aggressor_and_blended_exact_parity(self) -> None:
        """
        Verifies dynamic-`sigma_dp` BVC (`0.0`, `~1.0` monotonic drift, `0.68268949` for `window_n=1` &
        `window_n=4`, pure-BVC `0.42135040` vs blended `0.34134475`), `direct_aggressor` `0.700000` +
        trade-splitting across `V_bar`, `blended` `0.300000`, and `spread_multiplier_from_cdf`.
        """
        # 1. BVC zero imbalance & extreme monotonic-drift imbalance
        bucket_fields = {f.name for f in dataclasses.fields(VpinBucket)}
        self.assertTrue(
            {
                "bucket_index",
                "volume",
                "buy_volume",
                "sell_volume",
                "imbalance",
                "price_open",
                "price_close",
            }.issubset(bucket_fields)
        )
        eng_zero = VpinToxicityEngine(bucket_volume=100.0, window_n=2, classification_mode="bvc")
        eng_zero.ingest_trade(price=100.0, volume=100.0)
        eng_zero.ingest_trade(price=100.0, volume=100.0)
        ev_zero = eng_zero.evaluate()
        self.assertIsInstance(ev_zero, VpinEvaluation)
        self.assertAlmostEqual(ev_zero.vpin, 0.0, places=6)

        eng_ext = VpinToxicityEngine(bucket_volume=100.0, window_n=2, classification_mode="bvc")
        eng_ext.ingest_trade(price=100.0, volume=50.0)
        eng_ext.ingest_trade(price=101.0, volume=50.0)
        eng_ext.ingest_trade(price=102.01, volume=100.0)
        ev_ext = eng_ext.evaluate()
        self.assertAlmostEqual(ev_ext.sigma_dp, 0.007071, places=6)
        self.assertGreater(ev_ext.vpin, 0.9999)
        self.assertLessEqual(ev_ext.vpin, 1.0)
        self.assertTrue(ev_ext.should_pull_quotes)

        # 2. Exact 1-sigma BVC parity: erf(1/sqrt(2)) = 0.68268949 on both single-bucket (window_n=1)
        #    and multi-bucket ddof=1 (window_n=4 with dps=[-1, +1, +1, +1] -> sigma_dp=1.0)
        eng_1s_single = VpinToxicityEngine(bucket_volume=100.0, window_n=1, classification_mode="bvc")
        eng_1s_single.ingest_trade(price=100.0, volume=50.0)
        eng_1s_single.ingest_trade(price=101.0, volume=50.0)
        ev_1s_single = eng_1s_single.evaluate()
        self.assertAlmostEqual(ev_1s_single.sigma_dp, 1.0, places=6)
        self.assertAlmostEqual(ev_1s_single.vpin, math.erf(1.0 / math.sqrt(2.0)), places=6)
        self.assertAlmostEqual(ev_1s_single.vpin, 0.68268949, places=6)

        eng_1s = VpinToxicityEngine(bucket_volume=100.0, window_n=4, classification_mode="bvc")
        eng_1s.ingest_trade(price=101.0, volume=50.0)
        eng_1s.ingest_trade(price=100.0, volume=50.0)
        eng_1s.ingest_trade(price=101.0, volume=100.0)
        eng_1s.ingest_trade(price=102.0, volume=100.0)
        eng_1s.ingest_trade(price=103.0, volume=100.0)
        ev_1s = eng_1s.evaluate()
        self.assertAlmostEqual(ev_1s.sigma_dp, 1.0, places=6)
        self.assertAlmostEqual(ev_1s.vpin, math.erf(1.0 / math.sqrt(2.0)), places=6)
        self.assertAlmostEqual(ev_1s.vpin, 0.68268949, places=6)

        # Pure-BVC half-flat 2-bucket sequence: dps=[0.0, 1.0] -> sigma_dp=1/sqrt(2) -> 0.5*erf(1.0)=0.42135040
        eng_half_bvc = VpinToxicityEngine(bucket_volume=100.0, window_n=2, classification_mode="bvc")
        eng_half_bvc.ingest_trade(price=100.0, volume=100.0)
        eng_half_bvc.ingest_trade(price=101.0, volume=100.0)
        ev_half_bvc = eng_half_bvc.evaluate()
        self.assertAlmostEqual(ev_half_bvc.sigma_dp, 1.0 / math.sqrt(2.0), places=6)
        self.assertAlmostEqual(ev_half_bvc.vpin, 0.5 * math.erf(1.0), places=6)
        self.assertAlmostEqual(ev_half_bvc.vpin, 0.42135040, places=6)

        # Exact 0.5 * erf(1/sqrt(2)) = 0.34134475 via 50/50 blended aggressor + 1-sigma BVC
        eng_half = VpinToxicityEngine(
            bucket_volume=100.0, window_n=1, classification_mode="blended", aggressor_weight=0.5
        )
        eng_half.ingest_trade(price=100.0, volume=50.0, aggressor_side="BUY")
        eng_half.ingest_trade(price=101.0, volume=50.0, aggressor_side="SELL")
        ev_half = eng_half.evaluate()
        self.assertAlmostEqual(ev_half.vpin, 0.5 * math.erf(1.0 / math.sqrt(2.0)), places=6)
        self.assertAlmostEqual(ev_half.vpin, 0.34134475, places=6)

        # 3. Direct aggressor 0.700000 & trade-splitting across V_bar
        eng_dir = VpinToxicityEngine(bucket_volume=100.0, window_n=2, classification_mode="direct_aggressor")
        eng_dir.ingest_trade(price=50.0, volume=80.0, aggressor_side="BUY")
        eng_dir.ingest_trade(price=50.0, volume=20.0, aggressor_side="SELL")
        eng_dir.ingest_trade(price=50.0, volume=90.0, aggressor_side="BUY")
        eng_dir.ingest_trade(price=50.0, volume=10.0, aggressor_side="SELL")
        ev_dir = eng_dir.evaluate()
        self.assertAlmostEqual(ev_dir.vpin, 0.700000, places=6)
        self.assertTrue(ev_dir.should_pull_quotes)

        eng_split = VpinToxicityEngine(bucket_volume=100.0, window_n=2, classification_mode="direct_aggressor")
        closed_split = eng_split.ingest_trade(price=50.0, volume=250.0, aggressor_side="BUY")
        self.assertEqual(len(closed_split), 2)
        ev_split = eng_split.evaluate()
        self.assertEqual(ev_split.bucket_count, 2)
        self.assertAlmostEqual(ev_split.vpin, 1.0, places=6)

        # 4. Blended mode strictly between BVC (0.0) and direct_aggressor (0.60) on zero-delta bucket -> 0.300000
        eng_blend = VpinToxicityEngine(bucket_volume=100.0, window_n=1, classification_mode="blended")
        eng_blend.ingest_trade(price=50.0, volume=80.0, aggressor_side="BUY")
        eng_blend.ingest_trade(price=50.0, volume=20.0, aggressor_side="SELL")
        ev_blend = eng_blend.evaluate()
        self.assertGreater(ev_blend.vpin, 0.0)
        self.assertLess(ev_blend.vpin, 0.60)
        self.assertAlmostEqual(ev_blend.vpin, 0.300000, places=6)

        # 5. Exact spread_multiplier_from_cdf curve, 3.5x cap & NaN fallback
        for cdf, exp_mult in (
            (0.50, 1.00),
            (0.70, 1.00),
            (0.80, 1.50),
            (0.90, 2.00),
            (0.92, 2.10),
            (0.95, 2.25),
            (1.00, 2.50),
            (1.30, 3.50),
        ):
            mult = VpinToxicityEngine.spread_multiplier_from_cdf(cdf)
            self.assertAlmostEqual(mult, exp_mult, places=6)
            self.assertLessEqual(mult, 3.5)
        self.assertEqual(VpinToxicityEngine.spread_multiplier_from_cdf(float("nan")), 1.0)

    def test_vpin_widen_logit_quotes_trade_event_and_historical_cdf(self) -> None:
        """Verifies `widen_logit_quotes`, `ingest_trade_event`, `evaluate_trades`, and `historical_vpins` override."""
        base_q = BinaryMakerQuote(
            reservation_yes_cents=50.0,
            bid_yes_cents=48.0,
            ask_yes_cents=52.0,
            bid_no_cents=48.0,
            spread_cents=4.0,
            complete_set_merge_edge_cents=4.0,
            dr_as_logit_var=0.05,
        )
        self.assertEqual(VpinToxicityEngine.widen_logit_quotes(base_q, 1.0), base_q)
        self.assertEqual(VpinToxicityEngine.widen_logit_quotes(base_q, float("nan")), base_q)

        q2 = VpinToxicityEngine.widen_logit_quotes(base_q, 2.0)
        self.assertAlmostEqual(q2.bid_yes_cents, 46.01, places=2)
        self.assertAlmostEqual(q2.ask_yes_cents, 53.99, places=2)
        self.assertAlmostEqual(q2.bid_no_cents, 46.01, places=2)
        self.assertAlmostEqual(q2.spread_cents, 7.98, places=2)
        self.assertAlmostEqual(q2.complete_set_merge_edge_cents, 7.98, places=2)
        self.assertAlmostEqual(q2.dr_as_logit_var, 0.05, places=6)

        q_max = VpinToxicityEngine.widen_logit_quotes(base_q, 100.0)
        self.assertGreaterEqual(q_max.bid_yes_cents, 1.0)
        self.assertLessEqual(q_max.bid_yes_cents, 98.0)
        self.assertGreaterEqual(q_max.ask_yes_cents, 2.0)
        self.assertLessEqual(q_max.ask_yes_cents, 99.0)
        self.assertLess(q_max.bid_yes_cents, q_max.ask_yes_cents)

        # ingest_trade_event(TradePrintEvent)
        eng_ev = VpinToxicityEngine(bucket_volume=100.0, window_n=1, classification_mode="direct_aggressor")
        b_open = eng_ev.ingest_trade_event(
            TradePrintEvent("MKT", Venue.KALSHI, OrderSide.YES, 55.0, 85.0, 1_764_400_000_000, 1_000_000)
        )
        self.assertEqual(b_open, [])
        b_closed = eng_ev.ingest_trade_event(
            TradePrintEvent("MKT", Venue.KALSHI, OrderSide.NO, 54.0, 15.0, 1_764_400_000_500, 1_500_000)
        )
        self.assertEqual(len(b_closed), 1)
        self.assertEqual(b_closed[0], VpinBucket(0, 100.0, 85.0, 15.0, 70.0, 55.0, 54.0))
        self.assertAlmostEqual(eng_ev.evaluate().vpin, 0.700000, places=6)

        # evaluate_trades & historical_vpins override
        trades = [(50.0, 80.0, "BUY"), (50.0, 20.0, "SELL")]
        ev_mid, buckets_mid = VpinToxicityEngine.evaluate_trades(
            trades,
            bucket_volume=100.0,
            window_n=1,
            classification_mode="direct_aggressor",
            historical_vpins=[0.10 * i for i in range(1, 10)] + [0.95],
        )
        self.assertEqual(len(buckets_mid), 1)
        self.assertAlmostEqual(ev_mid.vpin, 0.600000, places=6)
        self.assertAlmostEqual(ev_mid.vpin_cdf, 0.600000, places=6)
        self.assertAlmostEqual(ev_mid.spread_multiplier, 1.000000, places=6)
        self.assertEqual(ev_mid.alert_level, "WIDEN_SPREADS")
        self.assertFalse(ev_mid.should_pull_quotes)

        ev_hi, _ = VpinToxicityEngine.evaluate_trades(
            trades,
            bucket_volume=100.0,
            window_n=1,
            classification_mode="direct_aggressor",
            historical_vpins=[0.10] * 19 + [0.60],
        )
        self.assertAlmostEqual(ev_hi.vpin_cdf, 1.000000, places=6)
        self.assertAlmostEqual(ev_hi.spread_multiplier, 2.500000, places=6)
        self.assertEqual(ev_hi.alert_level, "PULL_QUOTES")
        self.assertTrue(ev_hi.should_pull_quotes)

        ev_empty_hist, _ = VpinToxicityEngine.evaluate_trades(
            trades,
            bucket_volume=100.0,
            window_n=1,
            classification_mode="direct_aggressor",
            historical_vpins=[],
        )
        self.assertAlmostEqual(ev_empty_hist.vpin_cdf, 0.0, places=6)

    def test_multistrike_completeness_long_short_butterfly_and_monotonicity(self) -> None:
        """Verifies long/short completeness arbs, fee sensitivity, equilibrium, butterfly `-10c`, and monotonicity `+13c`."""
        scanner = MultiStrikeCompletenessScanner()
        t0_ms = 1_764_400_000_000

        def _make_slate(
            slate_id: str,
            asks: List[float],
            bids: List[float],
            mutually_exclusive: bool = True,
            strikes: List[float] | None = None,
        ) -> EventSlateState:
            sl = EventSlateState(slate_id, slate_id, category="CRYPTO_15M", mutually_exclusive=mutually_exclusive)
            for idx, (b, a) in enumerate(zip(bids, asks)):
                st = strikes[idx] if strikes else None
                lg = sl.add_leg(
                    MarketInstrument(
                        f"{slate_id}-L{idx}",
                        f"KX-{slate_id}-{idx}",
                        f"Leg {idx}",
                        category="CRYPTO_15M",
                        slate_id=slate_id,
                        strike_floor=st,
                    )
                )
                lg.book.apply_snapshot(
                    L2SnapshotEvent(
                        lg.instrument.market_id,
                        Venue.KALSHI,
                        ((b, 100.0),),
                        ((a, 100.0),),
                        t0_ms,
                        t0_ms * 1_000_000 + idx,
                        seq=1,
                    )
                )
            return sl

        # 1. Long-all-YES completeness arb (sum asks = 85c -> 15c gross)
        sl_long = _make_slate("SL-LONG", [20.0, 25.0, 22.0, 18.0], [18.0, 23.0, 20.0, 16.0], True)
        res_zero = scanner.scan_event_slate(sl_long, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        comp_zero = res_zero["completeness_signals"]
        self.assertTrue(len(comp_zero) >= 1)
        self.assertEqual(comp_zero[0]["arbitrage_type"], "LONG_ALL_YES")
        self.assertAlmostEqual(comp_zero[0]["gross_edge_cents"], 15.0, places=4)
        self.assertAlmostEqual(comp_zero[0]["net_edge_cents"], 15.0, places=4)
        self.assertTrue(res_zero["is_arbitrage"])
        self.assertAlmostEqual(res_zero["best_net_edge_cents"], 15.0, places=4)

        res_maker = scanner.scan_event_slate(sl_long, fee_per_leg_cents=0.0, use_kalshi_maker_fees=True)
        comp_maker = res_maker["completeness_signals"]
        self.assertTrue(len(comp_maker) >= 1)
        self.assertAlmostEqual(comp_maker[0]["total_fees_cents"], 1.1668, places=4)
        self.assertAlmostEqual(comp_maker[0]["net_edge_cents"], 13.8332, places=4)

        res_blocked = scanner.scan_event_slate(sl_long, fee_per_leg_cents=4.0, use_kalshi_maker_fees=False)
        self.assertEqual(res_blocked["completeness_signals"], [])

        # 2. Short-all-YES completeness arb (sum bids = 111c -> 11c gross)
        sl_short = _make_slate("SL-SHORT", [32.0, 30.0, 28.0, 29.0], [30.0, 28.0, 26.0, 27.0], True)
        res_short = scanner.scan_event_slate(sl_short, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertTrue(len(res_short["completeness_signals"]) >= 1)
        self.assertEqual(res_short["completeness_signals"][0]["arbitrage_type"], "SHORT_ALL_YES")
        self.assertAlmostEqual(res_short["completeness_signals"][0]["net_edge_cents"], 11.0, places=4)

        # 3. Equilibrium (no arb)
        sl_eq = _make_slate("SL-EQ", [26.0, 26.0, 26.0, 26.0], [24.0, 24.0, 24.0, 24.0], True)
        res_eq = scanner.scan_event_slate(sl_eq, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertEqual(res_eq["completeness_signals"], [])

        # 4. Butterfly concavity (violation_cents = +10.0c, structural warning) and monotonicity (+11.0c arb)
        sl_bfly = _make_slate(
            "SL-BFLY",
            [71.0, 56.0, 31.0],
            [69.0, 54.0, 29.0],
            mutually_exclusive=False,
            strikes=[90000.0, 92000.0, 94000.0],
        )
        res_bfly = scanner.scan_event_slate(sl_bfly, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        bfly_sigs = res_bfly["butterfly_violations"]
        self.assertTrue(len(bfly_sigs) >= 1)
        self.assertFalse(res_bfly["is_arbitrage"])
        self.assertTrue(
            any(
                sig["violation_type"] == "BUTTERFLY_CONVEXITY"
                and abs(sig["violation_cents"] - 10.0) < 1e-4
                and abs(sig["net_edge_cents"] - 0.0) < 1e-4
                and abs(sig["executable_contracts"] - 0.0) < 1e-4
                for sig in bfly_sigs
            )
        )

        sl_mono = _make_slate(
            "SL-MONO",
            [56.0, 69.0, 36.0],
            [54.0, 67.0, 34.0],
            mutually_exclusive=False,
            strikes=[90000.0, 92000.0, 94000.0],
        )
        res_mono = scanner.scan_event_slate(sl_mono, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertTrue(res_mono["is_arbitrage"])
        self.assertTrue(
            any(
                sig["violation_type"] == "MONOTONICITY_INVERSION"
                and abs(sig["violation_cents"] - 11.0) < 1e-4
                and abs(sig["net_edge_cents"] - 11.0) < 1e-4
                for sig in res_mono["butterfly_violations"]
            )
        )

        # 5. Clean convex monotone threshold slate (+5.0c -> 0 violations)
        sl_ok = _make_slate(
            "SL-CONVEX",
            [76.0, 51.0, 31.0],
            [74.0, 49.0, 29.0],
            mutually_exclusive=False,
            strikes=[90000.0, 92000.0, 94000.0],
        )
        res_ok = scanner.scan_event_slate(sl_ok, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertEqual(res_ok["butterfly_violations"], [])

    def test_multistrike_nonuniform_butterfly_negative_density_unsynced_and_default_snapshot(self) -> None:
        """
        Verifies non-uniform `w = 0.5` butterfly math, both `NEGATIVE_IMPLIED_DENSITY` paths,
        unsynced slates (`all_synced=False`), and `build_default_toxicity_snapshot()` JSON & numerical parity.
        """
        scanner = MultiStrikeCompletenessScanner()
        t0_ms = 1_764_400_000_000

        def _make_slate(
            slate_id: str,
            asks: List[float],
            bids: List[float],
            mutually_exclusive: bool,
            strikes: List[float] | None = None,
            sync_count: int | None = None,
        ) -> EventSlateState:
            sl = EventSlateState(slate_id, slate_id, category="CRYPTO_15M", mutually_exclusive=mutually_exclusive)
            limit = len(asks) if sync_count is None else sync_count
            for idx, (b, a) in enumerate(zip(bids, asks)):
                st = strikes[idx] if strikes else None
                lg = sl.add_leg(
                    MarketInstrument(
                        f"{slate_id}-L{idx}",
                        f"KX-{slate_id}-{idx}",
                        f"Leg {idx}",
                        category="CRYPTO_15M",
                        slate_id=slate_id,
                        strike_floor=st,
                    )
                )
                if idx < limit:
                    lg.book.apply_snapshot(
                        L2SnapshotEvent(
                            lg.instrument.market_id,
                            Venue.KALSHI,
                            ((b, 100.0),),
                            ((a, 100.0),),
                            t0_ms,
                            t0_ms * 1_000_000 + idx,
                            seq=1,
                        )
                    )
            return sl

        # 1. Non-uniform w = (91000 - 90000)/(93000 - 91000) = 0.5
        sl_nu_viol = _make_slate(
            "SL-NU-VIOL",
            [71.0, 61.0, 21.0],
            [69.0, 59.0, 19.0],
            mutually_exclusive=False,
            strikes=[90000.0, 91000.0, 93000.0],
        )
        res_nu_viol = scanner.scan_event_slate(sl_nu_viol, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertFalse(res_nu_viol["is_arbitrage"])
        self.assertTrue(
            any(
                sig["violation_type"] == "BUTTERFLY_CONVEXITY"
                and abs(sig["violation_cents"] - 10.0) < 1e-4
                and abs(sig["net_edge_cents"] - 0.0) < 1e-4
                for sig in res_nu_viol["butterfly_violations"]
            )
        )

        # Clean non-uniform convex slate: B = 70 - 1.5*52 + 0.5*20 = +2.0 > 0 (naive w=1 would fail at -14.0)
        sl_nu_clean = _make_slate(
            "SL-NU-CLEAN",
            [71.0, 53.0, 21.0],
            [69.0, 51.0, 19.0],
            mutually_exclusive=False,
            strikes=[90000.0, 91000.0, 93000.0],
        )
        res_nu_clean = scanner.scan_event_slate(sl_nu_clean, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertEqual(res_nu_clean["butterfly_violations"], [])

        # 2. NEGATIVE_IMPLIED_DENSITY path A: mutually-exclusive bid sum > 100c absorbed by fees
        sl_neg_me = _make_slate("SL-NEG-ME", [28.0] * 4, [25.2] * 4, mutually_exclusive=True)
        res_neg_me = scanner.scan_event_slate(sl_neg_me, fee_per_leg_cents=0.5, use_kalshi_maker_fees=False)
        self.assertFalse(res_neg_me["is_arbitrage"])
        self.assertEqual(len(res_neg_me["completeness_signals"]), 1)
        sig_me = res_neg_me["completeness_signals"][0]
        self.assertEqual(sig_me["arbitrage_type"], "NEGATIVE_IMPLIED_DENSITY")
        self.assertFalse(sig_me["is_arbitrage"])
        self.assertAlmostEqual(sig_me["gross_edge_cents"], 0.8, places=4)
        self.assertAlmostEqual(sig_me["net_edge_cents"], -1.2, places=4)

        # 3. NEGATIVE_IMPLIED_DENSITY path B: threshold mid inversion without crossed ask/bid
        sl_neg_th = _make_slate(
            "SL-NEG-TH",
            [54.0, 56.0],
            [48.0, 50.0],
            mutually_exclusive=False,
            strikes=[90000.0, 92000.0],
        )
        res_neg_th = scanner.scan_event_slate(sl_neg_th, fee_per_leg_cents=0.0, use_kalshi_maker_fees=False)
        self.assertFalse(res_neg_th["is_arbitrage"])
        self.assertTrue(
            any(
                sig["violation_type"] == "NEGATIVE_IMPLIED_DENSITY"
                and abs(sig["violation_cents"] - 2.0) < 1e-4
                and abs(sig["net_edge_cents"] - 0.0) < 1e-4
                and abs(sig["executable_contracts"] - 0.0) < 1e-4
                for sig in res_neg_th["butterfly_violations"]
            )
        )

        # 4. Unsynced slates (empty and partially synced)
        sl_empty = EventSlateState("SL-EMPTY", "Empty", category="WEATHER", mutually_exclusive=True)
        res_empty = scanner.scan_event_slate(sl_empty)
        self.assertFalse(res_empty["all_synced"])
        self.assertIsNone(res_empty["sum_yes_asks_cents"])
        self.assertEqual(res_empty["completeness_signals"], [])
        self.assertEqual(res_empty["butterfly_violations"], [])
        self.assertFalse(res_empty["is_arbitrage"])
        self.assertEqual(res_empty["best_net_edge_cents"], 0.0)

        sl_part = _make_slate("SL-PART", [40.0, 60.0], [38.0, 58.0], mutually_exclusive=True, sync_count=1)
        res_part = scanner.scan_event_slate(sl_part)
        self.assertFalse(res_part["all_synced"])
        self.assertIsNone(res_part["sum_yes_asks_cents"])
        self.assertEqual(res_part["completeness_signals"], [])
        self.assertFalse(res_part["is_arbitrage"])

        # 5. build_default_toxicity_snapshot()
        snap = build_default_toxicity_snapshot(vpin_cdf=0.92, bucket_volume=500.0, zq_price=95.54)
        json.dumps(snap, allow_nan=False)
        v_eval = snap["vpin_evaluation"]
        self.assertAlmostEqual(v_eval["vpin_cdf"], 0.92, places=6)
        self.assertAlmostEqual(v_eval["spread_multiplier"], 2.10, places=6)
        self.assertEqual(v_eval["alert_level"], "WIDEN_SPREADS")
        self.assertFalse(v_eval["should_pull_quotes"])
        self.assertEqual(v_eval["bucket_count"], 6)

        sc = snap["slate_completeness"]
        self.assertEqual(sc["slate_id"], "KXTSA-DEMO-SLATE")
        self.assertAlmostEqual(sc["sum_yes_asks_cents"], 97.0, places=4)
        self.assertEqual(sc["completeness_signals"][0]["arbitrage_type"], "LONG_ALL_YES")
        self.assertAlmostEqual(sc["completeness_signals"][0]["net_edge_cents"], 1.9011, places=4)

        disp = snap["dispersion_snapshot"]
        self.assertAlmostEqual(disp["rho_imp"], 0.433010, places=6)
        self.assertAlmostEqual(disp["sigma_idio_sq"], 0.105156, places=6)

        zq = snap["fomc_zq_snapshot"]
        self.assertAlmostEqual(zq["effr_avg_pct"], 4.46, places=6)
        self.assertAlmostEqual(zq["effr_end_pct"], 4.40, places=6)
        self.assertAlmostEqual(zq["implied_jump_bps"], -10.0, places=4)
        self.assertAlmostEqual(zq["prob_move"], -0.40, places=6)
        self.assertEqual(zq["move_probabilities_bps"], {"0bps": 0.6, "-25bps": 0.4})

    def test_spillover_dispersion_and_cme_zq_fomc_exact_parity(self) -> None:
        """
        Tier 1 & Tier 4 Scenario 5: Exact `0.00 bps` parity for Cboe `rho_imp` (`0.62`, `35/87`),
        `sigma_idio^2` (`0.1575`, zero floor), and CME `ZQ` FOMC hike (`+15.0 bps`, `0.60`) & cut (`-20.0 bps`, `0.80`).
        """
        eng = SpilloverDispersionAndFomcEngine()

        # Exact 2-name dispersion fixture
        d2 = eng.evaluate_etf_earnings_dispersion(
            index_iv=0.36,
            weights=[0.50, 0.50],
            constituent_ivs=[0.40, 0.40],
            realized_corr=0.40,
            target_ticker_iv=0.60,
            target_beta=1.25,
        )
        self.assertAlmostEqual(d2["rho_imp"], 0.620000, places=6)
        self.assertAlmostEqual(d2["corr_risk_premium"], 0.220000, places=6)
        self.assertAlmostEqual(d2["sigma_idio_sq"], 0.157500, places=6)
        self.assertAlmostEqual(d2["sigma_idio"], math.sqrt(0.1575), places=6)

        # Asymmetric 3-name fixture: 0.0420 / 0.1044 = 35 / 87
        d3 = eng.evaluate_etf_earnings_dispersion(
            index_iv=0.35,
            weights=[0.50, 0.30, 0.20],
            constituent_ivs=[0.50, 0.40, 0.30],
            realized_corr=0.30,
            target_ticker_iv=0.50,
            target_beta=1.0,
        )
        self.assertAlmostEqual(d3["rho_imp"], 35.0 / 87.0, places=6)

        # Zero-floor boundary when beta^2 * index_iv^2 > target_ticker_iv^2
        d_floor = eng.evaluate_etf_earnings_dispersion(
            index_iv=0.36,
            weights=[0.50, 0.50],
            constituent_ivs=[0.40, 0.40],
            realized_corr=0.40,
            target_ticker_iv=0.30,
            target_beta=1.20,
        )
        self.assertEqual(d_floor["sigma_idio_sq"], 0.0)
        self.assertEqual(d_floor["sigma_idio"], 0.0)

        # CME ZQ Hike: 95.62 -> effr_avg_pct=4.38, effr_end_pct=4.48, +15.0 bps, p=+0.60
        zq_hike = eng.extract_cme_zq_fomc_jump(
            zq_price=95.62,
            effr_start_pct=4.33,
            total_days_in_month=30,
            days_before_effective=20,
            move_size_bps=25.0,
        )
        self.assertAlmostEqual(zq_hike["effr_avg_pct"], 4.38, places=6)
        self.assertAlmostEqual(zq_hike["effr_end_pct"], 4.48, places=6)
        self.assertAlmostEqual(zq_hike["implied_jump_bps"], 15.0, places=6)
        self.assertAlmostEqual(zq_hike["prob_move"], 0.60, places=6)
        self.assertAlmostEqual(zq_hike["abs_prob_single_move"], 0.60, places=6)
        self.assertEqual(zq_hike["move_probabilities_bps"], {"0bps": 0.4, "+25bps": 0.6})

        # CME ZQ Cut: 95.50 -> effr_avg_pct=4.50, effr_end_pct=4.38, -20.0 bps, signed prob_move=-0.80
        zq_cut = eng.extract_cme_zq_fomc_jump(
            zq_price=95.50,
            effr_start_pct=4.58,
            total_days_in_month=30,
            days_before_effective=18,
            move_size_bps=25.0,
        )
        self.assertAlmostEqual(zq_cut["effr_avg_pct"], 4.50, places=6)
        self.assertAlmostEqual(zq_cut["effr_end_pct"], 4.38, places=6)
        self.assertAlmostEqual(zq_cut["implied_jump_bps"], -20.0, places=6)
        self.assertAlmostEqual(zq_cut["prob_move"], -0.80, places=6)
        self.assertAlmostEqual(zq_cut["abs_prob_single_move"], 0.80, places=6)
        self.assertEqual(zq_cut["move_probabilities_bps"], {"0bps": 0.2, "-25bps": 0.8})

        # Boundary errors: N <= 0 and move_size_bps <= 0
        with self.assertRaises(ValueError):
            eng.extract_cme_zq_fomc_jump(95.50, 4.50, total_days_in_month=30, days_before_effective=30)
        with self.assertRaises(ValueError):
            eng.extract_cme_zq_fomc_jump(95.50, 4.58, 30, 18, move_size_bps=-25.0)

    async def test_risk_guardian_vpin_backward_compat_and_quote_pull(self) -> None:
        """
        Verifies default `vpin_guard_enabled=False` backward compatibility vs active
        `vpin_guard_enabled=True` (`WIDEN_SPREADS`, `PULL_QUOTES`, `"VPIN_TOXIC_FLOW_PULL"`,
        `"VPIN_TOXICITY"` `TelemetryEvent`, pair isolation, and risk-reducing `SELL` bypass).
        """
        toxic_eval = VpinEvaluation(
            vpin=0.82,
            vpin_cdf=0.98,
            alert_level="PULL_QUOTES",
            spread_multiplier=2.40,
            should_pull_quotes=True,
            bucket_count=20,
            window_n=20,
            sigma_dp=1.0,
            classification_mode="bvc",
        )
        widen_eval = VpinEvaluation(
            vpin=0.58,
            vpin_cdf=0.92,
            alert_level="WIDEN_SPREADS",
            spread_multiplier=2.10,
            should_pull_quotes=False,
            bucket_count=20,
            window_n=20,
            sigma_dp=1.0,
            classification_mode="bvc",
        )
        normal_eval = VpinEvaluation(
            vpin=0.25,
            vpin_cdf=0.45,
            alert_level="NORMAL",
            spread_multiplier=1.00,
            should_pull_quotes=False,
            bucket_count=20,
            window_n=20,
            sigma_dp=1.0,
            classification_mode="bvc",
        )

        # 1. Legacy vpin_guard_enabled=False preserves existing behavior
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "rg_legacy.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                bus.register_market(SingleMarketState(MarketInstrument("MKT-VPIN", "KXVPIN-1", "VPIN Test")))
                await bus.publish(
                    L2SnapshotEvent("MKT-VPIN", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), 1_764_400_000_000, 1_000_000, seq=1)
                )

                limits_off = RiskLimits()
                self.assertFalse(limits_off.vpin_guard_enabled)
                guardian_off = RiskGuardian(sim, bus, portfolio, limits=limits_off)
                guardian_off.attach_to_bus()

                r1 = guardian_off.submit_order(
                    OrderIntent("OID-1", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=2_000_000),
                    now_ns=2_000_000,
                )
                self.assertEqual(r1.status, OrderStatus.RESTING)

                guardian_off.update_vpin_state("MKT-VPIN", toxic_eval)
                await bus.publish(
                    TelemetryEvent("MKT-VPIN", "VPIN_TOXICITY", 1_764_400_001_000, 1_764_400_001_050, 3_000_000, payload=dataclasses.asdict(toxic_eval))
                )
                self.assertEqual(portfolio.orders[r1.order_id].status, OrderStatus.RESTING)
                self.assertAlmostEqual(guardian_off.active_spread_multiplier("MKT-VPIN"), 1.0, places=6)

                r2 = guardian_off.submit_order(
                    OrderIntent("OID-2", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 47.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=4_000_000),
                    now_ns=4_000_000,
                )
                self.assertEqual(r2.status, OrderStatus.RESTING)
            finally:
                store.close()

        # 2. Active vpin_guard_enabled=True: widen, pull via method & bus, pair isolation, closing bypass
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "rg_active.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                bus.register_market(SingleMarketState(MarketInstrument("MKT-VPIN", "KXVPIN-1", "VPIN Test")))
                bus.register_market(SingleMarketState(MarketInstrument("MKT-OTHER", "KXVPIN-2", "Other Test")))

                t0 = 1_764_400_000_000
                await bus.publish(L2SnapshotEvent("MKT-VPIN", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), t0, 1_000_000, seq=1))
                await bus.publish(L2SnapshotEvent("MKT-OTHER", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), t0, 1_100_000, seq=1))

                guardian = RiskGuardian(sim, bus, portfolio, limits=RiskLimits(vpin_guard_enabled=True))
                guardian.attach_to_bus()

                # Fill 10 YES contracts first so we can test risk-reducing SELL bypass later
                fill_rec = guardian.submit_order(
                    OrderIntent("OID-FILL", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 52.0, 10, TimeInForce.IOC, post_only=False, submitted_recv_ns=1_500_000),
                    now_ns=1_500_000,
                )
                self.assertEqual(fill_rec.status, OrderStatus.FILLED)
                self.assertEqual(portfolio.free_owned_contracts(Venue.KALSHI, "MKT-VPIN", OrderSide.YES), 10)

                rest_vpin = guardian.submit_order(
                    OrderIntent("OID-R1", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=2_000_000),
                    now_ns=2_000_000,
                )
                rest_other = guardian.submit_order(
                    OrderIntent("OID-R2", "TEST", "MKT-OTHER", "KXVPIN-2", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=2_100_000),
                    now_ns=2_100_000,
                )
                self.assertEqual(rest_vpin.status, OrderStatus.RESTING)
                self.assertEqual(rest_other.status, OrderStatus.RESTING)

                # Step 1: Widen tier
                guardian.update_vpin_state("MKT-VPIN", widen_eval)
                self.assertAlmostEqual(guardian.active_spread_multiplier("MKT-VPIN"), 2.10, places=6)
                self.assertAlmostEqual(guardian.active_spread_multiplier("MKT-OTHER"), 1.00, places=6)
                self.assertEqual(portfolio.orders[rest_vpin.order_id].status, OrderStatus.RESTING)

                # Step 2: Pull tier via update_vpin_state
                guardian.update_vpin_state("MKT-VPIN", toxic_eval)
                self.assertEqual(portfolio.orders[rest_vpin.order_id].status, OrderStatus.CANCELED)
                self.assertEqual(portfolio.orders[rest_other.order_id].status, OrderStatus.RESTING)

                rej_rec = guardian.submit_order(
                    OrderIntent("OID-REJ", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 46.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_000_000),
                    now_ns=3_000_000,
                )
                self.assertEqual(rej_rec.status, OrderStatus.REJECTED)
                self.assertEqual(rej_rec.reject_reason, "VPIN_TOXIC_FLOW_PULL")
                self.assertEqual(guardian.reject_counts.get("VPIN_TOXIC_FLOW_PULL", 0), 1)

                # Risk-reducing SELL close bypasses VPIN pull
                close_rec = guardian.submit_order(
                    OrderIntent("OID-CLOSE", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.SELL, OrderSide.YES, 55.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_100_000),
                    now_ns=3_100_000,
                )
                self.assertEqual(close_rec.status, OrderStatus.RESTING)

                # Step 3: Recover then re-trigger via "VPIN_TOXICITY" TelemetryEvent on bus
                guardian.update_vpin_state("MKT-VPIN", normal_eval)
                self.assertAlmostEqual(guardian.active_spread_multiplier("MKT-VPIN"), 1.0, places=6)
                rest_vpin2 = guardian.submit_order(
                    OrderIntent("OID-R3", "TEST", "MKT-VPIN", "KXVPIN-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 47.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=4_000_000),
                    now_ns=4_000_000,
                )
                self.assertEqual(rest_vpin2.status, OrderStatus.RESTING)

                await bus.publish(
                    TelemetryEvent("MKT-VPIN", "VPIN_TOXICITY", t0 + 5_000, t0 + 5_020, 5_000_000, payload=dataclasses.asdict(toxic_eval))
                )
                self.assertEqual(portfolio.orders[rest_vpin2.order_id].status, OrderStatus.CANCELED)
                self.assertEqual(portfolio.orders[rest_other.order_id].status, OrderStatus.RESTING)
            finally:
                store.close()

    async def test_risk_guardian_vpin_slate_raw_threshold_and_kalshi_buy_no_bypass(self) -> None:
        """
        Verifies `EventSlateState`-level `"VPIN_TOXICITY"` canceling all legs, `vpin_pull_raw >= 0.70`
        independent trigger, and Kalshi same-venue `BUY NO` risk-reducing close bypass vs `POLY_GLOBAL`.
        """
        toxic_eval = VpinEvaluation(
            vpin=0.82,
            vpin_cdf=0.98,
            alert_level="PULL_QUOTES",
            spread_multiplier=2.40,
            should_pull_quotes=True,
            bucket_count=20,
            window_n=20,
            sigma_dp=1.0,
            classification_mode="bvc",
        )

        # 1. EventSlateState-level VPIN_TOXICITY cancels all legs & propagates active_spread_multiplier
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "rg_slate.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()

                slate = EventSlateState("SL-TOX", "Slate Toxicity", category="WEATHER", mutually_exclusive=True)
                slate.add_leg(MarketInstrument("SL-L0", "KX-SL-0", "Leg 0", category="WEATHER", slate_id="SL-TOX"))
                slate.add_leg(MarketInstrument("SL-L1", "KX-SL-1", "Leg 1", category="WEATHER", slate_id="SL-TOX"))
                bus.register_slate(slate)
                bus.register_market(SingleMarketState(MarketInstrument("MKT-OTHER", "KX-OTH", "Other")))

                t0 = 1_764_400_000_000
                await bus.publish(L2SnapshotEvent("SL-L0", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), t0, 1_000_000, seq=1))
                await bus.publish(L2SnapshotEvent("SL-L1", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), t0, 1_100_000, seq=1))
                await bus.publish(L2SnapshotEvent("MKT-OTHER", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), t0, 1_200_000, seq=1))

                guardian = RiskGuardian(sim, bus, portfolio, limits=RiskLimits(vpin_guard_enabled=True))
                guardian.attach_to_bus()

                r_l0 = guardian.submit_order(
                    OrderIntent("SL-R0", "MM", "SL-L0", "KX-SL-0", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, slate_id="SL-TOX", submitted_recv_ns=2_000_000),
                    now_ns=2_000_000,
                )
                r_l1 = guardian.submit_order(
                    OrderIntent("SL-R1", "MM", "SL-L1", "KX-SL-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, slate_id="SL-TOX", submitted_recv_ns=2_100_000),
                    now_ns=2_100_000,
                )
                r_oth = guardian.submit_order(
                    OrderIntent("OTH-R", "MM", "MKT-OTHER", "KX-OTH", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=2_200_000),
                    now_ns=2_200_000,
                )
                self.assertEqual(r_l0.status, OrderStatus.RESTING)
                self.assertEqual(r_l1.status, OrderStatus.RESTING)
                self.assertEqual(r_oth.status, OrderStatus.RESTING)

                await bus.publish(
                    TelemetryEvent("SL-TOX", "VPIN_TOXICITY", t0 + 1_000, t0 + 1_010, 3_000_000, payload=dataclasses.asdict(toxic_eval))
                )
                self.assertEqual(portfolio.orders[r_l0.order_id].status, OrderStatus.CANCELED)
                self.assertEqual(portfolio.orders[r_l1.order_id].status, OrderStatus.CANCELED)
                self.assertGreaterEqual(guardian.vpin_pulls, 2)
                self.assertEqual(portfolio.orders[r_oth.order_id].status, OrderStatus.RESTING)
                self.assertAlmostEqual(guardian.active_spread_multiplier("SL-L0"), 2.40, places=6)

                for leg_id, tk in (("SL-L0", "KX-SL-0"), ("SL-L1", "KX-SL-1")):
                    rej = guardian.submit_order(
                        OrderIntent(f"REJ-{leg_id}", "MM", leg_id, tk, Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 47.0, 5, TimeInForce.GTC, post_only=True, slate_id="SL-TOX", submitted_recv_ns=4_000_000),
                        now_ns=4_000_000,
                    )
                    self.assertEqual(rej.status, OrderStatus.REJECTED)
                    self.assertEqual(rej.reject_reason, "VPIN_TOXIC_FLOW_PULL")
            finally:
                store.close()

        # 2. vpin_pull_raw >= 0.70 independent trigger & Kalshi BUY NO risk-reducing close bypass
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "rg_raw_buyno.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                bus.register_market(SingleMarketState(MarketInstrument("MKT-RAW", "KXRAW-1", "Raw Threshold")))
                t0 = 1_764_400_000_000
                await bus.publish(L2SnapshotEvent("MKT-RAW", Venue.KALSHI, ((48.0, 50.0),), ((52.0, 50.0),), t0, 1_000_000, seq=1))

                guardian = RiskGuardian(sim, bus, portfolio, limits=RiskLimits(vpin_guard_enabled=True))
                guardian.attach_to_bus()

                # Fill 10 YES contracts to test Kalshi same-venue BUY NO risk-reducing close bypass
                fill_yes = guardian.submit_order(
                    OrderIntent("FILL-YES", "MM", "MKT-RAW", "KXRAW-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 52.0, 10, TimeInForce.IOC, post_only=False, submitted_recv_ns=1_500_000),
                    now_ns=1_500_000,
                )
                self.assertEqual(fill_yes.status, OrderStatus.FILLED)
                self.assertEqual(portfolio.free_owned_contracts(Venue.KALSHI, "MKT-RAW", OrderSide.YES), 10)

                rest_raw = guardian.submit_order(
                    OrderIntent("RAW-REST", "MM", "MKT-RAW", "KXRAW-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 48.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=2_000_000),
                    now_ns=2_000_000,
                )
                self.assertEqual(rest_raw.status, OrderStatus.RESTING)

                # vpin=0.72 >= 0.70 pulls despite low vpin_cdf=0.40 and should_pull_quotes=False
                raw_only_eval = VpinEvaluation(
                    vpin=0.72,
                    vpin_cdf=0.40,
                    alert_level="NORMAL",
                    spread_multiplier=1.0,
                    should_pull_quotes=False,
                    bucket_count=5,
                    window_n=5,
                    sigma_dp=1.0,
                    classification_mode="bvc",
                )
                guardian.update_vpin_state("MKT-RAW", raw_only_eval, now_ns=3_000_000)
                self.assertEqual(portfolio.orders[rest_raw.order_id].status, OrderStatus.CANCELED)

                rej_raw = guardian.submit_order(
                    OrderIntent("RAW-REJ", "MM", "MKT-RAW", "KXRAW-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 47.0, 5, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_100_000),
                    now_ns=3_100_000,
                )
                self.assertEqual(rej_raw.status, OrderStatus.REJECTED)
                self.assertEqual(rej_raw.reject_reason, "VPIN_TOXIC_FLOW_PULL")

                # Kalshi BUY NO <= 10 owned YES contracts is a risk-reducing close -> RESTING
                close_buy_no = guardian.submit_order(
                    OrderIntent("CLOSE-BUY-NO", "MM", "MKT-RAW", "KXRAW-1", Venue.KALSHI, OrderAction.BUY, OrderSide.NO, 45.0, 10, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_200_000),
                    now_ns=3_200_000,
                )
                self.assertEqual(close_buy_no.status, OrderStatus.RESTING)

                # Exceeding owned YES contracts (11 > 10) is NOT risk-reducing -> REJECTED
                over_buy_no = guardian.submit_order(
                    OrderIntent("OVER-BUY-NO", "MM", "MKT-RAW", "KXRAW-1", Venue.KALSHI, OrderAction.BUY, OrderSide.NO, 45.0, 11, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_300_000),
                    now_ns=3_300_000,
                )
                self.assertEqual(over_buy_no.status, OrderStatus.REJECTED)
                self.assertEqual(over_buy_no.reject_reason, "VPIN_TOXIC_FLOW_PULL")

                # POLY_GLOBAL BUY NO does NOT qualify for Kalshi same-venue netting bypass -> REJECTED
                poly_buy_no = guardian.submit_order(
                    OrderIntent("POLY-BUY-NO", "MM", "MKT-RAW", "KXRAW-1", Venue.POLY_GLOBAL, OrderAction.BUY, OrderSide.NO, 45.0, 5, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_400_000),
                    now_ns=3_400_000,
                )
                self.assertEqual(poly_buy_no.status, OrderStatus.REJECTED)
                self.assertEqual(poly_buy_no.reject_reason, "VPIN_TOXIC_FLOW_PULL")

                # Custom vpin_pull_raw=0.80 does NOT pull for vpin=0.72
                guardian_hi = RiskGuardian(
                    sim, bus, portfolio, limits=RiskLimits(vpin_guard_enabled=True, vpin_pull_raw=0.80)
                )
                guardian_hi.update_vpin_state("MKT-RAW", raw_only_eval, now_ns=3_500_000)
                ok_hi = guardian_hi.submit_order(
                    OrderIntent("HI-OK", "MM", "MKT-RAW", "KXRAW-1", Venue.KALSHI, OrderAction.BUY, OrderSide.YES, 47.0, 5, TimeInForce.GTC, post_only=True, submitted_recv_ns=3_600_000),
                    now_ns=3_600_000,
                )
                self.assertEqual(ok_hi.status, OrderStatus.RESTING)
            finally:
                store.close()

    async def test_e2e_brti_vpin_spike_triggers_risk_guardian_pull(self) -> None:
        """
        Tier 4 Scenario 3: Coinbase `l2update` + Binance `aggTrade` (`m=True`) -> `SyntheticBrtiAggregator`
        -> `Pod5TwapAndLadderLagStrategy` (`twap_lockin_snipes >= 1`) -> sudden toxic sell cascade in
        `VpinToxicityEngine` -> `"VPIN_TOXICITY"` `TelemetryEvent` -> `RiskGuardian` cancels resting
        `post_only` quotes & rejects new maker bids while allowing risk-reducing `SELL` exit.
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = LedgerStore(Path(tmp) / "e2e_vpin.db")
            try:
                portfolio = PortfolioLedger(store, initial_cash_usd=10_000.0)
                bus = UnifiedEventBus()
                sim = SimulatedBroker(bus=bus, portfolio=portfolio, submit_latency_ns=0, cancel_latency_ns=0)
                sim.attach_to_bus()
                guardian = RiskGuardian(sim, bus, portfolio, limits=RiskLimits(vpin_guard_enabled=True))
                guardian.attach_to_bus()

                bus.register_market(
                    SingleMarketState(
                        MarketInstrument("KXBTC15M-95000", "KXBTC15M-95K", "BTC >= 95k", category="CRYPTO_15M")
                    )
                )
                pod5 = Pod5TwapAndLadderLagStrategy(guardian, portfolio, clip_contracts=10)
                bus.subscribe_universal(pod5.on_event)

                t0_ms = 1_764_400_000_000
                await bus.publish(
                    L2SnapshotEvent(
                        "KXBTC15M-95000",
                        Venue.KALSHI,
                        ((42.0, 100.0),),
                        ((45.0, 100.0),),
                        t0_ms,
                        t0_ms * 1_000_000,
                        seq=1,
                    )
                )

                agg = SyntheticBrtiAggregator()
                vpin_eng = VpinToxicityEngine(bucket_volume=5.0, window_n=4, classification_mode="direct_aggressor")

                # Feed 42 distinct 1Hz BRTI prints above strike ($95,180 vs $95,000) -> Pod5 snipes YES @ 45c
                for sec in range(42):
                    ts_ms = t0_ms + (sec + 6) * 1_000
                    recv_ns = ts_ms * 1_000_000
                    agg.normalize_coinbase_frame(
                        {
                            "type": "l2update",
                            "product_id": "BTC-USD",
                            "ts_ms": ts_ms,
                            "changes": [["buy", "95178.00", "3.0"], ["sell", "95182.00", "3.0"]],
                        }
                    )
                    agg.normalize_binance_perp_frame(
                        {
                            "e": "bookTicker",
                            "s": "BTCUSDT",
                            "b": "95179.00",
                            "B": "2.0",
                            "a": "95181.00",
                            "A": "2.0",
                            "T": ts_ms,
                            "E": ts_ms + 5,
                        }
                    )
                    tev = agg.to_telemetry_event(
                        pair_id="KXBTC15M-95000",
                        strike=95_000.0,
                        observed_ts_ms=ts_ms,
                        published_ts_ms=ts_ms + 10,
                        recv_ns=recv_ns,
                    )
                    await bus.publish(tev)

                self.assertEqual(len(agg.brti_ticks_ns), 42)
                self.assertGreaterEqual(pod5.twap_lockin_snipes, 1)
                owned = portfolio.free_owned_contracts(Venue.KALSHI, "KXBTC15M-95000", OrderSide.YES)
                self.assertGreaterEqual(owned, 1)

                # Stage a resting post_only bid on the same market before toxic sell cascade
                rest_bid = guardian.submit_order(
                    OrderIntent(
                        "E2E-REST-BID",
                        "MM_TEST",
                        "KXBTC15M-95000",
                        "KXBTC15M-95K",
                        Venue.KALSHI,
                        OrderAction.BUY,
                        OrderSide.YES,
                        42.0,
                        5,
                        TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=(t0_ms + 50_000) * 1_000_000,
                    ),
                    now_ns=(t0_ms + 50_000) * 1_000_000,
                )
                self.assertEqual(rest_bid.status, OrderStatus.RESTING)

                # Toxic Binance aggTrade seller cascade (`m=True` -> SELL)
                for k in range(4):
                    tr_norm = agg.normalize_binance_perp_frame(
                        {
                            "e": "aggTrade",
                            "s": "BTCUSDT",
                            "p": str(95150.0 - k * 25.0),
                            "q": "5.0",
                            "m": True,
                            "T": t0_ms + 51_000 + k * 100,
                            "E": t0_ms + 51_005 + k * 100,
                        }
                    )
                    vpin_eng.ingest_trade(
                        price=tr_norm["price"],
                        volume=tr_norm["qty"],
                        aggressor_side=tr_norm["taker_side"],
                    )

                vpin_eval = vpin_eng.evaluate()
                self.assertTrue(vpin_eval.should_pull_quotes)
                await bus.publish(
                    TelemetryEvent(
                        pair_id="KXBTC15M-95000",
                        source="VPIN_TOXICITY",
                        observed_ts_ms=t0_ms + 52_000,
                        published_ts_ms=t0_ms + 52_010,
                        recv_ns=(t0_ms + 52_010) * 1_000_000,
                        payload=dataclasses.asdict(vpin_eval),
                    )
                )

                # Resting post_only bid is canceled; new post_only bid is rejected; closing SELL passes
                self.assertEqual(portfolio.orders[rest_bid.order_id].status, OrderStatus.CANCELED)
                blocked_bid = guardian.submit_order(
                    OrderIntent(
                        "E2E-BLOCKED-BID",
                        "MM_TEST",
                        "KXBTC15M-95000",
                        "KXBTC15M-95K",
                        Venue.KALSHI,
                        OrderAction.BUY,
                        OrderSide.YES,
                        41.0,
                        5,
                        TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=(t0_ms + 52_020) * 1_000_000,
                    ),
                    now_ns=(t0_ms + 52_020) * 1_000_000,
                )
                self.assertEqual(blocked_bid.status, OrderStatus.REJECTED)
                self.assertEqual(blocked_bid.reject_reason, "VPIN_TOXIC_FLOW_PULL")

                exit_sell = guardian.submit_order(
                    OrderIntent(
                        "E2E-CLOSE-SELL",
                        "MM_TEST",
                        "KXBTC15M-95000",
                        "KXBTC15M-95K",
                        Venue.KALSHI,
                        OrderAction.SELL,
                        OrderSide.YES,
                        55.0,
                        owned,
                        TimeInForce.GTC,
                        post_only=True,
                        submitted_recv_ns=(t0_ms + 52_030) * 1_000_000,
                    ),
                    now_ns=(t0_ms + 52_030) * 1_000_000,
                )
                self.assertEqual(exit_sell.status, OrderStatus.RESTING)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
