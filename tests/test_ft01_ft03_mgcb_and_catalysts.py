"""
Unit tests for FT-01 (`edge_finder.mgcb_ev_session_scanner`) and
FT-03 (`edge_finder.catalyst_sniper`).
"""

from __future__ import annotations

import asyncio
import json
import os
import unittest
from unittest.mock import patch

import edge_finder
from edge_finder.catalyst_sniper import (
    MAX_SNIPER_IOC_PRICE_CENTS,
    build_default_catalyst_sniper_snapshot,
    build_kalshi_ioc_sniper_plan,
    is_sports_kalshi_contract,
    parse_eia_weekly_release,
    parse_scotus_syllabus,
    parse_sec_edgar_filing,
)
from edge_finder.mgcb_ev_session_scanner import (
    MGCB_CANONICAL_BOOKS,
    MichiganRabSessionLogger,
    american_to_decimal,
    assert_mgcb_execution_venue,
    build_default_mgcb_scanner_snapshot,
    devig_multiplicative,
    evaluate_single_sided_ev_wager,
    find_stage0_promo_hedges,
    normalize_mgcb_book,
    parse_odds_api_payload,
    poll_odds_api_once,
    round_to_stealth_increment,
    scan_stage1_ev_steam,
    solve_snr_bonus_hedge,
)
from edge_finder.models import FeeEngine, Venue


class TestFt01MgcbEvSessionScanner(unittest.TestCase):
    """FT-01 Michigan MGCB 12-Book Promo Hedge, +EV Steam & RAB 2022-22 Session Logger."""

    def test_all_12_mgcb_books_supported_and_normalized(self) -> None:
        self.assertEqual(len(MGCB_CANONICAL_BOOKS), 12)
        expected = {
            "DraftKings",
            "FanDuel",
            "bet365",
            "Fanatics",
            "Four Winds",
            "Caesars",
            "BetMGM",
            "theScore Bet",
            "Hard Rock",
            "BetRivers",
            "FireKeepers",
            "Eagle",
        }
        self.assertEqual(set(MGCB_CANONICAL_BOOKS), expected)
        for book in MGCB_CANONICAL_BOOKS:
            self.assertEqual(normalize_mgcb_book(book), book)
            self.assertEqual(assert_mgcb_execution_venue(book), book)
        # Odds API & rebrand aliases
        self.assertEqual(normalize_mgcb_book("williamhill_us"), "Caesars")
        self.assertEqual(normalize_mgcb_book("espnbet"), "theScore Bet")
        self.assertEqual(normalize_mgcb_book("hardrockbet"), "Hard Rock")
        self.assertEqual(normalize_mgcb_book("Eagle Casino & Sports"), "Eagle")

    def test_mi_sports_injunction_hard_blocks_kalshi_and_polymarket(self) -> None:
        for venue in ("Kalshi", "kalshi_l2", "Polymarket", "poly_us", "poly_global"):
            with self.assertRaises(PermissionError):
                assert_mgcb_execution_venue(venue, michigan_resident=True)
            with self.assertRaises(PermissionError):
                solve_snr_bonus_hedge(
                    bonus_book="DraftKings",
                    hedge_book=venue,
                    bonus_outcome="Team A",
                    hedge_outcome="Team B",
                    bonus_face_usd=200.0,
                    bonus_odds=450,
                    hedge_odds=-500,
                    michigan_resident=True,
                )
            ev = evaluate_single_sided_ev_wager(
                event_id="evt_mi_block",
                book=venue,
                outcome="Team A",
                odds=220,
                fair_prob=0.40,
                bankroll_usd=2_000.0,
                michigan_resident=True,
            )
            self.assertFalse(ev.approved)
            self.assertEqual(ev.rejection_reason, "MI_SPORTS_INJUNCTION_BLOCK")
            self.assertEqual(ev.stealth_stake_usd, 0.0)

    def test_odds_api_parser_and_devig_with_readonly_l2(self) -> None:
        fair, overround = devig_multiplicative({"A": american_to_decimal(-105), "B": american_to_decimal(-105)})
        self.assertAlmostEqual(fair["A"], 0.5, places=6)
        self.assertAlmostEqual(fair["B"], 0.5, places=6)
        self.assertGreater(overround, 0.02)

        payload = [
            {
                "id": "nba_001",
                "sport_key": "basketball_nba",
                "home_team": "Pistons",
                "away_team": "Knicks",
                "commence_time": "2026-12-07T23:00:00Z",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "title": "Pinnacle",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Pistons", "price": 150},
                                    {"name": "Knicks", "price": -170},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "draftkings",
                        "title": "DraftKings",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Pistons", "price": 180},
                                    {"name": "Knicks", "price": -210},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "kalshi",
                        "title": "Kalshi",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Pistons", "price": 2.50},
                                    {"name": "Knicks", "price": 1.6667},
                                ],
                            }
                        ],
                    },
                ],
            }
        ]
        events = parse_odds_api_payload(
            payload,
            read_only_l2_probs={"nba_001": {"polymarket": {"Pistons": 0.40, "Knicks": 0.60}}},
        )
        self.assertEqual(len(events), 1)
        ev = events[0]
        # Kalshi/Pinnacle must NOT appear in executable MGCB quotes
        self.assertTrue(all(q.book == "DraftKings" for q in ev.mgcb_quotes))
        self.assertIn("Pinnacle", ev.oracle_sources)
        self.assertIn("Kalshi_L2_ReadOnly", ev.oracle_sources)
        self.assertIn("Polymarket_L2_ReadOnly", ev.oracle_sources)
        self.assertAlmostEqual(sum(ev.fair_probabilities.values()), 1.0, places=5)

    def test_optional_async_poller_offline_and_mocked(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ODDS_API_KEY", None)
            res = asyncio.run(poll_odds_api_once(api_key=""))
            self.assertEqual(res["status"], "OFFLINE_NO_API_KEY")
            self.assertEqual(res["events_count"], 0)

        class _FakeResp:
            def raise_for_status(self) -> None:
                return None

            def json(self):
                return [
                    {
                        "id": "mock_evt",
                        "sport_key": "basketball_nba",
                        "home_team": "A",
                        "away_team": "B",
                        "bookmakers": [],
                    }
                ]

        class _FakeClient:
            async def get(self, url, params=None, timeout=10.0):
                return _FakeResp()

        res_ok = asyncio.run(poll_odds_api_once(api_key="test_key_123", http_client=_FakeClient()))
        self.assertEqual(res_ok["status"], "OK")
        self.assertEqual(res_ok["events_count"], 1)

    def test_stage0_welcome_bonus_hedge_solver(self) -> None:
        # +450 (5.50 dec) hedged at -420 (1.2381 dec) -> conv = 4.5 * 0.238095 / 1.238095 = 86.54%
        sol = solve_snr_bonus_hedge(
            bonus_book="bet365",
            hedge_book="FanDuel",
            bonus_outcome="Underdog",
            hedge_outcome="Favorite",
            bonus_face_usd=200.0,
            bonus_odds=450,
            hedge_odds=-420,
        )
        self.assertTrue(sol.passes_target_gate)
        self.assertGreaterEqual(sol.conversion_rate_pct, 72.0)
        self.assertEqual(sol.verdict, "APPROVED_STAGE0_PROMO_HEDGE")
        # Verify equalized payout on both outcomes
        win_bonus_net = sol.bonus_face_usd * (sol.bonus_decimal_odds - 1.0) - sol.optimal_hedge_stake_usd
        win_hedge_net = sol.optimal_hedge_stake_usd * (sol.hedge_decimal_odds - 1.0)
        self.assertAlmostEqual(win_bonus_net, win_hedge_net, delta=0.05)

        # Low-odds bonus (-110 vs -110) gives ~45.4% conversion -> fails >= 72% gate
        low_sol = solve_snr_bonus_hedge(
            bonus_book="DraftKings",
            hedge_book="Caesars",
            bonus_outcome="Side A",
            hedge_outcome="Side B",
            bonus_face_usd=100.0,
            bonus_odds=-110,
            hedge_odds=-110,
        )
        self.assertFalse(low_sol.passes_target_gate)
        self.assertLess(low_sol.conversion_rate_pct, 72.0)

        # Same book rejected
        with self.assertRaises(ValueError):
            solve_snr_bonus_hedge(
                bonus_book="DraftKings",
                hedge_book="DraftKings",
                bonus_outcome="A",
                hedge_outcome="B",
                bonus_face_usd=100.0,
                bonus_odds=400,
                hedge_odds=-450,
            )

    def test_stage1_obbba_ev_filter_and_stealth_rounding(self) -> None:
        self.assertEqual(round_to_stealth_increment(37.4), 40.0)
        self.assertEqual(round_to_stealth_increment(114.0), 125.0)
        self.assertEqual(round_to_stealth_increment(2.0), 0.0)

        # Strong +EV (+10% pre-tax edge) passes OBBBA 90% loss cap hurdle
        good = evaluate_single_sided_ev_wager(
            event_id="evt_1",
            book="DraftKings",
            outcome="Pistons",
            odds=275,  # 3.75 dec
            fair_prob=0.30,  # edge = 12.5%
            bankroll_usd=3_000.0,
        )
        self.assertTrue(good.approved)
        self.assertGreaterEqual(good.pre_tax_edge_pct, 4.8)
        self.assertGreater(good.after_tax_ev_pct, 0.0)
        self.assertTrue(good.stealth_stake_usd % 10 == 0 or good.stealth_stake_usd % 25 == 0)

        # Thin +2.0% edge fails the +4.8% OBBBA hurdle
        thin = evaluate_single_sided_ev_wager(
            event_id="evt_2",
            book="FanDuel",
            outcome="Team A",
            odds=104,  # 2.04 dec
            fair_prob=0.50,  # +2.0% edge
            bankroll_usd=3_000.0,
        )
        self.assertFalse(thin.approved)
        self.assertIn(thin.rejection_reason, ("REJECTED_OBBBA_TAX_DESTROYED_EV", "REJECTED_BELOW_4_8PCT_OBBBA_HURDLE"))

        # Negative EV rejected
        neg = evaluate_single_sided_ev_wager(
            event_id="evt_3",
            book="BetMGM",
            outcome="Team B",
            odds=-110,
            fair_prob=0.48,
            bankroll_usd=3_000.0,
        )
        self.assertFalse(neg.approved)
        self.assertEqual(neg.rejection_reason, "REJECTED_NEGATIVE_PRETAX_EV")

        # Two-sided arb explicitly rejected
        arb = evaluate_single_sided_ev_wager(
            event_id="evt_4",
            book="Caesars",
            outcome="Team A",
            odds=275,
            fair_prob=0.30,
            bankroll_usd=3_000.0,
            is_two_sided_arb=True,
        )
        self.assertFalse(arb.approved)
        self.assertEqual(arb.rejection_reason, "REJECTED_TWO_SIDED_ARB_TAX_TRAP")

    def test_rab_2022_22_sqlite_session_logger_and_tax_escrow(self) -> None:
        with MichiganRabSessionLogger(":memory:") as logger:
            s1 = logger.log_session(
                operator="DraftKings",
                login_ts_utc="2026-12-07T15:00:00+00:00",
                logout_ts_utc="2026-12-07T16:00:00+00:00",
                start_balance_usd=500.0,
                end_balance_usd=800.0,
                deposits_usd=100.0,
                withdrawals_usd=0.0,
                notes="Session 1",
            )
            # Net PnL = (800 - 500) - 100 + 0 = +200.0; 32% escrow = 64.0 (MI 4.25% = 8.50, Fed = 55.50)
            self.assertEqual(s1.net_session_pnl_usd, 200.0)
            self.assertEqual(s1.tax_escrow_usd, 64.0)
            self.assertEqual(s1.mi_1040es_escrow_usd, 8.5)
            self.assertEqual(s1.fed_1040es_escrow_usd, 55.5)

            s2 = logger.log_session(
                operator="FanDuel",
                login_ts_utc="2026-12-07T17:00:00+00:00",
                logout_ts_utc="2026-12-07T17:30:00+00:00",
                start_balance_usd=400.0,
                end_balance_usd=350.0,
                notes="Session 2 loss",
            )
            self.assertEqual(s2.net_session_pnl_usd, -50.0)
            self.assertEqual(s2.tax_escrow_usd, 0.0)

            self.assertEqual(len(logger.list_sessions()), 2)
            self.assertEqual(len(logger.list_sessions(operator="DraftKings")), 1)

            summary = logger.tax_escrow_summary()
            self.assertEqual(summary["session_count"], 2)
            self.assertEqual(summary["net_pnl_usd"], 150.0)
            # 2026 OBBBA §70114 90% loss cap: allowable_losses = min(0.90*50, 200) = 45.0 -> taxable = 155.0
            self.assertEqual(summary["allowable_losses_usd"], 45.0)
            self.assertEqual(summary["taxable_income_usd"], 155.0)
            self.assertEqual(summary["quarterly_escrow_total_usd"], 49.6)  # 32% of 155
            self.assertAlmostEqual(summary["fed_1040es_usd"] + summary["mi_1040es_usd"], 49.6, places=2)

    def test_obbba_90pct_loss_cap_on_breakeven_sessions(self) -> None:
        with MichiganRabSessionLogger(":memory:") as logger:
            logger.log_session(operator="DraftKings", start_balance_usd=500.0, end_balance_usd=600.0)
            logger.log_session(operator="FanDuel", start_balance_usd=500.0, end_balance_usd=400.0)
            summary = logger.tax_escrow_summary()
            self.assertEqual(summary["net_pnl_usd"], 0.0)
            self.assertEqual(summary["allowable_losses_usd"], 90.0)
            self.assertEqual(summary["taxable_income_usd"], 10.0)
            self.assertEqual(summary["quarterly_escrow_total_usd"], 3.2)

    def test_poll_odds_api_once_validates_sport_and_redacts_apikey_errors(self) -> None:
        with self.assertRaises(ValueError):
            asyncio.run(poll_odds_api_once(sport="basketball_nba/../evil", api_key="secret123"))

        class _FailingClient:
            async def get(self, url: str, params: dict, timeout: float):
                raise RuntimeError(f"GET {url}?apiKey={params['apiKey']}&regions=us failed")

        res = asyncio.run(
            poll_odds_api_once(
                sport="basketball_nba",
                api_key="my_super_secret_key_999",
                http_client=_FailingClient(),
            )
        )
        self.assertEqual(res["status"], "OFFLINE_FETCH_ERROR")
        self.assertNotIn("my_super_secret_key_999", res["error"])
        self.assertIn("apiKey=[REDACTED]", res["error"])

    def test_spreads_keyed_by_point_and_invalid_point_skipped(self) -> None:
        payload = [
            {
                "id": "nba_spread_line_match",
                "sport_key": "basketball_nba",
                "home_team": "Detroit Pistons",
                "away_team": "Boston Celtics",
                "commence_time": "2026-12-07T23:30:00Z",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "title": "Pinnacle",
                        "markets": [
                            {
                                "key": "spreads",
                                "outcomes": [
                                    {"name": "Detroit Pistons", "price": -105, "point": -3.5},
                                    {"name": "Boston Celtics", "price": -105, "point": 3.5},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "draftkings",
                        "title": "DraftKings",
                        "markets": [
                            {
                                "key": "spreads",
                                "outcomes": [
                                    # Same line (-3.5) with big +EV edge -> should match
                                    {"name": "Detroit Pistons", "price": 120, "point": -3.5},
                                    # Different line (-4.5) -> must NOT match Pinnacle's -3.5
                                    {"name": "Detroit Pistons", "price": 200, "point": -4.5},
                                    # NaN point -> must be skipped
                                    {"name": "Boston Celtics", "price": 200, "point": float("nan")},
                                ],
                            }
                        ],
                    },
                ],
            }
        ]
        events = parse_odds_api_payload(payload, market_key="spreads")
        self.assertEqual(len(events), 1)
        self.assertIn("Detroit Pistons@-3.5", events[0].fair_probabilities)
        self.assertEqual(len(events[0].mgcb_quotes), 2)
        cands = scan_stage1_ev_steam(events, bankroll_usd=2_500.0, include_rejected=True)
        self.assertEqual(len(cands), 1)
        self.assertTrue(cands[0].approved)
        self.assertEqual(cands[0].american_odds, 120)

    def test_default_mgcb_snapshot_is_json_serializable(self) -> None:
        snap = build_default_mgcb_scanner_snapshot()
        encoded = json.dumps(snap)
        self.assertIn("FT-01_MGCB_EV_SESSION_SCANNER", encoded)
        self.assertEqual(snap["mgcb_books_count"], 12)
        self.assertEqual(snap["kalshi_polymarket_sports_orders_mi"], 0)
        self.assertGreaterEqual(len(snap["stage0_promo_hedges"]), 1)
        self.assertGreaterEqual(len(snap["stage1_ev_steam"]), 1)


class TestFt03CatalystSniper(unittest.TestCase):
    """FT-03 SEC EDGAR / SCOTUS / EIA Catalyst Parsers & Kalshi IOC <= 60c Sniper."""

    def test_sec_edgar_8k_effect_and_s1a_noise_filter(self) -> None:
        ma = parse_sec_edgar_filing(
            {
                "form_type": "8-K",
                "ticker": "ACME",
                "company_name": "Acme Corp",
                "accession_number": "0001-26-0001",
                "items": ["1.01"],
                "text": "Item 1.01 Definitive Agreement for cash acquisition.",
            }
        )
        self.assertTrue(ma.triggered)
        self.assertEqual(ma.catalyst_type, "SEC_8K_ITEM_1_01_MA")
        self.assertEqual(ma.direction, "YES")

        ceo = parse_sec_edgar_filing(
            {
                "form_type": "8-K",
                "ticker": "GLOB",
                "company_name": "Globex Inc",
                "accession_number": "0001-26-0002",
                "items": ["5.02"],
                "text": "Item 5.02 Resignation of Chief Executive Officer.",
            }
        )
        self.assertTrue(ceo.triggered)
        self.assertEqual(ceo.catalyst_type, "SEC_8K_ITEM_5_02_CEO")

        eff = parse_sec_edgar_filing(
            {
                "form_type": "EFFECT",
                "ticker": "NOVA",
                "company_name": "Nova Inc",
                "accession_number": "9999-26-0003",
            }
        )
        self.assertTrue(eff.triggered)
        self.assertEqual(eff.catalyst_type, "SEC_EFFECT_NOTICE")

        # Procedural S-1/A MUST be filtered out
        s1a = parse_sec_edgar_filing(
            {
                "form_type": "S-1/A",
                "ticker": "NOVA",
                "company_name": "Nova Inc",
                "accession_number": "0001-26-0004",
                "text": "Amendment No. 4 to Form S-1",
            }
        )
        self.assertFalse(s1a.triggered)
        self.assertEqual(s1a.rejection_reason, "IGNORED_PROCEDURAL_S1A_NOISE")

    def test_scotus_syllabus_parser_affirmed_reversed_vacated(self) -> None:
        rev = parse_scotus_syllabus(
            "SUPREME COURT OF THE UNITED STATES\n"
            "JONES v. SEC\n"
            "No. 25-777. Decided June 18, 2026\n"
            "Held: The lower court erred. Reversed and remanded.",
            expected_yes_holding="REVERSED",
        )
        self.assertTrue(rev.triggered)
        self.assertEqual(rev.metadata["docket"], "25-777")
        self.assertIn("JONES v. SEC", rev.metadata["case_name"])
        self.assertEqual(rev.metadata["holding_direction"], "REVERSED")
        self.assertEqual(rev.direction, "YES")

        aff = parse_scotus_syllabus(
            "ALPHA CORP v. EPA\nNo. 25-888. Decided June 22, 2026\nHeld: Judgment affirmed.",
            expected_yes_holding="REVERSED",
        )
        self.assertTrue(aff.triggered)
        self.assertEqual(aff.metadata["holding_direction"], "AFFIRMED")
        self.assertEqual(aff.direction, "NO")

        vac = parse_scotus_syllabus(
            "DOE v. STATE BOARD\nNo. 25-999. Decided June 25, 2026\nHeld: Vacated and remanded.",
            expected_yes_holding="VACATED",
        )
        self.assertTrue(vac.triggered)
        self.assertEqual(vac.metadata["holding_direction"], "VACATED")
        self.assertEqual(vac.direction, "YES")

        # Terminal disposition wins over earlier lower-court procedural history
        terminal = parse_scotus_syllabus(
            "ACME v. UNITED STATES\nNo. 25-1010. Decided June 28, 2026\n"
            "Held: Although the Fifth Circuit reversed the District Court and vacated the injunction, "
            "this Court concludes the agency acted within its statutory authority. Judgment affirmed.",
            expected_yes_holding="AFFIRMED",
        )
        self.assertTrue(terminal.triggered)
        self.assertEqual(terminal.metadata["holding_direction"], "AFFIRMED")
        self.assertEqual(terminal.direction, "YES")

    def test_expanded_sports_prefixes_and_word_boundary_title_checks(self) -> None:
        for ticker in ("KXWNBA-26", "KXMLS-26", "KXATP-USO", "KXWTA-USO", "KXFIFA-WC", "KXNCAA-26", "KXSB-LXI", "KXCBB-26", "KXCFB-26"):
            self.assertTrue(is_sports_kalshi_contract(ticker), f"Expected sports block for {ticker}")
        self.assertTrue(is_sports_kalshi_contract("KXGENERIC-1", title="Who wins the NBA"))
        self.assertTrue(is_sports_kalshi_contract("KXGENERIC-2", title="March Madness Winner"))
        self.assertTrue(is_sports_kalshi_contract("KXGENERIC-3", title="WNBA Championship"))
        self.assertFalse(is_sports_kalshi_contract("KXFED-26DEC", category="ECONOMICS", title="Fed rate decision"))

    def test_eia_weekly_release_parser_crude_and_natgas(self) -> None:
        crude = parse_eia_weekly_release(
            {"commodity": "CRUDE_OIL", "actual": -5.1, "consensus": -1.5, "unit": "MMbbl"},
            min_abs_surprise=1.0,
        )
        self.assertTrue(crude.triggered)
        self.assertAlmostEqual(crude.metadata["surprise"], -3.6, places=4)
        self.assertEqual(crude.metadata["eia_direction"], "BULLISH_DRAW")
        self.assertEqual(crude.direction, "YES")

        gas_text = parse_eia_weekly_release(
            {
                "commodity": "NATURAL_GAS",
                "consensus": 42.0,
                "text": "Working gas in storage increased by 58 Bcf from the previous week.",
            },
            min_abs_surprise=5.0,
        )
        self.assertTrue(gas_text.triggered)
        self.assertAlmostEqual(gas_text.metadata["surprise"], 16.0, places=4)
        self.assertEqual(gas_text.metadata["eia_direction"], "BEARISH_BUILD")
        self.assertEqual(gas_text.direction, "NO")

        inline = parse_eia_weekly_release(
            {"commodity": "CRUDE_OIL", "actual": -1.1, "consensus": -1.0, "unit": "MMbbl"},
            min_abs_surprise=1.0,
        )
        self.assertFalse(inline.triggered)
        self.assertEqual(inline.rejection_reason, "EIA_SURPRISE_BELOW_THRESHOLD")

    def test_kalshi_ioc_60c_sniper_resale_ladder_and_guardrails(self) -> None:
        sig = parse_sec_edgar_filing(
            {
                "form_type": "8-K",
                "ticker": "ACME",
                "company_name": "Acme Corp",
                "accession_number": "0001-26-1001",
                "items": ["1.01"],
                "text": "Item 1.01 Merger Definitive Agreement",
            }
        )
        plan = build_kalshi_ioc_sniper_plan(
            sig,
            ticker="KXMA-ACME-26DEC",
            best_ask_cents=55.0,
            ask_depth=200,
            max_notional_usd=500.0,
            category="CORPORATE",
        )
        self.assertTrue(plan.approved)
        self.assertEqual(plan.time_in_force, "IOC")
        self.assertLessEqual(plan.limit_price_cents, MAX_SNIPER_IOC_PRICE_CENTS)
        self.assertEqual(plan.contracts, 200)
        # Verify exact Kalshi centicent entry taker fee
        expected_entry_fee = FeeEngine.taker_fee_usd(Venue.KALSHI, 55.0, 200)
        self.assertEqual(plan.entry_taker_fee_usd, expected_entry_fee)
        # Verify 15-30s resale ladder into 90c+ bids
        self.assertEqual(sum(t.contracts for t in plan.resale_ladder), plan.contracts)
        for tranche in plan.resale_ladder:
            self.assertGreaterEqual(tranche.delay_seconds, 15)
            self.assertLessEqual(tranche.delay_seconds, 30)
            self.assertGreaterEqual(tranche.target_bid_cents, 90.0)
        self.assertGreater(plan.expected_net_profit_usd, 0.0)

        # Reject ask > 60.0c
        over_cap = build_kalshi_ioc_sniper_plan(
            sig,
            ticker="KXMA-ACME-26DEC",
            best_ask_cents=61.0,
            ask_depth=200,
            max_notional_usd=500.0,
            category="CORPORATE",
        )
        self.assertFalse(over_cap.approved)
        self.assertEqual(over_cap.rejection_reason, "REJECTED_ASK_ABOVE_60C_CAP")
        self.assertEqual(over_cap.contracts, 0)

        # Reject sports ticker in MI
        self.assertTrue(is_sports_kalshi_contract("KXNBA-DET-BOS"))
        sports_rej = build_kalshi_ioc_sniper_plan(
            sig,
            ticker="KXNBA-DET-BOS",
            best_ask_cents=50.0,
            ask_depth=200,
            max_notional_usd=500.0,
            category="SPORTS",
            michigan_resident=True,
        )
        self.assertFalse(sports_rej.approved)
        self.assertEqual(sports_rej.rejection_reason, "REJECTED_MI_SPORTS_INJUNCTION")

    def test_default_catalyst_snapshot_and_package_exports_invariant(self) -> None:
        snap = build_default_catalyst_sniper_snapshot()
        encoded = json.dumps(snap)
        self.assertIn("FT-03_CATALYST_SNIPER", encoded)
        self.assertEqual(snap["max_ioc_cap_cents"], 60.0)
        self.assertEqual(len(snap["sniper_plans"]), 3)
        self.assertTrue(all(p["approved"] for p in snap["sniper_plans"]))
        self.assertEqual(len(snap["guardrail_rejections"]), 2)
        self.assertTrue(all(not r["approved"] for r in snap["guardrail_rejections"]))
        # CI-pinned package export count invariant
        self.assertEqual(len(edge_finder.__all__), 227)


if __name__ == "__main__":
    unittest.main()
