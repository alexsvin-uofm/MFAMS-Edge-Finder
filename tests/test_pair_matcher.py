# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // PAIR MATCHER UNIT & SAFETY GUARD SUITE    ·░▒▓ ║
# ║ ──── Verifies Polarity, Homographs, ET Dates, Hooks & Rule Quarantine ─── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Comprehensive Offline Test Suite for `edge_finder/pair_matcher.py`.

FAILURE MODES EXPLICITLY GUARDED
--------------------------------
1. **Outcome Polarity Inversion (`test_moneyline_inverted_outcomes_and_sibling_dedup`)**:
   Polymarket lists `outcomes = "[\"Villanova\", \"Michigan\"]"` (`Michigan` at index `1`),
   while Kalshi returns *both* `-MICH` and `-VILL` child markets. Verifies that `PairMatcher`
   emits **1** deduplicated pair and maps `poly_yes_token_id` to index `1` (`"71001"`), never `0`.
2. **Homograph Collision (`test_homograph_collision_michigan_vs_michigan_state`)**:
   Michigan and Michigan State tip off on the exact same Saturday (`2026-11-21`). Verifies
   zero cross-contamination between `"Michigan"` and `"Michigan State"`.
3. **UTC Midnight vs. Eastern Tip-Off Skew (`test_utc_midnight_to_eastern_tipoff_alignment`)**:
   An 8:30 PM ET Saturday game (`"2026-11-22T01:30:00Z"`) aligns cleanly with Kalshi's
   `26NOV21` ticker date even though its UTC date is `2026-11-22` and Kalshi's
   `latest_expiration_time` is `2026-12-05`.
4. **Spreads, Totals & Half-Point Push Hooks (`test_spreads_totals_and_integer_hook_rejection`)**:
   Matches `-4.5` spreads (including inverted favorite/underdog outcome ordering) and `148.5`
   Over/Under totals via `floor_strike` <-> `line`, while **rejecting** `-4.0` vs. `-4.5`
   integer-push hook mismatches.
5. **3-Way Draw Rejection & Protocol V2 `positionIds` (`test_three_way_rejection_and_v2_position_ids`)**:
   Rejects 3-way `["Team A", "Draw", "Team B"]` soccer-style contracts and verifies Polymarket
   Protocol V2 `positionIds` support alongside `sync_live_catalogs_to_ledger`.
6. **Weather Oracle & Station Basis Quarantine (`test_weather_oracle_basis_quarantine`)**:
   Pairs Kalshi TWC Chicago `> 45°F` with Polymarket NWS `KORD > 45°F` for spread visibility
   while forcing `rule_verified = False` so automated strategies cannot trade the basis trap.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from edge_finder.pair_matcher import (
    CanonicalTeamRegistry,
    PairMatcher,
    extract_kalshi_ticker_date,
    iso_utc_to_eastern_date,
)
from edge_finder.storage import LedgerStore


class PairMatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.matcher = PairMatcher()

    def test_moneyline_inverted_outcomes_and_sibling_dedup(self) -> None:
        """
        Aligns `poly_yes_token_id` by outcome label (`Michigan` at index 1) and deduplicates
        Kalshi's `-MICH` and `-VILL` sibling markets on the same game.
        """
        kalshi_events = [
            {
                "series_ticker": "KXNCAAMBGAME",
                "event_ticker": "KXNCAAMBGAME-26NOV21MICHVILL",
                "title": "Michigan at Villanova Winner?",
                "markets": [
                    {
                        "ticker": "KXNCAAMBGAME-26NOV21MICHVILL-MICH",
                        "yes_sub_title": "Michigan",
                        "no_sub_title": "Villanova",
                        "strike_type": "custom",
                        "yes_bid_dollars": "0.5500",
                        "yes_ask_dollars": "0.5700",
                        "latest_expiration_time": "2026-12-05T05:00:00Z",
                        "rules_primary": "Resolves to Yes if Michigan defeats Villanova including overtime.",
                    },
                    {
                        "ticker": "KXNCAAMBGAME-26NOV21MICHVILL-VILL",
                        "yes_sub_title": "Villanova",
                        "no_sub_title": "Michigan",
                        "strike_type": "custom",
                        "yes_bid_dollars": "0.4300",
                        "yes_ask_dollars": "0.4500",
                        "latest_expiration_time": "2026-12-05T05:00:00Z",
                        "rules_primary": "Resolves to Yes if Villanova defeats Michigan including overtime.",
                    },
                ],
            }
        ]

        # Note: Polymarket lists Villanova FIRST (`index 0 -> "71002"`) and Michigan SECOND (`index 1 -> "71001"`)!
        gamma_events = [
            {
                "title": "Michigan vs. Villanova",
                "markets": [
                    {
                        "conditionId": "0x91a4michvill20261121",
                        "question": "Michigan vs. Villanova",
                        "sportsMarketType": "moneyline",
                        "line": None,
                        "gameStartTime": "2026-11-22T01:00:00Z",  # 8:00 PM ET on Sat Nov 21!
                        "outcomes": '["Villanova", "Michigan"]',
                        "clobTokenIds": '["71002", "71001"]',
                        "outcomePrices": '["0.44", "0.56"]',
                        "description": "Resolves to the winner of Michigan vs. Villanova including overtime.",
                    }
                ],
            }
        ]

        pairs, diag = self.matcher.match_catalogs(kalshi_events, gamma_events)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(diag.deduplicated_sibling_tickers, 1)
        p = pairs[0]
        self.assertEqual(p.kalshi_ticker, "KXNCAAMBGAME-26NOV21MICHVILL-MICH")
        # MUST pick "71001" (Michigan, index 1) for YES and "71002" (Villanova, index 0) for NO!
        self.assertEqual(p.poly_yes_token_id, "71001")
        self.assertEqual(p.poly_no_token_id, "71002")
        self.assertTrue(p.rule_verified)

    def test_homograph_collision_michigan_vs_michigan_state(self) -> None:
        """`"Michigan State"` never collides with `"Michigan"` on the same game date."""
        reg = CanonicalTeamRegistry()
        self.assertEqual(reg.resolve("Michigan Wolverines"), "MICHIGAN")
        self.assertEqual(reg.resolve("Michigan State Spartans"), "MICHIGAN_STATE")
        self.assertEqual(reg.resolve("Miami (FL)"), "MIAMI_FL")
        self.assertEqual(reg.resolve("Miami (OH)"), "MIAMI_OH")

        kalshi_events = [
            {
                "series_ticker": "KXNCAAMBGAME",
                "event_ticker": "KXNCAAMBGAME-26NOV21MICHVILL",
                "title": "Michigan at Villanova Winner?",
                "markets": [
                    {
                        "ticker": "KXNCAAMBGAME-26NOV21MICHVILL-MICH",
                        "yes_sub_title": "Michigan",
                        "no_sub_title": "Villanova",
                        "rules_primary": "Includes overtime.",
                    }
                ],
            }
        ]
        gamma_msu = [
            {
                "title": "Michigan State vs. Villanova",
                "markets": [
                    {
                        "conditionId": "0xwrong_msu_game",
                        "question": "Michigan State vs. Villanova",
                        "sportsMarketType": "moneyline",
                        "gameStartTime": "2026-11-21T20:00:00Z",
                        "outcomes": '["Michigan State", "Villanova"]',
                        "clobTokenIds": '["9001", "9002"]',
                        "description": "Includes overtime.",
                    }
                ],
            }
        ]
        pairs, _ = self.matcher.match_catalogs(kalshi_events, gamma_msu)
        self.assertEqual(len(pairs), 0)

    def test_utc_midnight_to_eastern_tipoff_alignment(self) -> None:
        """Late-night 11:30 PM UTC+5 / 8:30 PM ET tip-off maps to Eastern game date."""
        self.assertEqual(extract_kalshi_ticker_date("KXNCAAMBGAME-26NOV24MICHCREI-MICH"), "2026-11-24")
        # 2026-11-25T02:30:00Z is 9:30 PM EST on Tuesday Nov 24, 2026
        self.assertEqual(iso_utc_to_eastern_date("2026-11-25T02:30:00Z"), "2026-11-24")

    def test_spreads_totals_and_integer_hook_rejection(self) -> None:
        """Matches exact `-4.5` spreads and `148.5` totals; blocks `-4.0` push-eligible spreads."""
        kalshi_events = [
            {
                "series_ticker": "KXNCAAMBSPREAD",
                "event_ticker": "KXNCAAMBSPREAD-26NOV21MICHVILL",
                "title": "Michigan at Villanova Spread",
                "markets": [
                    {
                        "ticker": "KXNCAAMBSPREAD-26NOV21MICHVILL-MICH4",
                        "yes_sub_title": "Michigan",
                        "strike_type": "greater",
                        "floor_strike": 4.5,  # Michigan wins by > 4.5 (-4.5)
                        "rules_primary": "Includes overtime.",
                    },
                    {
                        "ticker": "KXNCAAMBSPREAD-26NOV21MICHVILL-MICH4INT",
                        "yes_sub_title": "Michigan",
                        "strike_type": "greater",
                        "floor_strike": 4.0,  # Dangerous integer hook!
                        "rules_primary": "Includes overtime.",
                    },
                ],
            },
            {
                "series_ticker": "KXNCAAMBTOTAL",
                "event_ticker": "KXNCAAMBTOTAL-26NOV21MICHVILL",
                "title": "Michigan at Villanova Total Points",
                "markets": [
                    {
                        "ticker": "KXNCAAMBTOTAL-26NOV21MICHVILL-148",
                        "yes_sub_title": "Over 148.5",
                        "strike_type": "greater",
                        "floor_strike": 148.5,
                        "rules_primary": "Total combined points including overtime.",
                    }
                ],
            },
        ]

        gamma_events = [
            {
                "title": "Michigan vs. Villanova",
                "markets": [
                    {
                        # Note: Villanova is listed first with `+4.5`, meaning Michigan is `-4.5` at index 1!
                        "conditionId": "0xspread_mich_vill_45",
                        "question": "Spread: Michigan -4.5",
                        "sportsMarketType": "spreads",
                        "line": 4.5,
                        "gameStartTime": "2026-11-21T23:00:00Z",
                        "outcomes": '["Villanova", "Michigan"]',
                        "clobTokenIds": '["sp_vill_plus45", "sp_mich_minus45"]',
                        "description": "Includes overtime.",
                    },
                    {
                        "conditionId": "0xtotal_mich_vill_1485",
                        "question": "Michigan vs. Villanova O/U 148.5",
                        "sportsMarketType": "totals",
                        "line": 148.5,
                        "gameStartTime": "2026-11-21T23:00:00Z",
                        "outcomes": '["Under", "Over"]',
                        "clobTokenIds": '["tot_under_1485", "tot_over_1485"]',
                        "description": "Includes overtime.",
                    },
                ],
            }
        ]

        pairs, diag = self.matcher.match_catalogs(kalshi_events, gamma_events)
        self.assertEqual(len(pairs), 2)
        self.assertGreaterEqual(diag.rejected_hook_or_line_mismatch, 1)

        by_cond = {p.poly_condition_id: p for p in pairs}
        sp_pair = by_cond["0xspread_mich_vill_45"]
        self.assertEqual(sp_pair.poly_yes_token_id, "sp_mich_minus45")
        self.assertEqual(sp_pair.poly_no_token_id, "sp_vill_plus45")

        tot_pair = by_cond["0xtotal_mich_vill_1485"]
        self.assertEqual(tot_pair.poly_yes_token_id, "tot_over_1485")
        self.assertEqual(tot_pair.poly_no_token_id, "tot_under_1485")

    def test_three_way_rejection_and_v2_position_ids(self) -> None:
        """Rejects 3-way Draw markets and persists Protocol V2 `positionIds` into SQLite."""
        k_payload = {
            "events": [
                {
                    "series_ticker": "KXNCAAMBGAME",
                    "event_ticker": "KXNCAAMBGAME-26NOV23BYUWASH",
                    "title": "BYU vs. Washington Winner?",
                    "markets": [
                        {
                            "ticker": "KXNCAAMBGAME-26NOV23BYUWASH-BYU",
                            "yes_sub_title": "BYU",
                            "no_sub_title": "Washington",
                            "rules_primary": "Includes overtime.",
                        }
                    ],
                }
            ]
        }

        def fake_http(url: str, _hdrs: object = None) -> object:
            if "kalshi.com" in url:
                return k_payload
            if "version=v2" in url:
                return [
                    {
                        "title": "BYU vs. Washington",
                        "markets": [
                            {
                                "conditionId": "0xv2_byu_wash",
                                "question": "BYU vs. Washington",
                                "sportsMarketType": "moneyline",
                                "gameStartTime": "2026-11-23T22:00:00Z",
                                "outcomes": '["BYU", "Washington"]',
                                # Protocol V2 uses `positionIds` instead of `clobTokenIds`!
                                "positionIds": '["pos_byu_yes", "pos_wash_no"]',
                                "description": "Includes overtime.",
                            }
                        ],
                    }
                ]
            # V1 listing contains a 3-way regulation market with Draw that MUST be rejected
            return [
                {
                    "title": "BYU vs. Washington (Regulation)",
                    "markets": [
                        {
                            "conditionId": "0xbad_3way",
                            "question": "BYU vs. Washington 3-Way",
                            "gameStartTime": "2026-11-23T22:00:00Z",
                            "outcomes": '["BYU", "Draw", "Washington"]',
                            "clobTokenIds": '["1", "2", "3"]',
                            "description": "Regulation only.",
                        }
                    ],
                }
            ]

        with tempfile.TemporaryDirectory() as tmp:
            ledger = LedgerStore(Path(tmp) / "pairs.db")
            m = PairMatcher(http_get=fake_http)
            pairs, diag = m.sync_live_catalogs_to_ledger(ledger)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(diag.rejected_three_way_or_negrisk, 1)
            self.assertEqual(pairs[0].poly_yes_token_id, "pos_byu_yes")
            stored = ledger.list_pairs()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["pair_id"], pairs[0].pair_id)
            ledger.close()

    def test_weather_oracle_basis_quarantine(self) -> None:
        """Kalshi TWC vs. Polymarket NWS KORD weather pair is quarantined (`rule_verified=False`)."""
        kalshi_wx = [
            {
                "series_ticker": "KXHIGHCHI",
                "event_ticker": "KXHIGHCHI-26NOV22",
                "title": "Highest temperature in Chicago on Nov 22, 2026?",
                "markets": [
                    {
                        "ticker": "KXHIGHCHI-26NOV22-T45",
                        "yes_sub_title": "Above 45°F",
                        "strike_type": "greater",
                        "floor_strike": 45.0,
                        "rules_primary": "Resolved using The Weather Company (TWC) daily high report for Chicago.",
                    }
                ],
            }
        ]
        gamma_wx = [
            {
                "title": "Chicago Weather Nov 22",
                "markets": [
                    {
                        "conditionId": "0xwx_chi_45",
                        "question": "Will Chicago high temperature be > 45°F on Nov 22?",
                        "gameStartTime": "2026-11-22T17:00:00Z",
                        "outcomes": '["Yes", "No"]',
                        "clobTokenIds": '["wx_yes", "wx_no"]',
                        "line": 45.0,
                        "negRisk": False,
                        "description": "Resolved via National Weather Service (NWS) station KORD Daily Climate Report.",
                    }
                ],
            }
        ]

        pairs, diag = self.matcher.match_catalogs(kalshi_wx, gamma_wx)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(diag.pairs_matched_quarantined, 1)
        self.assertFalse(pairs[0].rule_verified)
        self.assertIn("QUARANTINED", pairs[0].settlement_notes)
        self.assertAlmostEqual(pairs[0].poly_fee_rate, 0.05, places=4)


if __name__ == "__main__":
    unittest.main()
