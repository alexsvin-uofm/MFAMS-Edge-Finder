"""Comprehensive offline unit tests for FT-02 (Prop 15m ORB Copy-Router) & OR-05 (Cboe SPXW / CME ZQ Feeds)."""

from __future__ import annotations

import asyncio
import json
import math
import unittest

import edge_finder
from edge_finder.cboe_cme_feeds import (
    CBOE_SPXW_DELAYED_QUOTE_URL,
    CME_ZQ_QUOTES_URL,
    CboeCmeLiveFeedPoller,
    bridge_spxw_chain_to_kxinx,
    bridge_zq_quote_to_kxfed,
    build_default_cboe_cme_feeds_snapshot,
    extract_spxw_call_spread_digitals,
    parse_cboe_spxw_csv,
    parse_cboe_spxw_json,
    parse_cme_zq_quotes_csv,
    parse_cme_zq_quotes_json,
)
from edge_finder.prop_orb_copy_router import (
    HJB_COMBINE_DAILY_VOL_USD,
    HJB_XFA_DAILY_VOL_USD,
    MacroReleaseEvent,
    PropAccountConfig,
    PropOrb15mSignalEngine,
    PropOrbCopyRouter,
    build_atomic_oco_payload,
    build_default_eight_account_fleet,
    build_default_prop_orb_snapshot,
    check_consistency_cap,
    check_macro_blackout,
    check_min_hold_timer,
    check_personal_device_compliance,
    evaluate_payout_one_gate,
)


def _assert_all_finite_json(tc: unittest.TestCase, obj: object) -> None:
    dumped = json.dumps(obj, allow_nan=False)
    tc.assertTrue(len(dumped) > 2)


class TestPackageInvariant(unittest.TestCase):
    def test_edge_finder_all_length_is_pinned_227(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)


class TestFt02PropOrbCopyRouter(unittest.TestCase):
    def test_personal_device_rule_blocks_proxy_vpn_vps_and_remote_flag(self) -> None:
        clean = check_personal_device_compliance(env={}, remote_host_flag=False, hostname="alex-desktop")
        self.assertTrue(clean.compliant)
        self.assertEqual(clean.violations, ())

        proxy_blocked = check_personal_device_compliance(
            env={"HTTPS_PROXY": "http://10.0.0.2:8080"},
            remote_host_flag=False,
            hostname="alex-desktop",
        )
        self.assertFalse(proxy_blocked.compliant)
        self.assertTrue(any("HTTPS_PROXY" in v for v in proxy_blocked.violations))

        vpn_blocked = check_personal_device_compliance(
            env={"VPN_ACTIVE": "1", "SSH_CONNECTION": "1.2.3.4 5555 5.6.7.8 22"},
            remote_host_flag=False,
            hostname="alex-desktop",
        )
        self.assertFalse(vpn_blocked.compliant)
        self.assertGreaterEqual(len(vpn_blocked.violations), 2)

        remote_blocked = check_personal_device_compliance(
            env={}, remote_host_flag=True, hostname="alex-desktop"
        )
        self.assertFalse(remote_blocked.compliant)

        vps_host_blocked = check_personal_device_compliance(
            env={}, remote_host_flag=False, hostname="ec2-54-12-34-56.compute-1"
        )
        self.assertFalse(vps_host_blocked.compliant)

    def test_atomic_oco_brackets_and_naked_order_rejection(self) -> None:
        px_payload = build_atomic_oco_payload(
            account_id="TS-100K-01",
            router_protocol="PROJECTX",
            symbol="MNQ",
            side="BUY",
            contracts=4,
            entry_price=21_485.50,
            stop_loss_price=21_449.25,
            take_profit_price=21_558.00,
        )
        self.assertTrue(px_payload["atomicOco"])
        self.assertTrue(px_payload["serverSideBracket"])
        self.assertTrue(px_payload["stopLoss"]["serverSide"])
        self.assertTrue(px_payload["takeProfit"]["serverSide"])
        self.assertEqual(px_payload["stopLoss"]["side"], "SELL")

        ct_payload = build_atomic_oco_payload(
            account_id="MFFU-100K-01",
            router_protocol="CROSSTRADE",
            symbol="MES",
            side="SELL",
            contracts=2,
            entry_price=6_010.00,
            stop_loss_price=6_025.00,
            take_profit_price=5_980.00,
        )
        self.assertTrue(ct_payload["atomicOco"])
        self.assertEqual(ct_payload["stopLossOrder"]["action"], "BUY")
        self.assertEqual(ct_payload["takeProfitOrder"]["action"], "BUY")

        # Naked orders must raise ValueError
        with self.assertRaises(ValueError):
            build_atomic_oco_payload(
                account_id="TS-100K-01",
                router_protocol="PROJECTX",
                symbol="MNQ",
                side="BUY",
                contracts=2,
                entry_price=21_485.50,
                stop_loss_price=None,
                take_profit_price=21_550.00,
            )
        with self.assertRaises(ValueError):
            build_atomic_oco_payload(
                account_id="TS-100K-01",
                router_protocol="PROJECTX",
                symbol="MNQ",
                side="BUY",
                contracts=2,
                entry_price=21_485.50,
                stop_loss_price=21_450.00,
                take_profit_price=None,
            )
        # Inverted BUY bracket (SL above entry) must raise ValueError
        with self.assertRaises(ValueError):
            build_atomic_oco_payload(
                account_id="TS-100K-01",
                router_protocol="PROJECTX",
                symbol="MNQ",
                side="BUY",
                contracts=2,
                entry_price=21_485.50,
                stop_loss_price=21_490.00,
                take_profit_price=21_550.00,
            )

    def test_macro_blackout_plus_minus_5_minutes_for_cpi_fomc_nfp(self) -> None:
        base_ts = 1_765_120_800.0
        events = (
            MacroReleaseEvent("CPI", base_ts, "CPI YoY"),
            MacroReleaseEvent("FOMC", base_ts + 3_600.0, "FOMC Statement"),
            MacroReleaseEvent("NFP", base_ts + 7_200.0, "NFP Payrolls"),
        )
        for offset in (-300.0, -120.0, 0.0, 180.0, 300.0):
            res = check_macro_blackout(base_ts + offset, events)
            self.assertTrue(res.is_blackout, f"Expected blackout at offset {offset}s")
            self.assertEqual(res.recommended_action, "FLATTEN_AND_BLOCK")

        clear_res = check_macro_blackout(base_ts + 305.0, events)
        self.assertFalse(clear_res.is_blackout)
        self.assertEqual(clear_res.recommended_action, "CLEAR")

        # FOMC window check
        fomc_res = check_macro_blackout(base_ts + 3_600.0 - 60.0, events)
        self.assertTrue(fomc_res.is_blackout)
        self.assertTrue(any("FOMC" in b for b in fomc_res.blocking_events))

        # NFP window check
        nfp_res = check_macro_blackout(base_ts + 7_200.0 + 240.0, events)
        self.assertTrue(nfp_res.is_blackout)
        self.assertTrue(any("NFP" in b for b in nfp_res.blocking_events))

    def test_min_hold_timer_5_seconds(self) -> None:
        t0 = 1_765_120_800.0
        early = check_min_hold_timer(t0, t0 + 4.9)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining_sec, 0.1, places=3)

        exact = check_min_hold_timer(t0, t0 + 5.0)
        self.assertTrue(exact.allowed)
        self.assertEqual(exact.remaining_sec, 0.0)

        negative = check_min_hold_timer(t0, t0 - 1.0)
        self.assertFalse(negative.allowed)

    def test_consistency_cap_50_percent(self) -> None:
        ok = check_consistency_cap(6_000.0, 500.0, 600.0)
        self.assertTrue(ok.allowed)
        self.assertEqual(ok.status, "WITHIN_CONSISTENCY_CAP")
        self.assertEqual(ok.scale_factor, 1.0)

        scaled = check_consistency_cap(6_000.0, 2_700.0, 600.0)
        self.assertTrue(scaled.allowed)
        self.assertEqual(scaled.status, "SCALED_TO_CONSISTENCY_CAP")
        self.assertAlmostEqual(scaled.remaining_daily_headroom_usd, 300.0, places=2)
        self.assertAlmostEqual(scaled.scale_factor, 0.5, places=4)

        blocked = check_consistency_cap(6_000.0, 3_000.0, 400.0)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.status, "BLOCKED_DAILY_CONSISTENCY_CAP")

    def test_two_regime_hjb_step_down_340_to_210_and_8_account_fanout(self) -> None:
        fleet = build_default_eight_account_fleet()
        self.assertEqual(len(fleet), 8)
        self.assertEqual(sum(1 for a in fleet if a.firm == "TOPSTEP"), 5)
        self.assertEqual(sum(1 for a in fleet if a.firm == "MYFUNDEDFUTURES"), 3)

        signal = PropOrb15mSignalEngine.evaluate_15m_orb(
            symbol="MNQ",
            or_high=21_478.00,
            or_low=21_432.00,
            current_price=21_485.50,
            atr_14d=165.0,
            or_volume=14_800.0,
            avg_15m_volume=10_500.0,
        )
        self.assertTrue(signal.actionable)
        self.assertEqual(signal.direction, "LONG")

        router = PropOrbCopyRouter(fleet)
        fanout = router.route_signal(
            signal,
            now_ts_utc=1_765_120_800.0,
            macro_events=(),
            env={},
            remote_host_flag=False,
            hostname="local-workstation",
        )
        self.assertEqual(fanout["fleet_summary"]["routed_accounts"], 8)
        combine_decs = [d for d in fanout["account_decisions"] if d["regime"] == "COMBINE"]
        xfa_decs = [d for d in fanout["account_decisions"] if d["regime"] == "XFA"]
        self.assertTrue(all(d["hjb_daily_vol_target_usd"] == HJB_COMBINE_DAILY_VOL_USD for d in combine_decs))
        self.assertTrue(all(d["hjb_daily_vol_target_usd"] == HJB_XFA_DAILY_VOL_USD for d in xfa_decs))
        self.assertGreater(combine_decs[0]["contracts"], xfa_decs[0]["contracts"])

        # Personal Device Rule failure blocks all 8 accounts
        blocked_fanout = router.route_signal(
            signal,
            now_ts_utc=1_765_120_800.0,
            macro_events=(),
            env={"HTTP_PROXY": "http://proxy.corp:3128"},
            remote_host_flag=False,
            hostname="local-workstation",
        )
        self.assertEqual(blocked_fanout["fleet_summary"]["routed_accounts"], 0)
        self.assertTrue(
            all(d["status"] == "BLOCKED_PERSONAL_DEVICE_RULE" for d in blocked_fanout["account_decisions"])
        )

        # Macro blackout blocks all 8 accounts
        blackout_fanout = router.route_signal(
            signal,
            now_ts_utc=1_765_120_800.0,
            macro_events=(MacroReleaseEvent("CPI", 1_765_120_900.0),),
            env={},
            remote_host_flag=False,
            hostname="local-workstation",
        )
        self.assertEqual(blackout_fanout["fleet_summary"]["routed_accounts"], 0)
        self.assertTrue(
            all(d["status"] == "BLOCKED_MACRO_BLACKOUT" for d in blackout_fanout["account_decisions"])
        )

    def test_non_eod_and_lfa_five_payout_api_ban_blocked(self) -> None:
        accounts = (
            PropAccountConfig(
                account_id="BAD-INTRA-01",
                firm="TOPSTEP",
                router_protocol="PROJECTX",
                trailing_mode="INTRADAY_UNREALIZED",
                regime="COMBINE",
            ),
            PropAccountConfig(
                account_id="TS-LFA-WALL",
                firm="TOPSTEP",
                router_protocol="PROJECTX",
                trailing_mode="EOD",
                regime="XFA",
                payouts_completed=5,
                xfa_profit_above_zero_usd=6_000.0,
            ),
        )
        router = PropOrbCopyRouter(accounts)
        signal = PropOrb15mSignalEngine.evaluate_15m_orb(
            symbol="MES",
            or_high=6_005.0,
            or_low=5_990.0,
            current_price=6_008.0,
            atr_14d=55.0,
            or_volume=20_000.0,
            avg_15m_volume=12_000.0,
        )
        res = router.route_signal(
            signal,
            now_ts_utc=1_765_120_800.0,
            env={},
            hostname="local-pc",
        )
        statuses = {d["account_id"]: d["status"] for d in res["account_decisions"]}
        self.assertEqual(statuses["BAD-INTRA-01"], "BLOCKED_NON_EOD_TRAILING_TRAP")
        self.assertEqual(statuses["TS-LFA-WALL"], "BLOCKED_LFA_FIVE_PAYOUT_API_BAN")

    def test_payout_one_gate_4500_to_5000_and_2500_mll_buffer(self) -> None:
        below = evaluate_payout_one_gate(4_200.0, requested_payout_usd=1_500.0)
        self.assertFalse(below.eligible)
        self.assertEqual(below.status, "BLOCKED_BELOW_PAYOUT1_TRIGGER")

        too_much = evaluate_payout_one_gate(4_600.0, requested_payout_usd=2_200.0)
        self.assertFalse(too_much.eligible)
        self.assertEqual(too_much.status, "BLOCKED_INSUFFICIENT_POST_PAYOUT_BUFFER")
        self.assertAlmostEqual(too_much.max_safe_payout_usd, 2_100.0, places=2)

        approved = evaluate_payout_one_gate(4_750.0, requested_payout_usd=2_000.0)
        self.assertTrue(approved.eligible)
        self.assertEqual(approved.status, "ELIGIBLE_PAYOUT1_SAFE_BUFFER")
        self.assertAlmostEqual(approved.post_payout_buffer_usd, 2_750.0, places=2)
        self.assertEqual(approved.mll_lock_floor_usd, 0.0)

    def test_nan_rejection_and_default_snapshot_json_safe(self) -> None:
        with self.assertRaises(ValueError):
            PropOrb15mSignalEngine.evaluate_15m_orb(
                symbol="MNQ",
                or_high=math.nan,
                or_low=21_400.0,
                current_price=21_480.0,
                atr_14d=150.0,
                or_volume=10_000.0,
                avg_15m_volume=8_000.0,
            )
        snap = build_default_prop_orb_snapshot()
        _assert_all_finite_json(self, snap)
        self.assertEqual(snap["fleet_summary"]["total_accounts"], 8)
        self.assertEqual(snap["fleet_summary"]["routed_accounts"], 8)

    def test_consistency_tp_tick_floor_blocks_sub_tick_headroom_and_guards_bracket(self) -> None:
        sig = PropOrb15mSignalEngine.evaluate_15m_orb(
            symbol="MNQ",
            or_high=21_478.0,
            or_low=21_432.0,
            current_price=21_485.5,
            atr_14d=165.0,
            or_volume=14_000.0,
            avg_15m_volume=10_000.0,
        )
        # Headroom = $0.25 (< 1 MNQ tick $0.50) -> must return BLOCKED_DAILY_CONSISTENCY_CAP
        tight_acct = PropAccountConfig(
            account_id="TS-TIGHT-01",
            firm="topstep",
            router_protocol="PROJECTX",
            regime="COMBINE",
            profit_target_usd=6_000.0,
            realized_pnl_today_usd=2_999.75,
        )
        # Headroom = $10.25 -> floored TP ticks cannot exceed $10.25
        floor_acct = PropAccountConfig(
            account_id="MFFU-FLOOR-01",
            firm="myfundedfutures",
            router_protocol="CROSSTRADE",
            regime="COMBINE",
            profit_target_usd=6_000.0,
            realized_pnl_today_usd=2_989.75,
        )
        router = PropOrbCopyRouter(accounts=(tight_acct, floor_acct))
        res = router.route_signal(sig, now_ts_utc=1_765_120_800.0, env={}, hostname="local-pc")
        self.assertEqual(res["fleet_summary"]["topstep_accounts"], 1)
        self.assertEqual(res["fleet_summary"]["mffu_accounts"], 1)
        by_id = {d["account_id"]: d for d in res["account_decisions"]}
        self.assertEqual(by_id["TS-TIGHT-01"]["status"], "BLOCKED_DAILY_CONSISTENCY_CAP")
        self.assertFalse(by_id["TS-TIGHT-01"]["routed"])
        self.assertTrue(by_id["MFFU-FLOOR-01"]["routed"])
        tp_px = by_id["MFFU-FLOOR-01"]["oco_payload"]["takeProfitOrder"]["limitPrice"]
        qty = by_id["MFFU-FLOOR-01"]["contracts"]
        projected_tp_usd = qty * (tp_px - sig.entry_price) * 2.0  # MNQ $2/pt
        self.assertLessEqual(projected_tp_usd, 10.25 + 1e-6)

        # Non-positive bracket price must raise ValueError
        with self.assertRaises(ValueError):
            PropOrb15mSignalEngine.evaluate_15m_orb(
                symbol="MNQ",
                or_high=10.0,
                or_low=5.0,
                current_price=12.0,
                atr_14d=100.0,
                or_volume=10_000.0,
                avg_15m_volume=8_000.0,
                stop_atr_mult=0.5,
            )


class TestOr05CboeCmeFeeds(unittest.TestCase):
    def test_spxw_json_and_csv_parsers_digitals_and_kxinx_bridge(self) -> None:
        raw_json = {
            "data": {
                "current_price": 6000.0,
                "options": [
                    {"option": "SPXW261207C05995000", "bid": 12.40, "ask": 12.80, "iv": 0.164, "gamma": 0.017, "open_interest": 2000},
                    {"option": "SPXW261207C06000000", "bid": 9.50, "ask": 9.90, "iv": 0.160, "gamma": 0.019, "open_interest": 3000},
                    {"option": "SPXW261207C06005000", "bid": 7.10, "ask": 7.50, "iv": 0.156, "gamma": 0.016, "open_interest": 2000},
                    # Invalid rows (NaN and crossed bid > ask) must be skipped safely
                    {"option": "SPXW261207C06010000", "bid": "NaN", "ask": 5.50, "iv": 0.15},
                    {"option": "SPXW261207C06015000", "bid": 6.00, "ask": 5.00, "iv": 0.15},
                ],
            }
        }
        chain = parse_cboe_spxw_json(raw_json)
        self.assertEqual(chain.skipped_invalid_rows, 2)
        self.assertEqual(chain.strikes, (5995.0, 6000.0, 6005.0))
        self.assertAlmostEqual(chain.calls_by_strike[5995.0].mid, 12.60, places=6)
        self.assertAlmostEqual(chain.calls_by_strike[6005.0].mid, 7.30, places=6)

        digitals = extract_spxw_call_spread_digitals(chain, dk=5.0, risk_free_rate=0.0, time_years=1.0 / (252.0 * 6.5))
        self.assertEqual(len(digitals), 1)
        expected_p = (12.60 - 7.30) / (2.0 * 5.0)
        self.assertAlmostEqual(digitals[0].raw_digital_prob, expected_p, places=6)
        self.assertTrue(digitals[0].monotone_ok)

        bridge = bridge_spxw_chain_to_kxinx(
            chain,
            target_strike=6000.0,
            dk=5.0,
            kalshi_yes_bid_cents=47.0,
            kalshi_yes_ask_cents=49.0,
        )
        self.assertEqual(bridge["feed_source"], "CBOE_SPXW_0DTE")
        self.assertGreater(bridge["kxinx_wedge_signal"]["spxw_fair_yes_cents"], 52.0)
        self.assertEqual(bridge["kxinx_wedge_signal"]["recommended_action"], "BUY_KXINX_YES_TAKER")

        # CSV parser parity check
        csv_text = (
            "strike,option_type,bid,ask,iv,gamma,open_interest\n"
            "5995,C,12.40,12.80,16.4,0.017,2000\n"
            "6000,C,9.50,9.90,16.0,0.019,3000\n"
            "6005,C,7.10,7.50,15.6,0.016,2000\n"
            "6010,C,inf,5.50,15.0,0.010,1000\n"
        )
        csv_chain = parse_cboe_spxw_csv(csv_text, spot_spx=6000.0)
        self.assertEqual(csv_chain.skipped_invalid_rows, 1)
        self.assertAlmostEqual(csv_chain.calls_by_strike[6000.0].iv or 0.0, 0.16, places=6)

        # Bool dealer_net_gex_usd_per_1pct rejected
        with self.assertRaises(ValueError):
            bridge_spxw_chain_to_kxinx(
                chain,
                target_strike=6000.0,
                dk=5.0,
                kalshi_yes_bid_cents=47.0,
                kalshi_yes_ask_cents=49.0,
                dealer_net_gex_usd_per_1pct=True,  # type: ignore[arg-type]
            )

    def test_spxw_multi_expiry_filters_earliest_and_digitals_require_symmetry(self) -> None:
        multi_exp = {
            "data": {
                "current_price": 6000.0,
                "options": [
                    # Earliest expiry 261207
                    {"option": "SPXW261207C05995000", "bid": 12.40, "ask": 12.80, "iv": 0.16},
                    {"option": "SPXW261207C06000000", "bid": 9.50, "ask": 9.90, "iv": 0.16},
                    {"option": "SPXW261207C06005000", "bid": 7.10, "ask": 7.50, "iv": 0.16},
                    {"option": "SPXW261207C06015000", "bid": 3.00, "ask": 3.40, "iv": 0.16},
                    # Later expiry 261214 with higher prices that must NOT overwrite 261207
                    {"option": "SPXW261214C06000000", "bid": 40.00, "ask": 42.00, "iv": 0.20},
                ],
            }
        }
        snap = parse_cboe_spxw_json(multi_exp)
        self.assertEqual(snap.expiration_yymmdd, "261207")
        self.assertAlmostEqual(snap.calls_by_strike[6000.0].mid, 9.70, places=6)

        # dk=None skips asymmetric center 6005 (5995..6000..6005 is symmetric; 6000..6005..6015 is asymmetric)
        digs = extract_spxw_call_spread_digitals(snap, dk=None)
        self.assertEqual([d.strike for d in digs], [6000.0])

        # monotone_ok checks undiscounted probability <= 1.0
        high_r_chain = parse_cboe_spxw_json(
            {
                "data": {
                    "current_price": 6000.0,
                    "options": [
                        {"option": "SPXW261207C05995000", "bid": 20.00, "ask": 20.00, "iv": 0.16},
                        {"option": "SPXW261207C06000000", "bid": 15.00, "ask": 15.00, "iv": 0.16},
                        {"option": "SPXW261207C06005000", "bid": 10.10, "ask": 10.10, "iv": 0.16},
                    ],
                }
            }
        )
        # raw_p = (20.0 - 10.1) / 10 = 0.99; exp(0.10 * 1.0) * 0.99 > 1.0 -> monotone_ok=False
        dig_over = extract_spxw_call_spread_digitals(high_r_chain, dk=5.0, risk_free_rate=0.10, time_years=1.0)
        self.assertFalse(dig_over[0].monotone_ok)

    def test_cme_zq_json_and_csv_parsers_and_kxfed_bridge(self) -> None:
        raw_zq = {
            "quotes": [
                {"quoteCode": "ZQZ26", "expirationMonth": "DEC 2026", "bid": "95.575", "ask": "95.585", "volume": "18420"},
                {"quoteCode": "BAD1", "expirationMonth": "JAN 2027", "last": "NaN"},
                {"quoteCode": "BAD2", "expirationMonth": "FEB 2027", "last": "105.0"},
            ]
        }
        quotes, skipped = parse_cme_zq_quotes_json(raw_zq)
        self.assertEqual(len(quotes), 1)
        self.assertEqual(skipped, 2)
        self.assertAlmostEqual(quotes[0].zq_price, 95.58, places=4)
        self.assertAlmostEqual(quotes[0].implied_effr_pct, 4.42, places=6)

        kxfed = bridge_zq_quote_to_kxfed(
            quotes[0],
            effr_start_pct=4.50,
            total_days_in_month=31,
            days_before_effective=18,
            move_size_bps=25.0,
            kalshi_kxfed_quotes={"-25bps": (72.0, 74.0), "0bps": (25.0, 27.0)},
        )
        self.assertEqual(kxfed["feed_source"], "CME_ZQ_30D_FED_FUNDS")
        self.assertGreater(kxfed["fomc_25bp_summary"]["prob_cut_25bps"], 0.70)
        self.assertAlmostEqual(
            kxfed["fomc_25bp_summary"]["prob_cut_25bps"] + kxfed["fomc_25bp_summary"]["prob_hold_0bps"],
            1.0,
            places=5,
        )
        self.assertIn("-25bps", kxfed["kxfed_kalshi_comparison"])

        # CSV parser parity check
        csv_zq = (
            "contract,month,last,volume\n"
            "ZQZ26,DEC 2026,95.58,18420\n"
            "ZQBAD,JAN 2027,-5.0,10\n"
        )
        csv_quotes, csv_skipped = parse_cme_zq_quotes_csv(csv_zq)
        self.assertEqual(len(csv_quotes), 1)
        self.assertEqual(csv_skipped, 1)
        self.assertAlmostEqual(csv_quotes[0].implied_effr_pct, 4.42, places=6)

        # Case-insensitive CSV headers + individual bid/ask range validation (0 < bid <= ask <= 100)
        mixed_csv = (
            "QuoteCode,ExpirationMonth,Bid,ASK,Volume\n"
            "ZQZ26,DEC 2026,95.575,95.585,18420\n"
            "ZQBAD1,JAN 2027,0.0,95.50,100\n"
            "ZQBAD2,FEB 2027,95.50,101.0,100\n"
            "ZQBAD3,MAR 2027,96.00,95.50,100\n"
        )
        mixed_quotes, mixed_skipped = parse_cme_zq_quotes_csv(mixed_csv)
        self.assertEqual(len(mixed_quotes), 1)
        self.assertEqual(mixed_skipped, 3)
        self.assertEqual(mixed_quotes[0].contract_code, "ZQZ26")

    def test_ssrf_and_pinned_host_guards_on_async_poller(self) -> None:
        async def _mock_fetcher(url: str, _hosts: object) -> bytes:
            if "cboe.com" in url:
                return json.dumps(
                    {
                        "data": {
                            "current_price": 6000.0,
                            "options": [
                                {"option": "SPXW261207C05995000", "bid": 12.4, "ask": 12.8, "iv": 0.16},
                                {"option": "SPXW261207C06000000", "bid": 9.5, "ask": 9.9, "iv": 0.16},
                                {"option": "SPXW261207C06005000", "bid": 7.1, "ask": 7.5, "iv": 0.16},
                            ],
                        }
                    }
                ).encode("utf-8")
            return json.dumps(
                {"quotes": [{"quoteCode": "ZQZ26", "expirationMonth": "DEC 2026", "last": "95.58"}]}
            ).encode("utf-8")

        poller = CboeCmeLiveFeedPoller(fetcher=_mock_fetcher)

        # Allowlisted URLs work offline via mock fetcher
        chain = asyncio.run(poller.fetch_spxw_chain(url=CBOE_SPXW_DELAYED_QUOTE_URL))
        self.assertEqual(chain.spot_spx, 6000.0)
        zq_quotes, _ = asyncio.run(poller.fetch_zq_quotes(url=CME_ZQ_QUOTES_URL))
        self.assertEqual(len(zq_quotes), 1)

        # SSRF / non-HTTPS / IMDS / localhost / unpinned host attacks must raise PermissionError
        bad_urls = (
            "http://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json",
            "https://169.254.169.254/latest/meta-data/",
            "https://127.0.0.1/api/options",
            "https://localhost/api/options",
            "https://10.0.0.1/internal",
            "https://evil.example.com/spx.json",
        )
        for bad_url in bad_urls:
            with self.assertRaises(PermissionError, msg=f"Expected SSRF block for {bad_url}"):
                asyncio.run(poller.fetch_spxw_chain(url=bad_url))
            with self.assertRaises(PermissionError, msg=f"Expected SSRF block for {bad_url}"):
                asyncio.run(poller.fetch_zq_quotes(url=bad_url))

    def test_default_cboe_cme_feeds_snapshot_json_safe(self) -> None:
        snap = build_default_cboe_cme_feeds_snapshot()
        _assert_all_finite_json(self, snap)
        self.assertEqual(snap["spxw_chain_summary"]["strike_count"], 5)
        self.assertEqual(snap["cme_zq_summary"]["quote_count"], 2)
        self.assertIn("kxinx_wedge_signal", snap["kxinx_bridge"])
        self.assertIn("fomc_zq_jump", snap["kxfed_bridge"])


if __name__ == "__main__":
    unittest.main()
