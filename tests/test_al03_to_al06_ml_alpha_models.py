"""Unit tests for AL-03..AL-06 pure-stdlib statistical & ML alpha models."""

from __future__ import annotations

import json
import math
import unittest

import edge_finder
from edge_finder.ml_alpha_models import (
    AirportWeatherEmosModel,
    CeoHabitAndContagionModel,
    CountyElectionState,
    CriticReviewRecord,
    EmosTrainingSample,
    NcaabStint,
    PeerQaContagionEvent,
    PollAgingAndCriticIrtModel,
    PollObservation,
    SpatialCountyGpAndNcaabRapm,
    build_default_ml_alpha_snapshot,
    compute_onshore_breeze_indicator,
    parse_iem_metar_csv,
    summarize_morning_metar_features,
)


def _assert_all_finite(testcase: unittest.TestCase, obj: object, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        testcase.assertTrue(math.isfinite(obj), f"Non-finite value at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(testcase, v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite(testcase, v, f"{path}[{i}]")


class TestAl03AirportWeatherEmosModel(unittest.TestCase):
    def test_parse_iem_metar_csv_and_morning_features(self) -> None:
        csv_text = (
            "station,valid,tmpf,dwpf,drct,sknt,skyl1,skyc1\n"
            "MDW,2026-06-15 12:00,64.0,52.0,60,12,3500,BKN\n"
            "MDW,2026-06-15 13:00,67.0,53.0,65,14,M,CLR\n"
            "MDW,2026-06-15 14:00,70.0,M,55,11,4000,SCT\n"
            "MDW,2026-06-15 14:05,M,53.0,60,10,4000,SCT\n"
            "NYC,2026-06-15 12:00,71.0,60.0,140,9,6000,FEW\n"
        )
        obs = parse_iem_metar_csv(csv_text)
        self.assertEqual(len(obs), 4)
        self.assertEqual(obs[0].station, "KMDW")
        self.assertEqual(obs[1].cloud_ceiling_ft, 25000.0)
        self.assertIsNone(obs[2].dewpoint_f)
        self.assertEqual(obs[3].station, "KNYC")

        feats = summarize_morning_metar_features(obs, "KMDW")
        self.assertAlmostEqual(feats["morning_heating_slope_f_per_hr"], 3.0, places=6)
        self.assertAlmostEqual(feats["observed_max_f"], 70.0, places=6)
        self.assertGreater(feats["onshore_breeze_index"], 0.5)

    def test_emos_fit_all_five_airports_and_monotonicity(self) -> None:
        samples = []
        onshore_dir = {
            "KMDW": 60.0,
            "KNYC": 140.0,
            "KMIA": 100.0,
            "KAUS": 145.0,
            "KLAX": 255.0,
        }
        offshore_dir = {
            "KMDW": 240.0,
            "KNYC": 320.0,
            "KMIA": 280.0,
            "KAUS": 325.0,
            "KLAX": 75.0,
        }
        for st in AirportWeatherEmosModel.SUPPORTED_STATIONS:
            for i in range(24):
                is_onshore = (i % 2 == 0)
                w_dir = onshore_dir[st] if is_onshore else offshore_dir[st]
                w_spd = 14.0 if is_onshore else 8.0
                ens_mean = 70.0 + 0.9 * i
                ens_std = 1.2 + 0.4 * (i % 4)
                ceil_ft = 4000.0 + 6000.0 * (i % 3)
                slope = 1.2 + 0.7 * (i % 5)
                breeze = compute_onshore_breeze_indicator(st, w_dir, w_spd)
                # True DGP: onshore breeze cools by -3.5F, higher ceiling warms, steeper slope warms
                noise = ((i % 7) - 3) * 0.1 * ens_std
                y_obs = (
                    0.5
                    + 1.0 * ens_mean
                    - 3.5 * breeze
                    + 0.08 * (ceil_ft / 1000.0)
                    + 0.6 * slope
                    + noise
                )
                samples.append(
                    EmosTrainingSample(
                        station=st,
                        ensemble_mean_f=ens_mean,
                        ensemble_std_f=ens_std,
                        wind_dir_deg=w_dir,
                        wind_speed_kt=w_spd,
                        cloud_ceiling_ft=ceil_ft,
                        morning_heating_slope_f_per_hr=slope,
                        observed_tmax_f=y_obs,
                    )
                )

        model = AirportWeatherEmosModel()
        fitted = model.fit(samples, ridge_lambda=1e-2)
        self.assertEqual(set(fitted.keys()), set(AirportWeatherEmosModel.SUPPORTED_STATIONS))

        # Lake breeze cooling check on KMDW
        fc_breeze = model.predict(
            station="KMDW",
            ensemble_mean_f=80.0,
            ensemble_std_f=2.0,
            wind_dir_deg=60.0,
            wind_speed_kt=14.0,
            cloud_ceiling_ft=5000.0,
            morning_heating_slope_f_per_hr=2.0,
            strike_f=79.0,
        )
        fc_offshore = model.predict(
            station="KMDW",
            ensemble_mean_f=80.0,
            ensemble_std_f=2.0,
            wind_dir_deg=240.0,
            wind_speed_kt=14.0,
            cloud_ceiling_ft=5000.0,
            morning_heating_slope_f_per_hr=2.0,
            strike_f=79.0,
        )
        self.assertLess(fc_breeze.predicted_mean_f, fc_offshore.predicted_mean_f - 2.0)
        self.assertLess(fc_breeze.prob_ge_strike, fc_offshore.prob_ge_strike)

        # Quantile ordering and strike monotonicity
        self.assertLess(fc_breeze.q10_f, fc_breeze.q50_f)
        self.assertLess(fc_breeze.q50_f, fc_breeze.q90_f)
        fc_higher_strike = model.predict(
            station="KMDW",
            ensemble_mean_f=80.0,
            ensemble_std_f=2.0,
            wind_dir_deg=60.0,
            wind_speed_kt=14.0,
            cloud_ceiling_ft=5000.0,
            morning_heating_slope_f_per_hr=2.0,
            strike_f=84.0,
        )
        self.assertGreater(fc_breeze.prob_ge_strike, fc_higher_strike.prob_ge_strike)

        # Zero-NaN / Inf / bool guards
        for bad_val in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                model.predict(
                    station="KMDW",
                    ensemble_mean_f=bad_val,  # type: ignore[arg-type]
                    ensemble_std_f=2.0,
                    wind_dir_deg=60.0,
                    wind_speed_kt=10.0,
                    cloud_ceiling_ft=5000.0,
                    morning_heating_slope_f_per_hr=2.0,
                    strike_f=80.0,
                )

    def test_summarize_morning_metar_features_utc_midnight_wraparound(self) -> None:
        csv_text = (
            "station,valid,tmpf,dwpf,drct,sknt,skyl1,skyc1\n"
            "KMDW,2026-07-15T23:30:00Z,70.0,58.0,220,8,25000,CLR\n"
            "KMDW,2026-07-16T00:00:00Z,72.0,58.0,220,8,25000,CLR\n"
            "KMDW,2026-07-16T00:30:00Z,74.0,58.0,220,8,25000,CLR\n"
        )
        obs = parse_iem_metar_csv(csv_text)
        feats = summarize_morning_metar_features(obs, "KMDW")
        # +4.0 F over 1.0 hour across UTC midnight -> positive +4.0 F/hr (never inverted)
        self.assertAlmostEqual(feats["morning_heating_slope_f_per_hr"], 4.0, places=6)
        self.assertAlmostEqual(feats["observed_max_f"], 74.0, places=6)


class TestAl04CeoHabitAndContagionModel(unittest.TestCase):
    def test_beta_binomial_habit_and_same_week_contagion(self) -> None:
        model = CeoHabitAndContagionModel(
            prior_alpha=1.0,
            prior_beta=2.0,
            recency_decay=1.0,
            contagion_gain=0.9,
            contagion_window_days=7.0,
            contagion_half_life_days=3.0,
        )
        # Exact conjugate Beta-Binomial: (1 + 3) / (1 + 2 + 4) = 4/7
        base = model.predict(
            executive="Andy Jassy",
            ticker="AMZN",
            sector="CLOUD_AI",
            phrase="inference",
            prior_quarters=[0, 1, 1, 1],
        )
        self.assertAlmostEqual(base.habit_probability, 4.0 / 7.0, places=9)
        self.assertAlmostEqual(base.final_probability, 4.0 / 7.0, places=9)
        self.assertEqual(base.contagion_log_odds_boost, 0.0)

        # More prior mentions -> strictly higher habit probability
        more_mentions = model.predict(
            executive="Andy Jassy",
            ticker="AMZN",
            sector="CLOUD_AI",
            phrase="inference",
            prior_quarters=[1, 1, 1, 1],
        )
        self.assertGreater(more_mentions.habit_probability, base.habit_probability)

        # Tuesday MSFT Q&A surge boosts Thursday AMZN Q&A probability
        boosted = model.predict(
            executive="Andy Jassy",
            ticker="AMZN",
            sector="CLOUD_AI",
            phrase="inference",
            prior_quarters=[0, 1, 1, 1],
            peer_events=[
                PeerQaContagionEvent(
                    peer_ticker="MSFT",
                    sector="CLOUD_AI",
                    phrase="inference",
                    days_since_call=2.0,
                    qa_mention_rate=5.0,
                    baseline_rate=0.5,
                    sector_similarity=0.95,
                )
            ],
        )
        self.assertGreater(boosted.contagion_log_odds_boost, 0.0)
        self.assertGreater(boosted.final_probability, base.final_probability)
        self.assertEqual(boosted.contributing_peers, ("MSFT",))

        # Stale (>7d) or mismatched sector/phrase events produce zero boost
        ignored = model.predict(
            executive="Andy Jassy",
            ticker="AMZN",
            sector="CLOUD_AI",
            phrase="inference",
            prior_quarters=[0, 1, 1, 1],
            peer_events=[
                PeerQaContagionEvent("MSFT", "CLOUD_AI", "inference", 10.0, 6.0, 0.5, 1.0),
                PeerQaContagionEvent("XOM", "ENERGY", "inference", 1.0, 6.0, 0.5, 1.0),
                PeerQaContagionEvent("GOOGL", "CLOUD_AI", "other phrase", 1.0, 6.0, 0.5, 1.0),
            ],
        )
        self.assertEqual(ignored.contagion_log_odds_boost, 0.0)
        self.assertAlmostEqual(ignored.final_probability, base.final_probability, places=12)

        # Reject NaN / Inf / bool
        for bad_val in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                model.predict(
                    executive="Andy Jassy",
                    ticker="AMZN",
                    sector="CLOUD_AI",
                    phrase="inference",
                    prior_quarters=[1, 0],
                    peer_events=[
                        PeerQaContagionEvent(
                            "MSFT", "CLOUD_AI", "inference", bad_val, 3.0, 0.5, 1.0  # type: ignore[arg-type]
                        )
                    ],
                )


class TestAl05PollAgingAndCriticIrtModel(unittest.TestCase):
    def test_poll_aging_dropoff_rcp_and_silver538(self) -> None:
        model = PollAgingAndCriticIrtModel()
        polls = [
            PollObservation("OutlierNeg", end_day=100, margin=-8.0, weight=1.0, sample_size=1000),
            PollObservation("FirmA", end_day=106, margin=2.0, weight=1.0, sample_size=1000),
            PollObservation("FirmB", end_day=110, margin=2.0, weight=1.0, sample_size=1000),
            PollObservation("FirmC", end_day=112, margin=2.0, weight=1.0, sample_size=1000),
        ]
        # On day 114 (window 14), OutlierNeg is active: avg = (-8 + 2 + 2 + 2) / 4 = -0.5
        # On day 115, OutlierNeg expires: avg = (2 + 2 + 2) / 3 = +2.0 -> jump = +2.5
        jump_rcp = model.project_poll_aging_jump(
            polls, current_day=114, target_day=115, window_days=14, mode="RCP"
        )
        self.assertAlmostEqual(jump_rcp.current_average, -0.5, places=9)
        self.assertAlmostEqual(jump_rcp.projected_average, 2.0, places=9)
        self.assertAlmostEqual(jump_rcp.expected_jump, 2.5, places=9)
        self.assertEqual(jump_rcp.expiring_polls, ("OutlierNeg",))

        jump_538 = model.project_poll_aging_jump(
            polls, current_day=114, target_day=115, window_days=14, mode="SILVER_538"
        )
        self.assertGreater(jump_538.expected_jump, 0.0)
        self.assertAlmostEqual(jump_538.projected_average, 2.0, places=9)

    def test_critic_irt_convergence_and_dilution_forecast(self) -> None:
        model = PollAgingAndCriticIrtModel()
        # Synthetic panel: Indie critics (I1..I3) are generous; Mainstream (M1..M4) are harsh
        indie = ["I1", "I2", "I3"]
        mainstream = ["M1", "M2", "M3", "M4"]
        reviews = []
        # High quality movie: everyone fresh
        for c in indie + mainstream:
            reviews.append(CriticReviewRecord("GreatMovie", c, True, c in indie))
        # Mid quality movies: indie mostly fresh, mainstream mostly rotten
        for m_idx in range(4):
            mid_id = f"MidMovie_{m_idx}"
            for c in indie:
                reviews.append(CriticReviewRecord(mid_id, c, True, True))
            for k, c in enumerate(mainstream):
                reviews.append(CriticReviewRecord(mid_id, c, k == 0 and m_idx == 0, False))
        # Bad movie: indie 1/3 fresh, mainstream 0/4 fresh
        for k, c in enumerate(indie):
            reviews.append(CriticReviewRecord("BadMovie", c, k == 0, True))
        for c in mainstream:
            reviews.append(CriticReviewRecord("BadMovie", c, False, False))

        fit = model.fit_critic_irt(reviews, l2_reg=0.25, max_iter=150, tol=1e-7)
        self.assertTrue(fit.converged)
        self.assertLess(fit.max_abs_gradient, 1e-7)
        self.assertGreater(fit.movie_quality["GreatMovie"], fit.movie_quality["BadMovie"])
        mean_indie_theta = sum(fit.critic_generosity[c] for c in indie) / len(indie)
        mean_main_theta = sum(fit.critic_generosity[c] for c in mainstream) / len(mainstream)
        self.assertGreater(mean_indie_theta, mean_main_theta + 0.5)

        # Festival movie starts 3/3 (100%) from generous indie critics -> should dilute
        dilution = model.predict_tomatometer_dilution(
            movie_id="SundancePremiere",
            early_reviews=[CriticReviewRecord("SundancePremiere", c, True, True) for c in indie],
            expected_mainstream_critics=mainstream,
            strike_tomatometer=0.75,
        )
        self.assertAlmostEqual(dilution.early_tomatometer, 1.0, places=9)
        self.assertLess(dilution.projected_final_tomatometer, dilution.early_tomatometer)
        self.assertLess(dilution.expected_dilution, 0.0)

        # Strike monotonicity
        dilution_easy = model.predict_tomatometer_dilution(
            movie_id="SundancePremiere",
            early_reviews=[CriticReviewRecord("SundancePremiere", c, True, True) for c in indie],
            expected_mainstream_critics=mainstream,
            strike_tomatometer=0.50,
        )
        self.assertGreater(dilution_easy.prob_ge_strike, dilution.prob_ge_strike)

        with self.assertRaises(ValueError):
            model.project_poll_aging_jump(
                [PollObservation("Bad", end_day=100, margin=float("nan"))],
                current_day=105,
                target_day=106,
            )


class TestAl06SpatialCountyGpAndNcaabRapm(unittest.TestCase):
    def test_spatial_county_gp_propagation_and_monotonicity(self) -> None:
        model = SpatialCountyGpAndNcaabRapm(
            length_scale=1.2,
            signal_std=0.06,
            obs_noise_std=0.01,
            idiosyncratic_std=0.01,
        )
        base_counties = [
            CountyElectionState("C_Rep1", 42.3, -83.1, 300_000.0, 0.00, 0.90, 0.05, 0.5),
            CountyElectionState("C_Rep2", 42.5, -83.3, 250_000.0, 0.00, 0.85, 0.04, 0.5),
            CountyElectionState("C_Near", 42.4, -83.2, 200_000.0, 0.00, 0.0, None, 0.5),
            CountyElectionState("C_Far", 45.8, -87.0, 200_000.0, 0.00, 0.0, None, 0.1),
        ]
        fc_pos = model.predict_state_election_gp("MI", base_counties)
        self.assertGreater(fc_pos.county_predicted_swings["C_Near"], 0.02)
        self.assertGreater(
            fc_pos.county_predicted_swings["C_Near"],
            fc_pos.county_predicted_swings["C_Far"],
        )
        self.assertGreater(fc_pos.predicted_state_margin, 0.02)
        self.assertGreater(fc_pos.win_probability, 0.75)

        # Negative swing flips predicted margin and lowers win probability
        neg_counties = [
            CountyElectionState("C_Rep1", 42.3, -83.1, 300_000.0, 0.00, 0.90, -0.05, 0.5),
            CountyElectionState("C_Rep2", 42.5, -83.3, 250_000.0, 0.00, 0.85, -0.04, 0.5),
            CountyElectionState("C_Near", 42.4, -83.2, 200_000.0, 0.00, 0.0, None, 0.5),
            CountyElectionState("C_Far", 45.8, -87.0, 200_000.0, 0.00, 0.0, None, 0.1),
        ]
        fc_neg = model.predict_state_election_gp("MI", neg_counties)
        self.assertLess(fc_neg.predicted_state_margin, 0.0)
        self.assertLess(fc_neg.win_probability, 0.25)

        # 100% reported state equals exact vote-weighted margin
        done = model.predict_state_election_gp(
            "DONE",
            [
                CountyElectionState("A", 42.0, -83.0, 100.0, 0.0, 1.0, 0.10),
                CountyElectionState("B", 43.0, -84.0, 300.0, 0.0, 1.0, -0.02),
            ],
        )
        self.assertAlmostEqual(done.predicted_state_margin, (10.0 - 6.0) / 400.0, places=9)
        self.assertEqual(done.win_probability, 1.0)

        with self.assertRaises(ValueError):
            model.predict_state_election_gp(
                "BAD",
                [CountyElectionState("A", float("nan"), -83.0, 100.0, 0.0, 0.5, 0.01)],
            )

    def test_ncaab_ridge_rapm_recovers_true_ranking_and_shrinkage(self) -> None:
        model = SpatialCountyGpAndNcaabRapm()
        true_rapm = {
            "StarGuard": 8.0,
            "SolidWing": 3.0,
            "AvgBig": 0.5,
            "Bench1": -1.5,
            "Bench2": -3.0,
            "Liability": -7.0,
        }
        players = list(true_rapm.keys())
        stints = []
        # Deterministic rotation across distinct 3v3 matchups
        matchups = [
            (("StarGuard", "SolidWing", "AvgBig"), ("Bench1", "Bench2", "Liability")),
            (("StarGuard", "Bench1", "Bench2"), ("SolidWing", "AvgBig", "Liability")),
            (("StarGuard", "AvgBig", "Liability"), ("SolidWing", "Bench1", "Bench2")),
            (("SolidWing", "Bench1", "Liability"), ("StarGuard", "AvgBig", "Bench2")),
            (("AvgBig", "Bench2", "Liability"), ("StarGuard", "SolidWing", "Bench1")),
            (("StarGuard", "SolidWing", "Liability"), ("AvgBig", "Bench1", "Bench2")),
        ]
        for off, dfn in matchups:
            poss = 40.0
            net = sum(true_rapm[p] for p in off) - sum(true_rapm[p] for p in dfn)
            pts = poss * (100.0 + net) / 100.0
            stints.append(NcaabStint(off, dfn, poss, pts))
            # Reverse possession direction
            net_rev = -net
            pts_rev = poss * (100.0 + net_rev) / 100.0
            stints.append(NcaabStint(dfn, off, poss, pts_rev))

        fit_low_reg = model.fit_ncaab_rapm(stints, ridge_lambda=10.0)
        fit_high_reg = model.fit_ncaab_rapm(stints, ridge_lambda=500.0)

        self.assertAlmostEqual(fit_low_reg.baseline_ppp_100, 100.0, places=5)
        self.assertEqual(fit_low_reg.ratings[0].player_id, "StarGuard")
        self.assertEqual(fit_low_reg.ratings[-1].player_id, "Liability")
        self.assertGreater(
            fit_low_reg.ratings_by_player["StarGuard"],
            fit_low_reg.ratings_by_player["SolidWing"],
        )
        self.assertGreater(
            fit_low_reg.ratings_by_player["SolidWing"],
            fit_low_reg.ratings_by_player["Liability"],
        )

        # Higher ridge penalty shrinks L2 norm of player ratings
        norm_low = sum(v * v for v in fit_low_reg.ratings_by_player.values())
        norm_high = sum(v * v for v in fit_high_reg.ratings_by_player.values())
        self.assertLess(norm_high, norm_low)
        self.assertEqual(set(fit_low_reg.ratings_by_player.keys()), set(players))

        # Invalid stints rejected
        with self.assertRaises(ValueError):
            model.fit_ncaab_rapm([NcaabStint(("P1", "P2"), ("P2", "P3"), 10.0, 12.0)])
        with self.assertRaises(ValueError):
            model.fit_ncaab_rapm([NcaabStint(("P1",), ("P2",), float("nan"), 10.0)])


class TestDefaultSnapshotAndExportInvariant(unittest.TestCase):
    def test_default_ml_alpha_snapshot_is_finite_and_json_serializable(self) -> None:
        snap = build_default_ml_alpha_snapshot()
        expected_keys = {
            "al03_weather_emos",
            "al04_ceo_habit_contagion",
            "al05_poll_aging",
            "al05_critic_irt",
            "al06_spatial_county_gp",
            "al06_ncaab_rapm",
        }
        self.assertEqual(set(snap.keys()), expected_keys)
        _assert_all_finite(self, snap)
        encoded = json.dumps(snap, allow_nan=False)
        self.assertTrue(len(encoded) > 100)

    def test_edge_finder_all_export_count_invariant(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)


if __name__ == "__main__":
    unittest.main()
