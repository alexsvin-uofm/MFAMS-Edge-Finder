import json
import math
import unittest

import edge_finder
from edge_finder.earnings_audio_voiceprint import (
    DEFAULT_DEEPGRAM_WSS_URL,
    EnrolledExecutiveProfile,
    ExecutiveVoiceprintGate,
    MIN_VOICEPRINT_COSINE_SIMILARITY,
    MIN_VOICEPRINT_DURATION_SECONDS,
    TwilioDeepgramAudioStreamConfig,
    build_default_audio_voiceprint_snapshot,
    compute_voiceprint_cosine_similarity,
    parse_deepgram_nova3_transcript,
)


def _make_deepgram_payload(
    transcript: str,
    words: list,
    *,
    is_final: bool = True,
    speech_final: bool = True,
    confidence: float = 0.96,
) -> dict:
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "metadata": {
            "request_id": "dg-test-req-01",
            "model_info": {"name": "nova-3"},
        },
        "channel": {
            "alternatives": [
                {
                    "transcript": transcript,
                    "confidence": confidence,
                    "words": words,
                }
            ]
        },
    }


class TestEarningsAudioVoiceprint(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Deepgram Nova-3 JSON Parser
    # ------------------------------------------------------------------

    def test_parse_deepgram_nova3_transcript_diarized_words(self) -> None:
        payload = _make_deepgram_payload(
            "We expect tariff headwinds to ease next quarter.",
            [
                {"word": "we", "start": 1.0, "end": 1.25, "confidence": 0.99, "speaker": 0, "speaker_confidence": 0.95},
                {"word": "expect", "start": 1.25, "end": 1.60, "confidence": 0.98, "speaker": 0, "speaker_confidence": 0.94},
                {"word": "tariff", "start": 1.60, "end": 2.05, "confidence": 0.97, "speaker": 0, "speaker_confidence": 0.96},
                {"word": "headwinds", "start": 2.05, "end": 2.45, "confidence": 0.96, "speaker": 0, "speaker_confidence": 0.93},
                # Brief interjection by speaker 1
                {"word": "right", "start": 2.45, "end": 2.75, "confidence": 0.91, "speaker": 1, "speaker_confidence": 0.88},
            ],
            is_final=True,
            speech_final=True,
            confidence=0.97,
        )
        seg = parse_deepgram_nova3_transcript(payload)
        self.assertTrue(seg.is_final)
        self.assertTrue(seg.speech_final)
        self.assertEqual(seg.model_name, "nova-3")
        self.assertEqual(seg.request_id, "dg-test-req-01")
        self.assertEqual(seg.dominant_speaker_id, 0)
        self.assertAlmostEqual(seg.speaker_durations_s[0], 1.45, places=6)
        self.assertAlmostEqual(seg.speaker_durations_s[1], 0.30, places=6)
        self.assertAlmostEqual(seg.voiced_duration_s, 1.75, places=6)
        self.assertEqual(len(seg.words), 5)
        self.assertEqual(seg.words[2].word, "tariff")
        self.assertEqual(seg.words[2].speaker_id, 0)

    def test_parse_deepgram_nova3_merges_overlapping_word_timestamps(self) -> None:
        payload = _make_deepgram_payload(
            "tariff guidance",
            [
                {"word": "tariff", "start": 5.0, "end": 5.8, "confidence": 0.95, "speaker": 0},
                {"word": "guidance", "start": 5.5, "end": 6.4, "confidence": 0.94, "speaker": 0},
            ],
        )
        seg = parse_deepgram_nova3_transcript(payload)
        # Merged [5.0, 6.4] = 1.4s, not 0.8 + 0.9 = 1.7s
        self.assertAlmostEqual(seg.voiced_duration_s, 1.4, places=6)
        self.assertAlmostEqual(seg.speaker_durations_s[0], 1.4, places=6)

    def test_parse_deepgram_nova3_empty_alternatives_and_invalid_inputs(self) -> None:
        empty_seg = parse_deepgram_nova3_transcript(
            {"type": "Results", "is_final": False, "start": 2.0, "duration": 0.5, "channel": {"alternatives": []}}
        )
        self.assertEqual(empty_seg.transcript, "")
        self.assertAlmostEqual(empty_seg.voiced_duration_s, 0.5, places=6)
        self.assertIsNone(empty_seg.dominant_speaker_id)

        with self.assertRaises(ValueError):
            parse_deepgram_nova3_transcript("not-a-dict")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_deepgram_nova3_transcript({"type": "Metadata", "channel": {"alternatives": []}})
        with self.assertRaises(ValueError):
            parse_deepgram_nova3_transcript({"is_final": "yes", "channel": {"alternatives": []}})
        with self.assertRaises(ValueError):
            parse_deepgram_nova3_transcript(
                _make_deepgram_payload(
                    "bad", [{"word": "bad", "start": 2.0, "end": 1.5, "confidence": 0.9, "speaker": 0}]
                )
            )
        with self.assertRaises(ValueError):
            parse_deepgram_nova3_transcript(
                _make_deepgram_payload(
                    "nan", [{"word": "nan", "start": float("nan"), "end": 1.5, "confidence": 0.9, "speaker": 0}]
                )
            )

    # ------------------------------------------------------------------
    # 2. Voiceprint Cosine Similarity & Strict Numerical Guards
    # ------------------------------------------------------------------

    def test_cosine_similarity_math(self) -> None:
        self.assertAlmostEqual(compute_voiceprint_cosine_similarity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0, places=9)
        self.assertAlmostEqual(compute_voiceprint_cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=9)
        self.assertAlmostEqual(compute_voiceprint_cosine_similarity([1.0, -2.0], [-1.0, 2.0]), -1.0, places=9)

        # Exact cos(theta) = 0.82 test vector
        v1 = (1.0, 0.0)
        v2 = (0.82, math.sqrt(1.0 - 0.82 * 0.82))
        self.assertAlmostEqual(compute_voiceprint_cosine_similarity(v1, v2), 0.82, places=9)

    def test_cosine_similarity_rejects_nan_inf_bool_zero_norm_and_dim_mismatch(self) -> None:
        bad_cases = [
            ([1.0, float("nan")], [1.0, 1.0]),
            ([1.0, float("inf")], [1.0, 1.0]),
            ([1.0, float("-inf")], [1.0, 1.0]),
            ([True, 1.0], [1.0, 1.0]),
            ([1.0, False], [1.0, 1.0]),
            ([0.0, 0.0], [1.0, 1.0]),
            ([1.0, 1.0], [0.0, 0.0]),
            ([1.0, 2.0], [1.0, 2.0, 3.0]),
            ([], []),
            ("123", [1.0, 2.0, 3.0]),
        ]
        for a, b in bad_cases:
            with self.assertRaises(ValueError):
                compute_voiceprint_cosine_similarity(a, b)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # 3. ExecutiveVoiceprintGate (>= 1.2s, >= 0.82 cosine, IOC <= 60c)
    # ------------------------------------------------------------------

    def test_gate_blocks_analyst_qa_and_approves_verified_ceo_mention(self) -> None:
        ceo_vec = (1.0, 0.0, 0.0, 0.0)
        # Verified CEO vector: cosine ~ 0.98
        ceo_live_vec = (0.98, math.sqrt(1.0 - 0.98 * 0.98), 0.0, 0.0)
        # Analyst Q&A vector: cosine = 0.81 (< 0.82 threshold)
        analyst_vec = (0.81, math.sqrt(1.0 - 0.81 * 0.81), 0.0, 0.0)

        profile = EnrolledExecutiveProfile(
            executive_id="CEO_NVDA",
            name="Alex Rivera",
            role="CEO",
            company_ticker="ACME",
            embedding=ceo_vec,
            embedding_model="pyannote/embedding",
        )
        gate = ExecutiveVoiceprintGate([profile])

        # Analyst Q&A speaks for 1.5s and says "Blackwell" -> MUST BE BLOCKED
        analyst_payload = _make_deepgram_payload(
            "Can you comment on Blackwell rack yields this quarter?",
            [
                {"word": "can", "start": 20.0, "end": 20.3, "confidence": 0.96, "speaker": 4},
                {"word": "you", "start": 20.3, "end": 20.5, "confidence": 0.96, "speaker": 4},
                {"word": "comment", "start": 20.5, "end": 20.9, "confidence": 0.95, "speaker": 4},
                {"word": "blackwell", "start": 20.9, "end": 21.5, "confidence": 0.98, "speaker": 4},
            ],
        )
        analyst_res = gate.evaluate_and_plan_sniper(
            analyst_payload,
            analyst_vec,
            target_keywords=["Blackwell"],
            kalshi_ticker="KXEARNINGS-ACME-BLACKWELL",
            best_ask_cents=55.0,
            ask_depth=300,
            max_notional_usd=400.0,
            category="CORPORATE",
            michigan_resident=True,
        )
        self.assertFalse(analyst_res.verified)
        self.assertEqual(analyst_res.rejection_reason, "REJECTED_VOICEPRINT_MISMATCH_ANALYST_OR_UNKNOWN")
        self.assertLess(analyst_res.cosine_similarity, MIN_VOICEPRINT_COSINE_SIMILARITY)
        self.assertIsNotNone(analyst_res.sniper_plan)
        assert analyst_res.sniper_plan is not None
        self.assertFalse(analyst_res.sniper_plan.approved)
        self.assertEqual(analyst_res.sniper_plan.contracts, 0)

        # Verified CEO speaks for 1.5s and says "Blackwell" -> APPROVED IOC <= 60c plan
        ceo_payload = _make_deepgram_payload(
            "Blackwell demand remains extraordinary across hyperscale customers.",
            [
                {"word": "blackwell", "start": 30.0, "end": 30.5, "confidence": 0.99, "speaker": 0},
                {"word": "demand", "start": 30.5, "end": 30.9, "confidence": 0.98, "speaker": 0},
                {"word": "remains", "start": 30.9, "end": 31.2, "confidence": 0.97, "speaker": 0},
                {"word": "extraordinary", "start": 31.2, "end": 31.5, "confidence": 0.97, "speaker": 0},
            ],
        )
        ceo_res = gate.evaluate_and_plan_sniper(
            ceo_payload,
            ceo_live_vec,
            target_keywords=["Blackwell"],
            kalshi_ticker="KXEARNINGS-ACME-BLACKWELL",
            best_ask_cents=55.0,
            ask_depth=300,
            max_notional_usd=400.0,
            category="CORPORATE",
            michigan_resident=True,
        )
        self.assertTrue(ceo_res.verified)
        self.assertIsNone(ceo_res.rejection_reason)
        self.assertEqual(ceo_res.matched_executive_id, "CEO_NVDA")
        self.assertGreaterEqual(ceo_res.voiced_duration_s, MIN_VOICEPRINT_DURATION_SECONDS)
        self.assertGreaterEqual(ceo_res.cosine_similarity, MIN_VOICEPRINT_COSINE_SIMILARITY)
        self.assertEqual(ceo_res.matched_keywords, ("Blackwell",))
        assert ceo_res.sniper_plan is not None
        self.assertTrue(ceo_res.sniper_plan.approved)
        self.assertEqual(ceo_res.sniper_plan.time_in_force, "IOC")
        self.assertLessEqual(ceo_res.sniper_plan.limit_price_cents, 60.0)
        self.assertGreater(ceo_res.sniper_plan.contracts, 0)
        self.assertGreater(len(ceo_res.sniper_plan.resale_ladder), 0)

    def test_duration_gate_1_2s_boundary_and_cosine_0_82_boundary(self) -> None:
        ceo_vec = (1.0, 0.0)
        exact_082_vec = (0.82, math.sqrt(1.0 - 0.82 * 0.82))
        profile = EnrolledExecutiveProfile(
            executive_id="CEO_BOUNDARY",
            name="Boundary CEO",
            role="CEO",
            company_ticker="TEST",
            embedding=ceo_vec,
        )
        gate = ExecutiveVoiceprintGate([profile])

        # 1.19s clip -> BLOCKED even with perfect cosine=1.0
        short_payload = _make_deepgram_payload(
            "tariff update",
            [{"word": "tariff", "start": 0.0, "end": 1.19, "confidence": 0.99, "speaker": 0}],
        )
        short_res = gate.evaluate_and_plan_sniper(
            short_payload,
            ceo_vec,
            target_keywords=["tariff"],
            kalshi_ticker="KXEARNINGS-TEST-TARIFF",
            best_ask_cents=50.0,
        )
        self.assertFalse(short_res.verified)
        self.assertEqual(short_res.rejection_reason, "REJECTED_SEGMENT_TOO_SHORT")
        assert short_res.sniper_plan is not None
        self.assertFalse(short_res.sniper_plan.approved)

        # Exact 1.20s clip + exact 0.82 cosine -> APPROVED
        exact_payload = _make_deepgram_payload(
            "tariff update",
            [{"word": "tariff", "start": 0.0, "end": 1.20, "confidence": 0.99, "speaker": 0}],
        )
        exact_res = gate.evaluate_and_plan_sniper(
            exact_payload,
            exact_082_vec,
            target_keywords=["tariff"],
            kalshi_ticker="KXEARNINGS-TEST-TARIFF",
            best_ask_cents=60.0,
        )
        self.assertTrue(exact_res.verified)
        assert exact_res.sniper_plan is not None
        self.assertTrue(exact_res.sniper_plan.approved)
        self.assertEqual(exact_res.sniper_plan.limit_price_cents, 60.0)

    def test_gate_enforces_mi_sports_injunction_60c_cap_and_interim_block(self) -> None:
        ceo_vec = (0.6, 0.8)
        profile = EnrolledExecutiveProfile(
            executive_id="CEO_GUARD",
            name="Guard CEO",
            role="CEO",
            company_ticker="ACME",
            embedding=ceo_vec,
        )
        gate = ExecutiveVoiceprintGate([profile])
        valid_payload = _make_deepgram_payload(
            "We raised full year guidance today.",
            [{"word": "guidance", "start": 1.0, "end": 2.4, "confidence": 0.98, "speaker": 0}],
            is_final=True,
        )

        # MI sports injunction
        sports_res = gate.evaluate_and_plan_sniper(
            valid_payload,
            ceo_vec,
            target_keywords=["guidance"],
            kalshi_ticker="KXNBA-DET-BOS-26DEC",
            best_ask_cents=45.0,
            category="SPORTS",
            michigan_resident=True,
        )
        self.assertTrue(sports_res.verified)
        assert sports_res.sniper_plan is not None
        self.assertFalse(sports_res.sniper_plan.approved)
        self.assertEqual(sports_res.sniper_plan.rejection_reason, "REJECTED_MI_SPORTS_INJUNCTION")

        # > 60c ask cap
        overcap_res = gate.evaluate_and_plan_sniper(
            valid_payload,
            ceo_vec,
            target_keywords=["guidance"],
            kalshi_ticker="KXEARNINGS-ACME-GUIDANCE",
            best_ask_cents=61.0,
            category="CORPORATE",
            michigan_resident=True,
        )
        assert overcap_res.sniper_plan is not None
        self.assertFalse(overcap_res.sniper_plan.approved)
        self.assertEqual(overcap_res.sniper_plan.rejection_reason, "REJECTED_ASK_ABOVE_60C_CAP")

        # Interim transcript blocked
        interim_payload = _make_deepgram_payload(
            "We raised full year guidance today.",
            [{"word": "guidance", "start": 1.0, "end": 2.4, "confidence": 0.98, "speaker": 0}],
            is_final=False,
        )
        interim_res = gate.evaluate_and_plan_sniper(
            interim_payload,
            ceo_vec,
            target_keywords=["guidance"],
            kalshi_ticker="KXEARNINGS-ACME-GUIDANCE",
            best_ask_cents=50.0,
        )
        self.assertFalse(interim_res.verified)
        self.assertEqual(interim_res.rejection_reason, "REJECTED_INTERIM_TRANSCRIPT")

        # Cannot weaken gate floors below 1.2s / 0.82
        with self.assertRaises(ValueError):
            ExecutiveVoiceprintGate([profile], min_duration_s=0.9)
        with self.assertRaises(ValueError):
            ExecutiveVoiceprintGate([profile], min_cosine_similarity=0.75)

    # ------------------------------------------------------------------
    # 4. TwilioDeepgramAudioStreamConfig (WSS validation & zero-secret)
    # ------------------------------------------------------------------

    def test_stream_config_offline_disabled_and_zero_secret_redaction(self) -> None:
        offline_cfg = TwilioDeepgramAudioStreamConfig.from_env(env={})
        self.assertFalse(offline_cfg.enabled)
        self.assertEqual(offline_cfg.mode, "OFFLINE_DISABLED")
        self.assertIsNone(offline_cfg.to_redacted_dict()["deepgram_api_key"])
        self.assertIsNone(offline_cfg.to_redacted_dict()["twilio_account_sid"])

        partial_cfg = TwilioDeepgramAudioStreamConfig.from_env(env={"DEEPGRAM_API_KEY": "dg_secret_only"})
        self.assertFalse(partial_cfg.enabled)
        self.assertEqual(partial_cfg.mode, "OFFLINE_DISABLED")

        secret_dg = "dg_live_SUPERSECRET_9999"
        secret_sid = "FAKE_TWILIO_SID_FOR_UNIT_TEST"
        secret_tok = "twilio_auth_token_SUPERSECRET_8888"
        live_cfg = TwilioDeepgramAudioStreamConfig.from_env(
            env={
                "DEEPGRAM_API_KEY": secret_dg,
                "TWILIO_ACCOUNT_SID": secret_sid,
                "TWILIO_AUTH_TOKEN": secret_tok,
            },
            deepgram_wss_url=DEFAULT_DEEPGRAM_WSS_URL,
            twilio_stream_wss_url="wss://streams.example.com/twilio",
        )
        self.assertTrue(live_cfg.enabled)
        self.assertEqual(live_cfg.mode, "LIVE_READY")

        redacted = live_cfg.to_redacted_dict()
        self.assertEqual(redacted["deepgram_api_key"], "***REDACTED***")
        self.assertEqual(redacted["twilio_account_sid"], "***REDACTED***")
        self.assertEqual(redacted["twilio_auth_token"], "***REDACTED***")

        dumped = json.dumps(redacted) + repr(live_cfg) + live_cfg.build_deepgram_wss_url()
        for raw_secret in (secret_dg, secret_sid, secret_tok):
            self.assertNotIn(raw_secret, dumped)

    def test_stream_config_wss_url_validation(self) -> None:
        bad_urls = [
            "ws://api.deepgram.com/v1/listen",
            "https://api.deepgram.com/v1/listen",
            "wss://evil.example.com/v1/listen",
            "wss://user:pass@api.deepgram.com/v1/listen",
            "wss://api.deepgram.com/v1/listen?token=leaked",
            "wss://api.deepgram.com/v1/listen?api_key=leaked",
        ]
        for url in bad_urls:
            with self.assertRaises(ValueError):
                TwilioDeepgramAudioStreamConfig(deepgram_wss_url=url)

    # ------------------------------------------------------------------
    # 5. Deterministic Snapshot & Package Invariant
    # ------------------------------------------------------------------

    def test_default_snapshot_deterministic_and_json_safe(self) -> None:
        snap1 = build_default_audio_voiceprint_snapshot(max_notional_usd=500.0)
        snap2 = build_default_audio_voiceprint_snapshot(max_notional_usd=500.0)
        self.assertEqual(snap1, snap2)
        encoded = json.dumps(snap1)
        self.assertIsInstance(encoded, str)

        self.assertEqual(snap1["module"], "FT-03_EARNINGS_AUDIO_VOICEPRINT")
        self.assertFalse(snap1["stream_config"]["enabled"])
        self.assertEqual(snap1["stream_config"]["mode"], "OFFLINE_DISABLED")

        evals = snap1["evaluations"]
        self.assertTrue(evals["verified_ceo_mention"]["verified"])
        self.assertTrue(evals["verified_ceo_mention"]["sniper_plan"]["approved"])
        self.assertFalse(evals["blocked_analyst_qa_mention"]["verified"])
        self.assertFalse(evals["blocked_analyst_qa_mention"]["sniper_plan"]["approved"])
        self.assertFalse(evals["blocked_short_audio_segment"]["verified"])
        self.assertFalse(evals["blocked_mi_sports_injunction"]["sniper_plan"]["approved"])
        self.assertEqual(
            evals["blocked_mi_sports_injunction"]["sniper_plan"]["rejection_reason"],
            "REJECTED_MI_SPORTS_INJUNCTION",
        )
        self.assertFalse(evals["blocked_over_60c_cap"]["sniper_plan"]["approved"])
        self.assertEqual(
            evals["blocked_over_60c_cap"]["sniper_plan"]["rejection_reason"],
            "REJECTED_ASK_ABOVE_60C_CAP",
        )

    def test_edge_finder_all_export_count_invariant(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)


if __name__ == "__main__":
    unittest.main()
