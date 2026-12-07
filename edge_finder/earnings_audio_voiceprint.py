# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FT-03 EARNINGS AUDIO VOICEPRINT GATE      ·░▒▓ ║
# ║ ──── Twilio PSTN SIP · Deepgram Nova-3 · >=1.2s & >=0.82 Cosine     ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
FT-03: Twilio PSTN SIP -> Deepgram Nova-3 Streaming ASR -> Executive Voiceprint
Verification Gate (`>= 1.2s` audio segment, `>= 0.82` cosine similarity) ->
Kalshi `IOC <= 60c` Sniper Plan.

Core Components:
  1. `parse_deepgram_nova3_transcript(payload)`:
     Pure offline parser for streaming Deepgram Nova-3 `Results` JSON payloads
     extracting word-level timestamps, speaker diarization IDs, confidences,
     merged voiced duration per speaker, and `is_final` status.
  2. `compute_voiceprint_cosine_similarity(enrolled_vec, segment_vec)`:
     Strict finite-float, non-zero norm, equal-dimension cosine similarity
     (rejecting `NaN`, `Inf`, `bool`, empty, zero-norm, or mismatched dimensions).
  3. `ExecutiveVoiceprintGate`:
     Enforces minimum voiced duration `>= 1.2s` AND cosine similarity `>= 0.82`
     against enrolled executive voiceprints (`WeSpeaker` / `pyannote` embeddings).
     Explicitly blocks analyst Q&A speakers (`similarity < 0.82`) and short clips
     (`< 1.2s`) from triggering executive-mention Kalshi `IOC <= 60c` buys, and
     chains verified executive mentions into
     `edge_finder.catalyst_sniper.build_kalshi_ioc_sniper_plan` (respecting the
     Michigan sports injunction and `<= 60.0c` IOC cap).
  4. `TwilioDeepgramAudioStreamConfig`:
     Validates `wss://api.deepgram.com/...` streaming URLs, enforces zero-secret
     redaction across serialization/repr, and remains cleanly offline/disabled
     when `DEEPGRAM_API_KEY` or `TWILIO_ACCOUNT_SID` are unset.
  5. `build_default_audio_voiceprint_snapshot()`:
     Deterministic JSON-safe offline snapshot for CLI/API diagnostics.

NOTE: Do NOT re-export symbols in `edge_finder/__init__.py` (`len(__all__) == 227`
is a CI-pinned invariant). Import directly from `edge_finder.earnings_audio_voiceprint`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .catalyst_sniper import (
    CatalystSignal,
    KalshiIocSniperPlan,
    MAX_SNIPER_IOC_PRICE_CENTS,
    build_kalshi_ioc_sniper_plan,
)
from .fast_track_wealth import _require_finite_float, _require_int


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & HARD VOICEPRINT GATE THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════

MIN_VOICEPRINT_DURATION_SECONDS: float = 1.2
MIN_VOICEPRINT_COSINE_SIMILARITY: float = 0.82
DEFAULT_DEEPGRAM_WSS_URL: str = "wss://api.deepgram.com/v1/listen"
_ALLOWED_DEEPGRAM_HOSTS: Tuple[str, ...] = ("api.deepgram.com",)
_ALLOWED_AUDIO_ENCODINGS: Tuple[str, ...] = ("mulaw", "linear16", "alaw", "opus")
_FORBIDDEN_URL_QUERY_KEYS: Tuple[str, ...] = (
    "api_key",
    "apikey",
    "token",
    "key",
    "secret",
    "authorization",
    "auth_token",
)
_REDACTED_SENTINEL: str = "***REDACTED***"


# ═══════════════════════════════════════════════════════════════════════════
# INTERNAL VALIDATION & INTERVAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _validate_embedding_vector(name: str, vec: Any) -> Tuple[float, ...]:
    """
    Validates a non-empty 1D numeric embedding vector with strictly finite floats
    (rejecting `bool`, `None`, `NaN`, `Inf`, and zero-norm vectors).
    """
    if isinstance(vec, (str, bytes, bytearray, dict)) or not isinstance(vec, Sequence):
        raise ValueError(f"{name} must be a non-empty sequence of finite floats.")
    if len(vec) == 0:
        raise ValueError(f"{name} must not be empty.")

    cleaned: List[float] = []
    sq_sum = 0.0
    for idx, elem in enumerate(vec):
        val = _require_finite_float(f"{name}[{idx}]", elem)
        cleaned.append(val)
        sq_sum += val * val

    norm = math.sqrt(sq_sum)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"{name} must have a finite strictly positive L2 norm (got {norm}).")
    return tuple(cleaned)


def _merged_interval_duration(intervals: Sequence[Tuple[float, float]]) -> float:
    """Computes exact non-overlapping voiced duration across `(start_s, end_s)` spans."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0.0
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return round(total, 6)


def _match_keywords(transcript: str, target_keywords: Sequence[str]) -> Tuple[str, ...]:
    """Case-insensitive word-boundary match for target mention keywords/phrases."""
    matched: List[str] = []
    seen = set()
    for raw_kw in target_keywords:
        if not isinstance(raw_kw, str) or not raw_kw.strip():
            raise ValueError("Each target keyword must be a non-empty string.")
        kw = raw_kw.strip()
        kw_low = kw.lower()
        if kw_low in seen:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", re.IGNORECASE)
        if pattern.search(transcript):
            matched.append(kw)
            seen.add(kw_low)
    return tuple(matched)


# ═══════════════════════════════════════════════════════════════════════════
# 1. DEEPGRAM NOVA-3 STREAMING ASR JSON PARSER
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class DeepgramWord:
    """Single diarized word token from a Deepgram Nova-3 streaming result."""

    word: str
    punctuated_word: str
    start_s: float
    end_s: float
    duration_s: float
    confidence: float
    speaker_id: Optional[int]
    speaker_confidence: Optional[float]


@dataclass(frozen=True)
class DeepgramTranscriptSegment:
    """Normalized Deepgram Nova-3 streaming ASR transcript segment."""

    transcript: str
    is_final: bool
    speech_final: bool
    confidence: float
    start_s: float
    end_s: float
    voiced_duration_s: float
    dominant_speaker_id: Optional[int]
    speaker_durations_s: Dict[int, float]
    words: Tuple[DeepgramWord, ...]
    request_id: str = ""
    model_name: str = "nova-3"


def parse_deepgram_nova3_transcript(payload: Mapping[str, Any]) -> DeepgramTranscriptSegment:
    """
    Parses a streaming Deepgram Nova-3 JSON `Results` payload into a normalized
    `DeepgramTranscriptSegment` with word timestamps, speaker diarization IDs,
    confidences, merged voiced durations per speaker, and `is_final` flag.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Deepgram Nova-3 payload must be a mapping/dict.")

    msg_type = payload.get("type")
    if msg_type is not None and str(msg_type).strip() not in ("", "Results"):
        raise ValueError(f"Unsupported Deepgram message type: {msg_type!r} (expected 'Results').")

    is_final_raw = payload.get("is_final", False)
    if not isinstance(is_final_raw, bool):
        raise ValueError(f"is_final must be a bool (got {is_final_raw!r}).")
    speech_final_raw = payload.get("speech_final", False)
    if not isinstance(speech_final_raw, bool):
        raise ValueError(f"speech_final must be a bool (got {speech_final_raw!r}).")

    channel = payload.get("channel")
    if not isinstance(channel, Mapping):
        raise ValueError("Deepgram payload must include a 'channel' object.")

    alternatives = channel.get("alternatives")
    if not isinstance(alternatives, Sequence) or isinstance(alternatives, (str, bytes)):
        raise ValueError("Deepgram payload channel.alternatives must be a list.")

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
    request_id = str(metadata.get("request_id") or "").strip()
    model_info = metadata.get("model_info") if isinstance(metadata.get("model_info"), Mapping) else {}
    model_name = str(model_info.get("name") or "nova-3").strip() or "nova-3"

    if len(alternatives) == 0:
        start_s = _require_finite_float("start", payload.get("start", 0.0), min_val=0.0)
        dur_s = _require_finite_float("duration", payload.get("duration", 0.0), min_val=0.0)
        return DeepgramTranscriptSegment(
            transcript="",
            is_final=is_final_raw,
            speech_final=speech_final_raw,
            confidence=0.0,
            start_s=round(start_s, 6),
            end_s=round(start_s + dur_s, 6),
            voiced_duration_s=round(dur_s, 6),
            dominant_speaker_id=None,
            speaker_durations_s={},
            words=(),
            request_id=request_id,
            model_name=model_name,
        )

    alt0 = alternatives[0]
    if not isinstance(alt0, Mapping):
        raise ValueError("Deepgram channel.alternatives[0] must be a mapping/dict.")

    transcript = str(alt0.get("transcript") or "").strip()
    alt_conf = _require_finite_float(
        "alternative.confidence", alt0.get("confidence", 0.0), min_val=0.0, max_val=1.0
    )

    raw_words = alt0.get("words") or []
    if not isinstance(raw_words, Sequence) or isinstance(raw_words, (str, bytes)):
        raise ValueError("Deepgram alternative.words must be a list.")

    parsed_words: List[DeepgramWord] = []
    all_intervals: List[Tuple[float, float]] = []
    speaker_intervals: Dict[int, List[Tuple[float, float]]] = {}

    for idx, raw_w in enumerate(raw_words):
        if not isinstance(raw_w, Mapping):
            raise ValueError(f"Deepgram word[{idx}] must be a mapping/dict.")
        w_text = str(raw_w.get("word") or "").strip()
        p_text = str(raw_w.get("punctuated_word") or w_text).strip()
        w_start = _require_finite_float(f"words[{idx}].start", raw_w.get("start"), min_val=0.0)
        w_end = _require_finite_float(f"words[{idx}].end", raw_w.get("end"), min_val=0.0)
        if w_end < w_start:
            raise ValueError(
                f"words[{idx}].end ({w_end}) cannot be earlier than start ({w_start})."
            )
        w_conf = _require_finite_float(
            f"words[{idx}].confidence",
            raw_w.get("confidence", alt_conf),
            min_val=0.0,
            max_val=1.0,
        )
        spk_raw = raw_w.get("speaker")
        spk_id: Optional[int] = (
            _require_int(f"words[{idx}].speaker", spk_raw, min_val=0)
            if spk_raw is not None
            else None
        )
        spk_conf_raw = raw_w.get("speaker_confidence")
        spk_conf: Optional[float] = (
            _require_finite_float(
                f"words[{idx}].speaker_confidence", spk_conf_raw, min_val=0.0, max_val=1.0
            )
            if spk_conf_raw is not None
            else None
        )
        w_dur = round(w_end - w_start, 6)
        parsed_words.append(
            DeepgramWord(
                word=w_text,
                punctuated_word=p_text,
                start_s=round(w_start, 6),
                end_s=round(w_end, 6),
                duration_s=w_dur,
                confidence=round(w_conf, 6),
                speaker_id=spk_id,
                speaker_confidence=round(spk_conf, 6) if spk_conf is not None else None,
            )
        )
        all_intervals.append((w_start, w_end))
        if spk_id is not None:
            speaker_intervals.setdefault(spk_id, []).append((w_start, w_end))

    speaker_durations: Dict[int, float] = {
        spk: _merged_interval_duration(spans) for spk, spans in sorted(speaker_intervals.items())
    }
    dominant_speaker: Optional[int] = None
    if speaker_durations:
        dominant_speaker = max(
            speaker_durations.items(),
            key=lambda item: (item[1], -item[0]),
        )[0]

    if parsed_words:
        start_s = min(w.start_s for w in parsed_words)
        end_s = max(w.end_s for w in parsed_words)
        voiced_duration_s = _merged_interval_duration(all_intervals)
    else:
        start_s = _require_finite_float("start", payload.get("start", 0.0), min_val=0.0)
        voiced_duration_s = _require_finite_float("duration", payload.get("duration", 0.0), min_val=0.0)
        end_s = round(start_s + voiced_duration_s, 6)

    return DeepgramTranscriptSegment(
        transcript=transcript,
        is_final=is_final_raw,
        speech_final=speech_final_raw,
        confidence=round(alt_conf, 6),
        start_s=round(start_s, 6),
        end_s=round(end_s, 6),
        voiced_duration_s=round(voiced_duration_s, 6),
        dominant_speaker_id=dominant_speaker,
        speaker_durations_s=speaker_durations,
        words=tuple(parsed_words),
        request_id=request_id,
        model_name=model_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 2. VOICEPRINT COSINE SIMILARITY (STRICT NUMERICAL VALIDATION)
# ═══════════════════════════════════════════════════════════════════════════


def compute_voiceprint_cosine_similarity(
    enrolled_vec: Sequence[float],
    segment_vec: Sequence[float],
) -> float:
    """
    Computes exact cosine similarity between an enrolled executive voiceprint
    embedding and an incoming audio-segment speaker embedding.

    Strict Guards:
      - Both vectors must be non-empty 1D sequences of finite non-bool floats.
      - Equal dimensionality is strictly enforced.
      - Zero-norm (or non-finite norm) vectors are rejected with `ValueError`.
      - Result is clamped to `[-1.0, 1.0]` to guard floating-point rounding drift.
    """
    a = _validate_embedding_vector("enrolled_vec", enrolled_vec)
    b = _validate_embedding_vector("segment_vec", segment_vec)
    if len(a) != len(b):
        raise ValueError(
            f"Voiceprint embedding dimension mismatch: enrolled={len(a)} vs segment={len(b)}."
        )

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    denom = norm_a * norm_b
    if not math.isfinite(dot) or not math.isfinite(denom) or denom <= 1e-12:
        raise ValueError("Cosine similarity denominator is zero or non-finite.")

    sim = dot / denom
    if not math.isfinite(sim):
        raise ValueError("Computed cosine similarity is non-finite.")
    return max(-1.0, min(1.0, float(sim)))


# ═══════════════════════════════════════════════════════════════════════════
# 3. EXECUTIVE VOICEPRINT VERIFICATION GATE -> KALSHI IOC <= 60c SNIPER
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class EnrolledExecutiveProfile:
    """Enrolled executive speaker embedding (`WeSpeaker` / `pyannote`)."""

    executive_id: str
    name: str
    role: str
    company_ticker: str
    embedding: Tuple[float, ...]
    embedding_model: str = "wespeaker-resnet34"

    def __post_init__(self) -> None:
        if not isinstance(self.executive_id, str) or not self.executive_id.strip():
            raise ValueError("executive_id must be a non-empty string.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string.")
        if not isinstance(self.company_ticker, str) or not self.company_ticker.strip():
            raise ValueError("company_ticker must be a non-empty string.")
        if not isinstance(self.embedding_model, str) or not self.embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string.")
        validated = _validate_embedding_vector(f"enrolled[{self.executive_id}].embedding", self.embedding)
        object.__setattr__(self, "embedding", validated)
        object.__setattr__(self, "executive_id", self.executive_id.strip())
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "role", self.role.strip().upper())
        object.__setattr__(self, "company_ticker", self.company_ticker.strip().upper())
        object.__setattr__(self, "embedding_model", self.embedding_model.strip())


@dataclass(frozen=True)
class VoiceprintVerificationResult:
    """Outcome of gating a Deepgram Nova-3 transcript segment against executive voiceprints."""

    verified: bool
    rejection_reason: Optional[str]
    matched_executive_id: Optional[str]
    matched_executive_name: Optional[str]
    matched_executive_role: Optional[str]
    speaker_id: Optional[int]
    voiced_duration_s: float
    min_duration_s: float
    cosine_similarity: float
    min_cosine_similarity: float
    matched_keywords: Tuple[str, ...]
    is_final: bool
    transcript: str
    catalyst_signal: Optional[CatalystSignal] = None
    sniper_plan: Optional[KalshiIocSniperPlan] = None


class ExecutiveVoiceprintGate:
    """
    Verifies that a streaming earnings-call mention was spoken by an enrolled
    corporate executive (e.g., CEO/CFO) rather than an analyst on Q&A:

      - Hard voiced-duration floor: `>= 1.2` seconds (`min_duration_s >= 1.2`).
      - Hard cosine-similarity floor: `>= 0.82` (`min_cosine_similarity >= 0.82`).
      - Chains verified mentions directly into
        `edge_finder.catalyst_sniper.build_kalshi_ioc_sniper_plan`, preserving the
        Michigan sports injunction and `<= 60.0c` IOC cap.
    """

    def __init__(
        self,
        enrolled_profiles: Sequence[EnrolledExecutiveProfile],
        *,
        min_duration_s: float = MIN_VOICEPRINT_DURATION_SECONDS,
        min_cosine_similarity: float = MIN_VOICEPRINT_COSINE_SIMILARITY,
        require_final_transcript: bool = True,
    ) -> None:
        if not enrolled_profiles:
            raise ValueError("ExecutiveVoiceprintGate requires at least one enrolled executive profile.")
        self.min_duration_s = _require_finite_float(
            "min_duration_s",
            min_duration_s,
            min_val=MIN_VOICEPRINT_DURATION_SECONDS,
        )
        self.min_cosine_similarity = _require_finite_float(
            "min_cosine_similarity",
            min_cosine_similarity,
            min_val=MIN_VOICEPRINT_COSINE_SIMILARITY,
            max_val=1.0,
        )
        if not isinstance(require_final_transcript, bool):
            raise ValueError("require_final_transcript must be a bool.")
        self.require_final_transcript = require_final_transcript

        profiles_tuple = tuple(enrolled_profiles)
        expected_dim = len(profiles_tuple[0].embedding)
        for prof in profiles_tuple[1:]:
            if len(prof.embedding) != expected_dim:
                raise ValueError(
                    f"All enrolled voiceprints must share dimension {expected_dim} "
                    f"(got {len(prof.embedding)} for {prof.executive_id})."
                )
        self.enrolled_profiles: Tuple[EnrolledExecutiveProfile, ...] = profiles_tuple
        self.embedding_dim: int = expected_dim

    def verify_segment(
        self,
        segment: DeepgramTranscriptSegment,
        segment_embedding: Sequence[float],
        *,
        target_keywords: Sequence[str],
        speaker_id: Optional[int] = None,
        segment_duration_override_s: Optional[float] = None,
    ) -> VoiceprintVerificationResult:
        """
        Evaluates a parsed `DeepgramTranscriptSegment` + speaker embedding against
        enrolled executive voiceprints and target mention keywords.
        """
        if not isinstance(segment, DeepgramTranscriptSegment):
            raise ValueError("segment must be a DeepgramTranscriptSegment.")
        if not target_keywords or isinstance(target_keywords, (str, bytes)):
            raise ValueError("target_keywords must be a non-empty sequence of strings.")

        seg_vec = _validate_embedding_vector("segment_embedding", segment_embedding)
        if len(seg_vec) != self.embedding_dim:
            raise ValueError(
                f"segment_embedding dimension {len(seg_vec)} does not match enrolled dimension {self.embedding_dim}."
            )

        effective_speaker_id = (
            _require_int("speaker_id", speaker_id, min_val=0)
            if speaker_id is not None
            else segment.dominant_speaker_id
        )
        if segment_duration_override_s is not None:
            voiced_duration_s = _require_finite_float(
                "segment_duration_override_s", segment_duration_override_s, min_val=0.0
            )
        elif effective_speaker_id is not None and effective_speaker_id in segment.speaker_durations_s:
            voiced_duration_s = segment.speaker_durations_s[effective_speaker_id]
        else:
            voiced_duration_s = segment.voiced_duration_s

        matched_keywords = _match_keywords(segment.transcript, target_keywords)

        # Score against all enrolled executive voiceprints
        best_profile: Optional[EnrolledExecutiveProfile] = None
        best_sim = -1.0
        for prof in self.enrolled_profiles:
            sim = compute_voiceprint_cosine_similarity(prof.embedding, seg_vec)
            if sim > best_sim:
                best_sim = sim
                best_profile = prof

        best_sim_rounded = round(best_sim, 6)
        dur_rounded = round(voiced_duration_s, 6)

        def _reject(reason: str) -> VoiceprintVerificationResult:
            sig = CatalystSignal(
                source="EARNINGS_AUDIO_VOICEPRINT",
                event_key=(
                    f"VOICEPRINT:{best_profile.company_ticker if best_profile else 'UNKNOWN'}:"
                    f"SPK{effective_speaker_id if effective_speaker_id is not None else 'NONE'}:"
                    f"{segment.start_s:.2f}"
                ),
                catalyst_type="EXECUTIVE_MENTION_REJECTED",
                triggered=False,
                direction="NEUTRAL",
                confidence=0.0,
                summary=(
                    f"Blocked earnings-audio mention ({reason}): "
                    f"dur={dur_rounded:.2f}s (min {self.min_duration_s:.2f}s), "
                    f"cosine={best_sim_rounded:.4f} (min {self.min_cosine_similarity:.2f})."
                ),
                rejection_reason=reason,
                metadata={
                    "speaker_id": effective_speaker_id,
                    "voiced_duration_s": dur_rounded,
                    "cosine_similarity": best_sim_rounded,
                    "matched_keywords": list(matched_keywords),
                    "is_final": segment.is_final,
                    "best_candidate_executive_id": best_profile.executive_id if best_profile else None,
                },
            )
            return VoiceprintVerificationResult(
                verified=False,
                rejection_reason=reason,
                matched_executive_id=None,
                matched_executive_name=None,
                matched_executive_role=None,
                speaker_id=effective_speaker_id,
                voiced_duration_s=dur_rounded,
                min_duration_s=self.min_duration_s,
                cosine_similarity=best_sim_rounded,
                min_cosine_similarity=self.min_cosine_similarity,
                matched_keywords=matched_keywords,
                is_final=segment.is_final,
                transcript=segment.transcript,
                catalyst_signal=sig,
                sniper_plan=None,
            )

        # Gate 1: Require finalized ASR transcript when configured
        if self.require_final_transcript and not segment.is_final:
            return _reject("REJECTED_INTERIM_TRANSCRIPT")

        # Gate 2: Minimum >= 1.2s voiced audio segment duration
        if voiced_duration_s < self.min_duration_s:
            return _reject("REJECTED_SEGMENT_TOO_SHORT")

        # Gate 3: Minimum >= 0.82 cosine similarity (blocks analyst Q&A / unknown speakers)
        if best_profile is None or best_sim < self.min_cosine_similarity:
            return _reject("REJECTED_VOICEPRINT_MISMATCH_ANALYST_OR_UNKNOWN")

        # Gate 4: Target keyword must actually be spoken in the verified segment
        if not matched_keywords:
            return _reject("REJECTED_NO_TARGET_KEYWORD_MENTION")

        combined_conf = round(min(0.99, best_sim * max(0.5, segment.confidence)), 4)
        event_key = (
            f"VOICEPRINT:{best_profile.company_ticker}:{best_profile.executive_id}:"
            f"{','.join(k.upper() for k in matched_keywords)}:{segment.start_s:.2f}"
        )
        signal = CatalystSignal(
            source="EARNINGS_AUDIO_VOICEPRINT",
            event_key=event_key,
            catalyst_type="EXECUTIVE_MENTION_VERIFIED",
            triggered=True,
            direction="YES",
            confidence=combined_conf,
            summary=(
                f"Verified {best_profile.role} {best_profile.name} ({best_profile.company_ticker}) "
                f"mentioned {list(matched_keywords)} (dur={dur_rounded:.2f}s, cosine={best_sim_rounded:.4f})."
            ),
            rejection_reason=None,
            metadata={
                "executive_id": best_profile.executive_id,
                "executive_name": best_profile.name,
                "executive_role": best_profile.role,
                "company_ticker": best_profile.company_ticker,
                "embedding_model": best_profile.embedding_model,
                "speaker_id": effective_speaker_id,
                "voiced_duration_s": dur_rounded,
                "cosine_similarity": best_sim_rounded,
                "matched_keywords": list(matched_keywords),
                "asr_confidence": segment.confidence,
                "asr_model": segment.model_name,
            },
        )
        return VoiceprintVerificationResult(
            verified=True,
            rejection_reason=None,
            matched_executive_id=best_profile.executive_id,
            matched_executive_name=best_profile.name,
            matched_executive_role=best_profile.role,
            speaker_id=effective_speaker_id,
            voiced_duration_s=dur_rounded,
            min_duration_s=self.min_duration_s,
            cosine_similarity=best_sim_rounded,
            min_cosine_similarity=self.min_cosine_similarity,
            matched_keywords=matched_keywords,
            is_final=segment.is_final,
            transcript=segment.transcript,
            catalyst_signal=signal,
            sniper_plan=None,
        )

    def evaluate_and_plan_sniper(
        self,
        payload_or_segment: Union[Mapping[str, Any], DeepgramTranscriptSegment],
        segment_embedding: Sequence[float],
        *,
        target_keywords: Sequence[str],
        kalshi_ticker: str,
        best_ask_cents: float,
        ask_depth: int = 250,
        max_notional_usd: float = 500.0,
        max_ioc_cap_cents: float = MAX_SNIPER_IOC_PRICE_CENTS,
        category: str = "CORPORATE",
        title: str = "",
        michigan_resident: bool = True,
        speaker_id: Optional[int] = None,
        segment_duration_override_s: Optional[float] = None,
    ) -> VoiceprintVerificationResult:
        """
        End-to-end offline evaluation:
          Deepgram Nova-3 JSON/segment -> ExecutiveVoiceprintGate ->
          `edge_finder.catalyst_sniper.build_kalshi_ioc_sniper_plan` (`IOC <= 60c`).
        """
        segment = (
            payload_or_segment
            if isinstance(payload_or_segment, DeepgramTranscriptSegment)
            else parse_deepgram_nova3_transcript(payload_or_segment)
        )
        verif = self.verify_segment(
            segment,
            segment_embedding,
            target_keywords=target_keywords,
            speaker_id=speaker_id,
            segment_duration_override_s=segment_duration_override_s,
        )
        assert verif.catalyst_signal is not None
        sniper_plan = build_kalshi_ioc_sniper_plan(
            verif.catalyst_signal,
            ticker=kalshi_ticker,
            best_ask_cents=best_ask_cents,
            ask_depth=ask_depth,
            max_notional_usd=max_notional_usd,
            max_ioc_cap_cents=max_ioc_cap_cents,
            category=category,
            title=title,
            michigan_resident=michigan_resident,
        )
        return VoiceprintVerificationResult(
            verified=verif.verified,
            rejection_reason=verif.rejection_reason,
            matched_executive_id=verif.matched_executive_id,
            matched_executive_name=verif.matched_executive_name,
            matched_executive_role=verif.matched_executive_role,
            speaker_id=verif.speaker_id,
            voiced_duration_s=verif.voiced_duration_s,
            min_duration_s=verif.min_duration_s,
            cosine_similarity=verif.cosine_similarity,
            min_cosine_similarity=verif.min_cosine_similarity,
            matched_keywords=verif.matched_keywords,
            is_final=verif.is_final,
            transcript=verif.transcript,
            catalyst_signal=verif.catalyst_signal,
            sniper_plan=sniper_plan,
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. TWILIO PSTN SIP -> DEEPGRAM NOVA-3 STREAM CONFIG (ZERO-SECRET REDACTION)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class TwilioDeepgramAudioStreamConfig:
    """
    Validated configuration for Twilio PSTN SIP Media Streams -> Deepgram Nova-3
    streaming ASR WebSocket.

    Security & Offline Guarantees:
      - Strictly enforces `wss://api.deepgram.com/...` with no embedded credentials
        or secret query parameters.
      - Enforces zero-secret redaction in `to_redacted_dict()` and `__repr__()`.
      - Stays cleanly offline/disabled (`enabled=False`, `mode='OFFLINE_DISABLED'`)
        whenever `DEEPGRAM_API_KEY` or `TWILIO_ACCOUNT_SID` are unset.
    """

    deepgram_wss_url: str = DEFAULT_DEEPGRAM_WSS_URL
    twilio_stream_wss_url: Optional[str] = None
    deepgram_model: str = "nova-3"
    encoding: str = "mulaw"
    sample_rate_hz: int = 8000
    diarize: bool = True
    smart_format: bool = True
    interim_results: bool = True
    endpointing_ms: int = 300
    _deepgram_api_key: Optional[str] = field(default=None, repr=False, compare=False)
    _twilio_account_sid: Optional[str] = field(default=None, repr=False, compare=False)
    _twilio_auth_token: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._validate_deepgram_wss_url(self.deepgram_wss_url)
        if self.twilio_stream_wss_url is not None:
            self._validate_twilio_wss_url(self.twilio_stream_wss_url)
        if not isinstance(self.deepgram_model, str) or not self.deepgram_model.strip():
            raise ValueError("deepgram_model must be a non-empty string.")
        enc = (self.encoding or "").strip().lower()
        if enc not in _ALLOWED_AUDIO_ENCODINGS:
            raise ValueError(
                f"encoding must be one of {_ALLOWED_AUDIO_ENCODINGS} (got {self.encoding!r})."
            )
        object.__setattr__(self, "encoding", enc)
        _require_int("sample_rate_hz", self.sample_rate_hz, min_val=8000, max_val=48000)
        _require_int("endpointing_ms", self.endpointing_ms, min_val=50, max_val=5000)

        # Normalize blank secrets to None
        for attr in ("_deepgram_api_key", "_twilio_account_sid", "_twilio_auth_token"):
            raw = getattr(self, attr)
            cleaned = raw.strip() if isinstance(raw, str) and raw.strip() else None
            object.__setattr__(self, attr, cleaned)

    @staticmethod
    def _validate_deepgram_wss_url(url: str) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("deepgram_wss_url must be a non-empty WSS URL.")
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() != "wss":
            raise ValueError(f"deepgram_wss_url must use 'wss://' scheme (got {parsed.scheme!r}).")
        host = (parsed.hostname or "").lower()
        if host not in _ALLOWED_DEEPGRAM_HOSTS:
            raise ValueError(
                f"deepgram_wss_url host must be one of {_ALLOWED_DEEPGRAM_HOSTS} (got {host!r})."
            )
        if parsed.username or parsed.password:
            raise ValueError("deepgram_wss_url must not contain embedded userinfo credentials.")
        if not parsed.path or not parsed.path.startswith("/"):
            raise ValueError("deepgram_wss_url must include a valid path (e.g. '/v1/listen').")
        for k, _ in parse_qsl(parsed.query, keep_blank_values=True):
            if k.strip().lower() in _FORBIDDEN_URL_QUERY_KEYS:
                raise ValueError(
                    f"deepgram_wss_url must not embed secret query parameter {k!r}."
                )

    @staticmethod
    def _validate_twilio_wss_url(url: str) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("twilio_stream_wss_url must be a non-empty WSS URL when provided.")
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() != "wss":
            raise ValueError(f"twilio_stream_wss_url must use 'wss://' scheme (got {parsed.scheme!r}).")
        if not parsed.hostname:
            raise ValueError("twilio_stream_wss_url must include a valid hostname.")
        if parsed.username or parsed.password:
            raise ValueError("twilio_stream_wss_url must not contain embedded credentials.")
        for k, _ in parse_qsl(parsed.query, keep_blank_values=True):
            if k.strip().lower() in _FORBIDDEN_URL_QUERY_KEYS:
                raise ValueError(
                    f"twilio_stream_wss_url must not embed secret query parameter {k!r}."
                )

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        *,
        deepgram_wss_url: str = DEFAULT_DEEPGRAM_WSS_URL,
        twilio_stream_wss_url: Optional[str] = None,
        deepgram_model: str = "nova-3",
        encoding: str = "mulaw",
        sample_rate_hz: int = 8000,
    ) -> "TwilioDeepgramAudioStreamConfig":
        """
        Builds config from environment variables (`DEEPGRAM_API_KEY`,
        `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`). Defaults cleanly to
        `OFFLINE_DISABLED` when required credentials are absent.
        """
        source = os.environ if env is None else env
        return cls(
            deepgram_wss_url=deepgram_wss_url,
            twilio_stream_wss_url=twilio_stream_wss_url,
            deepgram_model=deepgram_model,
            encoding=encoding,
            sample_rate_hz=sample_rate_hz,
            _deepgram_api_key=source.get("DEEPGRAM_API_KEY"),
            _twilio_account_sid=source.get("TWILIO_ACCOUNT_SID"),
            _twilio_auth_token=source.get("TWILIO_AUTH_TOKEN"),
        )

    @property
    def has_deepgram_api_key(self) -> bool:
        return self._deepgram_api_key is not None

    @property
    def has_twilio_account_sid(self) -> bool:
        return self._twilio_account_sid is not None

    @property
    def has_twilio_auth_token(self) -> bool:
        return self._twilio_auth_token is not None

    @property
    def enabled(self) -> bool:
        """Enabled only when both `DEEPGRAM_API_KEY` and `TWILIO_ACCOUNT_SID` are configured."""
        return self.has_deepgram_api_key and self.has_twilio_account_sid

    @property
    def mode(self) -> str:
        return "LIVE_READY" if self.enabled else "OFFLINE_DISABLED"

    def build_deepgram_wss_url(self) -> str:
        """Builds the sanitized Deepgram Nova-3 streaming WSS URL (zero secrets in URL)."""
        parsed = urlparse(self.deepgram_wss_url)
        existing = dict(parse_qsl(parsed.query, keep_blank_values=False))
        params = {
            **existing,
            "model": self.deepgram_model,
            "encoding": self.encoding,
            "sample_rate": str(self.sample_rate_hz),
            "diarize": "true" if self.diarize else "false",
            "smart_format": "true" if self.smart_format else "false",
            "interim_results": "true" if self.interim_results else "false",
            "endpointing": str(self.endpointing_ms),
        }
        return urlunparse(parsed._replace(query=urlencode(params)))

    def to_redacted_dict(self) -> Dict[str, Any]:
        """Returns a JSON-safe dictionary with all secrets strictly redacted."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "deepgram_wss_url": self.build_deepgram_wss_url(),
            "twilio_stream_wss_url": self.twilio_stream_wss_url,
            "deepgram_model": self.deepgram_model,
            "encoding": self.encoding,
            "sample_rate_hz": self.sample_rate_hz,
            "diarize": self.diarize,
            "smart_format": self.smart_format,
            "interim_results": self.interim_results,
            "endpointing_ms": self.endpointing_ms,
            "deepgram_api_key": _REDACTED_SENTINEL if self.has_deepgram_api_key else None,
            "twilio_account_sid": _REDACTED_SENTINEL if self.has_twilio_account_sid else None,
            "twilio_auth_token": _REDACTED_SENTINEL if self.has_twilio_auth_token else None,
        }


# ═══════════════════════════════════════════════════════════════════════════
# 5. DETERMINISTIC OFFLINE SNAPSHOT FOR CLI / API DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════


def build_default_audio_voiceprint_snapshot(max_notional_usd: float = 500.0) -> Dict[str, Any]:
    """
    Builds a deterministic JSON-safe offline snapshot of the `FT-03` Twilio PSTN SIP ->
    Deepgram Nova-3 -> Executive Voiceprint Verification Gate pipeline.
    """
    stream_cfg = TwilioDeepgramAudioStreamConfig.from_env(
        env={},
        deepgram_wss_url=DEFAULT_DEEPGRAM_WSS_URL,
        twilio_stream_wss_url="wss://streams.example.com/twilio-earnings-sip",
    )

    ceo_embedding = (0.62, -0.31, 0.44, 0.28, -0.19, 0.35, 0.22, -0.18)
    ceo_live_embedding = (0.61, -0.30, 0.45, 0.27, -0.18, 0.36, 0.21, -0.19)
    analyst_embedding = (-0.40, 0.55, -0.12, 0.48, 0.33, -0.27, 0.19, 0.28)

    ceo_profile = EnrolledExecutiveProfile(
        executive_id="CEO_ACME_01",
        name="Elena Vance",
        role="CEO",
        company_ticker="ACME",
        embedding=ceo_embedding,
        embedding_model="wespeaker-resnet34",
    )
    gate = ExecutiveVoiceprintGate([ceo_profile])

    ceo_payload = {
        "type": "Results",
        "is_final": True,
        "speech_final": True,
        "metadata": {
            "request_id": "dg-nova3-ceo-001",
            "model_info": {"name": "nova-3"},
        },
        "channel": {
            "alternatives": [
                {
                    "transcript": "We expect tariff headwinds to moderate in the second half.",
                    "confidence": 0.97,
                    "words": [
                        {"word": "we", "start": 10.00, "end": 10.18, "confidence": 0.98, "speaker": 0},
                        {"word": "expect", "start": 10.18, "end": 10.48, "confidence": 0.97, "speaker": 0},
                        {"word": "tariff", "start": 10.48, "end": 10.86, "confidence": 0.99, "speaker": 0},
                        {"word": "headwinds", "start": 10.86, "end": 11.24, "confidence": 0.96, "speaker": 0},
                        {"word": "to", "start": 11.24, "end": 11.36, "confidence": 0.97, "speaker": 0},
                        {"word": "moderate", "start": 11.36, "end": 11.72, "confidence": 0.97, "speaker": 0},
                    ],
                }
            ]
        },
    }

    analyst_payload = {
        "type": "Results",
        "is_final": True,
        "speech_final": True,
        "metadata": {
            "request_id": "dg-nova3-analyst-002",
            "model_info": {"name": "nova-3"},
        },
        "channel": {
            "alternatives": [
                {
                    "transcript": "Could you clarify whether tariff costs impact Q4 gross margins?",
                    "confidence": 0.95,
                    "words": [
                        {"word": "could", "start": 42.00, "end": 42.22, "confidence": 0.96, "speaker": 3},
                        {"word": "you", "start": 42.22, "end": 42.38, "confidence": 0.96, "speaker": 3},
                        {"word": "clarify", "start": 42.38, "end": 42.78, "confidence": 0.95, "speaker": 3},
                        {"word": "whether", "start": 42.78, "end": 43.06, "confidence": 0.95, "speaker": 3},
                        {"word": "tariff", "start": 43.06, "end": 43.46, "confidence": 0.97, "speaker": 3},
                        {"word": "costs", "start": 43.46, "end": 43.78, "confidence": 0.94, "speaker": 3},
                    ],
                }
            ]
        },
    }

    short_clip_payload = {
        "type": "Results",
        "is_final": True,
        "speech_final": True,
        "metadata": {
            "request_id": "dg-nova3-short-003",
            "model_info": {"name": "nova-3"},
        },
        "channel": {
            "alternatives": [
                {
                    "transcript": "Yes, tariff impact.",
                    "confidence": 0.96,
                    "words": [
                        {"word": "yes", "start": 60.00, "end": 60.20, "confidence": 0.97, "speaker": 0},
                        {"word": "tariff", "start": 60.20, "end": 60.58, "confidence": 0.96, "speaker": 0},
                        {"word": "impact", "start": 60.58, "end": 60.88, "confidence": 0.95, "speaker": 0},
                    ],
                }
            ]
        },
    }

    verified_ceo = gate.evaluate_and_plan_sniper(
        ceo_payload,
        ceo_live_embedding,
        target_keywords=["tariff"],
        kalshi_ticker="KXEARNINGS-ACME-TARIFF-26Q4",
        best_ask_cents=52.0,
        ask_depth=400,
        max_notional_usd=max_notional_usd,
        category="CORPORATE",
        michigan_resident=True,
    )
    blocked_analyst = gate.evaluate_and_plan_sniper(
        analyst_payload,
        analyst_embedding,
        target_keywords=["tariff"],
        kalshi_ticker="KXEARNINGS-ACME-TARIFF-26Q4",
        best_ask_cents=52.0,
        ask_depth=400,
        max_notional_usd=max_notional_usd,
        category="CORPORATE",
        michigan_resident=True,
    )
    blocked_short_clip = gate.evaluate_and_plan_sniper(
        short_clip_payload,
        ceo_live_embedding,
        target_keywords=["tariff"],
        kalshi_ticker="KXEARNINGS-ACME-TARIFF-26Q4",
        best_ask_cents=52.0,
        ask_depth=400,
        max_notional_usd=max_notional_usd,
        category="CORPORATE",
        michigan_resident=True,
    )
    blocked_mi_sports = gate.evaluate_and_plan_sniper(
        ceo_payload,
        ceo_live_embedding,
        target_keywords=["tariff"],
        kalshi_ticker="KXNBA-DET-BOS-26DEC07",
        best_ask_cents=48.0,
        ask_depth=300,
        max_notional_usd=max_notional_usd,
        category="SPORTS",
        michigan_resident=True,
    )
    blocked_over_60c = gate.evaluate_and_plan_sniper(
        ceo_payload,
        ceo_live_embedding,
        target_keywords=["tariff"],
        kalshi_ticker="KXEARNINGS-ACME-TARIFF-26Q4",
        best_ask_cents=65.0,
        ask_depth=300,
        max_notional_usd=max_notional_usd,
        category="CORPORATE",
        michigan_resident=True,
    )

    return {
        "module": "FT-03_EARNINGS_AUDIO_VOICEPRINT",
        "min_voiceprint_duration_seconds": MIN_VOICEPRINT_DURATION_SECONDS,
        "min_voiceprint_cosine_similarity": MIN_VOICEPRINT_COSINE_SIMILARITY,
        "max_ioc_cap_cents": MAX_SNIPER_IOC_PRICE_CENTS,
        "stream_config": stream_cfg.to_redacted_dict(),
        "enrolled_executives": [
            {
                "executive_id": ceo_profile.executive_id,
                "name": ceo_profile.name,
                "role": ceo_profile.role,
                "company_ticker": ceo_profile.company_ticker,
                "embedding_model": ceo_profile.embedding_model,
                "embedding_dim": len(ceo_profile.embedding),
            }
        ],
        "evaluations": {
            "verified_ceo_mention": asdict(verified_ceo),
            "blocked_analyst_qa_mention": asdict(blocked_analyst),
            "blocked_short_audio_segment": asdict(blocked_short_clip),
            "blocked_mi_sports_injunction": asdict(blocked_mi_sports),
            "blocked_over_60c_cap": asdict(blocked_over_60c),
        },
    }
