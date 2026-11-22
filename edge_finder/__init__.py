# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // CORE MICROSTRUCTURE PACKAGE               ·░▒▓ ║
# ║ ──── Unified Live & Historical L2 Arbitrage Research Architecture   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
`edge_finder` — Core market-microstructure & quantitative alpha package for MFAMS Project H.

Architectural Overview (10-Layer Dataflow):
-------------------------------------------
1. Epistemic-Microstructure Meta-Allocator (`meta_allocator.py`):
   Mathematically selects optimal `(Category, Strategy)` subsets and dollar clip
   sizes `u_s^*(W)` as a function of bankroll `W`, reaction latency `l_team`,
   engineering budget `H_team`, L2 Kyle slippage `lambda_s`, and collateral
   lockup velocity `365 / T_lock`.

2. Position Pathologies & Big-Mover Dynamics (`position_dynamics.py`):
   Dual-Space Binary Greeks (Dalen logit-JD + spot digital Gamma/Vanna),
   Big-Mover Jump Classifier (Glosten-Harris + Sybil-cleaned Whale `SCI` +
   Salience x Illiquidity underreaction), Layer-3 `Above K` Monotonicity
   Scanner, 60-second BRTI/Chainlink TWAP Partial-Sum Lock-In, `95c-99c` Bond
   Carry Pre-Dispute Recycle Optimizer, and `1c-10c` Tail Convexity Resale.

3. Deterministic Instrument Master (`pair_matcher.py`)
4. Wire Normalization (`models.py`, `live_ingestor.py`, `hist_backfill.py`)
5. Authoritative L2 Order Book State (`orderbook.py`)
6. Unified Event Spine (`bus.py`)
7. Dual Laptop Persistence (`storage.py`, `schema.sql`)
8. Pluggable Strategies & Local UI Bridge (`strategies.py`, `server.py`)
9. Institutional Alpha & Cross-Asset Pricing (`alpha_models.py`)
10. Uncrowded Niche Exploitation Engines (`niche_exploits.py`)
"""

from .alpha_models import (
    BinaryMakerQuote,
    CrossAssetBasisEngine,
    ForecastAndKellyEngine,
    LogitAvellanedaStoikovMaker,
    OnChainSmartMoneyScorer,
)
from .bus import UnifiedEventBus
from .meta_allocator import (
    CALIBRATED_2026_STRATEGIES,
    EpistemicMicrostructureAllocator,
    PortfolioAllocationResult,
    StrategyEvaluation,
    StrategySpec,
    TeamConstraints,
)
from .models import (
    ArbitrageQuote,
    BookSide,
    ExecMode,
    FeeEngine,
    L2DeltaEvent,
    L2SnapshotEvent,
    MatchedPair,
    OrderSide,
    PaperTradeRecord,
    TradePrintEvent,
    Venue,
)
from .niche_exploits import (
    AsosRunningMaxWeatherEngine,
    CounterBracketOpportunity,
    DiurnalHawkesCounterPricer,
    EarlySeasonNcaabPortalEngine,
    EarningsMentionHazardEngine,
    RottenTomatoesNowcaster,
)
from .orderbook import CrossVenueBookPair, L2OrderBook, SequenceGapError
from .pair_matcher import CanonicalTeamRegistry, MatchDiagnostics, PairMatcher
from .position_dynamics import (
    BeliefLogitGreeks,
    BigMoverClassification,
    BigMoverJumpClassifier,
    BondCarryAssessment,
    BondCarryWipeoutAnalyzer,
    DualSpaceBinaryGreeks,
    JumpWindowObservation,
    LadderLagMonotonicityScanner,
    LongshotArchetypeEvaluation,
    MonotonicityViolationSignal,
    SpotDigitalGreeks,
    TailConvexityResaleOptimizer,
    ThresholdStrikeQuote,
    TwapLockInSignal,
    TwapPartialSumLockInEngine,
)
from .storage import LedgerStore, ParquetReplayReader, ParquetTickRecorder

__all__ = [
    "ArbitrageQuote",
    "AsosRunningMaxWeatherEngine",
    "BeliefLogitGreeks",
    "BigMoverClassification",
    "BigMoverJumpClassifier",
    "BinaryMakerQuote",
    "BondCarryAssessment",
    "BondCarryWipeoutAnalyzer",
    "BookSide",
    "CALIBRATED_2026_STRATEGIES",
    "CanonicalTeamRegistry",
    "CounterBracketOpportunity",
    "CrossAssetBasisEngine",
    "CrossVenueBookPair",
    "DiurnalHawkesCounterPricer",
    "DualSpaceBinaryGreeks",
    "EarlySeasonNcaabPortalEngine",
    "EarningsMentionHazardEngine",
    "EpistemicMicrostructureAllocator",
    "ExecMode",
    "FeeEngine",
    "ForecastAndKellyEngine",
    "JumpWindowObservation",
    "L2DeltaEvent",
    "L2OrderBook",
    "L2SnapshotEvent",
    "LadderLagMonotonicityScanner",
    "LedgerStore",
    "LogitAvellanedaStoikovMaker",
    "LongshotArchetypeEvaluation",
    "MatchDiagnostics",
    "MatchedPair",
    "MonotonicityViolationSignal",
    "OnChainSmartMoneyScorer",
    "OrderSide",
    "PairMatcher",
    "PaperTradeRecord",
    "ParquetReplayReader",
    "ParquetTickRecorder",
    "PortfolioAllocationResult",
    "RottenTomatoesNowcaster",
    "SequenceGapError",
    "SpotDigitalGreeks",
    "StrategyEvaluation",
    "StrategySpec",
    "TailConvexityResaleOptimizer",
    "TeamConstraints",
    "ThresholdStrikeQuote",
    "TradePrintEvent",
    "TwapLockInSignal",
    "TwapPartialSumLockInEngine",
    "UnifiedEventBus",
    "Venue",
]
