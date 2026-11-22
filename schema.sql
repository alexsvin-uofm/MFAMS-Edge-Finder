-- ╔══════════════════════════════════════════════════════════════════════════╗
-- ║ ▓▒░· MFAMS EDGE FINDER // RELATIONAL LEDGER & PAIR REGISTRY SCHEMA ·░▒▓ ║
-- ║ ──── SQLite 3 (WAL Mode) · Idempotent Paper Execution & Audit Log  ──── ║
-- ╚══════════════════════════════════════════════════════════════════════════╝
--
-- ARCHITECTURAL ROLE IN THE STORAGE SPLIT:
--   We intentionally split local laptop persistence across two specialized engines:
--     1. High-frequency Level-2 order book ticks (hundreds of deltas/sec across
--        30+ NCAA basketball games) go to append-only Zstd Parquet files
--        (`edge_finder/storage.py`), avoiding SQLite write-lock contention.
--     2. Low-frequency relational state — matched contract metadata, ex-ante
--        probability forecasts, and our paper-trading execution ledger — lives
--        here in SQLite 3 with Write-Ahead Logging (`WAL`) enabled.
--
-- CONCURRENCY & DURABILITY GUARANTEES:
--   * `journal_mode = WAL` allows the FastAPI UI server (`server.py`) to read
--     live trades and positions concurrently without blocking the `asyncio`
--     strategy runner when a new paper fill is committed.
--   * `synchronous = NORMAL` pairs safely with WAL on modern SSDs, cutting fsync
--     overhead by ~10x while preserving crash consistency.
--   * `foreign_keys = ON` guarantees no orphan forecast or paper trade can ever
--     reference an unregistered `pair_id`.

PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- ────────────────────────────────────────────────────────────────────────────
-- TABLE 1: matched_pairs
-- Canonical cross-venue registry linking a Kalshi market ticker to its exact
-- Polymarket condition & YES/NO ERC-1155 outcome token IDs.
--
-- CRITICAL BASIS-RISK GUARD (`rule_verified`):
--   Even identically titled events can settle differently (e.g., overtime
--   inclusion in CBB, postponed-game void windows, or Kalshi's Aug 2026 switch
--   to The Weather Company vs. airport ASOS stations ORD/MDW). Strategies must
--   refuse to auto-trade any pair until `rule_verified = 1`.
-- ────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS matched_pairs (
    pair_id             TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    category            TEXT NOT NULL CHECK (category IN ('NCAAB', 'WEATHER', 'MACRO', 'OTHER')),
    kalshi_ticker       TEXT NOT NULL,
    poly_condition_id   TEXT NOT NULL,
    poly_yes_token_id   TEXT NOT NULL,
    poly_no_token_id    TEXT NOT NULL,
    poly_fee_rate       REAL NOT NULL DEFAULT 0.03,   -- e.g. 0.03 Sports, 0.05 Weather, 0.00 Geopolitics
    kalshi_multiplier   REAL NOT NULL DEFAULT 1.0,    -- Standard series = 1.0; reduced-fee series < 1.0
    rule_verified       INTEGER NOT NULL DEFAULT 0 CHECK (rule_verified IN (0, 1)),
    settlement_notes    TEXT NOT NULL DEFAULT '',     -- Human or pre-game LLM rule-parity audit summary
    created_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- ────────────────────────────────────────────────────────────────────────────
-- TABLE 2: forecasts
-- Ex-ante model probability log (Elo ratings, Open-Meteo ensemble quantiles).
--
-- WHY EX-ANTE TIMESTAMPS MATTER:
--   Every probability `prob_yes` is committed with `logged_ts_ms` BEFORE event
--   resolution. Once settled (`outcome_yes` in {0, 1}), `score_forecasts()`
--   computes the strictly proper Brier score `(prob_yes - outcome_yes)^2`
--   (Gneiting & Raftery, 2007), preventing hindsight leakage.
-- ────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pair_id             TEXT NOT NULL REFERENCES matched_pairs(pair_id),
    model_name          TEXT NOT NULL,
    prob_yes            REAL NOT NULL CHECK (prob_yes >= 0.0 AND prob_yes <= 1.0),
    logged_ts_ms        INTEGER NOT NULL,
    outcome_yes         INTEGER CHECK (outcome_yes IN (0, 1)),
    brier_score         REAL
);

-- ────────────────────────────────────────────────────────────────────────────
-- TABLE 3: paper_trades
-- Append-only, idempotent execution ledger for all paper strategies.
--
-- EXACTLY-ONCE EXECUTION INVARIANT (`idempotency_key UNIQUE`):
--   In streaming order-book systems, a single lead-lag dislocation often spans
--   10-50 consecutive WebSocket delta frames over several seconds, and Parquet
--   replays may be re-run across overlapping windows. By hashing
--   `(strategy_id, pair_id, exec_mode, leg1_venue, leg1_side, time_bucket_ns)`
--   into `idempotency_key` and enforcing `UNIQUE` at the SQLite storage layer
--   (`INSERT OR IGNORE`), duplicate bursts can NEVER double-spend bankroll.
-- ────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id            TEXT PRIMARY KEY,
    idempotency_key     TEXT NOT NULL UNIQUE,
    strategy_id         TEXT NOT NULL,
    pair_id             TEXT NOT NULL REFERENCES matched_pairs(pair_id),
    exec_mode           TEXT NOT NULL CHECK (exec_mode IN ('TWO_LEG_LOCK', 'SINGLE_LEG_SNIPE')),
    contracts           INTEGER NOT NULL CHECK (contracts > 0),
    leg1_venue          TEXT NOT NULL,
    leg1_side           TEXT NOT NULL CHECK (leg1_side IN ('YES', 'NO')),
    leg1_vwap_cents     REAL NOT NULL,
    leg1_fee_usd        REAL NOT NULL,
    leg2_venue          TEXT,
    leg2_side           TEXT CHECK (leg2_side IN ('YES', 'NO') OR leg2_side IS NULL),
    leg2_vwap_cents     REAL,
    leg2_fee_usd        REAL NOT NULL DEFAULT 0.0,
    gross_gap_cents     REAL NOT NULL,
    net_edge_cents      REAL NOT NULL,
    total_outlay_usd    REAL NOT NULL,
    locked_profit_usd   REAL,                         -- Non-null on TWO_LEG_LOCK ($1.00 payout locked)
    signal_recv_ns      INTEGER NOT NULL,             -- Monotonic nanosecond clock at trigger instant
    rationale           TEXT NOT NULL DEFAULT '',     -- Human-readable microstructure trigger audit
    created_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Composite index accelerating per-pair trade lookups and reverse-chronological UI feeds
CREATE INDEX IF NOT EXISTS idx_paper_trades_pair_ts
    ON paper_trades(pair_id, signal_recv_ns DESC);
