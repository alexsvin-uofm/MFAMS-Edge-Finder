# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // LAPTOP STORAGE (ZSTD PARQUET + SQLITE)    ·░▒▓ ║
# ║ ──── Columnar L2 Tick Archive · Idempotent WAL Paper Trade Ledger   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Hybrid local laptop storage layer: Zstd Apache Parquet + SQLite 3 (WAL mode).

Why Laptop Storage Is Split Into Two Engines:
---------------------------------------------
1. `ParquetTickRecorder` & `ParquetReplayReader` (Columnar Time-Series):
   Order-book deltas arrive at hundreds of messages per second with highly
   repetitive columns (`pair_id`, `venue`, `side`, integer-like `price_cents`).
   Columnar run-length + dictionary encoding inside Apache Parquet compressed
   with Zstandard (`compression="zstd"`) shrinks a full 4-hour NCAA basketball
   slate (~500k L2 events) down to ~15-40 MB on disk — small enough to commit
   sample slates or drop them straight into the `MFAMS - team H` Google Drive
   folder so every teammate runs bit-identical backtests via DuckDB or PyArrow.

2. `LedgerStore` (Transactional Relational SQLite 3 WAL):
   Paper trades, matched-pair metadata, and ex-ante Brier forecasts require
   ACID uniqueness constraints (`UNIQUE(idempotency_key)`) and instant random
   reads from the UI server, which SQLite 3 in WAL mode handles effortlessly.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sqlite3
from typing import Dict, Iterator, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from .bus import MarketEvent
from .models import (
    BookSide,
    L2DeltaEvent,
    L2SnapshotEvent,
    MatchedPair,
    OrderSide,
    PaperTradeRecord,
    TradePrintEvent,
    Venue,
)


# Unified flat Arrow schema capable of storing SNAPSHOT, DELTA, and TRADE rows
# in a single chronologically ordered columnar stream without loss of fidelity.
TICK_ARROW_SCHEMA = pa.schema(
    [
        ("recv_ns", pa.int64()),            # Primary monotonic sort key for deterministic replay
        ("exchange_ts_ms", pa.int64()),     # Venue server epoch timestamp in milliseconds
        ("pair_id", pa.string()),           # Canonical matched pair ID
        ("venue", pa.string()),             # 'KALSHI', 'POLY_GLOBAL', or 'POLY_US'
        ("event_type", pa.string()),        # 'SNAPSHOT', 'DELTA', or 'TRADE'
        ("side", pa.string()),              # 'BID'/'ASK' for deltas; 'YES'/'NO' for trades
        ("price_cents", pa.float64()),      # Unified YES price scale (1..99 cents)
        ("size", pa.float64()),             # Resting size / delta contracts / trade print size
        ("is_absolute_size", pa.bool_()),   # True = replace level qty; False = add signed delta
        ("seq", pa.int64()),                # Exchange sequence ID (-1 when venue omits seq)
        ("snapshot_json", pa.string()),     # Full ladder JSON for SNAPSHOT, trade_id for TRADE
    ]
)


class ParquetTickRecorder:
    """
    Batches incoming `MarketEvent` objects in memory and flushes immutable,
    Hive-partitioned (`date=YYYY-MM-DD/part-XXXXX.parquet`) Zstd Parquet files.
    """

    def __init__(self, root_dir: Path, flush_every: int = 2000) -> None:
        self.root_dir = Path(root_dir)
        self.flush_every = flush_every
        self._buf: List[Dict[str, object]] = []
        self._part_counter: int = 0

    def record(self, event: MarketEvent) -> None:
        """Appends one normalized market event to the RAM buffer, auto-flushing at `flush_every`."""
        if isinstance(event, L2SnapshotEvent):
            payload = json.dumps({"yes_bids": event.yes_bids, "yes_asks": event.yes_asks})
            self._buf.append(
                {
                    "recv_ns": event.recv_ns,
                    "exchange_ts_ms": event.exchange_ts_ms,
                    "pair_id": event.pair_id,
                    "venue": event.venue.value,
                    "event_type": "SNAPSHOT",
                    "side": "",
                    "price_cents": 0.0,
                    "size": 0.0,
                    "is_absolute_size": True,
                    "seq": event.seq if event.seq is not None else -1,
                    "snapshot_json": payload,
                }
            )
        elif isinstance(event, L2DeltaEvent):
            self._buf.append(
                {
                    "recv_ns": event.recv_ns,
                    "exchange_ts_ms": event.exchange_ts_ms,
                    "pair_id": event.pair_id,
                    "venue": event.venue.value,
                    "event_type": "DELTA",
                    "side": event.side.value,
                    "price_cents": float(event.price_cents),
                    "size": float(event.new_size),
                    "is_absolute_size": bool(event.is_absolute_size),
                    "seq": event.seq if event.seq is not None else -1,
                    "snapshot_json": "",
                }
            )
        elif isinstance(event, TradePrintEvent):
            self._buf.append(
                {
                    "recv_ns": event.recv_ns,
                    "exchange_ts_ms": event.exchange_ts_ms,
                    "pair_id": event.pair_id,
                    "venue": event.venue.value,
                    "event_type": "TRADE",
                    "side": event.side.value,
                    "price_cents": float(event.price_cents),
                    "size": float(event.size),
                    "is_absolute_size": True,
                    "seq": -1,
                    "snapshot_json": event.trade_id,
                }
            )

        if len(self._buf) >= self.flush_every:
            self.flush()

    def flush(self) -> Optional[Path]:
        """Writes buffered ticks to a new Zstd-compressed Parquet part file and clears RAM."""
        if not self._buf:
            return None
        first_ms = int(self._buf[0]["exchange_ts_ms"])
        day_str = dt.datetime.fromtimestamp(first_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        out_dir = self.root_dir / f"date={day_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._part_counter += 1
        out_file = out_dir / f"part-{self._part_counter:05d}.parquet"

        table = pa.Table.from_pylist(self._buf, schema=TICK_ARROW_SCHEMA)
        pq.write_table(table, out_file, compression="zstd")
        self._buf.clear()
        return out_file


class ParquetReplayReader:
    """
    Reconstructs the exact historical event stream from partitioned Parquet files,
    globally merged and sorted by `recv_ns` so cross-venue arrival order is preserved.
    """

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)

    def iter_events(self, pair_ids: Optional[List[str]] = None) -> Iterator[MarketEvent]:
        """Yields typed `MarketEvent` instances in strict monotonic arrival order."""
        files = sorted(self.root_dir.glob("**/part-*.parquet"))
        all_rows: List[Dict[str, object]] = []
        allowed = set(pair_ids) if pair_ids else None

        for f in files:
            tbl = pq.read_table(f)
            for row in tbl.to_pylist():
                if allowed and row["pair_id"] not in allowed:
                    continue
                all_rows.append(row)

        # Sort globally across parts by monotonic `recv_ns` so Kalshi and Polymarket
        # ticks interleave in the exact nanosecond sequence they hit the network card.
        all_rows.sort(key=lambda r: int(r["recv_ns"]))

        for r in all_rows:
            etype = r["event_type"]
            venue = Venue(str(r["venue"]))
            seq = int(r["seq"]) if int(r["seq"]) >= 0 else None

            if etype == "SNAPSHOT":
                raw = json.loads(str(r["snapshot_json"]))
                yield L2SnapshotEvent(
                    pair_id=str(r["pair_id"]),
                    venue=venue,
                    yes_bids=tuple((float(p), float(s)) for p, s in raw["yes_bids"]),
                    yes_asks=tuple((float(p), float(s)) for p, s in raw["yes_asks"]),
                    exchange_ts_ms=int(r["exchange_ts_ms"]),
                    recv_ns=int(r["recv_ns"]),
                    seq=seq,
                )
            elif etype == "DELTA":
                yield L2DeltaEvent(
                    pair_id=str(r["pair_id"]),
                    venue=venue,
                    side=BookSide(str(r["side"])),
                    price_cents=float(r["price_cents"]),
                    new_size=float(r["size"]),
                    is_absolute_size=bool(r["is_absolute_size"]),
                    exchange_ts_ms=int(r["exchange_ts_ms"]),
                    recv_ns=int(r["recv_ns"]),
                    seq=seq,
                )
            elif etype == "TRADE":
                yield TradePrintEvent(
                    pair_id=str(r["pair_id"]),
                    venue=venue,
                    side=OrderSide(str(r["side"])),
                    price_cents=float(r["price_cents"]),
                    size=float(r["size"]),
                    exchange_ts_ms=int(r["exchange_ts_ms"]),
                    recv_ns=int(r["recv_ns"]),
                    trade_id=str(r["snapshot_json"]),
                )


class LedgerStore:
    """
    SQLite 3 WAL relational store managing:
      1. `matched_pairs` registry & human/LLM rule-parity verification status
      2. `paper_trades` with database-enforced `UNIQUE(idempotency_key)` deduplication
      3. `forecasts` with ex-post strictly proper Brier scoring `(prob_yes - outcome)^2`
    """

    def __init__(self, db_path: Path, schema_sql_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if schema_sql_path is None:
            schema_sql_path = Path(__file__).resolve().parent.parent / "schema.sql"
        self._conn.executescript(schema_sql_path.read_text(encoding="utf-8"))
        self._conn.commit()

    def upsert_pair(self, pair: MatchedPair) -> None:
        """Inserts or updates a canonical cross-venue pair in `matched_pairs`."""
        self._conn.execute(
            """
            INSERT INTO matched_pairs (
                pair_id, title, category, kalshi_ticker, poly_condition_id,
                poly_yes_token_id, poly_no_token_id, poly_fee_rate,
                kalshi_multiplier, rule_verified, settlement_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pair_id) DO UPDATE SET
                title = excluded.title,
                poly_fee_rate = excluded.poly_fee_rate,
                rule_verified = excluded.rule_verified,
                settlement_notes = excluded.settlement_notes
            """,
            (
                pair.pair_id,
                pair.title,
                pair.category,
                pair.kalshi_ticker,
                pair.poly_condition_id,
                pair.poly_yes_token_id,
                pair.poly_no_token_id,
                pair.poly_fee_rate,
                pair.kalshi_multiplier,
                1 if pair.rule_verified else 0,
                pair.settlement_notes,
            ),
        )
        self._conn.commit()

    def list_pairs(self, only_verified: bool = False) -> List[Dict[str, object]]:
        """Returns matched pairs persisted in SQLite `matched_pairs` (optionally filtered to `rule_verified=1`)."""
        if only_verified:
            rows = self._conn.execute(
                "SELECT * FROM matched_pairs WHERE rule_verified = 1 ORDER BY pair_id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM matched_pairs ORDER BY pair_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def record_trade_idempotent(self, trade: PaperTradeRecord) -> bool:
        """
        Atomically logs a paper trade if and only if `idempotency_key` has never been seen.
        Returns `True` when newly inserted, or `False` when safely suppressed as a duplicate.
        """
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO paper_trades (
                trade_id, idempotency_key, strategy_id, pair_id, exec_mode,
                contracts, leg1_venue, leg1_side, leg1_vwap_cents, leg1_fee_usd,
                leg2_venue, leg2_side, leg2_vwap_cents, leg2_fee_usd,
                gross_gap_cents, net_edge_cents, total_outlay_usd,
                locked_profit_usd, signal_recv_ns, rationale
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.idempotency_key,
                trade.strategy_id,
                trade.pair_id,
                trade.exec_mode.value,
                trade.contracts,
                trade.leg1_venue.value,
                trade.leg1_side.value,
                trade.leg1_vwap_cents,
                trade.leg1_fee_usd,
                trade.leg2_venue.value if trade.leg2_venue else None,
                trade.leg2_side.value if trade.leg2_side else None,
                trade.leg2_vwap_cents,
                trade.leg2_fee_usd,
                trade.gross_gap_cents,
                trade.net_edge_cents,
                trade.total_outlay_usd,
                trade.locked_profit_usd,
                trade.signal_recv_ns,
                trade.rationale,
            ),
        )
        self._conn.commit()
        return cur.rowcount == 1

    def list_trades(self, strategy_id: Optional[str] = None) -> List[Dict[str, object]]:
        """Fetches recorded paper trades in reverse chronological order for analytics or UI."""
        if strategy_id:
            rows = self._conn.execute(
                "SELECT * FROM paper_trades WHERE strategy_id = ? ORDER BY signal_recv_ns DESC",
                (strategy_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM paper_trades ORDER BY signal_recv_ns DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def log_forecast(self, pair_id: str, model_name: str, prob_yes: float, logged_ts_ms: int) -> int:
        """Commits an ex-ante probability estimate prior to event resolution."""
        cur = self._conn.execute(
            "INSERT INTO forecasts (pair_id, model_name, prob_yes, logged_ts_ms) VALUES (?, ?, ?, ?)",
            (pair_id, model_name, prob_yes, logged_ts_ms),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def score_forecasts(self, pair_id: str, outcome_yes: int) -> float:
        """Evaluates all stored forecasts for `pair_id` via Brier score `(p - outcome)^2`."""
        rows = self._conn.execute(
            "SELECT forecast_id, prob_yes FROM forecasts WHERE pair_id = ?",
            (pair_id,),
        ).fetchall()
        if not rows:
            return 0.0
        total = 0.0
        for r in rows:
            brier = (float(r["prob_yes"]) - float(outcome_yes)) ** 2
            total += brier
            self._conn.execute(
                "UPDATE forecasts SET outcome_yes = ?, brier_score = ? WHERE forecast_id = ?",
                (outcome_yes, brier, r["forecast_id"]),
            )
        self._conn.commit()
        return total / len(rows)

    def close(self) -> None:
        self._conn.close()
