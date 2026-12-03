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

import contextlib
import datetime as dt
import heapq
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from .bus import MarketEvent, UnifiedEventBus
from .fastcore_bridge import fast_platt_pava_calibrate_and_murphy
from .models import (
    BookSide,
    EquitySnapshot,
    FeeEngine,
    FidelityTier,
    FillRecord,
    L2DeltaEvent,
    L2SnapshotEvent,
    LiquidityRole,
    MatchedPair,
    OrderAction,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    PaperTradeRecord,
    PositionRecord,
    ResolutionEvent,
    TelemetryEvent,
    TimeInForce,
    TradePrintEvent,
    Venue,
)


# Unified flat Arrow schema capable of storing SNAPSHOT, DELTA, TRADE, TELEMETRY,
# and RESOLUTION rows in a single chronologically ordered columnar stream.
TICK_ARROW_SCHEMA = pa.schema(
    [
        ("recv_ns", pa.int64()),            # Primary monotonic sort key for deterministic replay
        ("exchange_ts_ms", pa.int64()),     # Venue server / oracle publication epoch timestamp in ms
        ("pair_id", pa.string()),           # Canonical matched pair / market / slate ID
        ("venue", pa.string()),             # 'KALSHI', 'POLY_GLOBAL', or 'POLY_US'
        ("event_type", pa.string()),        # 'SNAPSHOT', 'DELTA', 'TRADE', 'TELEMETRY', or 'RESOLUTION'
        ("side", pa.string()),              # 'BID'/'ASK' for deltas; 'YES'/'NO' for trades; source for TELEMETRY
        ("price_cents", pa.float64()),      # Unified YES price scale (1..99 cents)
        ("size", pa.float64()),             # Resting size / delta contracts / trade print size
        ("is_absolute_size", pa.bool_()),   # True = replace level qty; False = add signed delta
        ("seq", pa.int64()),                # Exchange sequence ID (-1 when venue omits seq)
        ("snapshot_json", pa.string()),     # Full ladder JSON, trade_id, telemetry payload, or resolution metadata
        ("fidelity", pa.string()),          # 'L2_TICK', 'L1_QUOTE', or 'BAR_1M_SYNTH'
    ]
)


class SymlinkEscapeError(PermissionError, ValueError):
    """Raised when a Parquet archive path traverses a symbolic link or escapes `root_dir`."""


def _assert_no_symlink_escape(path: Path, root: Path) -> None:
    """
    Verifies that neither `root` nor `path` nor any parent between `root` and `path`
    is a symlink/junction, and that `path.resolve()` stays strictly inside `root.resolve()`.
    """
    root_obj = Path(root)
    path_obj = Path(path)
    if root_obj.is_symlink() or path_obj.is_symlink():
        raise SymlinkEscapeError(f"Symlink rejected in Parquet storage tree: {path_obj}")
    root_abs = Path(os.path.abspath(str(root_obj)))
    path_abs = Path(os.path.abspath(str(path_obj)))
    if not path_abs.is_relative_to(root_abs):
        raise SymlinkEscapeError(
            f"Parquet path escapes root directory ({path_abs} not in {root_abs})"
        )
    cur = path_abs
    while True:
        is_junc = bool(getattr(cur, "is_junction", lambda: False)())
        if cur.is_symlink() or is_junc:
            raise SymlinkEscapeError(f"Symlink/junction rejected in Parquet storage tree: {cur}")
        if cur == root_abs or cur.parent == cur:
            break
        cur = cur.parent
    resolved_root = root_abs.resolve()
    resolved_path = path_abs.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise SymlinkEscapeError(
            f"Resolved Parquet path escapes root directory ({resolved_path} not in {resolved_root})"
        )


class ParquetTickRecorder:
    """
    Batches incoming `MarketEvent` objects in memory and flushes immutable,
    Hive-partitioned (`date=YYYY-MM-DD/part-XXXXX.parquet`) Zstd Parquet files.
    """

    def __init__(
        self,
        root_dir: Path,
        flush_every: int = 2000,
        max_disk_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> None:
        self.root_dir = Path(root_dir)
        _assert_no_symlink_escape(self.root_dir, self.root_dir)
        if self.root_dir.exists() and os.name != "nt":
            try:
                os.chmod(self.root_dir, 0o700)
            except OSError:
                pass
        self.flush_every = max(1, int(flush_every))
        self.max_disk_bytes = max(0, int(max_disk_bytes))
        self._buf: List[Dict[str, object]] = []
        self._part_counter: int = 0
        self._part_counter_by_day: Dict[str, int] = {}
        self._cached_total_bytes: Optional[int] = None
        self.flush_errors: int = 0
        self.pruned_files_count: int = 0

    def on_event(self, event: MarketEvent, _state: object = None) -> None:
        """Universal `UnifiedEventBus` callback forwarding every event to `record()`."""
        self.record(event)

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
                    "fidelity": event.fidelity.value,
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
                    "fidelity": event.fidelity.value,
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
                    "fidelity": event.fidelity.value,
                }
            )
        elif isinstance(event, TelemetryEvent):
            t_json = json.dumps(
                {
                    "observed_ts_ms": event.observed_ts_ms,
                    "published_ts_ms": event.published_ts_ms,
                    "payload": event.payload,
                }
            )
            self._buf.append(
                {
                    "recv_ns": event.recv_ns,
                    "exchange_ts_ms": event.published_ts_ms,
                    "pair_id": event.pair_id,
                    "venue": Venue.KALSHI.value,
                    "event_type": "TELEMETRY",
                    "side": event.source,
                    "price_cents": 0.0,
                    "size": 0.0,
                    "is_absolute_size": True,
                    "seq": -1,
                    "snapshot_json": t_json,
                    "fidelity": FidelityTier.L2_TICK.value,
                }
            )
        elif isinstance(event, ResolutionEvent):
            r_json = json.dumps(
                {
                    "outcome_yes": event.outcome_yes,
                    "close_ts_ms": event.close_ts_ms,
                    "settlement_ts_ms": event.settlement_ts_ms,
                    "payout_per_contract_usd": event.payout_per_contract_usd,
                    "resolution_source": event.resolution_source,
                }
            )
            self._buf.append(
                {
                    "recv_ns": event.recv_ns,
                    "exchange_ts_ms": event.settlement_ts_ms,
                    "pair_id": event.pair_id,
                    "venue": event.venue.value,
                    "event_type": "RESOLUTION",
                    "side": "YES" if event.outcome_yes == 1 else "NO",
                    "price_cents": float(event.outcome_yes * 100.0),
                    "size": 0.0,
                    "is_absolute_size": True,
                    "seq": -1,
                    "snapshot_json": r_json,
                    "fidelity": FidelityTier.L2_TICK.value,
                }
            )

        if len(self._buf) >= self.flush_every:
            self.flush()

    @staticmethod
    def _part_sort_key(path: Path) -> Tuple[str, int, str]:
        stem = path.stem
        num = int(stem.split("-")[1]) if ("-" in stem and stem.split("-")[1].isdigit()) else 0
        return (str(path.parent), num, path.name)

    def _scan_total_disk_bytes(self) -> int:
        total = 0
        if not self.root_dir.exists():
            return 0
        _assert_no_symlink_escape(self.root_dir, self.root_dir)
        for p in self.root_dir.glob("**/part-*.parquet"):
            try:
                _assert_no_symlink_escape(p, self.root_dir)
                total += int(p.stat().st_size)
            except SymlinkEscapeError:
                raise
            except (OSError, ValueError):
                continue
        return total

    def _enforce_disk_quota(self, keep_file: Optional[Path] = None) -> None:
        """Prunes oldest `part-*.parquet` files when archive size exceeds `max_disk_bytes`."""
        if self.max_disk_bytes <= 0:
            return
        try:
            _assert_no_symlink_escape(self.root_dir, self.root_dir)
            entries: List[Tuple[int, Path]] = []
            total_bytes = 0
            all_parts = sorted(self.root_dir.glob("**/part-*.parquet"), key=self._part_sort_key)
            for p in all_parts:
                try:
                    _assert_no_symlink_escape(p, self.root_dir)
                    sz = int(p.stat().st_size)
                except SymlinkEscapeError:
                    raise
                except (OSError, ValueError):
                    continue
                entries.append((sz, p))
                total_bytes += sz
            idx = 0
            while total_bytes > self.max_disk_bytes and idx < len(entries) - 1:
                sz, cand = entries[idx]
                idx += 1
                if keep_file is not None and cand == keep_file:
                    continue
                try:
                    _assert_no_symlink_escape(cand, self.root_dir)
                    cand.unlink(missing_ok=True)
                    total_bytes -= sz
                    self.pruned_files_count += 1
                except SymlinkEscapeError:
                    raise
                except (OSError, ValueError):
                    continue
            self._cached_total_bytes = total_bytes
        except SymlinkEscapeError:
            raise
        except OSError:
            pass

    def flush(self) -> Optional[Path]:
        """
        Atomically stages buffered ticks to `.part-XXXXXXXX.parquet.tmp` + `os.replace()`,
        caches per-day part counters & disk bytes, enforces `max_disk_bytes`, and isolates `OSError`s.
        """
        if not self._buf:
            return None
        try:
            raw_ms = int(self._buf[0]["exchange_ts_ms"])  # type: ignore[arg-type]
        except (TypeError, ValueError, KeyError):
            raw_ms = 0
        if 0 < raw_ms <= 4_102_444_800_000:
            day_str = dt.datetime.fromtimestamp(raw_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        else:
            day_str = dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%d")

        out_dir = self.root_dir / f"date={day_str}"
        tmp_file: Optional[Path] = None
        try:
            _assert_no_symlink_escape(self.root_dir, self.root_dir)
            _assert_no_symlink_escape(out_dir, self.root_dir)
            if self.max_disk_bytes > 0 and self._cached_total_bytes is None:
                self._cached_total_bytes = self._scan_total_disk_bytes()
            out_dir.mkdir(parents=True, exist_ok=True)
            _assert_no_symlink_escape(out_dir, self.root_dir)
            if os.name != "nt":
                os.chmod(self.root_dir, 0o700)
                os.chmod(out_dir, 0o700)
            if day_str not in self._part_counter_by_day:
                existing_nums: List[int] = []
                for p in out_dir.glob("part-*.parquet"):
                    _assert_no_symlink_escape(p, self.root_dir)
                    if "-" in p.stem and p.stem.split("-")[1].isdigit():
                        existing_nums.append(int(p.stem.split("-")[1]))
                self._part_counter_by_day[day_str] = max(existing_nums, default=0)
            next_num = self._part_counter_by_day[day_str] + 1
            tmp_file = out_dir / f".part-{next_num:08d}.parquet.tmp"
            out_file = out_dir / f"part-{next_num:08d}.parquet"
            _assert_no_symlink_escape(tmp_file, self.root_dir)
            _assert_no_symlink_escape(out_file, self.root_dir)

            table = pa.Table.from_pylist(self._buf, schema=TICK_ARROW_SCHEMA)
            pq.write_table(table, tmp_file, compression="zstd")
            _assert_no_symlink_escape(tmp_file, self.root_dir)
            _assert_no_symlink_escape(out_file, self.root_dir)
            if os.name != "nt":
                os.chmod(tmp_file, 0o600)
            os.replace(tmp_file, out_file)

            self._part_counter_by_day[day_str] = next_num
            self._part_counter = max(self._part_counter, next_num)
            self._buf.clear()
            if self.max_disk_bytes > 0:
                _assert_no_symlink_escape(out_file, self.root_dir)
                new_sz = int(out_file.stat().st_size)
                self._cached_total_bytes = (self._cached_total_bytes or 0) + new_sz
                if self._cached_total_bytes > self.max_disk_bytes:
                    self._enforce_disk_quota(keep_file=out_file)
            return out_file
        except SymlinkEscapeError:
            raise
        except OSError:
            self.flush_errors += 1
            if tmp_file is not None and not tmp_file.is_symlink():
                try:
                    tmp_file.unlink(missing_ok=True)
                except OSError:
                    pass
            keep_n = max(0, self.flush_every // 2)
            if keep_n == 0:
                self._buf.clear()
            elif len(self._buf) > keep_n:
                del self._buf[:-keep_n]
            return None


class ParquetReplayReader:
    """
    Reconstructs the exact historical event stream from partitioned Parquet files,
    globally merged and sorted by `recv_ns` so cross-venue arrival order is preserved.
    """

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        _assert_no_symlink_escape(self.root_dir, self.root_dir)

    @staticmethod
    def _iter_part_file_sorted(
        path: Path,
        allowed: Optional[set[str]],
        root_dir: Optional[Path] = None,
    ) -> Iterator[Dict[str, object]]:
        if root_dir is not None:
            _assert_no_symlink_escape(path, root_dir)
        elif path.is_symlink():
            raise SymlinkEscapeError(f"Symlink rejected in Parquet replay file: {path}")
        tbl = pq.read_table(path)
        rows = tbl.to_pylist()
        if allowed is not None:
            rows = [r for r in rows if r["pair_id"] in allowed]
        if len(rows) > 1:
            prev_ns = int(rows[0]["recv_ns"])
            needs_sort = False
            for r in rows[1:]:
                cur_ns = int(r["recv_ns"])
                if cur_ns < prev_ns:
                    needs_sort = True
                    break
                prev_ns = cur_ns
            if needs_sort:
                rows.sort(key=lambda r: int(r["recv_ns"]))
        yield from rows

    def iter_events(self, pair_ids: Optional[List[str]] = None) -> Iterator[MarketEvent]:
        """Yields typed `MarketEvent` instances in strict monotonic arrival order via streaming k-way merge."""
        _assert_no_symlink_escape(self.root_dir, self.root_dir)
        if not self.root_dir.exists():
            return
        for entry in self.root_dir.iterdir():
            _assert_no_symlink_escape(entry, self.root_dir)
            if entry.is_dir():
                for child in entry.iterdir():
                    if child.name.endswith((".parquet", ".jsonl.gz")) or child.is_symlink():
                        _assert_no_symlink_escape(child, self.root_dir)
        files = sorted(
            self.root_dir.glob("**/part-*.parquet"),
            key=ParquetTickRecorder._part_sort_key,
        )
        if not files:
            return
        for f in files:
            _assert_no_symlink_escape(f, self.root_dir)
        allowed = set(pair_ids) if pair_ids else None
        per_file_iters = [self._iter_part_file_sorted(f, allowed, self.root_dir) for f in files]
        merged_rows = heapq.merge(*per_file_iters, key=lambda r: int(r["recv_ns"]))

        for r in merged_rows:
            etype = r["event_type"]
            venue = Venue(str(r["venue"]))
            seq = int(r["seq"]) if int(r["seq"]) >= 0 else None
            fidelity = FidelityTier(str(r.get("fidelity") or "L2_TICK"))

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
                    fidelity=fidelity,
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
                    fidelity=fidelity,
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
                    fidelity=fidelity,
                )
            elif etype == "TELEMETRY":
                raw = json.loads(str(r["snapshot_json"]))
                yield TelemetryEvent(
                    pair_id=str(r["pair_id"]),
                    source=str(r["side"]),
                    observed_ts_ms=int(raw["observed_ts_ms"]),
                    published_ts_ms=int(raw["published_ts_ms"]),
                    recv_ns=int(r["recv_ns"]),
                    payload=dict(raw.get("payload") or {}),
                )
            elif etype == "RESOLUTION":
                raw = json.loads(str(r["snapshot_json"]))
                yield ResolutionEvent(
                    pair_id=str(r["pair_id"]),
                    venue=venue,
                    outcome_yes=int(raw["outcome_yes"]),
                    close_ts_ms=int(raw["close_ts_ms"]),
                    settlement_ts_ms=int(raw["settlement_ts_ms"]),
                    recv_ns=int(r["recv_ns"]),
                    payout_per_contract_usd=float(raw.get("payout_per_contract_usd", 1.0)),
                    resolution_source=str(raw.get("resolution_source", "")),
                )


class LedgerStore:
    """
    SQLite 3 WAL relational store managing:
      1. `matched_pairs` registry & human/LLM rule-parity verification status
      2. `paper_trades` with database-enforced `UNIQUE(idempotency_key)` deduplication
      3. `forecasts` with ex-post strictly proper Brier scoring `(prob_yes - outcome)^2`
    """

    def __init__(self, db_path: Path, schema_sql_path: Optional[Path] = None) -> None:
        import threading
        from .security_guard import harden_sqlite_permissions

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth: int = 0
        self._murphy_cache: Dict[Tuple[Optional[str], int], Tuple[Tuple[int, int], Dict[str, Any]]] = {}
        self._bss_cache: Dict[Optional[str], Tuple[Tuple[int, int], Optional[float]]] = {}
        self._murphy_cache_hits: int = 0
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn.execute("PRAGMA journal_size_limit = 67108864;")
        if schema_sql_path is None:
            schema_sql_path = Path(__file__).resolve().parent.parent / "schema.sql"
        self._conn.executescript(schema_sql_path.read_text(encoding="utf-8"))
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pod_forecasts_resolved "
            "ON pod_forecasts(outcome_yes, strategy_id, forecast_id);"
        )
        harden_sqlite_permissions(self.db_path)
        # Auto-migrate existing SQLite files created before `market_mid_prob` was added to `forecasts`
        existing_cols = {
            str(r["name"]) for r in self._conn.execute("PRAGMA table_info(forecasts)").fetchall()
        }
        if "market_mid_prob" not in existing_cols:
            self._conn.execute("ALTER TABLE forecasts ADD COLUMN market_mid_prob REAL")
        # Auto-migrate legacy `matched_pairs` CHECK constraints missing CRYPTO_* categories
        mp_row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'matched_pairs'"
        ).fetchone()
        if mp_row is not None and "'CRYPTO_15M'" not in str(mp_row["sql"]):
            self._conn.commit()
            self._conn.execute("PRAGMA foreign_keys = OFF")
            try:
                self._conn.executescript(
                    """
                    BEGIN;
                    CREATE TABLE matched_pairs_migrated (
                        pair_id             TEXT PRIMARY KEY,
                        title               TEXT NOT NULL,
                        category            TEXT NOT NULL CHECK (category IN ('NCAAB', 'WEATHER', 'MACRO', 'CRYPTO_15M', 'CRYPTO_5M', 'CRYPTO', 'OTHER')),
                        kalshi_ticker       TEXT NOT NULL,
                        poly_condition_id   TEXT NOT NULL,
                        poly_yes_token_id   TEXT NOT NULL,
                        poly_no_token_id    TEXT NOT NULL,
                        poly_fee_rate       REAL NOT NULL DEFAULT 0.03,
                        kalshi_multiplier   REAL NOT NULL DEFAULT 1.0,
                        rule_verified       INTEGER NOT NULL DEFAULT 0 CHECK (rule_verified IN (0, 1)),
                        settlement_notes    TEXT NOT NULL DEFAULT '',
                        created_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                    );
                    INSERT INTO matched_pairs_migrated (
                        pair_id, title, category, kalshi_ticker, poly_condition_id,
                        poly_yes_token_id, poly_no_token_id, poly_fee_rate,
                        kalshi_multiplier, rule_verified, settlement_notes, created_at_utc
                    )
                    SELECT
                        pair_id, title, category, kalshi_ticker, poly_condition_id,
                        poly_yes_token_id, poly_no_token_id, poly_fee_rate,
                        kalshi_multiplier, rule_verified, settlement_notes, created_at_utc
                    FROM matched_pairs;
                    DROP TABLE matched_pairs;
                    ALTER TABLE matched_pairs_migrated RENAME TO matched_pairs;
                    COMMIT;
                    """
                )
            finally:
                if self._conn.in_transaction:
                    self._conn.rollback()
                self._conn.execute("PRAGMA foreign_keys = ON")

        # Auto-migrate legacy `orders` CHECK (1.0..99.0 -> 0.01..99.99) & fee accumulator columns
        ord_row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'orders'"
        ).fetchone()
        ord_cols = {
            str(r["name"]) for r in self._conn.execute("PRAGMA table_info(orders)").fetchall()
        }
        if ord_row is not None and ("0.01" not in str(ord_row["sql"]) or "exact_fee_accrued_usd" not in ord_cols):
            if "exact_fee_accrued_usd" not in ord_cols:
                self._conn.execute(
                    "ALTER TABLE orders ADD COLUMN exact_fee_accrued_usd REAL NOT NULL DEFAULT 0.0"
                )
            if "billed_fee_accrued_usd" not in ord_cols:
                self._conn.execute(
                    "ALTER TABLE orders ADD COLUMN billed_fee_accrued_usd REAL NOT NULL DEFAULT 0.0"
                )
            self._conn.commit()
            if "0.01" not in str(ord_row["sql"]):
                self._conn.execute("PRAGMA foreign_keys = OFF")
                try:
                    self._conn.executescript(
                        """
                        BEGIN;
                        CREATE TABLE orders_migrated (
                            order_id                TEXT PRIMARY KEY,
                            client_order_id         TEXT NOT NULL UNIQUE,
                            strategy_id             TEXT NOT NULL,
                            pair_id                 TEXT NOT NULL,
                            kalshi_ticker           TEXT NOT NULL,
                            venue                   TEXT NOT NULL,
                            action                  TEXT NOT NULL CHECK (action IN ('BUY', 'SELL')),
                            side                    TEXT NOT NULL CHECK (side IN ('YES', 'NO')),
                            limit_price_cents       REAL NOT NULL CHECK (limit_price_cents >= 0.01 AND limit_price_cents <= 99.99),
                            requested_contracts     INTEGER NOT NULL CHECK (requested_contracts > 0),
                            filled_contracts        INTEGER NOT NULL DEFAULT 0 CHECK (filled_contracts >= 0),
                            remaining_contracts     INTEGER NOT NULL DEFAULT 0 CHECK (remaining_contracts >= 0),
                            tif                     TEXT NOT NULL CHECK (tif IN ('GTC', 'IOC', 'FOK')),
                            post_only               INTEGER NOT NULL DEFAULT 1 CHECK (post_only IN (0, 1)),
                            status                  TEXT NOT NULL CHECK (status IN ('PENDING_NEW', 'RESTING', 'PARTIAL', 'FILLED', 'CANCELED', 'REJECTED')),
                            reserved_cash_usd       REAL NOT NULL DEFAULT 0.0,
                            queue_ahead_contracts   REAL NOT NULL DEFAULT 0.0,
                            order_group_id          TEXT,
                            slate_id                TEXT,
                            submitted_recv_ns       INTEGER NOT NULL,
                            active_recv_ns          INTEGER NOT NULL DEFAULT 0,
                            updated_recv_ns         INTEGER NOT NULL,
                            reject_reason           TEXT NOT NULL DEFAULT '',
                            rationale               TEXT NOT NULL DEFAULT '',
                            exact_fee_accrued_usd   REAL NOT NULL DEFAULT 0.0,
                            billed_fee_accrued_usd  REAL NOT NULL DEFAULT 0.0
                        );
                        INSERT INTO orders_migrated SELECT
                            order_id, client_order_id, strategy_id, pair_id, kalshi_ticker, venue,
                            action, side, limit_price_cents, requested_contracts, filled_contracts,
                            remaining_contracts, tif, post_only, status, reserved_cash_usd,
                            queue_ahead_contracts, order_group_id, slate_id, submitted_recv_ns,
                            active_recv_ns, updated_recv_ns, reject_reason, rationale,
                            exact_fee_accrued_usd, billed_fee_accrued_usd
                        FROM orders;
                        DROP TABLE orders;
                        ALTER TABLE orders_migrated RENAME TO orders;
                        CREATE INDEX IF NOT EXISTS idx_orders_status_pair
                            ON orders(status, pair_id, updated_recv_ns DESC);
                        COMMIT;
                        """
                    )
                finally:
                    if self._conn.in_transaction:
                        self._conn.rollback()
                    self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.commit()

    def _commit_if_outermost(self) -> None:
        if self._tx_depth == 0:
            self._conn.commit()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """
        Re-entrant atomic SQLite transaction context manager.
        Suppresses inner `commit()` calls until the outermost block exits cleanly,
        using nested `SAVEPOINT`s for inner blocks and rolling back on exception.
        """
        with self._lock:
            is_outer = self._tx_depth == 0
            sp_name = f"mfams_sp_{self._tx_depth}"
            if is_outer:
                if not self._conn.in_transaction:
                    self._conn.execute("BEGIN")
            else:
                self._conn.execute(f"SAVEPOINT {sp_name}")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                self._murphy_cache.clear()
                self._bss_cache.clear()
                if is_outer:
                    self._conn.rollback()
                else:
                    self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                raise
            else:
                self._tx_depth -= 1
                if is_outer:
                    self._conn.commit()
                else:
                    self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")

    def upsert_pair(self, pair: MatchedPair) -> None:
        """Inserts or updates a canonical cross-venue pair in `matched_pairs`."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO matched_pairs (
                    pair_id, title, category, kalshi_ticker, poly_condition_id,
                    poly_yes_token_id, poly_no_token_id, poly_fee_rate,
                    kalshi_multiplier, rule_verified, settlement_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pair_id) DO UPDATE SET
                    title = excluded.title,
                    category = excluded.category,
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
            self._commit_if_outermost()

    def list_pairs(self, only_verified: bool = False) -> List[Dict[str, object]]:
        """Returns matched pairs persisted in SQLite `matched_pairs` (optionally filtered to `rule_verified=1`)."""
        with self._lock:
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
        with self._lock:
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
            self._commit_if_outermost()
            return cur.rowcount == 1

    @staticmethod
    def _normalize_query_limit(limit: Optional[int]) -> int:
        if limit is None:
            return 100_000
        if isinstance(limit, bool):
            raise ValueError("Query limit must be an integer, not bool")
        eff = int(limit)
        if eff <= 0:
            return 0
        return min(eff, 100_000)

    def list_trades(
        self,
        strategy_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """Fetches recorded paper trades in reverse chronological order for analytics or UI."""
        lim = self._normalize_query_limit(limit)
        if lim == 0:
            return []
        with self._lock:
            if strategy_id:
                rows = self._conn.execute(
                    "SELECT * FROM paper_trades WHERE strategy_id = ? ORDER BY signal_recv_ns DESC LIMIT ?",
                    (strategy_id, lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM paper_trades ORDER BY signal_recv_ns DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [dict(r) for r in rows]

    def log_forecast(
        self,
        pair_id: str,
        model_name: str,
        prob_yes: float,
        logged_ts_ms: int,
        market_mid_prob: Optional[float] = None,
    ) -> int:
        """Commits an ex-ante probability estimate (with optional Kalshi mid benchmark) prior to resolution."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO forecasts (pair_id, model_name, prob_yes, logged_ts_ms, market_mid_prob) VALUES (?, ?, ?, ?, ?)",
                (pair_id, model_name, prob_yes, logged_ts_ms, market_mid_prob),
            )
            self._commit_if_outermost()
            return int(cur.lastrowid)

    def score_forecasts(self, pair_id: str, outcome_yes: int) -> float:
        """Evaluates all stored forecasts for `pair_id` via Brier score `(p - outcome)^2`."""
        with self._lock:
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
            self._commit_if_outermost()
            return total / len(rows)

    def log_pod_forecast(
        self,
        pair_id: str,
        strategy_id: str,
        prob_yes: float,
        market_mid_prob: float,
        logged_ts_ms: int,
    ) -> int:
        """Logs an ex-ante probability forecast for any single-venue or slate pod alongside market mid."""
        if (
            isinstance(prob_yes, bool)
            or isinstance(market_mid_prob, bool)
            or isinstance(logged_ts_ms, bool)
        ):
            raise ValueError("prob_yes, market_mid_prob, and logged_ts_ms must not be bool")
        p_val = float(prob_yes)
        m_val = float(market_mid_prob)
        if not math.isfinite(p_val) or not math.isfinite(m_val):
            raise ValueError("prob_yes and market_mid_prob must be finite floats")
        p_clip = max(0.0, min(1.0, p_val))
        m_clip = max(0.0, min(1.0, m_val))
        ts_val = int(logged_ts_ms)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO pod_forecasts (pair_id, strategy_id, prob_yes, market_mid_prob, logged_ts_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (pair_id, strategy_id, p_clip, m_clip, ts_val),
            )
            self._commit_if_outermost()
            return int(cur.lastrowid)

    def score_pod_forecasts(self, pair_id: str, outcome_yes: int) -> Tuple[float, float]:
        """Scores `pod_forecasts` for `pair_id`, returning `(mean_model_brier, mean_market_brier)`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT forecast_id, prob_yes, market_mid_prob FROM pod_forecasts WHERE pair_id = ?",
                (pair_id,),
            ).fetchall()
            if not rows:
                return 0.0, 0.0
            tot_mod = 0.0
            tot_mkt = 0.0
            for r in rows:
                mb = (float(r["prob_yes"]) - float(outcome_yes)) ** 2
                kb = (float(r["market_mid_prob"]) - float(outcome_yes)) ** 2
                tot_mod += mb
                tot_mkt += kb
                self._conn.execute(
                    """
                    UPDATE pod_forecasts
                    SET outcome_yes = ?, model_brier = ?, market_brier = ?
                    WHERE forecast_id = ?
                    """,
                    (outcome_yes, mb, kb, r["forecast_id"]),
                )
            self._murphy_cache.clear()
            self._bss_cache.clear()
            self._commit_if_outermost()
            n = float(len(rows))
            return tot_mod / n, tot_mkt / n

    def _pod_forecast_cache_stamp(self, strategy_id: Optional[str]) -> Tuple[int, int]:
        with self._lock:
            if strategy_id:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(MAX(forecast_id), 0) AS max_fid "
                    "FROM pod_forecasts WHERE strategy_id = ? AND outcome_yes IS NOT NULL",
                    (strategy_id,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(MAX(forecast_id), 0) AS max_fid "
                    "FROM pod_forecasts WHERE outcome_yes IS NOT NULL"
                ).fetchone()
            if row is None:
                return (0, 0)
            return (int(row["cnt"] or 0), int(row["max_fid"] or 0))

    def compute_brier_skill_score(self, strategy_id: Optional[str] = None) -> Optional[float]:
        """
        Computes `BSS = 1 - (BS_model / BS_market)` across resolved `pod_forecasts` with
        `O(1)` `(row_cnt, max_fid)` caching for 20 Hz WebSocket snapshot broadcasts.
        """
        with self._lock:
            stamp = self._pod_forecast_cache_stamp(strategy_id)
            cached = self._bss_cache.get(strategy_id)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            if stamp[0] == 0:
                while len(self._bss_cache) >= 64 and strategy_id not in self._bss_cache:
                    self._bss_cache.pop(next(iter(self._bss_cache)), None)
                self._bss_cache[strategy_id] = (stamp, None)
                return None
            if strategy_id:
                rows = self._conn.execute(
                    "SELECT model_brier, market_brier FROM pod_forecasts "
                    "WHERE strategy_id = ? AND outcome_yes IS NOT NULL LIMIT 100000",
                    (strategy_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT model_brier, market_brier FROM pod_forecasts "
                    "WHERE outcome_yes IS NOT NULL LIMIT 100000"
                ).fetchall()

            valid_pairs: List[Tuple[float, float]] = []
            for r in rows:
                try:
                    mb = float(r["model_brier"])
                    kb = float(r["market_brier"])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(mb) and math.isfinite(kb):
                    valid_pairs.append((mb, kb))

            if not valid_pairs:
                bss_val: Optional[float] = None
            else:
                bs_mod = sum(m for m, _ in valid_pairs) / len(valid_pairs)
                bs_mkt = sum(k for _, k in valid_pairs) / len(valid_pairs)
                bss_val = 0.0 if bs_mkt <= 1e-12 else 1.0 - (bs_mod / bs_mkt)

            while len(self._bss_cache) >= 64 and strategy_id not in self._bss_cache:
                self._bss_cache.pop(next(iter(self._bss_cache)), None)
            self._bss_cache[strategy_id] = (stamp, bss_val)
            return bss_val

    def compute_murphy_brier_decomposition(
        self,
        strategy_id: Optional[str] = None,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes Centered-Prior Platt + Weighted PAVA calibration and Murphy (1973) exact
        3-term Brier decomposition (`REL - RES + UNC + within_bin_term`) across resolved
        `pod_forecasts` (`outcome_yes IS NOT NULL`), deduplicated per `(strategy_id, pair_id)`
        (latest ex-ante forecast per settled market so `1` settled market = `1` trial with zero
        same-market train/eval leakage), using `O(1)` `(row_cnt, max_fid)` caching and switching
        automatically to `"CHRONOLOGICAL_OOS_SPLIT"` at `>= 20` distinct settled markets.
        """
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or not (2 <= n_bins <= 50):
            raise ValueError("n_bins must be an integer in [2, 50]")
        cache_key = (strategy_id, int(n_bins))
        zero_template: Dict[str, Any] = {
            "sample_count": 0,
            "distinct_pair_count": 0,
            "evaluation_mode": "REGULARIZED_BAYES_FIT",
            "platt_slope_a": 1.0,
            "platt_intercept_b": 0.0,
            "brier_score": 0.0,
            "raw_brier_score": 0.0,
            "reliability": 0.0,
            "raw_reliability": 0.0,
            "resolution": 0.0,
            "uncertainty": 0.0,
            "within_bin_term": 0.0,
            "ece": 0.0,
            "brier_skill_score": 0.0,
            "raw_brier_skill_score": 0.0,
        }
        with self._lock:
            stamp = self._pod_forecast_cache_stamp(strategy_id)
            cached = self._murphy_cache.get(cache_key)
            if cached is not None and cached[0] == stamp:
                self._murphy_cache_hits += 1
                return dict(cached[1])

            if stamp[0] < 2:
                zero_res = dict(zero_template)
                while len(self._murphy_cache) >= 64 and cache_key not in self._murphy_cache:
                    self._murphy_cache.pop(next(iter(self._murphy_cache)), None)
                self._murphy_cache[cache_key] = (stamp, dict(zero_res))
                return zero_res

            if strategy_id:
                rows = self._conn.execute(
                    """
                    SELECT pair_id, strategy_id, prob_yes, market_mid_prob, outcome_yes
                    FROM (
                        SELECT
                            pair_id,
                            strategy_id,
                            prob_yes,
                            market_mid_prob,
                            outcome_yes,
                            logged_ts_ms,
                            forecast_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY strategy_id, pair_id
                                ORDER BY logged_ts_ms DESC, forecast_id DESC
                            ) AS rn
                        FROM pod_forecasts
                        WHERE strategy_id = ? AND outcome_yes IS NOT NULL
                    )
                    WHERE rn = 1
                    ORDER BY logged_ts_ms ASC, forecast_id ASC
                    LIMIT 100000
                    """,
                    (strategy_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT pair_id, strategy_id, prob_yes, market_mid_prob, outcome_yes
                    FROM (
                        SELECT
                            pair_id,
                            strategy_id,
                            prob_yes,
                            market_mid_prob,
                            outcome_yes,
                            logged_ts_ms,
                            forecast_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY strategy_id, pair_id
                                ORDER BY logged_ts_ms DESC, forecast_id DESC
                            ) AS rn
                        FROM pod_forecasts
                        WHERE outcome_yes IS NOT NULL
                    )
                    WHERE rn = 1
                    ORDER BY logged_ts_ms ASC, forecast_id ASC
                    LIMIT 100000
                    """
                ).fetchall()

            clean_rows: List[Tuple[str, float, float, int]] = []
            for r in rows:
                try:
                    pid_s = str(r["pair_id"])
                    pr = float(r["prob_yes"])
                    mr = float(r["market_mid_prob"])
                    oy_raw = r["outcome_yes"]
                except (TypeError, ValueError):
                    continue
                if isinstance(oy_raw, bool) or oy_raw not in (0, 1):
                    continue
                if not math.isfinite(pr) or not math.isfinite(mr):
                    continue
                clean_rows.append((pid_s, max(0.0, min(1.0, pr)), max(0.0, min(1.0, mr)), int(oy_raw)))

            ordered_pairs = list(dict.fromkeys(x[0] for x in clean_rows))
            distinct_pairs = len(ordered_pairs)

            if len(clean_rows) < 2:
                zero_res = dict(zero_template)
                while len(self._murphy_cache) >= 64 and cache_key not in self._murphy_cache:
                    self._murphy_cache.pop(next(iter(self._murphy_cache)), None)
                self._murphy_cache[cache_key] = (stamp, dict(zero_res))
                return zero_res

            if distinct_pairs >= 20:
                train_pair_set = set(ordered_pairs[: distinct_pairs // 2])
                train_slice = [x for x in clean_rows if x[0] in train_pair_set]
                eval_slice = [x for x in clean_rows if x[0] not in train_pair_set]
                res = fast_platt_pava_calibrate_and_murphy(
                    train_probs=[x[1] for x in train_slice],
                    train_outcomes=[x[3] for x in train_slice],
                    eval_probs=[x[1] for x in eval_slice],
                    eval_outcomes=[x[3] for x in eval_slice],
                    eval_market_mids=[x[2] for x in eval_slice],
                    n_bins=n_bins,
                )
                eval_mode = "CHRONOLOGICAL_OOS_SPLIT"
            else:
                res = fast_platt_pava_calibrate_and_murphy(
                    train_probs=[x[1] for x in clean_rows],
                    train_outcomes=[x[3] for x in clean_rows],
                    eval_market_mids=[x[2] for x in clean_rows],
                    n_bins=n_bins,
                )
                eval_mode = "REGULARIZED_BAYES_FIT"

            out_dict: Dict[str, Any] = {
                "sample_count": len(clean_rows),
                "distinct_pair_count": distinct_pairs,
                "evaluation_mode": eval_mode,
                "platt_slope_a": float(res["platt_slope_a"]),
                "platt_intercept_b": float(res["platt_intercept_b"]),
                "brier_score": float(res["brier_score"]),
                "raw_brier_score": float(res["raw_brier_score"]),
                "reliability": float(res["reliability"]),
                "raw_reliability": float(res["raw_reliability"]),
                "resolution": float(res["resolution"]),
                "uncertainty": float(res["uncertainty"]),
                "within_bin_term": float(res["within_bin_term"]),
                "ece": float(res["ece"]),
                "brier_skill_score": float(res["brier_skill_score"]),
                "raw_brier_skill_score": float(res["raw_brier_skill_score"]),
            }
            while len(self._murphy_cache) >= 64 and cache_key not in self._murphy_cache:
                self._murphy_cache.pop(next(iter(self._murphy_cache)), None)
            self._murphy_cache[cache_key] = (stamp, dict(out_dict))
            return out_dict

    def list_resolved_pod_forecasts(
        self,
        strategy_id: Optional[str] = None,
        limit: int = 100_000,
        deduplicate_by_pair: bool = False,
        most_recent: bool = False,
        max_settled_ts_ms: Optional[int] = None,
        max_settled_recv_ns: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Returns chronological resolved `(prob_yes, market_mid_prob, outcome_yes)` rows,
        optionally deduplicating to the latest ex-ante forecast per `(strategy_id, pair_id)`,
        selecting the `limit` most recent rows (returned in ascending chronological order),
        and enforcing causal settlement bounds against `market_resolutions`.
        """
        if isinstance(max_settled_ts_ms, bool) or isinstance(max_settled_recv_ns, bool):
            raise ValueError("max_settled_ts_ms and max_settled_recv_ns must not be bool")
        lim = min(100_000, max(0, int(self._normalize_query_limit(limit))))
        if lim == 0:
            return []

        use_mr_join = max_settled_ts_ms is not None or max_settled_recv_ns is not None
        where_parts: List[str] = ["pf.outcome_yes IS NOT NULL"]
        params: List[Any] = []
        if strategy_id:
            where_parts.append("pf.strategy_id = ?")
            params.append(strategy_id)

        join_sql = ""
        if use_mr_join:
            join_sql = (
                "INNER JOIN ("
                "SELECT pair_id, MIN(settlement_ts_ms) AS settlement_ts_ms, MIN(recv_ns) AS recv_ns "
                "FROM market_resolutions GROUP BY pair_id"
                ") mr ON mr.pair_id = pf.pair_id "
            )
            where_parts.append("pf.logged_ts_ms <= mr.settlement_ts_ms")
            if max_settled_ts_ms is not None:
                where_parts.append("mr.settlement_ts_ms <= ?")
                params.append(int(max_settled_ts_ms))
            if max_settled_recv_ns is not None:
                where_parts.append("mr.recv_ns <= ?")
                params.append(int(max_settled_recv_ns))

        where_clause = " AND ".join(where_parts)
        order_dir = "DESC" if bool(most_recent) else "ASC"
        if deduplicate_by_pair:
            sql = (
                "SELECT forecast_id, pair_id, strategy_id, prob_yes, market_mid_prob, "
                "outcome_yes, logged_ts_ms FROM ("
                "SELECT pf.forecast_id, pf.pair_id, pf.strategy_id, pf.prob_yes, "
                "pf.market_mid_prob, pf.outcome_yes, pf.logged_ts_ms, "
                "ROW_NUMBER() OVER ("
                "PARTITION BY pf.strategy_id, pf.pair_id "
                "ORDER BY pf.logged_ts_ms DESC, pf.forecast_id DESC"
                ") AS rn "
                f"FROM pod_forecasts pf {join_sql}"
                f"WHERE {where_clause}"
                f") WHERE rn = 1 ORDER BY logged_ts_ms {order_dir}, forecast_id {order_dir} LIMIT ?"
            )
        else:
            sql = (
                "SELECT pf.forecast_id, pf.pair_id, pf.strategy_id, pf.prob_yes, "
                "pf.market_mid_prob, pf.outcome_yes, pf.logged_ts_ms "
                f"FROM pod_forecasts pf {join_sql}"
                f"WHERE {where_clause} "
                f"ORDER BY pf.logged_ts_ms {order_dir}, pf.forecast_id {order_dir} LIMIT ?"
            )
        params.append(lim)

        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                pr = float(r["prob_yes"])
                mr = float(r["market_mid_prob"])
                oy_raw = r["outcome_yes"]
            except (TypeError, ValueError):
                continue
            if isinstance(oy_raw, bool) or oy_raw not in (0, 1):
                continue
            if not math.isfinite(pr) or not math.isfinite(mr):
                continue
            out.append(
                {
                    "forecast_id": int(r["forecast_id"]),
                    "pair_id": str(r["pair_id"]),
                    "strategy_id": str(r["strategy_id"]),
                    "prob_yes": max(0.0, min(1.0, pr)),
                    "market_mid_prob": max(0.0, min(1.0, mr)),
                    "outcome_yes": int(oy_raw),
                    "logged_ts_ms": int(r["logged_ts_ms"]),
                }
            )
        if most_recent:
            out.reverse()
        return out

    def list_resolved_forecast_strategies(
        self,
        pair_id: Optional[str] = None,
        limit: int = 64,
    ) -> List[str]:
        """Lists up to `limit` (`<= 256`) distinct `strategy_id`s that have resolved `pod_forecasts` rows."""
        lim = min(256, max(0, int(self._normalize_query_limit(limit))))
        if lim == 0:
            return []
        with self._lock:
            if pair_id:
                rows = self._conn.execute(
                    "SELECT DISTINCT strategy_id FROM pod_forecasts "
                    "WHERE pair_id = ? AND outcome_yes IS NOT NULL ORDER BY strategy_id ASC LIMIT ?",
                    (pair_id, lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT strategy_id FROM pod_forecasts "
                    "WHERE outcome_yes IS NOT NULL ORDER BY strategy_id ASC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [str(r["strategy_id"]) for r in rows if r["strategy_id"]]

    def list_settled_event_cluster_rows(self, limit: int = 16) -> List[Dict[str, Any]]:
        """
        Extracts up to `limit` (`<= 64`) recent settled event clusters from `market_resolutions`
        plus closed zero-open-inventory `fills` (where no resolution row exists) for
        `GET /api/sister-bridge` Port-8001 replay synchronization.
        """
        lim = min(64, max(0, int(self._normalize_query_limit(limit))))
        if lim == 0:
            return []
        with self._lock:
            res_rows = self._conn.execute(
                """
                SELECT
                    mr.pair_id AS cluster_id,
                    MAX(mr.settlement_ts_ms) AS settled_ts_ms,
                    SUM(mr.settled_pnl_delta_usd) + COALESCE((
                        SELECT SUM(f.realized_pnl_delta_usd)
                        FROM fills f
                        WHERE f.pair_id = mr.pair_id
                    ), 0.0) AS net_pnl_usd,
                    COALESCE((
                        SELECT SUM(
                            CASE WHEN f.action = 'BUY'
                                 THEN (f.fill_price_cents * f.contracts) / 100.0 + f.fee_usd
                                 ELSE 0.0 END
                        )
                        FROM fills f
                        WHERE f.pair_id = mr.pair_id
                    ), 0.0) AS capital_deployed_usd,
                    COALESCE((
                        SELECT mp.category FROM matched_pairs mp WHERE mp.pair_id = mr.pair_id
                    ), 'STANDARD') AS event_regime
                FROM market_resolutions mr
                GROUP BY mr.pair_id
                ORDER BY settled_ts_ms DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()

            fill_rows = self._conn.execute(
                """
                SELECT
                    f.pair_id AS cluster_id,
                    MAX(f.fill_recv_ns) AS last_fill_ns,
                    SUM(f.realized_pnl_delta_usd) AS net_pnl_usd,
                    SUM(
                        CASE WHEN f.action = 'BUY'
                             THEN (f.fill_price_cents * f.contracts) / 100.0 + f.fee_usd
                             ELSE 0.0 END
                    ) AS capital_deployed_usd,
                    COALESCE((
                        SELECT mp.category FROM matched_pairs mp WHERE mp.pair_id = f.pair_id
                    ), 'REALIZED_FILL') AS event_regime
                FROM fills f
                WHERE NOT EXISTS (
                    SELECT 1 FROM market_resolutions mr WHERE mr.pair_id = f.pair_id
                )
                GROUP BY f.pair_id
                HAVING ABS(SUM(f.realized_pnl_delta_usd)) > 1e-9
                   AND COALESCE((
                       SELECT SUM(p.open_contracts) FROM positions p WHERE p.pair_id = f.pair_id
                   ), 0) = 0
                   AND (
                       COUNT(*) >= 2
                       OR SUM(CASE WHEN f.action = 'SELL' THEN 1 ELSE 0 END) >= 1
                   )
                ORDER BY last_fill_ns DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()

        merged: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for r in res_rows:
            cid = str(r["cluster_id"])[:96]
            if not cid or cid in seen_ids:
                continue
            try:
                ts_ms = int(r["settled_ts_ms"])
                pnl_val = float(r["net_pnl_usd"])
                cap_val = float(r["capital_deployed_usd"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(pnl_val) or not math.isfinite(cap_val):
                continue
            merged.append(
                {
                    "cluster_id": cid,
                    "settled_ts_ms": ts_ms,
                    "net_pnl_usd": pnl_val,
                    "capital_deployed_usd": max(0.0, cap_val),
                    "event_regime": str(r["event_regime"] or "STANDARD")[:32],
                }
            )
            seen_ids.add(cid)

        for fr in fill_rows:
            cid = str(fr["cluster_id"])[:96]
            if not cid or cid in seen_ids:
                continue
            try:
                raw_ns = int(fr["last_fill_ns"])
                pnl_val = float(fr["net_pnl_usd"])
                cap_val = float(fr["capital_deployed_usd"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(pnl_val) or not math.isfinite(cap_val):
                continue
            ts_ms = max(0, raw_ns) // 1_000_000
            merged.append(
                {
                    "cluster_id": cid,
                    "settled_ts_ms": ts_ms,
                    "net_pnl_usd": pnl_val,
                    "capital_deployed_usd": max(0.0, cap_val),
                    "event_regime": str(fr["event_regime"] or "REALIZED_FILL")[:32],
                }
            )
            seen_ids.add(cid)

        merged.sort(key=lambda item: (int(item["settled_ts_ms"]), str(item["cluster_id"])), reverse=True)
        return merged[:lim]

    # ── OMS & DOUBLE-ENTRY PORTFOLIO PERSISTENCE HELPERS ──

    def upsert_order(self, order: OrderRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO orders (
                    order_id, client_order_id, strategy_id, pair_id, kalshi_ticker, venue,
                    action, side, limit_price_cents, requested_contracts, filled_contracts,
                    remaining_contracts, tif, post_only, status, reserved_cash_usd,
                    queue_ahead_contracts, order_group_id, slate_id, submitted_recv_ns,
                    active_recv_ns, updated_recv_ns, reject_reason, rationale,
                    exact_fee_accrued_usd, billed_fee_accrued_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    client_order_id = excluded.client_order_id,
                    limit_price_cents = excluded.limit_price_cents,
                    requested_contracts = excluded.requested_contracts,
                    filled_contracts = excluded.filled_contracts,
                    remaining_contracts = excluded.remaining_contracts,
                    status = excluded.status,
                    reserved_cash_usd = excluded.reserved_cash_usd,
                    queue_ahead_contracts = excluded.queue_ahead_contracts,
                    active_recv_ns = excluded.active_recv_ns,
                    updated_recv_ns = excluded.updated_recv_ns,
                    reject_reason = excluded.reject_reason,
                    exact_fee_accrued_usd = excluded.exact_fee_accrued_usd,
                    billed_fee_accrued_usd = excluded.billed_fee_accrued_usd
                """,
                (
                    order.order_id,
                    order.client_order_id,
                    order.strategy_id,
                    order.pair_id,
                    order.kalshi_ticker,
                    order.venue.value,
                    order.action.value,
                    order.side.value,
                    order.limit_price_cents,
                    order.requested_contracts,
                    order.filled_contracts,
                    order.remaining_contracts,
                    order.tif.value,
                    1 if order.post_only else 0,
                    order.status.value,
                    order.reserved_cash_usd,
                    order.queue_ahead_contracts,
                    order.order_group_id,
                    order.slate_id,
                    order.submitted_recv_ns,
                    order.active_recv_ns,
                    order.updated_recv_ns,
                    order.reject_reason,
                    order.rationale,
                    order.exact_fee_accrued_usd,
                    order.billed_fee_accrued_usd,
                ),
            )
            self._commit_if_outermost()

    def rekey_order_id(self, old_order_id: str, new_order_id: str) -> None:
        """
        Atomically updates a pending order's temporary local `order_id` to Kalshi's
        authoritative exchange UUID without violating `UNIQUE(client_order_id)`.
        """
        if old_order_id == new_order_id:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE orders SET order_id = ? WHERE order_id = ?",
                (new_order_id, old_order_id),
            )
            self._commit_if_outermost()

    def insert_fill(self, fill: FillRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO fills (
                    fill_id, order_id, client_order_id, strategy_id, pair_id, venue,
                    action, side, fill_price_cents, yes_price_cents, contracts,
                    liquidity_role, fee_usd, realized_pnl_delta_usd, fill_recv_ns,
                    markout_10s_cents, markout_5m_cents
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill.fill_id,
                    fill.order_id,
                    fill.client_order_id,
                    fill.strategy_id,
                    fill.pair_id,
                    fill.venue.value,
                    fill.action.value,
                    fill.side.value,
                    fill.fill_price_cents,
                    fill.yes_price_cents,
                    fill.contracts,
                    fill.liquidity_role.value,
                    fill.fee_usd,
                    fill.realized_pnl_delta_usd,
                    fill.fill_recv_ns,
                    fill.markout_10s_cents,
                    fill.markout_5m_cents,
                ),
            )
            self._commit_if_outermost()

    def update_fill_markouts(
        self,
        fill_id: str,
        markout_10s_cents: Optional[float] = None,
        markout_5m_cents: Optional[float] = None,
    ) -> None:
        with self._lock:
            if markout_10s_cents is not None:
                self._conn.execute(
                    "UPDATE fills SET markout_10s_cents = ? WHERE fill_id = ?",
                    (markout_10s_cents, fill_id),
                )
            if markout_5m_cents is not None:
                self._conn.execute(
                    "UPDATE fills SET markout_5m_cents = ? WHERE fill_id = ?",
                    (markout_5m_cents, fill_id),
                )
            self._commit_if_outermost()

    def upsert_position(self, pos: PositionRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO positions (
                    venue, pair_id, side, open_contracts, avg_entry_cents,
                    cost_basis_usd, realized_pnl_usd, fees_paid_usd, updated_recv_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(venue, pair_id, side) DO UPDATE SET
                    open_contracts = excluded.open_contracts,
                    avg_entry_cents = excluded.avg_entry_cents,
                    cost_basis_usd = excluded.cost_basis_usd,
                    realized_pnl_usd = excluded.realized_pnl_usd,
                    fees_paid_usd = excluded.fees_paid_usd,
                    updated_recv_ns = excluded.updated_recv_ns
                """,
                (
                    pos.venue.value,
                    pos.pair_id,
                    pos.side.value,
                    pos.open_contracts,
                    pos.avg_entry_cents,
                    pos.cost_basis_usd,
                    pos.realized_pnl_usd,
                    pos.fees_paid_usd,
                    pos.updated_recv_ns,
                ),
            )
            self._commit_if_outermost()

    def record_resolution(self, res: ResolutionEvent, settled_pnl_delta_usd: float) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO market_resolutions (
                    pair_id, venue, outcome_yes, close_ts_ms, settlement_ts_ms,
                    recv_ns, payout_per_contract_usd, settled_pnl_delta_usd, resolution_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    res.pair_id,
                    res.venue.value,
                    res.outcome_yes,
                    res.close_ts_ms,
                    res.settlement_ts_ms,
                    res.recv_ns,
                    res.payout_per_contract_usd,
                    settled_pnl_delta_usd,
                    res.resolution_source,
                ),
            )
            self._commit_if_outermost()

    def insert_equity_snapshot(self, snap: EquitySnapshot) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO equity_snapshots (
                    recv_ns, total_cash_usd, reserved_order_cash_usd, available_cash_usd,
                    open_cost_basis_usd, unrealized_mtm_pnl_usd, net_realized_pnl_usd,
                    cumulative_fees_usd, total_equity_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.recv_ns,
                    snap.total_cash_usd,
                    snap.reserved_order_cash_usd,
                    snap.available_cash_usd,
                    snap.open_cost_basis_usd,
                    snap.unrealized_mtm_pnl_usd,
                    snap.net_realized_pnl_usd,
                    snap.cumulative_fees_usd,
                    snap.total_equity_usd,
                ),
            )
            self._commit_if_outermost()

    def list_orders(
        self,
        active_only: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        lim = self._normalize_query_limit(limit)
        if lim == 0:
            return []
        with self._lock:
            if active_only:
                rows = self._conn.execute(
                    "SELECT * FROM orders WHERE status IN ('PENDING_NEW', 'RESTING', 'PARTIAL') ORDER BY updated_recv_ns DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM orders ORDER BY updated_recv_ns DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_fills(
        self,
        strategy_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        lim = self._normalize_query_limit(limit)
        if lim == 0:
            return []
        with self._lock:
            if strategy_id:
                rows = self._conn.execute(
                    "SELECT * FROM fills WHERE strategy_id = ? ORDER BY fill_recv_ns DESC LIMIT ?",
                    (strategy_id, lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM fills ORDER BY fill_recv_ns DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_positions(
        self,
        open_only: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        lim = self._normalize_query_limit(limit)
        if lim == 0:
            return []
        with self._lock:
            if open_only:
                rows = self._conn.execute(
                    "SELECT * FROM positions WHERE open_contracts > 0 ORDER BY updated_recv_ns DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM positions ORDER BY pair_id ASC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_equity_snapshots(self, limit: Optional[int] = None) -> List[Dict[str, object]]:
        lim = self._normalize_query_limit(limit)
        if lim == 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM equity_snapshots ORDER BY recv_ns ASC LIMIT ?",
                (lim,),
            ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


DEFAULT_FEE_PAIR = MatchedPair(
    pair_id="__DEFAULT__",
    title="Default Fee Schedule",
    category="OTHER",
    kalshi_ticker="KXDEFAULT",
    poly_condition_id="",
    poly_yes_token_id="",
    poly_no_token_id="",
    poly_fee_rate=0.03,
    kalshi_multiplier=1.0,
    rule_verified=True,
)


class PortfolioLedger:
    """
    Double-Entry Collateral, Inventory Netting & Settlement State Machine.

    Models exact prediction-market clearinghouse physics:
      1. **Resting Order Cash Reservation**: Submitting a passive `BUY YES @ 54c` locks
         `54c * Q + maker_fee` immediately (`reserved_cash_usd`), preventing strategy pods
         from over-committing bankroll across resting limit ladders.
      2. **Inventory-Backed Early Exit (`SELL YES @ 99c`)**: Selling contracts already owned
         on `(venue, pair_id, side)` requires `$0.00` new cash collateral and immediately
         restores liquid `cash_usd` on fill (avoiding dispute-window lockup).
      3. **Kalshi Same-Venue Clearinghouse Netting**: Filling `BUY NO @ 1c` on `KALSHI` when
         holding `YES` on the same `(KALSHI, pair_id)` immediately collapses `1 YES + 1 NO`
         into `$1.00` settled cash! Cross-venue hedges (`KALSHI YES` + `POLY_GLOBAL NO`)
         intentionally do NOT net, preserving realistic 2x dual-venue lockup until settlement.
      4. **Strict Double-Entry Invariant**:
         At every instant:
           `cash_usd + total_open_cost_basis_usd == initial_cash_usd + net_realized_pnl_usd`
    """

    def __init__(self, store: LedgerStore, initial_cash_usd: float = 10_000.0) -> None:
        if initial_cash_usd <= 0.0:
            raise ValueError("initial_cash_usd must be positive")
        self.store = store
        self.initial_cash_usd = float(initial_cash_usd)
        self.cash_usd = float(initial_cash_usd)
        self.reserved_cash_usd = 0.0
        self.gross_realized_pnl_usd = 0.0
        self.cumulative_fees_usd = 0.0
        self.positions: Dict[Tuple[Venue, str, OrderSide], PositionRecord] = {}
        self.orders: Dict[str, OrderRecord] = {}
        self._active_orders_by_pair: Dict[str, Dict[str, OrderRecord]] = {}
        self._terminal_order_ids: Dict[str, None] = {}
        self.max_retained_terminal_orders: int = 4096
        self.fee_pairs: Dict[str, MatchedPair] = {}
        self._resolved_markets: set[Tuple[Venue, str]] = set()
        self._fill_listeners: List[Any] = []

    def _sync_order_index(self, order: OrderRecord) -> None:
        """Maintains `O(1)` `_active_orders_by_pair` and prunes terminal `orders` beyond `4,096`."""
        oid = order.order_id
        self.orders[oid] = order
        if order.status in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
            self._active_orders_by_pair.setdefault(order.pair_id, {})[oid] = order
            self._terminal_order_ids.pop(oid, None)
            return

        pair_bucket = self._active_orders_by_pair.get(order.pair_id)
        if pair_bucket is not None:
            pair_bucket.pop(oid, None)
            if not pair_bucket:
                self._active_orders_by_pair.pop(order.pair_id, None)
        self._terminal_order_ids.pop(oid, None)
        self._terminal_order_ids[oid] = None
        while len(self._terminal_order_ids) > 0 and (
            len(self._terminal_order_ids) > self.max_retained_terminal_orders
            or len(self.orders) > self.max_retained_terminal_orders
        ):
            oldest_oid = next(iter(self._terminal_order_ids))
            self._terminal_order_ids.pop(oldest_oid, None)
            old_rec = self.orders.get(oldest_oid)
            if old_rec is not None and old_rec.status not in (
                OrderStatus.PENDING_NEW,
                OrderStatus.RESTING,
                OrderStatus.PARTIAL,
            ):
                self.orders.pop(oldest_oid, None)

    def rekey_order_in_memory(self, old_oid: str, new_oid: str, order: OrderRecord) -> None:
        """Atomically re-keys `order` from `old_oid` -> `new_oid` across `orders` and active indexes."""
        if old_oid != new_oid:
            self.orders.pop(old_oid, None)
            self._terminal_order_ids.pop(old_oid, None)
            pair_bucket = self._active_orders_by_pair.get(order.pair_id)
            if pair_bucket is not None:
                pair_bucket.pop(old_oid, None)
                if not pair_bucket:
                    self._active_orders_by_pair.pop(order.pair_id, None)
        order.order_id = new_oid
        self._sync_order_index(order)

    def _iter_active_orders_for_pair(self, pair_id: str) -> Iterator[OrderRecord]:
        bucket = self._active_orders_by_pair.get(pair_id)
        if bucket:
            for o in list(bucket.values()):
                if o.status in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
                    yield o
        elif len(self.orders) <= 64:
            # Fallback if a unit test inserted into `self.orders` directly without `_sync_order_index`
            for o in self.orders.values():
                if o.pair_id == pair_id and o.status in (
                    OrderStatus.PENDING_NEW,
                    OrderStatus.RESTING,
                    OrderStatus.PARTIAL,
                ):
                    yield o

    def register_fill_listener(self, callback: Any) -> None:
        """Registers an `O(1)` in-memory callback `fn(fill_record)` invoked on every fill."""
        self._fill_listeners.append(callback)

    def register_fee_pair(self, pair: MatchedPair) -> None:
        self.fee_pairs[pair.pair_id] = pair

    def _fee_pair(self, pair_id: str) -> MatchedPair:
        return self.fee_pairs.get(pair_id, DEFAULT_FEE_PAIR)

    @property
    def available_cash_usd(self) -> float:
        return max(0.0, self.cash_usd - self.reserved_cash_usd)

    @property
    def total_open_cost_basis_usd(self) -> float:
        return sum(p.cost_basis_usd for p in self.positions.values() if p.open_contracts > 0)

    @property
    def net_realized_pnl_usd(self) -> float:
        return self.gross_realized_pnl_usd - self.cumulative_fees_usd

    def assert_double_entry_invariant(self) -> None:
        """Verifies `cash_usd + open_cost_basis == initial_cash_usd + net_realized_pnl`."""
        lhs = self.cash_usd + self.total_open_cost_basis_usd
        rhs = self.initial_cash_usd + self.net_realized_pnl_usd
        if abs(lhs - rhs) > 1e-6:
            raise AssertionError(
                f"Double-entry accounting drift: cash+basis={lhs:.8f} != initial+realized={rhs:.8f}"
            )

    def free_owned_contracts(self, venue: Venue, pair_id: str, side: OrderSide) -> int:
        """Owned `open_contracts` not already committed to active resting `SELL` orders."""
        pos = self.positions.get((venue, pair_id, side))
        owned = pos.open_contracts if pos else 0
        committed = sum(
            o.remaining_contracts
            for o in self._iter_active_orders_for_pair(pair_id)
            if o.venue == venue and o.side == side and o.action == OrderAction.SELL
        )
        return max(0, owned - committed)

    def market_exposure_usd(self, pair_id: str) -> float:
        """Open cost basis + resting order cash reserved on `pair_id`."""
        basis = sum(
            p.cost_basis_usd for (_v, pid, _s), p in self.positions.items() if pid == pair_id
        )
        resting = sum(o.reserved_cash_usd for o in self._iter_active_orders_for_pair(pair_id))
        return basis + resting

    def slate_exposure_usd(self, slate_id: str, slate_pair_ids: Optional[List[str]] = None) -> float:
        """Combined open cost basis + resting order cash across a correlated event slate."""
        allowed = set(slate_pair_ids or [])
        seen_oids: set[str] = set()
        resting = 0.0
        for bucket in self._active_orders_by_pair.values():
            for o in bucket.values():
                if (
                    o.status in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL)
                    and (o.slate_id == slate_id or o.pair_id in allowed)
                ):
                    seen_oids.add(o.order_id)
                    resting += o.reserved_cash_usd
        if not seen_oids and len(self.orders) <= 64:
            for o in self.orders.values():
                if (
                    o.status in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL)
                    and (o.slate_id == slate_id or o.pair_id in allowed)
                ):
                    resting += o.reserved_cash_usd
        basis = sum(
            p.cost_basis_usd
            for (_v, pid, _s), p in self.positions.items()
            if pid in allowed or pid.startswith(slate_id)
        )
        return basis + resting

    def true_slate_risk_usd(
        self,
        slate: Any,
        extra_intent: Optional[OrderIntent] = None,
        *,
        exclude_order_id: Optional[str] = None,
    ) -> float:
        """
        Computes exact worst-case adversarial clearinghouse loss across atomic strike outcomes
        `Omega` for an `EventSlateState` whenever every leg defines `strike_floor` and/or
        `strike_cap` (falling back safely to `slate_exposure_usd` otherwise).
        """
        legs_map = getattr(slate, "legs", None)
        slate_id = str(getattr(slate, "slate_id", ""))
        if not legs_map:
            base = self.slate_exposure_usd(slate_id)
            if exclude_order_id and exclude_order_id in self.orders:
                base = max(0.0, base - self.orders[exclude_order_id].reserved_cash_usd)
            if extra_intent is not None:
                base += self.estimate_order_cash_reservation(extra_intent)
            return round(base, 6)

        legs_list = list(legs_map.items())
        mut_ex = bool(getattr(slate, "mutually_exclusive", True))
        bounds: List[Tuple[float, float, str]] = []
        any_missing_strike = False
        has_continuous_macro_crypto = False
        for leg_id, sm in legs_list:
            inst = sm.instrument
            cat_up = str(getattr(inst, "category", "") or "").upper()
            if "MACRO" in cat_up or "CRYPTO" in cat_up:
                has_continuous_macro_crypto = True
            if inst.strike_floor is None and inst.strike_cap is None:
                any_missing_strike = True
                bounds.append((-math.inf, math.inf, leg_id))
                continue
            lo = float(inst.strike_floor) if inst.strike_floor is not None else -math.inf
            hi = float(inst.strike_cap) if inst.strike_cap is not None else math.inf
            if lo > hi:
                lo, hi = hi, lo
            bounds.append((lo, hi, leg_id))

        if any_missing_strike and not mut_ex:
            base = self.slate_exposure_usd(slate_id, [k for k, _ in legs_list])
            if exclude_order_id and exclude_order_id in self.orders:
                base = max(0.0, base - self.orders[exclude_order_id].reserved_cash_usd)
            if extra_intent is not None:
                base += self.estimate_order_cash_reservation(extra_intent)
            return round(base, 6)

        m_legs = len(bounds)
        state_vectors: List[Tuple[float, ...]] = []
        if mut_ex:
            for idx in range(m_legs):
                vec = tuple(1.0 if j == idx else 0.0 for j in range(m_legs))
                state_vectors.append(vec)
            if any_missing_strike:
                state_vectors.append(tuple(0.0 for _ in range(m_legs)))
            else:
                sorted_b = sorted(bounds, key=lambda item: (item[0], item[1]))
                covers_low = sorted_b[0][0] == -math.inf
                covers_high = sorted_b[-1][1] == math.inf
                has_gap = False
                for idx in range(len(sorted_b) - 1):
                    u_a = sorted_b[idx][1]
                    l_b = sorted_b[idx + 1][0]
                    if l_b <= u_a + 1e-9:
                        continue
                    if (
                        not has_continuous_macro_crypto
                        and math.isfinite(u_a)
                        and math.isfinite(l_b)
                        and abs(u_a - round(u_a)) <= 1e-9
                        and abs(l_b - round(l_b)) <= 1e-9
                        and (l_b - u_a) <= 1.0 + 1e-9
                    ):
                        continue
                    has_gap = True
                    break
                if not (covers_low and covers_high and not has_gap):
                    state_vectors.append(tuple(0.0 for _ in range(m_legs)))
        else:
            finite_pts = sorted(
                {
                    val
                    for lo, hi, _ in bounds
                    for val in (lo, hi)
                    if math.isfinite(val)
                }
            )
            test_omegas: List[float] = []
            if not finite_pts:
                test_omegas.append(0.0)
            else:
                test_omegas.append(finite_pts[0] - 1.0)
                for j, pt in enumerate(finite_pts):
                    test_omegas.extend((pt - 1e-6, pt, pt + 1e-6))
                    if j + 1 < len(finite_pts):
                        test_omegas.append(0.5 * (pt + finite_pts[j + 1]))
                test_omegas.append(finite_pts[-1] + 1.0)
            seen_vecs: set[Tuple[float, ...]] = set()
            for om in test_omegas:
                vec = tuple(
                    1.0 if (lo <= om <= hi) else 0.0
                    for lo, hi, _ in bounds
                )
                if vec not in seen_vecs:
                    seen_vecs.add(vec)
                    state_vectors.append(vec)

        leg_index = {leg_id: idx for idx, (_, _, leg_id) in enumerate(bounds)}
        allowed_ids = set(leg_index.keys())

        # Pre-gather open positions per leg
        open_leg_terms: List[Tuple[int, float, float]] = []
        unmapped_exposure = 0.0
        for (_venue, pid, side), pos in self.positions.items():
            if pos.open_contracts <= 0 and pos.cost_basis_usd <= 0.0:
                continue
            if pid in leg_index:
                idx = leg_index[pid]
                if side == OrderSide.YES:
                    open_leg_terms.append((idx, float(pos.open_contracts), -pos.cost_basis_usd))
                else:
                    # NO pays 1 - y_idx: `q * (1 - y) - basis = -q * y + (q - basis)`
                    open_leg_terms.append((idx, -float(pos.open_contracts), float(pos.open_contracts) - pos.cost_basis_usd))
            elif pid.startswith(slate_id):
                unmapped_exposure += pos.cost_basis_usd

        # Pre-gather active resting orders + extra_intent: `(leg_idx, action, side, px_usd, qty, rem_fee_usd)`
        order_specs: List[Tuple[int, OrderAction, OrderSide, float, int, float]] = []
        seen_oids: set[str] = set()
        active_candidates: List[OrderRecord] = []
        for bucket in self._active_orders_by_pair.values():
            active_candidates.extend(bucket.values())
        if not active_candidates and len(self.orders) <= 64:
            active_candidates.extend(self.orders.values())

        for o in active_candidates:
            if o.order_id in seen_oids or o.order_id == exclude_order_id:
                continue
            if o.status not in (OrderStatus.PENDING_NEW, OrderStatus.RESTING, OrderStatus.PARTIAL):
                continue
            if o.remaining_contracts <= 0:
                continue
            if o.pair_id not in leg_index and o.slate_id != slate_id:
                continue
            seen_oids.add(o.order_id)
            if o.pair_id not in leg_index:
                unmapped_exposure += o.reserved_cash_usd
                continue
            fp = self._fee_pair(o.pair_id)
            fee_px = (100.0 - o.limit_price_cents) if o.action == OrderAction.SELL else o.limit_price_cents
            rem_fee = (
                FeeEngine.maker_fee_usd(o.venue, fee_px, o.remaining_contracts, fp)
                if o.post_only
                else FeeEngine.taker_fee_usd(o.venue, fee_px, o.remaining_contracts, fp)
            )
            order_specs.append(
                (
                    leg_index[o.pair_id],
                    o.action,
                    o.side,
                    o.limit_price_cents / 100.0,
                    o.remaining_contracts,
                    rem_fee,
                )
            )

        if extra_intent is not None:
            if extra_intent.pair_id in leg_index:
                fp_ex = self._fee_pair(extra_intent.pair_id)
                fee_px_ex = (
                    (100.0 - extra_intent.limit_price_cents)
                    if extra_intent.action == OrderAction.SELL
                    else extra_intent.limit_price_cents
                )
                ex_fee = (
                    FeeEngine.maker_fee_usd(
                        extra_intent.venue, fee_px_ex, extra_intent.contracts, fp_ex
                    )
                    if extra_intent.post_only
                    else FeeEngine.taker_fee_usd(
                        extra_intent.venue, fee_px_ex, extra_intent.contracts, fp_ex
                    )
                )
                order_specs.append(
                    (
                        leg_index[extra_intent.pair_id],
                        extra_intent.action,
                        extra_intent.side,
                        extra_intent.limit_price_cents / 100.0,
                        extra_intent.contracts,
                        ex_fee,
                    )
                )
            else:
                unmapped_exposure += self.estimate_order_cash_reservation(extra_intent)

        max_loss = 0.0
        for y_vec in state_vectors:
            pnl_omega = 0.0
            for idx, coeff_y, const_term in open_leg_terms:
                pnl_omega += coeff_y * y_vec[idx] + const_term
            for idx, act, side, px_usd, qty, fee_usd in order_specs:
                v_side = y_vec[idx] if side == OrderSide.YES else (1.0 - y_vec[idx])
                if act == OrderAction.BUY:
                    d_pnl = float(qty) * (v_side - px_usd) - fee_usd
                else:
                    d_pnl = float(qty) * (px_usd - v_side) - fee_usd
                if d_pnl < 0.0:
                    pnl_omega += d_pnl
            loss_omega = max(0.0, -pnl_omega)
            if loss_omega > max_loss:
                max_loss = loss_omega

        return round(max_loss + unmapped_exposure, 6)

    def estimate_order_cash_reservation(self, intent: OrderIntent) -> float:
        """Computes upfront USD collateral locked when `intent` enters the OMS."""
        fp = self._fee_pair(intent.pair_id)
        if intent.action == OrderAction.SELL:
            free_owned = self.free_owned_contracts(intent.venue, intent.pair_id, intent.side)
            uncovered = max(0, intent.contracts - free_owned)
            if uncovered == 0:
                return 0.0
            # Uncovered SELL YES @ p is economically opening NO @ (100 - p)
            comp_cents = 100.0 - intent.limit_price_cents
            fee = (
                FeeEngine.maker_fee_usd(intent.venue, comp_cents, uncovered, fp)
                if intent.post_only
                else FeeEngine.taker_fee_usd(intent.venue, comp_cents, uncovered, fp)
            )
            return round((uncovered * comp_cents) / 100.0 + fee, 6)

        fee = (
            FeeEngine.maker_fee_usd(intent.venue, intent.limit_price_cents, intent.contracts, fp)
            if intent.post_only
            else FeeEngine.taker_fee_usd(intent.venue, intent.limit_price_cents, intent.contracts, fp)
        )
        return round((intent.contracts * intent.limit_price_cents) / 100.0 + fee, 6)

    def create_and_reserve_order(
        self,
        intent: OrderIntent,
        order_id: Optional[str] = None,
        status: OrderStatus = OrderStatus.PENDING_NEW,
        queue_ahead_contracts: float = 0.0,
        active_recv_ns: int = 0,
    ) -> OrderRecord:
        """Creates an `OrderRecord`, locks collateral if available, or rejects on insufficient cash."""
        oid = order_id or f"ORD-{uuid.uuid4().hex[:10].upper()}"
        req_cash = self.estimate_order_cash_reservation(intent)
        if req_cash > self.available_cash_usd + 1e-9:
            rej = OrderRecord(
                order_id=oid,
                client_order_id=intent.client_order_id,
                strategy_id=intent.strategy_id,
                pair_id=intent.pair_id,
                kalshi_ticker=intent.kalshi_ticker,
                venue=intent.venue,
                action=intent.action,
                side=intent.side,
                limit_price_cents=intent.limit_price_cents,
                requested_contracts=intent.contracts,
                filled_contracts=0,
                remaining_contracts=0,
                tif=intent.tif,
                post_only=intent.post_only,
                status=OrderStatus.REJECTED,
                reserved_cash_usd=0.0,
                queue_ahead_contracts=0.0,
                order_group_id=intent.order_group_id,
                slate_id=intent.slate_id,
                submitted_recv_ns=intent.submitted_recv_ns,
                active_recv_ns=active_recv_ns,
                updated_recv_ns=intent.submitted_recv_ns,
                reject_reason=f"INSUFFICIENT_CASH: need ${req_cash:.2f}, avail ${self.available_cash_usd:.2f}",
                rationale=intent.rationale,
            )
            self._sync_order_index(rej)
            self.store.upsert_order(rej)
            return rej

        self.reserved_cash_usd += req_cash
        rec = OrderRecord(
            order_id=oid,
            client_order_id=intent.client_order_id,
            strategy_id=intent.strategy_id,
            pair_id=intent.pair_id,
            kalshi_ticker=intent.kalshi_ticker,
            venue=intent.venue,
            action=intent.action,
            side=intent.side,
            limit_price_cents=intent.limit_price_cents,
            requested_contracts=intent.contracts,
            filled_contracts=0,
            remaining_contracts=intent.contracts,
            tif=intent.tif,
            post_only=intent.post_only,
            status=status,
            reserved_cash_usd=req_cash,
            queue_ahead_contracts=queue_ahead_contracts,
            order_group_id=intent.order_group_id,
            slate_id=intent.slate_id,
            submitted_recv_ns=intent.submitted_recv_ns,
            active_recv_ns=active_recv_ns,
            updated_recv_ns=intent.submitted_recv_ns,
            rationale=intent.rationale,
        )
        self._sync_order_index(rec)
        self.store.upsert_order(rec)
        return rec

    def release_order(
        self,
        order_id: str,
        terminal_status: OrderStatus,
        recv_ns: int,
        reason: str = "",
    ) -> Optional[OrderRecord]:
        """Cancels or rejects an active order and immediately unlocks its reserved collateral."""
        order = self.orders.get(order_id)
        if order is None:
            return None
        if order.reserved_cash_usd > 0.0:
            self.reserved_cash_usd = max(0.0, self.reserved_cash_usd - order.reserved_cash_usd)
            order.reserved_cash_usd = 0.0
        order.remaining_contracts = 0
        order.status = terminal_status
        order.updated_recv_ns = recv_ns
        if reason:
            order.reject_reason = reason
        self._sync_order_index(order)
        self.store.upsert_order(order)
        return order

    def record_fill(
        self,
        order_id: str,
        contracts: int,
        fill_price_cents: float,
        liquidity_role: LiquidityRole,
        fill_recv_ns: int,
        fill_id: Optional[str] = None,
    ) -> FillRecord:
        """
        Applies an execution fill (`MAKER` or `TAKER`), releasing proportional reserved cash,
        computing exact exchange fees, netting inventory, and asserting double-entry parity.
        """
        order = self.orders[order_id]
        if contracts <= 0 or contracts > order.remaining_contracts:
            raise ValueError(
                f"Invalid fill qty {contracts} on order {order_id} (remaining={order.remaining_contracts})"
            )

        pos_key = (order.venue, order.pair_id, order.side)
        opp_side = OrderSide.NO if order.side == OrderSide.YES else OrderSide.YES
        opp_key = (order.venue, order.pair_id, opp_side)
        had_pos = pos_key in self.positions
        had_opp = opp_key in self.positions
        snap_portfolio = (
            self.cash_usd,
            self.reserved_cash_usd,
            self.cumulative_fees_usd,
            self.gross_realized_pnl_usd,
        )
        snap_order = (
            order.reserved_cash_usd,
            order.filled_contracts,
            order.remaining_contracts,
            order.updated_recv_ns,
            order.status,
            order.exact_fee_accrued_usd,
            order.billed_fee_accrued_usd,
        )
        snap_pos = (
            (
                self.positions[pos_key].open_contracts,
                self.positions[pos_key].avg_entry_cents,
                self.positions[pos_key].cost_basis_usd,
                self.positions[pos_key].realized_pnl_usd,
                self.positions[pos_key].fees_paid_usd,
                self.positions[pos_key].updated_recv_ns,
            )
            if had_pos
            else None
        )
        snap_opp = (
            (
                self.positions[opp_key].open_contracts,
                self.positions[opp_key].avg_entry_cents,
                self.positions[opp_key].cost_basis_usd,
                self.positions[opp_key].realized_pnl_usd,
                self.positions[opp_key].fees_paid_usd,
                self.positions[opp_key].updated_recv_ns,
            )
            if had_opp
            else None
        )

        # 1. Release proportional collateral reservation for this slice
        slice_frac = float(contracts) / float(order.remaining_contracts)
        released_res = order.reserved_cash_usd * slice_frac
        self.reserved_cash_usd = max(0.0, self.reserved_cash_usd - released_res)
        order.reserved_cash_usd = max(0.0, order.reserved_cash_usd - released_res)
        order.filled_contracts += contracts
        order.remaining_contracts -= contracts
        order.updated_recv_ns = fill_recv_ns
        order.status = OrderStatus.FILLED if order.remaining_contracts == 0 else OrderStatus.PARTIAL
        if order.remaining_contracts == 0 and order.reserved_cash_usd > 0.0:
            self.reserved_cash_usd = max(0.0, self.reserved_cash_usd - order.reserved_cash_usd)
            order.reserved_cash_usd = 0.0

        # 2. Compute exact incremental fee via stateful per-order Fee Accumulator
        fp = self._fee_pair(order.pair_id)
        fee_usd, new_exact_fee, new_billed_fee = FeeEngine.incremental_order_fill_fee_usd(
            order.venue,
            fill_price_cents,
            contracts,
            liquidity_role,
            fp,
            exact_fee_accrued_usd=order.exact_fee_accrued_usd,
            billed_fee_accrued_usd=order.billed_fee_accrued_usd,
        )
        order.exact_fee_accrued_usd = new_exact_fee
        order.billed_fee_accrued_usd = new_billed_fee
        self.cumulative_fees_usd += fee_usd
        fill_price_usd = fill_price_cents / 100.0
        yes_price_cents = (
            fill_price_cents if order.side == OrderSide.YES else round(100.0 - fill_price_cents, 4)
        )

        pos = self.positions.setdefault(
            pos_key, PositionRecord(venue=order.venue, pair_id=order.pair_id, side=order.side)
        )
        opp_pos = self.positions.setdefault(
            opp_key, PositionRecord(venue=order.venue, pair_id=order.pair_id, side=opp_side)
        )

        realized_delta_net = -fee_usd

        if order.action == OrderAction.SELL:
            # Close owned inventory on `order.side` first
            closed_qty = min(contracts, pos.open_contracts)
            if closed_qty > 0:
                if closed_qty == pos.open_contracts:
                    retired_basis = pos.cost_basis_usd
                else:
                    retired_basis = (pos.cost_basis_usd / float(pos.open_contracts)) * closed_qty
                gross_pnl = closed_qty * fill_price_usd - retired_basis
                self.cash_usd += closed_qty * fill_price_usd
                pos.open_contracts -= closed_qty
                pos.cost_basis_usd = max(0.0, pos.cost_basis_usd - retired_basis)
                if pos.open_contracts == 0:
                    pos.avg_entry_cents = 0.0
                    pos.cost_basis_usd = 0.0
                pos.realized_pnl_usd += gross_pnl
                self.gross_realized_pnl_usd += gross_pnl
                realized_delta_net += gross_pnl

            # Any uncovered remainder opens opposing binary side at `(100 - fill_price_cents)`
            uncovered = contracts - closed_qty
            if uncovered > 0:
                comp_usd = 1.0 - fill_price_usd
                self.cash_usd -= uncovered * comp_usd
                opp_pos.cost_basis_usd += uncovered * comp_usd
                opp_pos.open_contracts += uncovered
                opp_pos.avg_entry_cents = (opp_pos.cost_basis_usd / opp_pos.open_contracts) * 100.0
                opp_pos.updated_recv_ns = fill_recv_ns

            self.cash_usd -= fee_usd
            pos.fees_paid_usd += fee_usd
            pos.updated_recv_ns = fill_recv_ns

        else:
            # OrderAction.BUY
            rem_buy = contracts
            # On Kalshi's single clearinghouse, holding opposing side nets 1 YES + 1 NO -> $1.00 cash immediately
            if order.venue == Venue.KALSHI and opp_pos.open_contracts > 0:
                netted_qty = min(rem_buy, opp_pos.open_contracts)
                if netted_qty == opp_pos.open_contracts:
                    retired_basis = opp_pos.cost_basis_usd
                else:
                    retired_basis = (opp_pos.cost_basis_usd / float(opp_pos.open_contracts)) * netted_qty
                gross_pnl = netted_qty * (1.0 - fill_price_usd) - retired_basis
                # Pay `fill_price_usd` and immediately receive `$1.00` clearinghouse settlement
                self.cash_usd += netted_qty * (1.0 - fill_price_usd)
                opp_pos.open_contracts -= netted_qty
                opp_pos.cost_basis_usd = max(0.0, opp_pos.cost_basis_usd - retired_basis)
                if opp_pos.open_contracts == 0:
                    opp_pos.avg_entry_cents = 0.0
                    opp_pos.cost_basis_usd = 0.0
                opp_pos.realized_pnl_usd += gross_pnl
                opp_pos.updated_recv_ns = fill_recv_ns
                self.gross_realized_pnl_usd += gross_pnl
                realized_delta_net += gross_pnl
                rem_buy -= netted_qty

            if rem_buy > 0:
                self.cash_usd -= rem_buy * fill_price_usd
                pos.cost_basis_usd += rem_buy * fill_price_usd
                pos.open_contracts += rem_buy
                pos.avg_entry_cents = (pos.cost_basis_usd / float(pos.open_contracts)) * 100.0

            self.cash_usd -= fee_usd
            pos.fees_paid_usd += fee_usd
            pos.updated_recv_ns = fill_recv_ns

        self.assert_double_entry_invariant()

        fill_rec = FillRecord(
            fill_id=fill_id or f"FILL-{uuid.uuid4().hex[:10].upper()}",
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            strategy_id=order.strategy_id,
            pair_id=order.pair_id,
            venue=order.venue,
            action=order.action,
            side=order.side,
            fill_price_cents=fill_price_cents,
            yes_price_cents=yes_price_cents,
            contracts=contracts,
            liquidity_role=liquidity_role,
            fee_usd=fee_usd,
            realized_pnl_delta_usd=realized_delta_net,
            fill_recv_ns=fill_recv_ns,
        )
        try:
            with self.store.transaction():
                self.store.upsert_order(order)
                self.store.insert_fill(fill_rec)
                self.store.upsert_position(pos)
                if opp_pos.updated_recv_ns == fill_recv_ns:
                    self.store.upsert_position(opp_pos)
        except Exception:
            (
                self.cash_usd,
                self.reserved_cash_usd,
                self.cumulative_fees_usd,
                self.gross_realized_pnl_usd,
            ) = snap_portfolio
            (
                order.reserved_cash_usd,
                order.filled_contracts,
                order.remaining_contracts,
                order.updated_recv_ns,
                order.status,
                order.exact_fee_accrued_usd,
                order.billed_fee_accrued_usd,
            ) = snap_order
            if snap_pos is not None:
                (
                    pos.open_contracts,
                    pos.avg_entry_cents,
                    pos.cost_basis_usd,
                    pos.realized_pnl_usd,
                    pos.fees_paid_usd,
                    pos.updated_recv_ns,
                ) = snap_pos
            else:
                self.positions.pop(pos_key, None)
            if snap_opp is not None:
                (
                    opp_pos.open_contracts,
                    opp_pos.avg_entry_cents,
                    opp_pos.cost_basis_usd,
                    opp_pos.realized_pnl_usd,
                    opp_pos.fees_paid_usd,
                    opp_pos.updated_recv_ns,
                ) = snap_opp
            else:
                self.positions.pop(opp_key, None)
            self._sync_order_index(order)
            raise
        self._sync_order_index(order)
        for listener in self._fill_listeners:
            listener(fill_rec)
        return fill_rec

    def apply_resolution(self, res: ResolutionEvent) -> float:
        """
        Sweeps all open `YES` and `NO` contracts on `(res.venue, res.pair_id)` at terminal
        settlement (`$1.00` winning side, `$0.00` losing side) and cancels resting orders.
        Returns net realized PnL delta generated at settlement.
        """
        res_key = (res.venue, res.pair_id)
        if res_key in self._resolved_markets:
            return 0.0
        self._resolved_markets.add(res_key)

        settled_pnl_delta = 0.0
        with self.store.transaction():
            # 1. Cancel any leftover resting orders on `(res.venue, res.pair_id)`
            for o in list(self._iter_active_orders_for_pair(res.pair_id)):
                if o.venue == res.venue:
                    self.release_order(o.order_id, OrderStatus.CANCELED, res.recv_ns, reason="MARKET_RESOLVED")

            for side in (OrderSide.YES, OrderSide.NO):
                pos = self.positions.get((res.venue, res.pair_id, side))
                if pos is None or pos.open_contracts == 0:
                    continue
                wins = (side == OrderSide.YES and res.outcome_yes == 1) or (
                    side == OrderSide.NO and res.outcome_yes == 0
                )
                payout_per_c = res.payout_per_contract_usd if wins else 0.0
                total_payout = pos.open_contracts * payout_per_c
                gross_pnl = total_payout - pos.cost_basis_usd

                self.cash_usd += total_payout
                self.gross_realized_pnl_usd += gross_pnl
                settled_pnl_delta += gross_pnl

                pos.realized_pnl_usd += gross_pnl
                pos.open_contracts = 0
                pos.avg_entry_cents = 0.0
                pos.cost_basis_usd = 0.0
                pos.updated_recv_ns = res.recv_ns
                self.store.upsert_position(pos)

            self.assert_double_entry_invariant()
            self.store.record_resolution(res, settled_pnl_delta)
            self.store.score_forecasts(res.pair_id, res.outcome_yes)
            self.store.score_pod_forecasts(res.pair_id, res.outcome_yes)
        return settled_pnl_delta

    def snapshot_equity(
        self,
        recv_ns: int,
        bus: Optional[UnifiedEventBus] = None,
        persist: bool = True,
    ) -> EquitySnapshot:
        """Computes mark-to-market equity across all open positions and optionally logs to SQLite."""
        unrealized = 0.0
        for (venue, pair_id, side), pos in self.positions.items():
            if pos.open_contracts <= 0:
                continue
            mark_cents = pos.avg_entry_cents
            if bus is not None:
                book = bus.resolve_book(pair_id, venue)
                if book is not None and book.mid_yes_cents is not None:
                    mark_cents = (
                        book.mid_yes_cents
                        if side == OrderSide.YES
                        else (100.0 - book.mid_yes_cents)
                    )
            mtm_val = (pos.open_contracts * mark_cents) / 100.0
            unrealized += mtm_val - pos.cost_basis_usd

        open_basis = self.total_open_cost_basis_usd
        total_eq = self.cash_usd + open_basis + unrealized
        snap = EquitySnapshot(
            recv_ns=recv_ns,
            total_cash_usd=round(self.cash_usd, 6),
            reserved_order_cash_usd=round(self.reserved_cash_usd, 6),
            available_cash_usd=round(self.available_cash_usd, 6),
            open_cost_basis_usd=round(open_basis, 6),
            unrealized_mtm_pnl_usd=round(unrealized, 6),
            net_realized_pnl_usd=round(self.net_realized_pnl_usd, 6),
            cumulative_fees_usd=round(self.cumulative_fees_usd, 6),
            total_equity_usd=round(total_eq, 6),
        )
        if persist:
            self.store.insert_equity_snapshot(snap)
        return snap
