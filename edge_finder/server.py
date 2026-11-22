# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // FASTAPI LOCAL UI & WEBSOCKET BRIDGE       ·░▒▓ ║
# ║ ──── Serves Cloud-Light UI + Streams Live L2 & Paper Ledger State   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Local FastAPI HTTP + WebSocket Push Server (`http://127.0.0.1:8000`).

WHY A LOCAL PYTHON BRIDGE IS REQUIRED
-------------------------------------
Browser JavaScript (`new WebSocket(url)`) cannot attach custom HTTP Upgrade headers such as
`KALSHI-ACCESS-KEY` / `KALSHI-ACCESS-SIGNATURE`, nor should Ed25519/RSA private keys ever be
exposed inside frontend HTML. Instead:
  1. Python (`LiveIngestorSupervisor` or `ParquetReplayReader`) owns all exchange credentials,
     L2 book reconstruction, Parquet persistence, and SQLite WAL paper-trade execution.
  2. `create_cockpit_app` attaches `_broadcast_on_bus` as a standard subscriber on
     `UnifiedEventBus`, pushing pre-computed L2 top-5 ladders, net-of-fee VWAP quotes, and
     idempotent paper-trade receipts over `ws://127.0.0.1:8000/ws` to `ui/index.html`.
  3. Dead/closed browser tabs are evicted non-fatally during broadcast so UI disconnects can
     never interrupt tick recording or strategy execution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .bus import MarketEvent, UnifiedEventBus
from .orderbook import CrossVenueBookPair
from .storage import LedgerStore


def create_cockpit_app(
    bus: UnifiedEventBus,
    ledger: LedgerStore,
    ui_html_path: Path,
    default_clip: int = 50,
) -> FastAPI:
    """
    Builds the local FastAPI application serving:
      - `GET /`          -> Single-file progressive-disclosure Cockpit UI (`ui/index.html`)
      - `GET /api/state` -> Instant JSON snapshot of all L2 books + recent paper trades
      - `WS  /ws`        -> Live push stream triggered on every `UnifiedEventBus` event
    """
    app = FastAPI(title="MFAMS Edge Finder Local Bridge", version="1.0.0")
    clients: Set[WebSocket] = set()

    def build_state_snapshot() -> Dict[str, object]:
        """Serializes top-5 L2 ladders, net VWAP edge, and top-50 SQLite paper trades for the UI."""
        markets_out: List[Dict[str, object]] = []
        for pid, bp in bus.books.items():
            quote = bp.best_arbitrage_quote(default_clip, bp.kalshi_book.last_recv_ns)
            markets_out.append(
                {
                    "pair_id": pid,
                    "title": bp.pair.title,
                    "category": bp.pair.category,
                    "rule_verified": bp.pair.rule_verified,
                    "kalshi_mid": bp.kalshi_book.mid_yes_cents,
                    "poly_mid": bp.poly_book.mid_yes_cents,
                    # Top 5 Kalshi YES asks paired against Polymarket synthetic NO asks (`100 - YES_bid`)
                    "kalshi_asks": bp.kalshi_book.top_yes_asks(5),
                    "poly_no_asks": bp.poly_book.top_no_asks(5),
                    "net_edge_cents": round(quote.net_edge_cents, 2) if quote else None,
                    "total_fee_cents": round(quote.total_fee_cents, 2) if quote else None,
                }
            )
        return {
            "type": "STATE_SNAPSHOT",
            "events_processed": bus.events_processed,
            "markets": markets_out,
            "trades": ledger.list_trades()[:50],
        }

    async def _broadcast_on_bus(_event: MarketEvent, _bp: CrossVenueBookPair) -> None:
        """
        EventBus subscriber callback: fans out `STATE_SNAPSHOT` only when >= 1 browser tab is
        connected (zero JSON serialization overhead during headless backtests).
        """
        if not clients:
            return
        payload = json.dumps(build_state_snapshot())
        stale: List[WebSocket] = []
        for ws in list(clients):
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for s in stale:
            clients.discard(s)

    bus.subscribe(_broadcast_on_bus)

    @app.get("/")
    async def serve_ui() -> FileResponse:
        """Serves the Cloud-Light / Slate-Dark Cockpit UI."""
        return FileResponse(str(ui_html_path))

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        """REST fallback for polling or debugging current engine state."""
        return JSONResponse(build_state_snapshot())

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        """Hydrates newly connected browser tabs immediately, then keeps socket open for pushes."""
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_text(json.dumps(build_state_snapshot()))
            while True:
                # Keep receive loop alive to detect client-initiated close frames cleanly
                await ws.receive_text()
        except WebSocketDisconnect:
            clients.discard(ws)

    return app
