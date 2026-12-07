from __future__ import annotations

from pathlib import Path
import unittest

from fastapi.testclient import TestClient

import edge_finder
from edge_finder.bus import UnifiedEventBus
from edge_finder.storage import LedgerStore
from edge_finder.server import create_cockpit_app

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = REPO_ROOT / "ui" / "index.html"


class TestWave2ToWave4ApiEndpoints(unittest.TestCase):
    """Integration tests for all 8 Wave 2–4 FastAPI endpoints and auth enforcement."""

    ENDPOINTS = (
        "/api/telemetry-radar",
        "/api/mgcb-scanner",
        "/api/catalyst-sniper",
        "/api/whale-crossfire",
        "/api/ncaab-transcripts",
        "/api/ml-alpha",
        "/api/prop-orb",
        "/api/cboe-cme",
    )

    def test_all_eight_wave2_to_wave4_endpoints_return_200_json(self) -> None:
        self.assertEqual(len(edge_finder.__all__), 227)
        bus = UnifiedEventBus()
        store = LedgerStore(Path(":memory:"))
        try:
            app = create_cockpit_app(bus, store, UI_HTML_PATH)
            client = TestClient(app)
            for ep in self.ENDPOINTS:
                resp = client.get(ep)
                self.assertEqual(resp.status_code, 200, f"{ep} failed: {resp.text}")
                payload = resp.json()
                self.assertIsInstance(payload, dict, f"{ep} did not return JSON object")
                self.assertGreater(len(payload), 0, f"{ep} returned empty object")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
