# MFAMS Teammate Onboarding Guide (`DX-01`)

Welcome to **MFAMS Edge Finder** (`Port 8000`). This guide gets new analysts and engineers from zero to safely testing and shipping custom strategy pods under `strategies_custom/` without touching core engine files or breaking CI invariants.

---

## 1. Quickstart & Virtualenv Setup

Always run commands from the repository root using the project `.venv` (not global Python/Miniconda):

### Windows (PowerShell)
```powershell
Set-Location C:\Users\alexa\MFAMS-Edge-Finder
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Core Verification & CI Smoke Commands
```powershell
# Full offline test suite (matches .github/workflows/ci.yml)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Pre-flight cybersecurity & secret posture audit
.\.venv\Scripts\python.exe run_cockpit.py security-audit --json

# Core CLI smoke commands
.\.venv\Scripts\python.exe run_cockpit.py allocate --bankroll 10000 --hours 400
.\.venv\Scripts\python.exe run_cockpit.py lab
.\.venv\Scripts\python.exe run_cockpit.py backtest --bankroll 10000 --latency-ms 50
.\.venv\Scripts\python.exe run_cockpit.py validate --bankroll 10000 --trials 5
.\.venv\Scripts\python.exe run_cockpit.py pool --bankroll 10000
.\.venv\Scripts\python.exe run_cockpit.py quant-radar --bankroll 10000
```

---

## 2. Dual-Desk Architecture, `.env` Safety & Michigan Geofence

- **Dual-Desk Overview**:
  - **Port `8000` (`MFAMS-Edge-Finder`)**: Prediction markets (`Kalshi` + read-only `Polymarket` L2, `Pod1`–`Pod6`, `AL-08`, `LIP` rebate maker, `AutonomousShadowDesk`, `CloudTraderDaemon`).
  - **Port `8001` (`MFAMS-Equities-Desk`)**: Sister equities, options, and micro-futures desk bridged via `/api/sister-bridge`.
- **Secrets & `.env` Safety**:
  - **NEVER** read, print, log, or commit `.env*`, `*.pem`, `keys/`, or API credentials.
  - Keep `KALSHI_ALLOW_LIVE_MONEY=false` locally; develop and backtest exclusively in `LIVE_SHADOW` / `SHADOW_PAPER` or `KALSHI_DEMO` (`demo.kalshi.co`).
  - Keep `ui/index.html` offline-pure (zero external CDN tags) and never bind `0.0.0.0` without a `>= 24`-char `MFAMS_COCKPIT_API_TOKEN`.
- **Michigan Legal Geofence (*KalshiEX LLC v. Schuler*, 6th Cir., Sept 2026)**:
  - **NEVER** place sports orders (`Pod2`, `P1-16`, `SPORTS`/`NCAAB`/`NBA`/`NFL`/`MLB`/`NHL`/`PGA` contracts, or sports parlays/MVE) on Kalshi or Polymarket from Michigan.
  - Sports feeds may only be consumed **read-only** inside Michigan (non-sports Kalshi series — Weather, Alt-Data, CPI, Earnings Mentions, BTC 15m, `KXINX`, Civic — are legal in MI).

---

## 3. Zero-Core-Edit `strategies_custom/*.py` Pod Contract

You do **NOT** need to edit `edge_finder/pod_runners.py`, `edge_finder/shadow_desk.py`, or `edge_finder/__init__.py` to add a new strategy.

1. Copy `strategies_custom/_template_custom_pod.py` to `strategies_custom/<your_pod_name>.py`.
   - Files starting with `_` (like `_template_custom_pod.py` or `__init__.py`) are ignored by the loader.
2. Define a class in that module with:
   - `STRATEGY_ID`: non-empty `str`, `<= 64` characters, no whitespace, and **must not** collide with core IDs (`POD1_COUNTER_SLATE`, `POD2_NCAAB_PORTAL_MAKER`, `POD3_EARNINGS_MENTION`, `POD4_WEATHER_ASOS`, `POD5_TWAP_LADDER`, `POD6_ALTDATA_CLIFF_MAKER`, `AL08_*`, `LIP_*`, etc.) or another custom pod.
   - `ENABLED = True` (set `ENABLED = False` to disable cleanly without deleting your file).
   - `__init__(self, broker: BrokerPort, portfolio: PortfolioLedger)` (positional or keyword `(broker, portfolio)` verified via `inspect.signature`).
   - `on_event(self, event: MarketEvent, state: BookTopology)` (either synchronous `def` or `async def`).
3. **Why `edge_finder/__init__.py` MUST Stay Untouched (`227` Exports)**:
   - CI tests (`tests/test_ui_server.py`, `tests/test_v45_queue_shield_shadow_calibration.py`) strictly assert `len(edge_finder.__all__) == 227` and `len(set(edge_finder.__all__)) == 227`.
   - Custom pods live strictly in `strategies_custom/*.py` and are auto-discovered at runtime by `edge_finder/custom_pod_loader.py`. Never add custom pod imports or exports to `edge_finder/__init__.py`.
4. **Safety Guarantees Built Into `edge_finder/custom_pod_loader.py`**:
   - **Symlink & Path-Traversal Guard**: Rejects symlinks and any resolved path outside `strategies_custom/`.
   - **File Size Cap**: Rejects files `> 512 KiB`.
   - **`RiskGuardian` Routing**: Pods always receive the `RiskGuardian`-wrapped `broker` (`2%` single-market cap, `6%` slate cap, `3%` daily DD kill switch, VPIN pulls), never an unwrapped `KalshiExecutionClient`.
   - **`SafeCustomPodAdapter` Circuit Breaker**: Isolates exceptions per event so a buggy pod never crashes `UnifiedEventBus` or core pods, tripping a per-pod circuit breaker after `5` consecutive errors.

---

## 4. Testing Locally & Writing Unit Tests

### Inspect Discovered Pods (Zero Execution / AST-Only)
```powershell
.\.venv\Scripts\python.exe run_cockpit.py shadow --list-custom-pods
.\.venv\Scripts\python.exe run_cockpit.py shadow --list-custom-pods --json
```

### Run Shadow Replay With Custom Pods Enabled
```powershell
.\.venv\Scripts\python.exe run_cockpit.py shadow --custom-pods --bankroll-usd 10000
```

### Writing Offline Unit Tests (`tests/`)
Add a deterministic test file `tests/test_<your_pod>.py` using:
- `UnifiedEventBus`, `SimulatedBroker`, `RiskGuardian`, `LedgerStore(Path(tmp) / "test.db")`, `PortfolioLedger`
- Synthetic `L2SnapshotEvent`, `L2DeltaEvent`, `TelemetryEvent` (`published_ts_ms >= observed_ts_ms`), and `ResolutionEvent`
- `discover_and_instantiate_custom_pods(guardian, portfolio)` from `edge_finder.custom_pod_loader`

Run your test suite + architecture checks:
```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_dx01_custom_pod_loader tests.test_architecture -v
```

---

## 5. PR & CI Verification Checklist

Before opening a pull request:

- [ ] `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` passes with `0` failures and `0` errors.
- [ ] `git diff -- edge_finder/__init__.py` is **empty** (`len(edge_finder.__all__) == 227`).
- [ ] `.\.venv\Scripts\python.exe run_cockpit.py security-audit --json` passes.
- [ ] If `ui/index.html` was ever inspected/touched, line `874` is intact, zero duplicate `id="..."` attributes exist, zero external CDN tags exist, and `node --check` passes on the extracted `<script>`.
- [ ] `git status --short` contains **no** `.env*`, `*.pem`, `keys/`, `data/*.db`, or scratch temp files.
- [ ] Custom pod respects `FidelityTier.BAR_1M_SYNTH` guard, `RiskGuardian` routing, and the Michigan sports geofence.
