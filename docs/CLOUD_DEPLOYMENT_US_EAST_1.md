# MFAMS Edge Finder v4.5 — Hardened `us-east-1` Cloud Deployment & Kalshi LIP / DMM Runbook

Step-by-step operational guide for deploying the **24/7 Hybrid Cloud Trader (`v4.5` + `mfams_fastcore v0.9.0`, building on `v4.1`–`v4.4` container/healthz hardening)** in Northern Virginia (`us-east-1` / `Ashburn, VA` — `1–3ms` fiber RTT to Kalshi, Coinbase, and NOAA/SEC CDNs) for **\$0–\$5/mo**, enforcing non-root read-only containers, zombie-daemon `/api/healthz` `HTTP 503` (`"degraded_daemon_crashed"`) liveness & `MFAMS_COCKPIT_API_TOKEN` security, bridging `mfams-shared-net` (`/api/sister-bridge`) with sister container `MFAMS-Equities-Desk` (`Port 8001`), wiring **Discord Webhook** emergency & fill alerts, viewing **Cockpit UI** safely on your laptop over an SSH loopback tunnel, and compiling your 60-day **Designated Market Maker (`DMM`)** application packet.

---

## 1. Why Hybrid (`us-east-1` Daemon + Laptop SSH Cockpit)?

| Dimension | Laptop / Dorm Wi-Fi Only | Hybrid `us-east-1` Docker + Laptop SSH Tunnel |
| :--- | :--- | :--- |
| **Wire RTT to Kalshi (`external-api.kalshi.com`)** | `35–85 ms` + Wi-Fi packet jitter | **`1.2–3.0 ms`** datacenter fiber |
| **Passive Maker Quote Safety (`post_only`)** | Closing laptop lid leaves quotes unmonitored | **24/7 uninterrupted** `VPIN` pulls + Kalshi `order_groups` 15s hardware brake |
| **Kalshi `LIP` `1/5th` Snapshot Capture** | Misses overnight `1/s` snapshots | Captures **all `86,400` daily `1/s` snapshots** continuously |
| **Attack Surface (`/api/kill-switch`)** | Localhost | Bound strictly to `127.0.0.1:8000` on VPS — **zero public HTTP ports exposed** |
| **Monthly Infrastructure Cost** | \$0 | **\$0.00/mo** (`.edu` Azure / AWS Free Tier / Oracle Ashburn) or **\$5.00/mo flat** (AWS Lightsail `us-east-1`) |

---

## 2. Provisioning an Ashburn / `us-east-1` Host (\$0–\$5/mo Student Guide)

Pick **one** of these Northern Virginia (`Ashburn, VA`) hosts so your multi-stage container (`rust:1.83-slim-bookworm` -> hardened `python:3.12-slim-bookworm`, `read_only: true`, `/api/healthz` liveness probe — runs on both `x86_64` and `ARM64`) sits inside the same metro fiber ring as Kalshi and Coinbase:

1. **Azure for Students (`East US` — Virginia) — \$0.00/mo (No Credit Card Required)**
   - Verify with your `.edu` email via GitHub Student Developer Pack / Azure for Students to receive **\$100 credit + 12 months of free Linux VM (`B1s` / `B2pts v2`)** with **zero credit card on file** (impossible to get an accidental bill).
2. **AWS EC2 Free Tier (`us-east-1` N. Virginia) — \$0.00/mo for 12 Months**
   - Includes `750 hrs/mo` of `t3.micro` / `t4g.small` compute **plus `750 hrs/mo` of 1 public IPv4 address** (warning: keep **only 1** instance/IP running so you don't trigger AWS's \$3.65/mo extra IPv4 fee, and set a \$1 AWS Budget alert).
   - **Security Group rule**: Allow **ONLY Inbound TCP `22` (SSH)**. **Do NOT open port `8000` publicly** — `docker-compose.yml` binds `127.0.0.1:8000:8000` for SSH port-forwarding.
3. **Oracle Cloud Always Free (`us-ashburn-1`) — \$0.00/mo Forever**
   - Up to `2 Ampere A1 OCPUs + 12 GB RAM` in Ashburn (`VM.Standard.A1.Flex`) at \$0 forever (subject to Ashburn free-tier host availability).
4. **AWS Lightsail (`us-east-1` Virginia, `1 GB RAM / 2 vCPU`) — \$5.00/mo Flat**
   - Best paid backup if free tiers are full: fixed **\$5.00/mo** bundle (includes static IPv4 + `2 TB` transfer, unlike raw EC2 metered bandwidth).

SSH into the fresh Ubuntu server and install Docker Engine + Compose plugin:

```bash
ssh ubuntu@<your-us-east-1-ip>

sudo apt-get update && sudo apt-get install -y ca-certificates curl git python3
# Recommended on 1 GB RAM VMs (t3.micro / Lightsail) so initial Rust PyO3 wheel build never OOMs:
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
newgrp docker
```

---

## 3. Cloning, Mounting Read-Only `Ed25519` Keys (`uid 10001`) & Configuring `.env`

```bash
git clone https://github.com/alexsvin-uofm/MFAMS-Edge-Finder.git
cd MFAMS-Edge-Finder

mkdir -p data/ticks keys
cp .env.example .env
chmod 600 .env
```

### 3.1 Generate / Copy Your Kalshi API Keys (`DEMO` First!) & Set Container UID Ownership
1. Log into `https://demo.kalshi.co` (Sandbox) -> **Account & Security -> API Keys -> Create Key** (disable withdrawal scope on production keys!).
2. Save the private key onto your VPS at `./keys/kalshi_demo_ed25519.pem`, then assign ownership of `./data` and `./keys` to the hardened container's non-root `mfams` user (`uid 10001`):
   ```bash
   sudo chown -R 10001:10001 data keys
   sudo chmod 700 data data/ticks keys
   sudo chmod 400 keys/*.pem
   ```
   - `docker-compose.yml` runs as `uid 10001` with `read_only: true` and `cap_drop: [ALL]`, mounting `./keys:/app/keys:ro` **read-only**, while `load_and_audit_private_key()` rejects world/group-readable `.pem` files (`0644`).

### 3.2 Create Your Discord Alert Webhook (30 Seconds)
1. In your private MFAMS Discord server, open **Channel Settings -> Integrations -> Webhooks -> New Webhook**.
2. Copy the Webhook URL and paste it into `.env`:
   - `DiscordAlertNotifier` enforces a `25 msg / 60s` rolling token bucket and **reserves `5` emergency tokens exclusively for `P0_CRITICAL` `@here` kill-switch alerts** so a burst of maker fills can never HTTP-429-starve an emergency halt notification.

### 3.3 Recommended Stage-0 `.env` (`SHADOW_PAPER` — \$0 Real Risk)

Generate a strong `>= 24`-char `MFAMS_COCKPIT_API_TOKEN` (`python3 -c "import secrets; print(secrets.token_urlsafe(32))"`) and add it to `.env`:

```ini
MFAMS_COCKPIT_API_TOKEN=<paste-32-byte-random-token>
MFAMS_DAEMON_MODE=SHADOW_PAPER
CLOUD_REGION=us-east-1
MFAMS_BANKROLL_USD=2500
MFAMS_REBATE_REGIME=KALSHI_CLIFF_COMBO_LEG
MFAMS_CLIP_CONTRACTS=25
MFAMS_LIP_TARGET_SIZE=1000
MFAMS_LIP_DAILY_POOL_USD=180
MFAMS_ORDER_GROUP_15S=150
# Populate real active Kalshi tickers before switching MFAMS_DAEMON_MODE to KALSHI_DEMO or KALSHI_LIVE_CANARY:
MFAMS_KALSHI_TICKERS=
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
KALSHI_ALLOW_LIVE_MONEY=false
```

### 3.4 `$100` Personal Canary `.env` Override (`$0`-Maker-Fee `M = 0` Series)
When running with a **`$100` personal micro-canary**, override these four keys in `.env` so `LipTruncationAndCongruenceOptimizer` concentrates `100%` of active margin onto **1** `$0`-maker-fee (`M = 0`) weather/macro market with `C ≡ 0 (mod 4)` clip sizing (staying safely above Kalshi's `$1.00` `LIP` daily payout truncation floor):

```ini
MFAMS_BANKROLL_USD=100
MFAMS_REBATE_REGIME=KALSHI_STANDARD_ZERO_FEE
MFAMS_CLIP_CONTRACTS=4
# Concentrate on 1 active $0-maker-fee LIP weather/macro ticker:
MFAMS_KALSHI_TICKERS=KXHIGHCHI-26DEC01-T40:WEATHER
```

---

## 4. Launching the 24/7 Container & Side-by-Side Dual-Desk (`Port 8000 + Port 8001`)

### On the `us-east-1` Server (`Port 8000` Kalshi Desk):
```bash
# Build & launch in detached 24/7 mode (auto-restarts on host reboot)
docker compose up -d --build

# Verify container health & inspect logs (`/api/healthz` returns 200 active/halted_safe, or 503 if background daemon task crashes)
docker compose ps
docker compose logs -f mfams-trader
```

### Side-by-Side Dual-Desk (`Port 8000` + `Port 8001`) via `mfams-shared-net`
`docker-compose.yml` creates a dedicated bridge network named **`mfams-shared-net`** and registers network aliases `mfams-edge-finder` and `mfams-trader` (with `allowed_hosts_set()` automatically trusting `mfams-edge-finder` and `mfams-trader` inside Docker while keeping host ports `8000` and `8001` bound strictly to `127.0.0.1`).
- **Combined Memory Budget**: Running both containers side-by-side uses **`~1.1–1.5 GB` combined steady-state RAM** (keep the `2 GB` `/swapfile` from Step 2 enabled on `1–2 GB` VMs).
- Copy-pasteable launch block for sister container **`MFAMS-Equities-Desk` (`Port 8001`)** on the same VPS:
  ```bash
  cd ~/MFAMS-Equities-Desk
  mkdir -p data/bars && sudo chown -R 10001:10001 data && sudo chmod 700 data
  cp .env.example .env && chmod 600 .env
  # In ~/MFAMS-Equities-Desk/.env, point the cross-desk bridge at mfams-edge-finder on mfams-shared-net:
  #   MFAMS_SISTER_KALSHI_HOST=mfams-edge-finder
  #   MFAMS_SISTER_KALSHI_URL=http://mfams-edge-finder:8000/api/sister-bridge
  #   MFAMS_SISTER_KALSHI_TOKEN=<exact same token as MFAMS_COCKPIT_API_TOKEN in MFAMS-Edge-Finder/.env>
  docker compose up -d --build
  ```

### On Your Windows / Mac Laptop (PowerShell or Terminal):
Open a single SSH loopback tunnel forwarding both `8000` (Kalshi & Microstructure Cockpit) and `8001` (Sister Equities & Options Desk):

```powershell
ssh -N -L 8000:127.0.0.1:8000 -L 8001:127.0.0.1:8001 ubuntu@<your-us-east-1-ip>
```

Now open `http://127.0.0.1:8000` (and `http://127.0.0.1:8001`) in your laptop browser:
- **Topbar Safety Telemetry (Port `8000` & Port `8001`)**: On Port `8000`, monitor live resting margin utilization on `#topbar-reserve-chip` (`RESERVE: X%`), live Murphy Brier Skill Score on `#topbar-bss-chip` (`BSS: +X.XX` / `BSS: N/A`), and the 2-step `#btn-topbar-kill-arm` (`ARM HALT` -> `CONFIRM HALT`) hardware-style safety switch. On sister Port `8001` (`MFAMS-Equities-Desk`), verify the `92.5%` (`-7.5%`) Hard IC Principal Floor cushion on `#floor-cushion-badge` and live broker reconciliation / wire provenance on `#recon-provenance-badge`.
- Click **`Compounding & 0DTE`** -> **`LIP Shield & Cloud`** subtab to inspect live `1/5th Target Size` Reference Prices, cannon-fodder queue shields, accrued `LIP` + `CLIFF` rebates, and `DMM` readiness.
- Click **`Send Test Discord Embed`** to verify end-to-end Discord delivery.
- Open **`Execution & Pool`** -> click **`Trigger Emergency Kill Switch (Order-Group Brake)`** (or double-confirm `#btn-topbar-kill-arm` in the header) at any time to fire `/api/kill-switch` over your encrypted SSH tunnel.

### Graceful Container Updates (`SIGTERM` Quote Drain)
Whenever you `git pull` new strategy code and redeploy:
```bash
git pull
docker compose up -d --build
```
Docker sends `SIGTERM` with `stop_grace_period: 20s`. `CloudTraderDaemon.graceful_shutdown()` **automatically cancels all resting orders FIRST**, flushes buffered Zstd Parquet ticks (`./data/ticks/`), posts a shutdown `DMM` scorecard digest to Discord, and closes the SQLite WAL (`./data/ledger.db`). Upon restart, `_recover_sqlite_state()` reloads open positions and active orders while preserving exact double-entry accounting parity.

---

## 5. Strategy Playbook: Exploiting Kalshi `LIP` (`1/5th` Shield) -> `CLIFF` -> Formal `DMM`

### Phase A — Day 1 Open Access (`LIP` + `CLIFF` + Standard `M = 0` Series)
Every verified US Kalshi account is **automatically enrolled** in Kalshi's **Liquidity Incentive Program (`LIP`, Rule 3.13(f))** with zero application or minimum net worth:
1. **`1/5th Target Size` Queue Shielding**: Kalshi samples books once per second (`1/s`) and sets the `Reference Price` where cumulative depth reaches **`20%` (`1/5th`) of `Target Size`**, NOT at the Level-1 Best Bid/Ask. `LipOptimalPlacementEngine` parks our passive `post_only` `BUY YES` and `BUY NO` quotes right at the `1/5th` Reference Price — earning **`100%` (`d = 0`) reward weight** while `100+` contracts of top-of-book cannon fodder absorb small informed sweeps ahead of us.
2. **Complete-Set Rebate Stacking**: Whenever `BUY YES @ bid_yes` and `BUY NO @ bid_no` (`bid_yes + bid_no < 100c`) both fill against impatient retail takers, Kalshi's clearinghouse automatically nets `1 YES + 1 NO -> $1.00` cash immediately, locking `100 - (bid_yes + bid_no)` cents of spread plus **`CLIFF` parlay leg taker-fee rebates** (or **`$0` maker fees** on standard `M = 0` weather/econ series).

### Phase B — Safe 3-Stage Promotion Gate
1. **Stage 1 (`SHADOW_PAPER` — 7 Days)**: Run `MFAMS_DAEMON_MODE=SHADOW_PAPER` streaming live Kalshi + Polymarket + NOAA/BRTI feeds into `SimulatedBroker` and `ParquetTickRecorder`. Confirm `ready_for_canary=True` across all 7 Shadow Desk gates.
2. **Stage 2 (`KALSHI_DEMO` — 14 Days)**: Switch `.env` to `MFAMS_DAEMON_MODE=KALSHI_DEMO` with `KALSHI_DEMO_KEY_ID`. Verify `order_groups` 15-second fill brakes, `amend_order` queue preservation, and zero sequence/reconciliation drift on `demo.kalshi.co`.
3. **Stage 3 (`KALSHI_LIVE_CANARY` — \$750–\$2,500 Pool)**: Only after Stages 1–2 pass and `python run_cockpit.py security-audit` reports `OverallSecure=True`, ensure `MFAMS_COCKPIT_API_TOKEN` (`>= 24` chars) is set in `.env`, then set `MFAMS_DAEMON_MODE=KALSHI_LIVE_CANARY` and `KALSHI_ALLOW_LIVE_MONEY=true` (`assert_safe_bind_host` and `CloudTraderDaemon` raise a hard `PermissionError` if either safety gate is missing).

### Phase C — 60-Day Formal Designated Market Maker (`DMM`) Application
After 30–60 days of clean live quoting, export your `MarketMakerApplicationScorecard`:
```bash
python run_cockpit.py lip-backtest --json
# Or query your live daemon over SSH tunnel (passing X-MFAMS-Token when configured):
curl -s -H "X-MFAMS-Token: $MFAMS_COCKPIT_API_TOKEN" http://127.0.0.1:8000/api/cloud-status | python -m json.tool
```
Submit the exported metrics (`two_sided_uptime_pct >= 70%`, `queue_shielded_quote_pct`, `cancel_to_fill_ratio <= 8.0`, positive `+10s`/`+5m` post-fill markouts, and zero `STP` self-trade incidents) to Kalshi's Liquidity Desk to apply for a formal **Market Maker Agreement** (**100% fee waivers** across `M = 1` sports/index series + direct LP stipend auctions).
