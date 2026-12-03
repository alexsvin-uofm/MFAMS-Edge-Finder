# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // MULTI-STAGE RUST PYO3 + HARDENED RUNTIME  ·░▒▓ ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Stage 1: Compile Native `mfams_fastcore` Rust PyO3 Wheel (`abi3-py311`) ──
FROM rust:1.83-slim-bookworm AS rust-builder

ENV PYO3_NO_PYTHON=1
WORKDIR /build/rust_fastcore
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip && \
    rm -rf /var/lib/apt/lists/* && \
    pip3 install --no-cache-dir --break-system-packages "maturin>=1.7,<2.0"

COPY rust_fastcore/Cargo.toml rust_fastcore/pyproject.toml ./
RUN mkdir -p src && \
    printf 'use pyo3::prelude::*;\n#[pymodule]\nfn mfams_fastcore(_m: &Bound<\x27_, PyModule>) -> PyResult<()> { Ok(()) }\n' > src/lib.rs && \
    maturin build --release --compatibility off --out /tmp/dummy_wheels && \
    rm -rf /tmp/dummy_wheels target/release/.fingerprint/mfams_fastcore* target/release/deps/*mfams_fastcore* target/release/libmfams_fastcore*

COPY rust_fastcore/src ./src
RUN touch src/lib.rs && \
    maturin build --release --strip --compatibility off --out /wheels

# ── Stage 2: Hardened Non-Root Read-Only Runtime (`python:3.12-slim-bookworm`) ─
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=America/New_York \
    CLOUD_REGION=us-east-1 \
    MFAMS_IN_DOCKER=1 \
    MFAMS_DAEMON_MODE=SHADOW_PAPER \
    MFAMS_BIND_HOST=0.0.0.0 \
    MFAMS_BIND_PORT=8000

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
COPY --from=rust-builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt /tmp/*.whl && \
    rm -f /tmp/*.whl && \
    python -c "import mfams_fastcore; assert mfams_fastcore.BACKEND == 'rust_pyo3_native'"

# Copy immutable runtime code owned by root:root (`mfams` user CANNOT tamper with code!)
COPY schema.sql run_cockpit.py README.md /app/
COPY edge_finder /app/edge_finder
COPY ui /app/ui

# Create non-root uid 10001 `mfams` user with write access ONLY to `/app/data` (0700)
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin mfams && \
    chown -R root:root /app && \
    chmod -R a+rX,u+w /app && \
    install -d -m 0700 -o mfams -g mfams /app/data /app/data/ticks && \
    install -d -m 0500 -o mfams -g mfams /app/keys

USER mfams

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request, json, sys; r = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/api/healthz', timeout=4).read()); sys.exit(0 if r.get('ok') else 1)"

CMD ["python", "run_cockpit.py", "cloud-daemon", "--serve", "--host", "0.0.0.0", "--port", "8000"]
