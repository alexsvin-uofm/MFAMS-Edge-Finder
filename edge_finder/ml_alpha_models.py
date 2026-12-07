# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // AL-03..AL-06 STATISTICAL & ML ALPHA      ·░▒▓ ║
# ║ ──── Weather EMOS · CEO Habit/Contagion · Poll/IRT · County GP/RAPM ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Pure-stdlib statistical and ML alpha models (`AL-03`, `AL-04`, `AL-05`, `AL-06`).

Implements four deterministic, zero-external-dependency prediction-market alpha
engines:

1. **`AL-03` `AirportWeatherEmosModel`**:
   - `parse_iem_metar_csv(...)` for Iowa State Mesonet (`IEM`) 5-minute `METAR` CSV.
   - Regularized linear EMOS (mean + spread) over ensemble mean/std, wind-bearing
     (lake/sea breeze indicator), cloud ceiling, and morning heating slope for
     `KMDW`, `KNYC`, `KMIA`, `KAUS`, and `KLAX`.
   - Outputs calibrated `P(T_max >= K)` and quantile bands (`q10`, `q50`, `q90`).

2. **`AL-04` `CeoHabitAndContagionModel`**:
   - Conjugate Beta-Binomial executive vocabulary persistence model
     `P(mention | prior_quarters)` with optional recency decay.
   - Same-week sector analyst Q&A contagion booster in log-odds space (e.g.,
     Tuesday `MSFT` Q&A phrase surge boosting Thursday `AMZN` Q&A probability).

3. **`AL-05` `PollAgingAndCriticIrtModel`**:
   - Poll-aggregator rolling-window drop-off engine reconstructing exact
     `RCP` and `SILVER_538` expiration jumps when outlier polls age out.
   - Critic Item-Response Theory (`IRT`) generosity estimator fitting critic
     leniency `theta_j` and movie quality `b_i` via regularized logistic Newton
     steps to predict early indie-festival Tomatometer inflation vs. late
     mainstream critic dilution.

4. **`AL-06` `SpatialCountyGpAndNcaabRapm`**:
   - Election-night county-residual Spatial Gaussian Process (RBF kernel +
     Cholesky solve over reported counties predicting unreported county swings
     and state win probability).
   - Mid-major `NCAAB` Ridge-Regularized Adjusted Plus-Minus (`RAPM`) solver
     solving `(X^T W X + lambda * D)^-1 X^T W y` via Cholesky decomposition.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & STRICT FINITE-FLOAT VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

_Z_90: float = 1.2815515655446004  # Phi^-1(0.90)
_SQRT_2: float = math.sqrt(2.0)
_SQRT_2PI: float = math.sqrt(2.0 * math.pi)
_MISSING_METAR_TOKENS = frozenset({"", "M", "NULL", "NONE", "NAN", "NA", "-999", "-9999"})

# Onshore lake/sea breeze wind-bearing sectors (degrees clockwise from true North).
STATION_BREEZE_SECTORS: Dict[str, Tuple[float, float]] = {
    "KMDW": (15.0, 105.0),   # Lake Michigan easterly/northeasterly lake breeze
    "KNYC": (90.0, 190.0),   # Atlantic / NY Harbor southerly/southeasterly sea breeze
    "KMIA": (45.0, 155.0),   # Atlantic easterly/southeasterly sea breeze
    "KAUS": (110.0, 180.0),  # Gulf southeasterly moisture/breeze flow
    "KLAX": (210.0, 300.0),  # Pacific westerly/southwesterly marine-layer breeze
}

_FAA_TO_ICAO_ALIAS: Dict[str, str] = {
    "MDW": "KMDW",
    "NYC": "KNYC",
    "MIA": "KMIA",
    "AUS": "KAUS",
    "LAX": "KLAX",
}


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    """Validate that `value` is a finite real number (rejecting bool/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
) -> int:
    """Validate that `value` is an int (rejecting bool and float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    p_clamped = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p_clamped / (1.0 - p_clamped))


def _cholesky_decompose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Cholesky decomposition A = L L^T for a symmetric positive-definite matrix."""
    n = len(matrix)
    if n == 0:
        raise ValueError("Cannot Cholesky-decompose an empty matrix")
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        if len(matrix[i]) != n:
            raise ValueError("Matrix must be square for Cholesky decomposition")
        for j in range(i + 1):
            a_ij = _require_finite_float(matrix[i][j], f"matrix[{i}][{j}]")
            s = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diag = a_ij - s
                if diag <= 0.0 or not math.isfinite(diag):
                    raise ValueError(
                        f"Matrix is not positive definite at pivot {i} (diag={diag})"
                    )
                lower[i][j] = math.sqrt(diag)
            else:
                lower[i][j] = (a_ij - s) / lower[j][j]
    return lower


def _cholesky_solve_lower(
    lower: Sequence[Sequence[float]], rhs: Sequence[float]
) -> List[float]:
    """Solve L y = rhs for lower-triangular L."""
    n = len(lower)
    if len(rhs) != n:
        raise ValueError("RHS dimension mismatch in forward substitution")
    y = [0.0] * n
    for i in range(n):
        b_i = _require_finite_float(rhs[i], f"rhs[{i}]")
        s = sum(lower[i][k] * y[k] for k in range(i))
        y[i] = (b_i - s) / lower[i][i]
    return y


def _cholesky_solve(
    lower: Sequence[Sequence[float]], rhs: Sequence[float]
) -> List[float]:
    """Solve (L L^T) x = rhs given Cholesky factor L."""
    n = len(lower)
    y = _cholesky_solve_lower(lower, rhs)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(lower[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (y[i] - s) / lower[i][i]
    return x


def _solve_spd_system(
    matrix: Sequence[Sequence[float]], rhs: Sequence[float]
) -> List[float]:
    """Solve A x = rhs for SPD matrix A using Cholesky decomposition."""
    lower = _cholesky_decompose(matrix)
    return _cholesky_solve(lower, rhs)


def _weighted_ridge_regression(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    *,
    weights: Optional[Sequence[float]] = None,
    ridge_lambda: float = 1e-2,
    penalize_intercept: bool = False,
) -> List[float]:
    """Solve (X^T W X + lambda * D) beta = X^T W y via Cholesky."""
    n_samples = len(features)
    if n_samples == 0:
        raise ValueError("features must be non-empty")
    if len(targets) != n_samples:
        raise ValueError("features and targets must have the same length")
    lam = _require_finite_float(ridge_lambda, "ridge_lambda", min_value=0.0)
    n_cols = len(features[0])
    if n_cols == 0:
        raise ValueError("features must have at least one column")

    xtx = [[0.0] * n_cols for _ in range(n_cols)]
    xty = [0.0] * n_cols
    for idx in range(n_samples):
        row = features[idx]
        if len(row) != n_cols:
            raise ValueError("All feature rows must have identical width")
        w = 1.0 if weights is None else _require_finite_float(
            weights[idx], f"weights[{idx}]", strictly_positive=True
        )
        y_i = _require_finite_float(targets[idx], f"targets[{idx}]")
        validated_row = [
            _require_finite_float(val, f"features[{idx}][{col}]")
            for col, val in enumerate(row)
        ]
        for j in range(n_cols):
            wj = w * validated_row[j]
            xty[j] += wj * y_i
            for k in range(j, n_cols):
                xtx[j][k] += wj * validated_row[k]

    for j in range(n_cols):
        for k in range(j):
            xtx[j][k] = xtx[k][j]

    for j in range(n_cols):
        if j == 0 and not penalize_intercept:
            xtx[j][j] += 1e-10
        else:
            xtx[j][j] += max(lam, 1e-10)

    return _solve_spd_system(xtx, xty)


# ══════════════════════════════════════════════════════════════════════════════
# AL-03: AIRPORT WEATHER EMOS MODEL + IEM 5-MIN METAR CSV PARSER
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class IemMetarObservation:
    station: str
    timestamp_utc: str
    temp_f: float
    wind_dir_deg: float
    wind_speed_kt: float
    cloud_ceiling_ft: float
    dewpoint_f: Optional[float] = None
    sky_cover: str = ""


@dataclass(frozen=True)
class EmosTrainingSample:
    station: str
    ensemble_mean_f: float
    ensemble_std_f: float
    wind_dir_deg: float
    wind_speed_kt: float
    cloud_ceiling_ft: float
    morning_heating_slope_f_per_hr: float
    observed_tmax_f: float


@dataclass(frozen=True)
class EmosStationParameters:
    station: str
    mean_weights: Tuple[float, float, float, float, float, float]
    spread_intercept: float
    spread_slope: float
    residual_rmse_f: float
    n_samples: int


@dataclass(frozen=True)
class EmosForecast:
    station: str
    predicted_mean_f: float
    predicted_std_f: float
    strike_f: float
    prob_ge_strike: float
    q10_f: float
    q50_f: float
    q90_f: float
    onshore_breeze_index: float


def normalize_airport_station(station: str) -> str:
    code = _require_non_empty_str(station, "station").upper()
    return _FAA_TO_ICAO_ALIAS.get(code, code)


def _parse_optional_metar_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned.upper() in _MISSING_METAR_TOKENS:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def parse_iem_metar_csv(
    csv_source: str | Iterable[str],
    *,
    default_clear_ceiling_ft: float = 25000.0,
) -> List[IemMetarObservation]:
    """Parse Iowa State Mesonet (`IEM`) ASOS 5-minute `METAR` CSV rows.

    Accepts either a raw CSV string or an iterable of lines. Handles standard IEM
    columns (`station`, `valid`, `tmpf`, `dwpf`, `drct`, `sknt`, `skyl1`, `skyc1`)
    and missing-value sentinels (`M`, empty string, `null`).
    """
    clear_ceil = _require_finite_float(
        default_clear_ceiling_ft, "default_clear_ceiling_ft", min_value=0.0
    )
    if isinstance(csv_source, str):
        lines: Iterable[str] = io.StringIO(csv_source)
    else:
        lines = csv_source

    reader = csv.DictReader(lines)
    observations: List[IemMetarObservation] = []
    for row in reader:
        if not row:
            continue
        norm_row = {
            (k.strip().lower() if isinstance(k, str) else ""): (
                v.strip() if isinstance(v, str) else ""
            )
            for k, v in row.items()
        }
        raw_station = norm_row.get("station", "")
        raw_valid = norm_row.get("valid", "")
        temp_f = _parse_optional_metar_float(norm_row.get("tmpf"))
        if not raw_station or not raw_valid or temp_f is None:
            continue

        station = normalize_airport_station(raw_station)
        wind_dir = _parse_optional_metar_float(norm_row.get("drct"))
        wind_spd = _parse_optional_metar_float(norm_row.get("sknt"))
        ceiling = _parse_optional_metar_float(norm_row.get("skyl1"))
        dewpoint = _parse_optional_metar_float(norm_row.get("dwpf"))
        sky_cover = norm_row.get("skyc1", "").upper()

        wind_dir_clean = 0.0 if wind_dir is None else (wind_dir % 360.0)
        wind_spd_clean = 0.0 if wind_spd is None else max(0.0, wind_spd)
        ceiling_clean = clear_ceil if ceiling is None else max(0.0, ceiling)

        observations.append(
            IemMetarObservation(
                station=station,
                timestamp_utc=raw_valid,
                temp_f=temp_f,
                wind_dir_deg=wind_dir_clean,
                wind_speed_kt=wind_spd_clean,
                cloud_ceiling_ft=ceiling_clean,
                dewpoint_f=dewpoint,
                sky_cover=sky_cover,
            )
        )
    return observations


def compute_onshore_breeze_indicator(
    station: str,
    wind_dir_deg: float,
    wind_speed_kt: float,
) -> float:
    """Compute smooth `[0.0, 1.0]` lake/sea breeze indicator for an airport station."""
    code = normalize_airport_station(station)
    w_dir = _require_finite_float(wind_dir_deg, "wind_dir_deg") % 360.0
    w_spd = _require_finite_float(wind_speed_kt, "wind_speed_kt", min_value=0.0)

    if w_spd < 3.0 or code not in STATION_BREEZE_SECTORS:
        return 0.0

    low_deg, high_deg = STATION_BREEZE_SECTORS[code]
    center = 0.5 * (low_deg + high_deg)
    half_width = max(0.5 * (high_deg - low_deg), 1.0)
    angular_diff = abs((w_dir - center + 180.0) % 360.0 - 180.0)
    if angular_diff >= half_width:
        return 0.0

    direction_weight = math.cos(0.5 * math.pi * (angular_diff / half_width))
    speed_weight = min((w_spd - 3.0) / 12.0, 1.0)
    return max(0.0, min(1.0, direction_weight * speed_weight))


def summarize_morning_metar_features(
    observations: Sequence[IemMetarObservation],
    station: str,
) -> Dict[str, float]:
    """Aggregate parsed IEM METAR rows into morning heating slope & sky/wind features."""
    code = normalize_airport_station(station)
    filtered = [obs for obs in observations if obs.station == code]
    if not filtered:
        raise ValueError(f"No METAR observations found for station {code}")

    parsed_points: List[Tuple[datetime, IemMetarObservation]] = []
    for obs in filtered:
        ts_clean = obs.timestamp_utc.strip()
        if ts_clean.endswith(("Z", "z")):
            ts_clean = ts_clean[:-1] + "+00:00"
        dt = datetime.fromisoformat(ts_clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        parsed_points.append((dt, obs))
    parsed_points.sort(key=lambda item: item[0])

    slope = 0.0
    if len(parsed_points) >= 2:
        dt_min = parsed_points[0][0]
        xs = [(pt[0] - dt_min).total_seconds() / 3600.0 for pt in parsed_points]
        ys = [pt[1].temp_f for pt in parsed_points]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom > 1e-9:
            slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom

    latest = parsed_points[-1][1]
    mean_ceiling = sum(pt[1].cloud_ceiling_ft for pt in parsed_points) / len(parsed_points)
    mean_breeze = sum(
        compute_onshore_breeze_indicator(code, pt[1].wind_dir_deg, pt[1].wind_speed_kt)
        for pt in parsed_points
    ) / len(parsed_points)

    return {
        "morning_heating_slope_f_per_hr": slope,
        "cloud_ceiling_ft": mean_ceiling,
        "wind_dir_deg": latest.wind_dir_deg,
        "wind_speed_kt": latest.wind_speed_kt,
        "onshore_breeze_index": mean_breeze,
        "observed_max_f": max(pt[1].temp_f for pt in parsed_points),
    }


class AirportWeatherEmosModel:
    """`AL-03`: Station-level regularized linear EMOS (mean + spread) for `KXHIGH*`."""

    SUPPORTED_STATIONS: Tuple[str, ...] = ("KMDW", "KNYC", "KMIA", "KAUS", "KLAX")

    def __init__(self, *, min_std_f: float = 0.75) -> None:
        self._min_std_f = _require_finite_float(
            min_std_f, "min_std_f", strictly_positive=True
        )
        self._params: Dict[str, EmosStationParameters] = {}

    @property
    def fitted_stations(self) -> Tuple[str, ...]:
        return tuple(sorted(self._params.keys()))

    def get_station_parameters(self, station: str) -> EmosStationParameters:
        code = normalize_airport_station(station)
        if code not in self._params:
            raise KeyError(f"Station {code} has not been fitted")
        return self._params[code]

    @staticmethod
    def _build_feature_row(
        station: str,
        ensemble_mean_f: float,
        ensemble_std_f: float,
        wind_dir_deg: float,
        wind_speed_kt: float,
        cloud_ceiling_ft: float,
        morning_heating_slope_f_per_hr: float,
    ) -> Tuple[List[float], float]:
        ens_mean = _require_finite_float(ensemble_mean_f, "ensemble_mean_f")
        ens_std = _require_finite_float(
            ensemble_std_f, "ensemble_std_f", min_value=0.0
        )
        ceil_ft = _require_finite_float(
            cloud_ceiling_ft, "cloud_ceiling_ft", min_value=0.0
        )
        slope = _require_finite_float(
            morning_heating_slope_f_per_hr, "morning_heating_slope_f_per_hr"
        )
        breeze = compute_onshore_breeze_indicator(station, wind_dir_deg, wind_speed_kt)
        ceil_kft = min(ceil_ft, 25000.0) / 1000.0
        return [1.0, ens_mean, breeze, ceil_kft, slope, ens_std], breeze

    def fit(
        self,
        samples: Sequence[EmosTrainingSample],
        *,
        ridge_lambda: float = 1e-2,
    ) -> Dict[str, EmosStationParameters]:
        """Fit per-station regularized linear EMOS mean and spread models."""
        if not samples:
            raise ValueError("samples must be non-empty")
        lam = _require_finite_float(ridge_lambda, "ridge_lambda", min_value=0.0)

        grouped: Dict[str, List[EmosTrainingSample]] = {}
        for sample in samples:
            code = normalize_airport_station(sample.station)
            grouped.setdefault(code, []).append(sample)

        fitted: Dict[str, EmosStationParameters] = {}
        min_var = self._min_std_f ** 2
        for code, station_samples in grouped.items():
            if len(station_samples) < 6:
                raise ValueError(
                    f"Station {code} requires at least 6 training samples, got {len(station_samples)}"
                )
            x_rows: List[List[float]] = []
            y_vals: List[float] = []
            ens_vars: List[float] = []
            for s in station_samples:
                row, _ = self._build_feature_row(
                    code,
                    s.ensemble_mean_f,
                    s.ensemble_std_f,
                    s.wind_dir_deg,
                    s.wind_speed_kt,
                    s.cloud_ceiling_ft,
                    s.morning_heating_slope_f_per_hr,
                )
                y_obs = _require_finite_float(s.observed_tmax_f, "observed_tmax_f")
                x_rows.append(row)
                y_vals.append(y_obs)
                ens_vars.append(float(s.ensemble_std_f) ** 2)

            beta = _weighted_ridge_regression(
                x_rows, y_vals, ridge_lambda=lam, penalize_intercept=False
            )
            residuals_sq: List[float] = []
            for row, y_obs in zip(x_rows, y_vals):
                pred = sum(w * x for w, x in zip(beta, row))
                residuals_sq.append((y_obs - pred) ** 2)

            rmse = math.sqrt(sum(residuals_sq) / len(residuals_sq))

            # EMOS variance regression: sigma^2 = c + d * s_E^2 with c >= min_var, d >= 0
            spread_x = [[1.0, v] for v in ens_vars]
            spread_beta = _weighted_ridge_regression(
                spread_x, residuals_sq, ridge_lambda=max(lam, 1e-3), penalize_intercept=False
            )
            spread_c = max(min_var, spread_beta[0])
            spread_d = max(0.0, spread_beta[1])
            if spread_d == 0.0 and rmse ** 2 > spread_c:
                spread_c = rmse ** 2

            params = EmosStationParameters(
                station=code,
                mean_weights=(
                    beta[0],
                    beta[1],
                    beta[2],
                    beta[3],
                    beta[4],
                    beta[5],
                ),
                spread_intercept=spread_c,
                spread_slope=spread_d,
                residual_rmse_f=rmse,
                n_samples=len(station_samples),
            )
            self._params[code] = params
            fitted[code] = params
        return fitted

    def predict(
        self,
        *,
        station: str,
        ensemble_mean_f: float,
        ensemble_std_f: float,
        wind_dir_deg: float,
        wind_speed_kt: float,
        cloud_ceiling_ft: float,
        morning_heating_slope_f_per_hr: float,
        strike_f: float,
    ) -> EmosForecast:
        """Predict calibrated `P(T_max >= strike_f)` and `(q10, q50, q90)` bands."""
        code = normalize_airport_station(station)
        params = self.get_station_parameters(code)
        strike = _require_finite_float(strike_f, "strike_f")
        row, breeze = self._build_feature_row(
            code,
            ensemble_mean_f,
            ensemble_std_f,
            wind_dir_deg,
            wind_speed_kt,
            cloud_ceiling_ft,
            morning_heating_slope_f_per_hr,
        )
        mean_f = sum(w * x for w, x in zip(params.mean_weights, row))
        ens_std = row[5]
        var_f = max(
            self._min_std_f ** 2,
            params.spread_intercept + params.spread_slope * (ens_std ** 2),
        )
        std_f = math.sqrt(var_f)
        prob_ge = _norm_cdf((mean_f - strike) / std_f)
        return EmosForecast(
            station=code,
            predicted_mean_f=mean_f,
            predicted_std_f=std_f,
            strike_f=strike,
            prob_ge_strike=prob_ge,
            q10_f=mean_f - _Z_90 * std_f,
            q50_f=mean_f,
            q90_f=mean_f + _Z_90 * std_f,
            onshore_breeze_index=breeze,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-04: CEO HABIT PRIORS (BETA-BINOMIAL) + SAME-WEEK SECTOR Q&A CONTAGION
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class PeerQaContagionEvent:
    peer_ticker: str
    sector: str
    phrase: str
    days_since_call: float
    qa_mention_rate: float
    baseline_rate: float
    sector_similarity: float = 1.0


@dataclass(frozen=True)
class ExecutiveMentionPrediction:
    executive: str
    ticker: str
    sector: str
    phrase: str
    prior_mentions: int
    prior_quarters_count: int
    habit_probability: float
    contagion_log_odds_boost: float
    final_probability: float
    posterior_alpha: float
    posterior_beta: float
    contributing_peers: Tuple[str, ...]


class CeoHabitAndContagionModel:
    """`AL-04`: Beta-Binomial executive habit prior + same-week Q&A contagion booster."""

    def __init__(
        self,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 2.0,
        recency_decay: float = 1.0,
        contagion_gain: float = 0.85,
        contagion_window_days: float = 7.0,
        contagion_half_life_days: float = 3.5,
    ) -> None:
        self.prior_alpha = _require_finite_float(
            prior_alpha, "prior_alpha", strictly_positive=True
        )
        self.prior_beta = _require_finite_float(
            prior_beta, "prior_beta", strictly_positive=True
        )
        self.recency_decay = _require_finite_float(
            recency_decay, "recency_decay", min_value=1e-6, max_value=1.0
        )
        self.contagion_gain = _require_finite_float(
            contagion_gain, "contagion_gain", min_value=0.0
        )
        self.contagion_window_days = _require_finite_float(
            contagion_window_days, "contagion_window_days", strictly_positive=True
        )
        self.contagion_half_life_days = _require_finite_float(
            contagion_half_life_days,
            "contagion_half_life_days",
            strictly_positive=True,
        )

    def habit_posterior(
        self, prior_quarters: Sequence[bool | int]
    ) -> Tuple[float, float, float, int]:
        """Compute `(p_habit, alpha_post, beta_post, mention_count)` from chronological quarters.

        `prior_quarters` is ordered oldest -> most recent.
        """
        alpha_post = self.prior_alpha
        beta_post = self.prior_beta
        n = len(prior_quarters)
        mention_count = 0
        for idx, raw_obs in enumerate(prior_quarters):
            if isinstance(raw_obs, bool):
                obs = 1 if raw_obs else 0
            elif isinstance(raw_obs, int) and raw_obs in (0, 1):
                obs = raw_obs
            else:
                raise ValueError(
                    f"prior_quarters[{idx}] must be bool or 0/1 int, got {raw_obs!r}"
                )
            age = (n - 1) - idx
            weight = self.recency_decay ** age
            mention_count += obs
            if obs == 1:
                alpha_post += weight
            else:
                beta_post += weight
        p_habit = alpha_post / (alpha_post + beta_post)
        return p_habit, alpha_post, beta_post, mention_count

    def predict(
        self,
        *,
        executive: str,
        ticker: str,
        sector: str,
        phrase: str,
        prior_quarters: Sequence[bool | int],
        peer_events: Sequence[PeerQaContagionEvent] = (),
    ) -> ExecutiveMentionPrediction:
        """Predict `P(mention)` combining Beta-Binomial habit prior and peer Q&A contagion."""
        exec_name = _require_non_empty_str(executive, "executive")
        ticker_clean = _require_non_empty_str(ticker, "ticker").upper()
        sector_clean = _require_non_empty_str(sector, "sector").upper()
        phrase_clean = _require_non_empty_str(phrase, "phrase").lower()

        p_habit, alpha_post, beta_post, mention_count = self.habit_posterior(
            prior_quarters
        )

        boost = 0.0
        contributing: List[str] = []
        for event in peer_events:
            days = _require_finite_float(
                event.days_since_call, "days_since_call", min_value=0.0
            )
            qa_rate = _require_finite_float(
                event.qa_mention_rate, "qa_mention_rate", min_value=0.0
            )
            base_rate = _require_finite_float(
                event.baseline_rate, "baseline_rate", min_value=0.0
            )
            sim = _require_finite_float(
                event.sector_similarity,
                "sector_similarity",
                min_value=0.0,
                max_value=1.0,
            )
            ev_sector = _require_non_empty_str(event.sector, "event.sector").upper()
            ev_phrase = _require_non_empty_str(event.phrase, "event.phrase").lower()
            ev_peer = _require_non_empty_str(event.peer_ticker, "event.peer_ticker").upper()

            if ev_peer == ticker_clean:
                continue
            if ev_sector != sector_clean or ev_phrase != phrase_clean:
                continue
            if days > self.contagion_window_days:
                continue

            surge = max(0.0, qa_rate - base_rate)
            if surge <= 0.0 or sim <= 0.0:
                continue
            decay = math.exp(-math.log(2.0) * days / self.contagion_half_life_days)
            delta = self.contagion_gain * sim * decay * math.log1p(surge)
            boost += delta
            contributing.append(ev_peer)

        final_prob = _sigmoid(_logit(p_habit) + boost)
        return ExecutiveMentionPrediction(
            executive=exec_name,
            ticker=ticker_clean,
            sector=sector_clean,
            phrase=phrase_clean,
            prior_mentions=mention_count,
            prior_quarters_count=len(prior_quarters),
            habit_probability=p_habit,
            contagion_log_odds_boost=boost,
            final_probability=final_prob,
            posterior_alpha=alpha_post,
            posterior_beta=beta_post,
            contributing_peers=tuple(contributing),
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-05: POLL-AGGREGATOR DROP-OFF WINDOW ENGINE & CRITIC IRT GENEROSITY MODEL
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class PollObservation:
    pollster: str
    end_day: int
    margin: float
    weight: float = 1.0
    sample_size: int = 1000


@dataclass(frozen=True)
class PollAgingJump:
    mode: str
    current_day: int
    target_day: int
    window_days: int
    current_average: float
    projected_average: float
    expected_jump: float
    active_count_before: int
    active_count_after: int
    expiring_polls: Tuple[str, ...]


@dataclass(frozen=True)
class CriticReviewRecord:
    movie_id: str
    critic_id: str
    is_fresh: bool
    is_festival_early: bool = False


@dataclass(frozen=True)
class CriticIrtFitResult:
    movie_quality: Dict[str, float]
    critic_generosity: Dict[str, float]
    iterations: int
    max_abs_gradient: float
    converged: bool


@dataclass(frozen=True)
class TomatometerDilutionForecast:
    movie_id: str
    estimated_movie_quality: float
    early_review_count: int
    early_tomatometer: float
    early_critic_mean_generosity: float
    mainstream_review_count: int
    mainstream_critic_mean_generosity: float
    projected_final_tomatometer: float
    expected_dilution: float
    strike_tomatometer: float
    prob_ge_strike: float


class PollAgingAndCriticIrtModel:
    """`AL-05`: Poll-aggregator drop-off jump engine + Rotten Tomatoes Critic IRT."""

    def __init__(self) -> None:
        self._irt_fit: Optional[CriticIrtFitResult] = None

    @property
    def irt_fit(self) -> Optional[CriticIrtFitResult]:
        return self._irt_fit

    def project_poll_aging_jump(
        self,
        polls: Sequence[PollObservation],
        *,
        current_day: int,
        target_day: int,
        window_days: int = 14,
        mode: str = "RCP",
        half_life_days: float = 10.0,
    ) -> PollAgingJump:
        """Reconstruct exact rolling-window drop-off jump between `current_day` and `target_day`."""
        cur_day = _require_int(current_day, "current_day")
        tgt_day = _require_int(target_day, "target_day")
        if tgt_day < cur_day:
            raise ValueError("target_day must be >= current_day")
        win = _require_int(window_days, "window_days", min_value=1)
        half_life = _require_finite_float(
            half_life_days, "half_life_days", strictly_positive=True
        )
        mode_clean = _require_non_empty_str(mode, "mode").upper()
        if mode_clean not in ("RCP", "SILVER_538"):
            raise ValueError(f"Unsupported poll aggregator mode: {mode!r}")

        def _weighted_avg(as_of: int) -> Tuple[float, List[PollObservation]]:
            active: List[PollObservation] = []
            num = 0.0
            den = 0.0
            for p in polls:
                _require_non_empty_str(p.pollster, "pollster")
                end_d = _require_int(p.end_day, "end_day")
                margin = _require_finite_float(p.margin, "margin")
                w_base = _require_finite_float(p.weight, "weight", strictly_positive=True)
                n_samp = _require_int(p.sample_size, "sample_size", min_value=1)
                age = as_of - end_d
                if age < 0 or age > win:
                    continue
                active.append(p)
                if mode_clean == "RCP":
                    eff_w = w_base
                else:
                    sample_factor = math.sqrt(n_samp / 1000.0)
                    recency = math.exp(-math.log(2.0) * age / half_life)
                    eff_w = w_base * sample_factor * recency
                num += eff_w * margin
                den += eff_w
            if not active or den <= 0.0:
                raise ValueError(f"No active polls remaining on day {as_of}")
            return num / den, active

        cur_avg, active_before = _weighted_avg(cur_day)
        tgt_avg, active_after = _weighted_avg(tgt_day)
        after_keys = {(p.pollster, p.end_day, p.margin) for p in active_after}
        expiring = tuple(
            p.pollster
            for p in active_before
            if (p.pollster, p.end_day, p.margin) not in after_keys
        )

        return PollAgingJump(
            mode=mode_clean,
            current_day=cur_day,
            target_day=tgt_day,
            window_days=win,
            current_average=cur_avg,
            projected_average=tgt_avg,
            expected_jump=tgt_avg - cur_avg,
            active_count_before=len(active_before),
            active_count_after=len(active_after),
            expiring_polls=expiring,
        )

    def fit_critic_irt(
        self,
        reviews: Sequence[CriticReviewRecord],
        *,
        l2_reg: float = 0.25,
        max_iter: int = 120,
        tol: float = 1e-7,
    ) -> CriticIrtFitResult:
        """Fit Rasch/1PL logistic IRT: `P(Fresh_ij = 1) = sigmoid(b_i + theta_j)` via Newton steps."""
        if not reviews:
            raise ValueError("reviews must be non-empty")
        reg = _require_finite_float(l2_reg, "l2_reg", strictly_positive=True)
        iters_cap = _require_int(max_iter, "max_iter", min_value=1)
        tol_val = _require_finite_float(tol, "tol", strictly_positive=True)

        by_movie: Dict[str, List[Tuple[str, float]]] = {}
        by_critic: Dict[str, List[Tuple[str, float]]] = {}
        for r in reviews:
            m_id = _require_non_empty_str(r.movie_id, "movie_id")
            c_id = _require_non_empty_str(r.critic_id, "critic_id")
            if not isinstance(r.is_fresh, bool):
                raise ValueError("is_fresh must be a bool")
            y = 1.0 if r.is_fresh else 0.0
            by_movie.setdefault(m_id, []).append((c_id, y))
            by_critic.setdefault(c_id, []).append((m_id, y))

        b: Dict[str, float] = {m: 0.0 for m in by_movie}
        theta: Dict[str, float] = {c: 0.0 for c in by_critic}

        converged = False
        max_grad = float("inf")
        it = 0
        for it in range(1, iters_cap + 1):
            # Newton update for movie qualities b_i
            for m_id, entries in by_movie.items():
                grad = -reg * b[m_id]
                hess = reg
                b_m = b[m_id]
                for c_id, y in entries:
                    p = _sigmoid(b_m + theta[c_id])
                    grad += y - p
                    hess += p * (1.0 - p)
                step = max(-2.0, min(2.0, grad / hess))
                b[m_id] = b_m + step

            # Newton update for critic generosities theta_j
            for c_id, entries in by_critic.items():
                grad = -reg * theta[c_id]
                hess = reg
                th_c = theta[c_id]
                for m_id, y in entries:
                    p = _sigmoid(b[m_id] + th_c)
                    grad += y - p
                    hess += p * (1.0 - p)
                step = max(-2.0, min(2.0, grad / hess))
                theta[c_id] = th_c + step

            # Evaluate full gradient infinity norm
            max_grad = 0.0
            for m_id, entries in by_movie.items():
                grad = -reg * b[m_id]
                b_m = b[m_id]
                for c_id, y in entries:
                    grad += y - _sigmoid(b_m + theta[c_id])
                max_grad = max(max_grad, abs(grad))
            for c_id, entries in by_critic.items():
                grad = -reg * theta[c_id]
                th_c = theta[c_id]
                for m_id, y in entries:
                    grad += y - _sigmoid(b[m_id] + th_c)
                max_grad = max(max_grad, abs(grad))

            if max_grad < tol_val:
                converged = True
                break

        result = CriticIrtFitResult(
            movie_quality=b,
            critic_generosity=theta,
            iterations=it,
            max_abs_gradient=max_grad,
            converged=converged,
        )
        self._irt_fit = result
        return result

    def predict_tomatometer_dilution(
        self,
        *,
        movie_id: str,
        early_reviews: Sequence[CriticReviewRecord],
        expected_mainstream_critics: Sequence[str],
        strike_tomatometer: float = 0.75,
        l2_reg: float = 0.5,
    ) -> TomatometerDilutionForecast:
        """Predict final Tomatometer and dilution after mainstream critics review."""
        if self._irt_fit is None:
            raise RuntimeError("Call fit_critic_irt(...) before predict_tomatometer_dilution")
        m_id = _require_non_empty_str(movie_id, "movie_id")
        if not early_reviews:
            raise ValueError("early_reviews must be non-empty")
        strike = _require_finite_float(
            strike_tomatometer, "strike_tomatometer", min_value=0.0, max_value=1.0
        )
        reg = _require_finite_float(l2_reg, "l2_reg", strictly_positive=True)

        theta_map = self._irt_fit.critic_generosity
        early_pairs: List[Tuple[float, float]] = []
        early_fresh_count = 0
        for rev in early_reviews:
            c_id = _require_non_empty_str(rev.critic_id, "critic_id")
            if not isinstance(rev.is_fresh, bool):
                raise ValueError("is_fresh must be a bool")
            th = theta_map.get(c_id, 0.0)
            y = 1.0 if rev.is_fresh else 0.0
            early_fresh_count += int(rev.is_fresh)
            early_pairs.append((th, y))

        # 1D Newton MLE for target movie quality b_hat given fixed critic thetas
        b_hat = 0.0
        for _ in range(50):
            grad = -reg * b_hat
            hess = reg
            for th, y in early_pairs:
                p = _sigmoid(b_hat + th)
                grad += y - p
                hess += p * (1.0 - p)
            step = max(-2.0, min(2.0, grad / hess))
            b_hat += step
            if abs(grad) < 1e-8:
                break

        early_n = len(early_pairs)
        early_score = early_fresh_count / early_n
        early_mean_theta = sum(th for th, _ in early_pairs) / early_n

        mainstream_thetas = [
            theta_map.get(_require_non_empty_str(c, "mainstream_critic"), 0.0)
            for c in expected_mainstream_critics
        ]
        main_n = len(mainstream_thetas)
        main_mean_theta = (
            sum(mainstream_thetas) / main_n if main_n > 0 else 0.0
        )

        main_probs = [_sigmoid(b_hat + th) for th in mainstream_thetas]
        expected_main_fresh = sum(main_probs)
        var_main_fresh = sum(p * (1.0 - p) for p in main_probs)

        total_n = early_n + main_n
        projected_final = (early_fresh_count + expected_main_fresh) / total_n
        required_total_fresh = strike * total_n
        if var_main_fresh <= 1e-12:
            prob_ge = 1.0 if (early_fresh_count + expected_main_fresh) >= required_total_fresh else 0.0
        else:
            z = (
                (early_fresh_count + expected_main_fresh) - required_total_fresh
            ) / math.sqrt(var_main_fresh)
            prob_ge = _norm_cdf(z)

        return TomatometerDilutionForecast(
            movie_id=m_id,
            estimated_movie_quality=b_hat,
            early_review_count=early_n,
            early_tomatometer=early_score,
            early_critic_mean_generosity=early_mean_theta,
            mainstream_review_count=main_n,
            mainstream_critic_mean_generosity=main_mean_theta,
            projected_final_tomatometer=projected_final,
            expected_dilution=projected_final - early_score,
            strike_tomatometer=strike,
            prob_ge_strike=prob_ge,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AL-06: SPATIAL COUNTY-RESIDUAL GP & MID-MAJOR NCAAB RIDGE RAPM SOLVER
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CountyElectionState:
    county_id: str
    latitude: float
    longitude: float
    expected_votes: float
    prior_margin: float
    reported_fraction: float
    reported_margin: Optional[float] = None
    urbanicity: float = 0.0


@dataclass(frozen=True)
class CountyGpForecast:
    state_name: str
    reported_vote_share: float
    predicted_state_margin: float
    state_margin_std: float
    win_probability: float
    county_predicted_swings: Dict[str, float]
    reported_counties: int
    unreported_counties: int


@dataclass(frozen=True)
class NcaabStint:
    offense_players: Tuple[str, ...]
    defense_players: Tuple[str, ...]
    possessions: float
    points_scored: float


@dataclass(frozen=True)
class RapmPlayerRating:
    player_id: str
    rapm_per_100: float
    possessions_played: float


@dataclass(frozen=True)
class RapmFitResult:
    baseline_ppp_100: float
    ridge_lambda: float
    n_stints: int
    total_possessions: float
    ratings: Tuple[RapmPlayerRating, ...]
    ratings_by_player: Dict[str, float]


class SpatialCountyGpAndNcaabRapm:
    """`AL-06`: Election-night Spatial County GP + Mid-Major NCAAB Ridge RAPM."""

    def __init__(
        self,
        *,
        length_scale: float = 1.5,
        signal_std: float = 0.05,
        obs_noise_std: float = 0.015,
        idiosyncratic_std: float = 0.01,
    ) -> None:
        self.length_scale = _require_finite_float(
            length_scale, "length_scale", strictly_positive=True
        )
        self.signal_std = _require_finite_float(
            signal_std, "signal_std", strictly_positive=True
        )
        self.obs_noise_std = _require_finite_float(
            obs_noise_std, "obs_noise_std", strictly_positive=True
        )
        self.idiosyncratic_std = _require_finite_float(
            idiosyncratic_std, "idiosyncratic_std", min_value=0.0
        )

    def _rbf_kernel(
        self, a: CountyElectionState, b: CountyElectionState
    ) -> float:
        d_lat = a.latitude - b.latitude
        d_lon = a.longitude - b.longitude
        d_urb = a.urbanicity - b.urbanicity
        sq_dist = d_lat * d_lat + d_lon * d_lon + d_urb * d_urb
        return (self.signal_std ** 2) * math.exp(
            -0.5 * sq_dist / (self.length_scale ** 2)
        )

    def predict_state_election_gp(
        self,
        state_name: str,
        counties: Sequence[CountyElectionState],
    ) -> CountyGpForecast:
        """Predict unreported county swings & state win probability via Spatial GP."""
        state = _require_non_empty_str(state_name, "state_name")
        if not counties:
            raise ValueError("counties must be non-empty")

        validated: List[CountyElectionState] = []
        seen_ids = set()
        for c in counties:
            cid = _require_non_empty_str(c.county_id, "county_id")
            if cid in seen_ids:
                raise ValueError(f"Duplicate county_id: {cid}")
            seen_ids.add(cid)
            lat = _require_finite_float(c.latitude, "latitude", min_value=-90.0, max_value=90.0)
            lon = _require_finite_float(c.longitude, "longitude", min_value=-180.0, max_value=180.0)
            votes = _require_finite_float(c.expected_votes, "expected_votes", strictly_positive=True)
            prior = _require_finite_float(c.prior_margin, "prior_margin", min_value=-1.0, max_value=1.0)
            rep_frac = _require_finite_float(
                c.reported_fraction, "reported_fraction", min_value=0.0, max_value=1.0
            )
            urb = _require_finite_float(c.urbanicity, "urbanicity")
            rep_margin: Optional[float] = None
            if c.reported_margin is not None:
                rep_margin = _require_finite_float(
                    c.reported_margin, "reported_margin", min_value=-1.0, max_value=1.0
                )
            if rep_frac > 0.0 and rep_margin is None:
                raise ValueError(
                    f"County {cid} has reported_fraction > 0 but reported_margin is None"
                )
            validated.append(
                CountyElectionState(
                    county_id=cid,
                    latitude=lat,
                    longitude=lon,
                    expected_votes=votes,
                    prior_margin=prior,
                    reported_fraction=rep_frac,
                    reported_margin=rep_margin,
                    urbanicity=urb,
                )
            )

        observed = [c for c in validated if c.reported_fraction > 0.0]
        remaining = [c for c in validated if c.reported_fraction < 1.0]
        unreported_only_count = sum(1 for c in validated if c.reported_fraction == 0.0)

        total_votes = sum(c.expected_votes for c in validated)
        reported_votes = sum(c.expected_votes * c.reported_fraction for c in validated)
        counted_margin_votes = sum(
            c.expected_votes * c.reported_fraction * float(c.reported_margin)
            for c in observed
        )

        county_swings: Dict[str, float] = {}
        for c in observed:
            county_swings[c.county_id] = float(c.reported_margin) - c.prior_margin

        if not remaining:
            final_margin = counted_margin_votes / total_votes
            return CountyGpForecast(
                state_name=state,
                reported_vote_share=1.0,
                predicted_state_margin=final_margin,
                state_margin_std=1e-6,
                win_probability=1.0 if final_margin > 0.0 else (0.5 if final_margin == 0.0 else 0.0),
                county_predicted_swings=county_swings,
                reported_counties=len(observed),
                unreported_counties=0,
            )

        m = len(remaining)
        rem_weights = [c.expected_votes * (1.0 - c.reported_fraction) for c in remaining]

        if not observed:
            # Pure prior GP
            mu_rem = [0.0] * m
            cov_rem = [
                [self._rbf_kernel(remaining[i], remaining[j]) for j in range(m)]
                for i in range(m)
            ]
        else:
            n = len(observed)
            k_oo = [[0.0] * n for _ in range(n)]
            residuals = [float(c.reported_margin) - c.prior_margin for c in observed]
            for i in range(n):
                for j in range(i, n):
                    val = self._rbf_kernel(observed[i], observed[j])
                    k_oo[i][j] = val
                    k_oo[j][i] = val
                noise_var = (self.obs_noise_std ** 2) / max(observed[i].reported_fraction, 0.05)
                k_oo[i][i] += noise_var

            lower = _cholesky_decompose(k_oo)
            alpha = _cholesky_solve(lower, residuals)

            # K_ou columns solved against L: V[:, u] = L^-1 k(O, u)
            v_cols: List[List[float]] = []
            mu_rem = [0.0] * m
            for u_idx, u_county in enumerate(remaining):
                k_ou = [self._rbf_kernel(o_county, u_county) for o_county in observed]
                mu_rem[u_idx] = sum(k_val * a_val for k_val, a_val in zip(k_ou, alpha))
                v_cols.append(_cholesky_solve_lower(lower, k_ou))

            cov_rem = [[0.0] * m for _ in range(m)]
            for i in range(m):
                for j in range(i, m):
                    k_ij = self._rbf_kernel(remaining[i], remaining[j])
                    v_dot = sum(a * b for a, b in zip(v_cols[i], v_cols[j]))
                    val = k_ij - v_dot
                    cov_rem[i][j] = val
                    cov_rem[j][i] = val

        for u_county, swing in zip(remaining, mu_rem):
            county_swings[u_county.county_id] = swing

        expected_rem_margin_votes = sum(
            w * max(-1.0, min(1.0, c.prior_margin + swing))
            for w, c, swing in zip(rem_weights, remaining, mu_rem)
        )
        predicted_margin = (counted_margin_votes + expected_rem_margin_votes) / total_votes

        # State margin variance = (w^T Sigma_UU w + sum(w_i^2 * idio^2)) / total_votes^2
        quad_form = 0.0
        for i in range(m):
            wi = rem_weights[i]
            quad_form += (wi * wi) * (self.idiosyncratic_std ** 2)
            for j in range(m):
                quad_form += wi * cov_rem[i][j] * rem_weights[j]

        state_var = max(1e-12, quad_form / (total_votes ** 2))
        state_std = math.sqrt(state_var)
        win_prob = _norm_cdf(predicted_margin / state_std)

        return CountyGpForecast(
            state_name=state,
            reported_vote_share=reported_votes / total_votes,
            predicted_state_margin=predicted_margin,
            state_margin_std=state_std,
            win_probability=win_prob,
            county_predicted_swings=county_swings,
            reported_counties=len(observed),
            unreported_counties=unreported_only_count,
        )

    def fit_ncaab_rapm(
        self,
        stints: Sequence[NcaabStint],
        *,
        ridge_lambda: float = 200.0,
    ) -> RapmFitResult:
        """Fit mid-major `NCAAB` Ridge-Regularized Adjusted Plus-Minus (`RAPM`).

        Solves `(X^T W X + lambda * D)^-1 X^T W y` via Cholesky where `y_s` is
        points per 100 possessions, `W = diag(possessions_s)`, column 0 is an
        unpenalized baseline PPP*100 intercept, offense players receive `+1`, and
        defense players receive `-1`.
        """
        if not stints:
            raise ValueError("stints must be non-empty")
        lam = _require_finite_float(ridge_lambda, "ridge_lambda", strictly_positive=True)

        player_index: Dict[str, int] = {}
        player_poss: Dict[str, float] = {}
        validated_stints: List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float]] = []

        for idx, s in enumerate(stints):
            if not s.offense_players or not s.defense_players:
                raise ValueError(f"Stint {idx} must have non-empty offense and defense lineups")
            off = tuple(_require_non_empty_str(p, "offense_player") for p in s.offense_players)
            dfn = tuple(_require_non_empty_str(p, "defense_player") for p in s.defense_players)
            if len(set(off)) != len(off) or len(set(dfn)) != len(dfn):
                raise ValueError(f"Stint {idx} contains duplicate players on the same side")
            if set(off) & set(dfn):
                raise ValueError(f"Stint {idx} has player on both offense and defense")
            poss = _require_finite_float(s.possessions, f"stints[{idx}].possessions", strictly_positive=True)
            pts = _require_finite_float(s.points_scored, f"stints[{idx}].points_scored", min_value=0.0)

            for p in off:
                if p not in player_index:
                    player_index[p] = len(player_index) + 1  # col 0 reserved for intercept
                player_poss[p] = player_poss.get(p, 0.0) + poss
            for p in dfn:
                if p not in player_index:
                    player_index[p] = len(player_index) + 1
                player_poss[p] = player_poss.get(p, 0.0) + poss

            validated_stints.append((off, dfn, poss, pts))

        n_cols = len(player_index) + 1
        xtx = [[0.0] * n_cols for _ in range(n_cols)]
        xty = [0.0] * n_cols
        total_poss = 0.0

        # Assemble sparse normal equations directly in O(stints * lineup_size^2)
        for off, dfn, poss, pts in validated_stints:
            total_poss += poss
            y_100 = 100.0 * (pts / poss)
            active_cols: List[Tuple[int, float]] = [(0, 1.0)]
            active_cols.extend((player_index[p], 1.0) for p in off)
            active_cols.extend((player_index[p], -1.0) for p in dfn)

            for col_a, sign_a in active_cols:
                w_a = poss * sign_a
                xty[col_a] += w_a * y_100
                for col_b, sign_b in active_cols:
                    xtx[col_a][col_b] += w_a * sign_b

        xtx[0][0] += 1e-10
        for col in range(1, n_cols):
            xtx[col][col] += lam

        beta = _solve_spd_system(xtx, xty)
        baseline_ppp_100 = beta[0]
        ratings_list = [
            RapmPlayerRating(
                player_id=pid,
                rapm_per_100=beta[col],
                possessions_played=player_poss[pid],
            )
            for pid, col in player_index.items()
        ]
        ratings_list.sort(key=lambda r: (-r.rapm_per_100, r.player_id))

        return RapmFitResult(
            baseline_ppp_100=baseline_ppp_100,
            ridge_lambda=lam,
            n_stints=len(validated_stints),
            total_possessions=total_poss,
            ratings=tuple(ratings_list),
            ratings_by_player={r.player_id: r.rapm_per_100 for r in ratings_list},
        )


# ══════════════════════════════════════════════════════════════════════════════
# DEFAULT DETERMINISTIC SNAPSHOT BUILDER
# ══════════════════════════════════════════════════════════════════════════════


def build_default_ml_alpha_snapshot() -> Dict[str, Any]:
    """Build a deterministic JSON-serializable snapshot across `AL-03`..`AL-06`."""
    # AL-03: Airport Weather EMOS (KMDW lake-breeze scenario)
    sample_metar_csv = (
        "station,valid,tmpf,dwpf,drct,sknt,skyl1,skyc1\n"
        "MDW,2026-06-15 12:00,66.0,55.0,60,11,4500,SCT\n"
        "MDW,2026-06-15 13:00,69.0,55.5,65,12,5000,SCT\n"
        "MDW,2026-06-15 14:00,72.0,56.0,60,13,5500,FEW\n"
    )
    metar_obs = parse_iem_metar_csv(sample_metar_csv)
    morning_feats = summarize_morning_metar_features(metar_obs, "KMDW")

    emos_train = [
        EmosTrainingSample("KMDW", 74.0 + i * 1.1, 1.5 + 0.1 * (i % 4), 240.0 if i % 2 == 0 else 60.0, 10.0, 20000.0 if i % 2 == 0 else 4000.0, 3.0 if i % 2 == 0 else 1.5, 74.2 + i * 1.1 - (3.2 if i % 2 == 1 else 0.0) + (0.4 if i % 2 == 0 else -0.2))
        for i in range(16)
    ]
    emos_model = AirportWeatherEmosModel()
    emos_model.fit(emos_train, ridge_lambda=1e-2)
    emos_forecast = emos_model.predict(
        station="KMDW",
        ensemble_mean_f=82.0,
        ensemble_std_f=2.0,
        wind_dir_deg=morning_feats["wind_dir_deg"],
        wind_speed_kt=morning_feats["wind_speed_kt"],
        cloud_ceiling_ft=morning_feats["cloud_ceiling_ft"],
        morning_heating_slope_f_per_hr=morning_feats["morning_heating_slope_f_per_hr"],
        strike_f=80.0,
    )

    # AL-04: CEO Habit + Same-Week Sector Q&A Contagion (MSFT -> AMZN)
    habit_model = CeoHabitAndContagionModel()
    habit_forecast = habit_model.predict(
        executive="Andy Jassy",
        ticker="AMZN",
        sector="CLOUD_AI",
        phrase="agentic ai",
        prior_quarters=[0, 0, 1, 1, 1, 1],
        peer_events=[
            PeerQaContagionEvent(
                peer_ticker="MSFT",
                sector="CLOUD_AI",
                phrase="agentic ai",
                days_since_call=2.0,
                qa_mention_rate=4.0,
                baseline_rate=0.5,
                sector_similarity=0.95,
            )
        ],
    )

    # AL-05: Poll Aging Drop-Off + Critic IRT Dilution
    poll_irt_model = PollAgingAndCriticIrtModel()
    poll_jump = poll_irt_model.project_poll_aging_jump(
        polls=[
            PollObservation("OutlierPoll", end_day=100, margin=-6.0, weight=1.0, sample_size=900),
            PollObservation("PollA", end_day=108, margin=1.5, weight=1.0, sample_size=1200),
            PollObservation("PollB", end_day=111, margin=2.0, weight=1.0, sample_size=1100),
            PollObservation("PollC", end_day=113, margin=2.5, weight=1.0, sample_size=1000),
        ],
        current_day=114,
        target_day=115,
        window_days=14,
        mode="RCP",
    )
    irt_reviews = [
        CriticReviewRecord("M1", "Indie1", True, True),
        CriticReviewRecord("M1", "Indie2", True, True),
        CriticReviewRecord("M1", "Main1", True, False),
        CriticReviewRecord("M1", "Main2", False, False),
        CriticReviewRecord("M2", "Indie1", True, True),
        CriticReviewRecord("M2", "Indie2", True, True),
        CriticReviewRecord("M2", "Main1", False, False),
        CriticReviewRecord("M2", "Main2", False, False),
        CriticReviewRecord("M3", "Indie1", True, True),
        CriticReviewRecord("M3", "Indie2", False, True),
        CriticReviewRecord("M3", "Main1", False, False),
        CriticReviewRecord("M3", "Main2", False, False),
    ]
    poll_irt_model.fit_critic_irt(irt_reviews)
    rt_dilution = poll_irt_model.predict_tomatometer_dilution(
        movie_id="FestivalHit",
        early_reviews=[
            CriticReviewRecord("FestivalHit", "Indie1", True, True),
            CriticReviewRecord("FestivalHit", "Indie2", True, True),
        ],
        expected_mainstream_critics=["Main1", "Main2"],
        strike_tomatometer=0.75,
    )

    # AL-06: Spatial County GP + Mid-Major NCAAB Ridge RAPM
    gp_rapm = SpatialCountyGpAndNcaabRapm()
    county_forecast = gp_rapm.predict_state_election_gp(
        "MI",
        [
            CountyElectionState("Wayne", 42.33, -83.05, 850_000.0, 0.36, 0.40, 0.39, 1.0),
            CountyElectionState("Oakland", 42.66, -83.38, 720_000.0, 0.12, 0.90, 0.15, 0.7),
            CountyElectionState("Macomb", 42.69, -82.91, 490_000.0, -0.08, 0.95, -0.05, 0.5),
            CountyElectionState("Kent", 43.03, -85.55, 360_000.0, 0.06, 0.0, None, 0.6),
            CountyElectionState("Washtenaw", 42.25, -83.84, 220_000.0, 0.45, 0.0, None, 0.8),
        ],
    )
    rapm_fit = gp_rapm.fit_ncaab_rapm(
        [
            NcaabStint(("P1", "P2", "P3"), ("P4", "P5", "P6"), 25.0, 32.0),
            NcaabStint(("P4", "P5", "P6"), ("P1", "P2", "P3"), 25.0, 21.0),
            NcaabStint(("P1", "P4", "P5"), ("P2", "P3", "P6"), 20.0, 23.0),
            NcaabStint(("P2", "P3", "P6"), ("P1", "P4", "P5"), 20.0, 19.0),
        ],
        ridge_lambda=50.0,
    )

    return {
        "al03_weather_emos": asdict(emos_forecast),
        "al04_ceo_habit_contagion": asdict(habit_forecast),
        "al05_poll_aging": asdict(poll_jump),
        "al05_critic_irt": asdict(rt_dilution),
        "al06_spatial_county_gp": asdict(county_forecast),
        "al06_ncaab_rapm": {
            "baseline_ppp_100": rapm_fit.baseline_ppp_100,
            "ridge_lambda": rapm_fit.ridge_lambda,
            "n_stints": rapm_fit.n_stints,
            "total_possessions": rapm_fit.total_possessions,
            "top_player": asdict(rapm_fit.ratings[0]),
            "ratings_by_player": rapm_fit.ratings_by_player,
        },
    }


__all__ = [
    "STATION_BREEZE_SECTORS",
    "IemMetarObservation",
    "EmosTrainingSample",
    "EmosStationParameters",
    "EmosForecast",
    "normalize_airport_station",
    "parse_iem_metar_csv",
    "compute_onshore_breeze_indicator",
    "summarize_morning_metar_features",
    "AirportWeatherEmosModel",
    "PeerQaContagionEvent",
    "ExecutiveMentionPrediction",
    "CeoHabitAndContagionModel",
    "PollObservation",
    "PollAgingJump",
    "CriticReviewRecord",
    "CriticIrtFitResult",
    "TomatometerDilutionForecast",
    "PollAgingAndCriticIrtModel",
    "CountyElectionState",
    "CountyGpForecast",
    "NcaabStint",
    "RapmPlayerRating",
    "RapmFitResult",
    "SpatialCountyGpAndNcaabRapm",
    "build_default_ml_alpha_snapshot",
]
