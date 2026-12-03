// ╔══════════════════════════════════════════════════════════════════════════╗
// ║ ▓▒░· MFAMS FASTCORE // NATIVE RUST PYO3 MICROSTRUCTURE KERNEL      ·░▒▓ ║
// ║ ──── O(1) Bitset Deci-Cent L2 Book · BVC VPIN · Xoshiro256++ Boot  ──── ║
// ╚══════════════════════════════════════════════════════════════════════════╝

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

const NUM_SLOTS: usize = 10_000; // 0.01c .. 99.99c (slots 1..=9999)
const BITSET_WORDS: usize = 157; // 157 * 64 = 10,048 >= 10,000
const EULER_MASCHERONI: f64 = 0.5772156649015329;

#[inline]
fn price_to_slot(price_cents: f64) -> Option<usize> {
    if !price_cents.is_finite() {
        return None;
    }
    let idx = (price_cents * 100.0).round() as isize;
    if (1..=9_999).contains(&idx) {
        Some(idx as usize)
    } else {
        None
    }
}

#[inline]
fn slot_to_price(slot: usize) -> f64 {
    (slot as f64) / 100.0
}

#[inline]
fn set_bit(bits: &mut [u64; BITSET_WORDS], slot: usize) {
    bits[slot >> 6] |= 1u64 << (slot & 63);
}

#[inline]
fn clear_bit(bits: &mut [u64; BITSET_WORDS], slot: usize) {
    bits[slot >> 6] &= !(1u64 << (slot & 63));
}

#[inline]
fn lowest_set_slot(bits: &[u64; BITSET_WORDS]) -> Option<usize> {
    for (w, &word) in bits.iter().enumerate() {
        if word != 0 {
            return Some((w << 6) + (word.trailing_zeros() as usize));
        }
    }
    None
}

#[inline]
fn highest_set_slot(bits: &[u64; BITSET_WORDS]) -> Option<usize> {
    for (w, &word) in bits.iter().enumerate().rev() {
        if word != 0 {
            return Some((w << 6) + (63 - (word.leading_zeros() as usize)));
        }
    }
    None
}

#[inline]
fn clamp_grid(price_cents: f64, tick_deci_cent: bool) -> f64 {
    if !price_cents.is_finite() {
        return 50.0;
    }
    if tick_deci_cent {
        let clamped = price_cents.clamp(0.1, 99.9);
        if clamped <= 10.0 || clamped >= 90.0 {
            (clamped * 10.0).round() / 10.0
        } else {
            clamped.round().clamp(1.0, 99.0)
        }
    } else {
        price_cents.round().clamp(1.0, 99.0)
    }
}

#[inline]
fn round_ties_even_scaled(x: f64, scale: f64) -> f64 {
    if !x.is_finite() || !scale.is_finite() || scale == 0.0 {
        return 0.0;
    }
    let sx = x * scale;
    if !sx.is_finite() {
        return 0.0;
    }
    sx.round_ties_even() / scale
}

/// Cody (1969) rational Chebyshev approximation for `erf(x)`, matching IEEE-754 `libm::erf`
/// to `< 1e-15` across `(-inf, +inf)` in 100% safe Rust with zero external crates.
#[inline]
fn erf_approx(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { f64::NAN } else if x > 0.0 { 1.0 } else { -1.0 };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let y = x.abs();
    if y <= 0.46875 {
        let ysq = y * y;
        let a = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01,
        ];
        let b = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let xnum = (((a[4] * ysq + a[0]) * ysq + a[1]) * ysq + a[2]) * ysq + a[3];
        let xden = (((ysq + b[0]) * ysq + b[1]) * ysq + b[2]) * ysq + b[3];
        return x * (xnum / xden);
    }
    let erfc_y = if y <= 4.0 {
        let c = [
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        ];
        let d = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = c[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + c[i]) * y;
            xden = (xden + d[i]) * y;
        }
        let ratio = (xnum + c[7]) / (xden + d[7]);
        let ysq = (y * 16.0).floor() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else if y < 26.6 {
        let ysq = 1.0 / (y * y);
        let p = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        let q = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let xnum = (((((p[5] * ysq + p[0]) * ysq + p[1]) * ysq + p[2]) * ysq + p[3]) * ysq + p[4])
            * ysq;
        let xden =
            ((((ysq + q[0]) * ysq + q[1]) * ysq + q[2]) * ysq + q[3]) * ysq + q[4];
        let ratio = (std::f64::consts::FRAC_1_SQRT_PI - xnum / xden) / y;
        let y_trunc = (y * 16.0).floor() / 16.0;
        let del = (y - y_trunc) * (y + y_trunc);
        (-y_trunc * y_trunc).exp() * (-del).exp() * ratio
    } else {
        0.0
    };
    sign * (1.0 - erfc_y)
}

#[inline]
fn std_norm_cdf_fast(z: f64) -> f64 {
    0.5 * (1.0 + erf_approx(z * std::f64::consts::FRAC_1_SQRT_2))
}

/// Scaled complementary error function `erfcx(y) = exp(y^2) * erfc(y)` for `y >= 0`,
/// using Cody (1969) rational approximations without `exp(-y^2) * exp(+y^2)` cancellation.
#[inline]
fn erfcx_cody(y_in: f64) -> f64 {
    if !y_in.is_finite() {
        return if y_in.is_nan() {
            f64::NAN
        } else if y_in > 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
    }
    let y = y_in.max(0.0);
    if y <= 0.46875 {
        return (y * y).exp() * (1.0 - erf_approx(y));
    }
    if y <= 4.0 {
        let c = [
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        ];
        let d = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = c[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + c[i]) * y;
            xden = (xden + d[i]) * y;
        }
        return (xnum + c[7]) / (xden + d[7]);
    }
    if y < 26.6 {
        let ysq = 1.0 / (y * y);
        let p = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        let q = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let xnum =
            (((((p[5] * ysq + p[0]) * ysq + p[1]) * ysq + p[2]) * ysq + p[3]) * ysq + p[4])
                * ysq;
        let xden =
            ((((ysq + q[0]) * ysq + q[1]) * ysq + q[2]) * ysq + q[3]) * ysq + q[4];
        return (std::f64::consts::FRAC_1_SQRT_PI - xnum / xden) / y;
    }
    let y2 = y * y;
    let inv_y2 = 1.0 / y2;
    let poly = 1.0 - 0.5 * inv_y2 + 0.75 * inv_y2 * inv_y2
        - 1.875 * inv_y2 * inv_y2 * inv_y2
        + 6.5625 * inv_y2 * inv_y2 * inv_y2 * inv_y2;
    (std::f64::consts::FRAC_1_SQRT_PI / y) * poly
}

#[inline]
fn ig_first_passage_prob(q_bar: f64, mu: f64, sig: f64, tau: f64) -> f64 {
    if q_bar <= 1e-9 {
        return 1.0;
    }
    if mu <= 1e-12 {
        return 0.0;
    }
    let denom = sig * tau.sqrt();
    let z1 = (mu * tau - q_bar) / denom;
    let z2 = (mu * tau + q_bar) / denom;
    let term1 = std_norm_cdf_fast(z1);
    let neg_half_z1_sq = -0.5 * z1 * z1;
    let term2 = if neg_half_z1_sq < -700.0 || z2 <= 0.0 {
        0.0
    } else {
        0.5 * neg_half_z1_sq.exp() * erfcx_cody(z2 * std::f64::consts::FRAC_1_SQRT_2)
    };
    (term1 + term2).clamp(0.0, 1.0)
}

#[inline]
fn inv_std_norm_cdf_fast(p: f64) -> f64 {
    let u = p.clamp(1e-12, 1.0 - 1e-12);
    let a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ];
    let b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ];
    let c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ];
    let d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x = if u < p_low {
        let q = (-2.0 * u.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if u <= p_high {
        let q = u - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - u).ln()).sqrt();
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    };
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for _ in 0..2 {
        let err = std_norm_cdf_fast(x) - u;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf > 1e-15 {
            x -= err / pdf;
        }
    }
    x
}

#[derive(Clone, Copy)]
struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            sm = sm.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    #[inline]
    fn next_std_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_u01();
        let u2 = self.next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

#[inline]
fn ln_gamma_lanczos(z: f64) -> f64 {
    if z < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().abs().max(1e-300).ln()
            - ln_gamma_lanczos(1.0 - z);
    }
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_m1 = z - 1.0;
    let mut x = P[0];
    for (i, &coeff) in P.iter().enumerate().skip(1) {
        x += coeff / (z_m1 + (i as f64));
    }
    let t = z_m1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_m1 + 0.5) * t.ln() - t + x.ln()
}

fn betacf_fast(a: f64, b: f64, x: f64) -> f64 {
    let fpmin = 1e-30;
    let eps = 3e-13;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..250 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let mut aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < eps {
            break;
        }
    }
    h
}

fn reg_incomplete_beta_fast(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma_lanczos(a + b) - ln_gamma_lanczos(a) - ln_gamma_lanczos(b)
        + a * x.ln()
        + b * (1.0 - x).ln())
    .exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf_fast(a, b, x) / a
    } else {
        1.0 - bt * betacf_fast(b, a, 1.0 - x) / b
    }
}

fn student_t_cdf_fast(t: f64, df: f64) -> f64 {
    let nu = df.max(0.5);
    if t.abs() < 1e-15 {
        return 0.5;
    }
    let x = nu / (nu + t * t);
    let ib = reg_incomplete_beta_fast(0.5 * nu, 0.5, x);
    if t > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

fn inv_student_t_cdf_fast(u: f64, df: f64) -> f64 {
    let nu = df.max(0.5);
    let uc = u.clamp(1e-12, 1.0 - 1e-12);
    if (uc - 0.5).abs() < 1e-14 {
        return 0.0;
    }
    let sign = if uc > 0.5 { 1.0 } else { -1.0 };
    let u_hi = if uc > 0.5 { uc } else { 1.0 - uc };
    let mut lo = 0.0;
    let mut hi = (inv_std_norm_cdf_fast(u_hi).abs() * 2.0 + 2.0).max(5.0);
    while student_t_cdf_fast(hi, nu) < u_hi && hi < 1e8 {
        hi *= 2.0;
    }
    for _ in 0..65 {
        let mid = 0.5 * (lo + hi);
        if student_t_cdf_fast(mid, nu) < u_hi {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    sign * 0.5 * (lo + hi)
}

fn sample_gamma_ge1(alpha: f64, rng: &mut Xoshiro256PlusPlus) -> f64 {
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let (z, _) = rng.next_std_normal_pair();
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = rng.next_u01();
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
}

fn sample_chi2(df: f64, rng: &mut Xoshiro256PlusPlus) -> f64 {
    let alpha = 0.5 * df.max(0.5);
    if alpha >= 1.0 {
        (2.0 * sample_gamma_ge1(alpha, rng)).max(1e-12)
    } else {
        let g = sample_gamma_ge1(alpha + 1.0, rng);
        let u = rng.next_u01();
        (2.0 * g * u.powf(1.0 / alpha)).max(1e-12)
    }
}

fn cholesky_corr_fast(corr_flat: &[f64], n: usize) -> Result<Vec<Vec<f64>>, String> {
    if !(2..=64).contains(&n) || corr_flat.len() != n * n {
        return Err("corr_matrix must be square with dimension in [2, 64]".to_string());
    }
    let mut base = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                let d_val = corr_flat[i * n + j];
                if !d_val.is_finite() {
                    return Err("corr_matrix contains non-finite diagonal entries".to_string());
                }
                base[i][j] = 1.0;
            } else {
                let a = corr_flat[i * n + j];
                let b = corr_flat[j * n + i];
                if !a.is_finite() || !b.is_finite() {
                    return Err("corr_matrix contains non-finite entries".to_string());
                }
                let sym = 0.5 * (a + b);
                base[i][j] = sym.clamp(-0.9999, 0.9999);
            }
        }
    }
    for jitter in [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 5e-2] {
        let mut lower = vec![vec![0.0; n]; n];
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0;
                for k in 0..j {
                    s += lower[i][k] * lower[j][k];
                }
                if i == j {
                    let diag = (1.0 + jitter) - s;
                    if diag <= 1e-12 {
                        ok = false;
                        break;
                    }
                    lower[i][j] = diag.sqrt();
                } else {
                    lower[i][j] = (base[i][j] - s) / lower[j][j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            if jitter > 0.0 {
                for row in lower.iter_mut().take(n) {
                    let norm_sq: f64 = row.iter().map(|v| v * v).sum();
                    let row_norm = norm_sq.sqrt();
                    if row_norm > 1e-12 {
                        for v in row.iter_mut() {
                            *v /= row_norm;
                        }
                    }
                }
            }
            return Ok(lower);
        }
    }
    Err("Correlation matrix is not positive semi-definite".to_string())
}

/// Zero-allocation O(1) bitset Level-2 binary order book supporting 1c, 0.1c deci-cent,
/// and 0.01c sub-penny ticks across `0.01c .. 99.99c`.
#[pyclass]
pub struct FastDeciCentBook {
    pair_id_str: String,
    venue_str: String,
    bids: Box<[f64; NUM_SLOTS]>,
    asks: Box<[f64; NUM_SLOTS]>,
    bid_bits: [u64; BITSET_WORDS],
    ask_bits: [u64; BITSET_WORDS],
    last_seq_val: Option<i64>,
    last_exchange_ts: i64,
    last_recv: i64,
    is_synced: bool,
}

#[pymethods]
impl FastDeciCentBook {
    #[new]
    #[pyo3(signature = (pair_id, venue="KALSHI"))]
    pub fn new(pair_id: String, venue: &str) -> Self {
        Self {
            pair_id_str: pair_id,
            venue_str: venue.to_string(),
            bids: Box::new([0.0; NUM_SLOTS]),
            asks: Box::new([0.0; NUM_SLOTS]),
            bid_bits: [0u64; BITSET_WORDS],
            ask_bits: [0u64; BITSET_WORDS],
            last_seq_val: None,
            last_exchange_ts: 0,
            last_recv: 0,
            is_synced: false,
        }
    }

    #[getter]
    pub fn pair_id(&self) -> &str {
        &self.pair_id_str
    }

    #[getter]
    pub fn venue(&self) -> &str {
        &self.venue_str
    }

    #[getter]
    pub fn synced(&self) -> bool {
        self.is_synced
    }

    #[setter]
    pub fn set_synced(&mut self, val: bool) {
        self.is_synced = val;
    }

    #[getter]
    pub fn last_seq(&self) -> Option<i64> {
        self.last_seq_val
    }

    #[getter]
    pub fn last_exchange_ts_ms(&self) -> i64 {
        self.last_exchange_ts
    }

    #[getter]
    pub fn last_recv_ns(&self) -> i64 {
        self.last_recv
    }

    #[pyo3(signature = (yes_bids, yes_asks, seq=None, exchange_ts_ms=0, recv_ns=0))]
    pub fn apply_snapshot(
        &mut self,
        yes_bids: Vec<(f64, f64)>,
        yes_asks: Vec<(f64, f64)>,
        seq: Option<i64>,
        exchange_ts_ms: i64,
        recv_ns: i64,
    ) {
        self.bids.fill(0.0);
        self.asks.fill(0.0);
        self.bid_bits = [0u64; BITSET_WORDS];
        self.ask_bits = [0u64; BITSET_WORDS];
        if let Some(s) = seq {
            if s < 0 || s == i64::MAX {
                self.last_seq_val = None;
                self.is_synced = false;
                return;
            }
        }

        for (p, sz) in yes_bids {
            if sz.is_finite() && sz > 1e-9 && sz <= 1e12 {
                if let Some(slot) = price_to_slot(p) {
                    self.bids[slot] = sz;
                    set_bit(&mut self.bid_bits, slot);
                }
            }
        }
        for (p, sz) in yes_asks {
            if sz.is_finite() && sz > 1e-9 && sz <= 1e12 {
                if let Some(slot) = price_to_slot(p) {
                    self.asks[slot] = sz;
                    set_bit(&mut self.ask_bits, slot);
                }
            }
        }
        self.last_seq_val = seq;
        self.last_exchange_ts = exchange_ts_ms;
        self.last_recv = recv_ns;
        self.is_synced = true;
    }

    #[pyo3(signature = (is_bid, price_cents, size, is_absolute=false, seq=None, exchange_ts_ms=0, recv_ns=0))]
    pub fn apply_delta(
        &mut self,
        is_bid: bool,
        price_cents: f64,
        size: f64,
        is_absolute: bool,
        seq: Option<i64>,
        exchange_ts_ms: i64,
        recv_ns: i64,
    ) -> PyResult<bool> {
        if !self.is_synced {
            return Err(PyRuntimeError::new_err(format!(
                "{} received delta before initial snapshot on {}",
                self.venue_str, self.pair_id_str
            )));
        }
        if !size.is_finite() || size.abs() > 1e12 {
            return Err(PyValueError::new_err(format!(
                "non-finite or out-of-range delta size: {}",
                size
            )));
        }
        if let Some(d_seq) = seq {
            if d_seq < 0 || d_seq == i64::MAX {
                self.is_synced = false;
                return Err(PyRuntimeError::new_err(format!(
                    "{} invalid seq {} on {}",
                    self.venue_str, d_seq, self.pair_id_str
                )));
            }
            if let Some(prev_seq) = self.last_seq_val {
                if d_seq <= prev_seq {
                    return Ok(false);
                }
                let expected = prev_seq.checked_add(1).ok_or_else(|| {
                    self.is_synced = false;
                    PyRuntimeError::new_err("sequence counter overflow")
                })?;
                if d_seq != expected {
                    self.is_synced = false;
                    return Err(PyRuntimeError::new_err(format!(
                        "{} seq gap on {}: expected {}, got {}",
                        self.venue_str, self.pair_id_str, expected, d_seq
                    )));
                }
            }
        }

        let slot = price_to_slot(price_cents).ok_or_else(|| {
            PyValueError::new_err(format!("price_cents out of [0.01, 99.99]: {}", price_cents))
        })?;

        if is_bid {
            let updated = if is_absolute {
                size
            } else {
                self.bids[slot] + size
            };
            if updated <= 1e-9 {
                self.bids[slot] = 0.0;
                clear_bit(&mut self.bid_bits, slot);
            } else {
                self.bids[slot] = updated;
                set_bit(&mut self.bid_bits, slot);
            }
        } else {
            let updated = if is_absolute {
                size
            } else {
                self.asks[slot] + size
            };
            if updated <= 1e-9 {
                self.asks[slot] = 0.0;
                clear_bit(&mut self.ask_bits, slot);
            } else {
                self.asks[slot] = updated;
                set_bit(&mut self.ask_bits, slot);
            }
        }

        if seq.is_some() {
            self.last_seq_val = seq;
        }
        self.last_exchange_ts = exchange_ts_ms;
        self.last_recv = recv_ns;
        Ok(true)
    }

    pub fn best_yes_bid(&self) -> Option<(f64, f64)> {
        highest_set_slot(&self.bid_bits).map(|s| (slot_to_price(s), self.bids[s]))
    }

    pub fn best_yes_ask(&self) -> Option<(f64, f64)> {
        lowest_set_slot(&self.ask_bits).map(|s| (slot_to_price(s), self.asks[s]))
    }

    pub fn has_liquidity(&self) -> bool {
        self.bid_bits.iter().any(|&w| w != 0) || self.ask_bits.iter().any(|&w| w != 0)
    }

    pub fn spread_cents(&self) -> Option<f64> {
        match (self.best_yes_ask(), self.best_yes_bid()) {
            (Some((a, _)), Some((b, _))) => Some(((a - b) * 10_000.0).round() / 10_000.0),
            _ => None,
        }
    }

    pub fn mid_yes_cents(&self) -> Option<f64> {
        match (self.best_yes_ask(), self.best_yes_bid()) {
            (Some((a, _)), Some((b, _))) => Some(0.5 * (a + b)),
            (Some((a, _)), None) => Some(a),
            (None, Some((b, _))) => Some(b),
            (None, None) => None,
        }
    }

    #[pyo3(signature = (depth=5))]
    pub fn top_yes_asks(&self, depth: usize) -> Vec<(f64, f64)> {
        if depth == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(depth.min(64));
        for (w, &word_init) in self.ask_bits.iter().enumerate() {
            let mut word = word_init;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let slot = (w << 6) + tz;
                out.push((slot_to_price(slot), self.asks[slot]));
                if out.len() >= depth {
                    return out;
                }
                word &= word - 1;
            }
        }
        out
    }

    #[pyo3(signature = (depth=5))]
    pub fn top_yes_bids(&self, depth: usize) -> Vec<(f64, f64)> {
        if depth == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(depth.min(64));
        for (w, &word_init) in self.bid_bits.iter().enumerate().rev() {
            let mut word = word_init;
            while word != 0 {
                let bit = 63 - (word.leading_zeros() as usize);
                let slot = (w << 6) + bit;
                out.push((slot_to_price(slot), self.bids[slot]));
                if out.len() >= depth {
                    return out;
                }
                word &= !(1u64 << bit);
            }
        }
        out
    }

    #[pyo3(signature = (depth=5))]
    pub fn top_no_asks(&self, depth: usize) -> Vec<(f64, f64)> {
        self.top_yes_bids(depth)
            .into_iter()
            .map(|(p, sz)| (((100.0 - p) * 100.0).round() / 100.0, sz))
            .collect()
    }

    pub fn resting_size_at(&self, is_bid: bool, yes_price_cents: f64) -> f64 {
        match price_to_slot(yes_price_cents) {
            Some(slot) => {
                if is_bid {
                    self.bids[slot]
                } else {
                    self.asks[slot]
                }
            }
            None => 0.0,
        }
    }

    pub fn consume_liquidity(&mut self, is_bid: bool, yes_price_cents: f64, contracts: f64) -> f64 {
        if !contracts.is_finite() || contracts <= 0.0 {
            return 0.0;
        }
        let Some(slot) = price_to_slot(yes_price_cents) else {
            return 0.0;
        };
        if is_bid {
            let avail = self.bids[slot];
            let taken = avail.min(contracts);
            let rem = avail - taken;
            if rem <= 1e-9 {
                self.bids[slot] = 0.0;
                clear_bit(&mut self.bid_bits, slot);
            } else {
                self.bids[slot] = rem;
            }
            taken
        } else {
            let avail = self.asks[slot];
            let taken = avail.min(contracts);
            let rem = avail - taken;
            if rem <= 1e-9 {
                self.asks[slot] = 0.0;
                clear_bit(&mut self.ask_bits, slot);
            } else {
                self.asks[slot] = rem;
            }
            taken
        }
    }

    #[pyo3(signature = (buy_yes, clip_contracts, max_depth=50))]
    pub fn walk_vwap(
        &self,
        buy_yes: bool,
        clip_contracts: i64,
        max_depth: usize,
    ) -> Option<(f64, f64, bool)> {
        if clip_contracts <= 0 {
            return None;
        }
        let levels = if buy_yes {
            self.top_yes_asks(max_depth)
        } else {
            self.top_no_asks(max_depth)
        };
        if levels.is_empty() {
            return None;
        }

        let mut remaining = clip_contracts as f64;
        let mut notional_cents = 0.0;
        let mut filled = 0.0;
        let mut last_price = levels[0].0;

        for (price, avail) in &levels {
            last_price = *price;
            let take = remaining.min(*avail);
            notional_cents += take * (*price);
            filled += take;
            remaining -= take;
            if remaining <= 1e-9 {
                break;
            }
        }

        let exhausted = remaining > 1e-9;
        if exhausted {
            let cap = if last_price > 99.0 { 99.9 } else { 99.0 };
            let worst_price = (last_price + 3.0).min(cap);
            notional_cents += remaining * worst_price;
        }

        Some((notional_cents / (clip_contracts as f64), filled, exhausted))
    }

    #[pyo3(signature = (target_size_contracts, tick_deci_cent=false))]
    pub fn compute_lip_reference(
        &self,
        target_size_contracts: f64,
        tick_deci_cent: bool,
    ) -> (
        Option<f64>,
        Option<f64>,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        bool,
        bool,
    ) {
        let thresh = (0.20 * target_size_contracts * 10_000.0).round() / 10_000.0;
        let bids_desc = self.top_yes_bids(256);
        let asks_asc = self.top_yes_asks(256);

        let best_bid = bids_desc.first().map(|kv| kv.0);
        let best_ask = asks_asc.first().map(|kv| kv.0);
        let total_bid_depth: f64 = bids_desc.iter().map(|kv| kv.1).sum();
        let total_ask_depth: f64 = asks_asc.iter().map(|kv| kv.1).sum();

        let mut cum_bid = 0.0;
        let mut ref_bid_opt: Option<f64> = None;
        let mut shield_bid = 0.0;
        for (p_c, sz) in &bids_desc {
            if cum_bid + sz >= thresh - 1e-9 {
                ref_bid_opt = Some(*p_c);
                break;
            }
            cum_bid += sz;
            shield_bid += sz;
        }

        let mut bid_shortfall = false;
        let mut ref_bid = match ref_bid_opt {
            Some(v) => v,
            None => {
                bid_shortfall = true;
                if let Some((last_p, _)) = bids_desc.last() {
                    let rb = *last_p;
                    shield_bid = bids_desc.iter().filter(|(p, _)| *p > rb).map(|(_, s)| *s).sum();
                    rb
                } else {
                    shield_bid = 0.0;
                    clamp_grid(best_ask.map(|a| a - 4.0).unwrap_or(48.0), tick_deci_cent)
                }
            }
        };

        let mut cum_ask = 0.0;
        let mut ref_ask_opt: Option<f64> = None;
        let mut shield_ask = 0.0;
        for (p_c, sz) in &asks_asc {
            if cum_ask + sz >= thresh - 1e-9 {
                ref_ask_opt = Some(*p_c);
                break;
            }
            cum_ask += sz;
            shield_ask += sz;
        }

        let mut ask_shortfall = false;
        let mut ref_ask = match ref_ask_opt {
            Some(v) => v,
            None => {
                ask_shortfall = true;
                if let Some((last_p, _)) = asks_asc.last() {
                    let ra = *last_p;
                    shield_ask = asks_asc.iter().filter(|(p, _)| *p < ra).map(|(_, s)| *s).sum();
                    ra
                } else {
                    shield_ask = 0.0;
                    clamp_grid(best_bid.map(|b| b + 4.0).unwrap_or(52.0), tick_deci_cent)
                }
            }
        };

        if ref_bid >= ref_ask {
            let mid_anchor = 0.5 * (ref_bid + ref_ask);
            let step = if tick_deci_cent && (mid_anchor <= 10.0 || mid_anchor >= 90.0) {
                0.1
            } else {
                1.0
            };
            ref_bid = clamp_grid(mid_anchor - step, tick_deci_cent);
            ref_ask = clamp_grid((mid_anchor + step).max(ref_bid + step), tick_deci_cent);
        }

        let ref_no_bid = ((100.0 - ref_ask) * 100.0).round() / 100.0;
        (
            best_bid,
            best_ask,
            ref_bid,
            ref_ask,
            ref_no_bid,
            shield_bid,
            shield_ask,
            total_bid_depth,
            total_ask_depth,
            bid_shortfall,
            ask_shortfall,
        )
    }

    #[pyo3(signature = (
        target_size_contracts,
        discount_factor,
        period_pool_usd,
        tick_deci_cent = false,
        own_resting_yes_bid_sz = 0.0,
        own_resting_yes_ask_sz = 0.0,
        own_yes_bid_cents = None,
        own_yes_ask_cents = None,
        our_clip_contracts = 50.0
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn evaluate_lip_reference(
        &self,
        target_size_contracts: f64,
        discount_factor: f64,
        period_pool_usd: f64,
        tick_deci_cent: bool,
        own_resting_yes_bid_sz: f64,
        own_resting_yes_ask_sz: f64,
        own_yes_bid_cents: Option<f64>,
        own_yes_ask_cents: Option<f64>,
        our_clip_contracts: f64,
    ) -> PyResult<(
        Option<f64>,
        Option<f64>,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        bool,
        bool,
        f64,
        f64,
    )> {
        if !target_size_contracts.is_finite()
            || target_size_contracts <= 0.0
            || target_size_contracts > 1e12
        {
            return Err(PyValueError::new_err(
                "target_size_contracts must be finite and in (0, 1e12]",
            ));
        }
        if !discount_factor.is_finite() || discount_factor <= 0.0 || discount_factor > 1.0 {
            return Err(PyValueError::new_err(
                "discount_factor must be finite and in (0, 1]",
            ));
        }
        if !period_pool_usd.is_finite() || period_pool_usd < 0.0 || period_pool_usd > 1e12 {
            return Err(PyValueError::new_err(
                "period_pool_usd must be finite and in [0, 1e12]",
            ));
        }
        if !own_resting_yes_bid_sz.is_finite()
            || own_resting_yes_bid_sz.abs() > 1e12
            || !own_resting_yes_ask_sz.is_finite()
            || own_resting_yes_ask_sz.abs() > 1e12
            || !our_clip_contracts.is_finite()
            || our_clip_contracts.abs() > 1e12
        {
            return Err(PyValueError::new_err(
                "resting sizes and our_clip_contracts must be finite and within [-1e12, 1e12]",
            ));
        }
        if own_yes_bid_cents.is_some_and(|p| !p.is_finite() || p.abs() > 1e6)
            || own_yes_ask_cents.is_some_and(|p| !p.is_finite() || p.abs() > 1e6)
        {
            return Err(PyValueError::new_err(
                "own_yes_bid_cents / own_yes_ask_cents must be finite and within [-1e6, 1e6]",
            ));
        }

        let thresh = (0.20 * target_size_contracts * 10_000.0).round() / 10_000.0;

        // Pass 1a: Register-only bitset scan over ALL occupied YES bids descending (0 Vec allocs)
        let mut best_bid: Option<f64> = None;
        let mut worst_bid: Option<f64> = None;
        let mut total_bid_depth = 0.0;
        let mut depth_before_last_bid = 0.0;
        let mut cum_bid = 0.0;
        let mut ref_bid_opt: Option<f64> = None;
        let mut shield_bid = 0.0;

        for (w, &word_init) in self.bid_bits.iter().enumerate().rev() {
            let mut word = word_init;
            while word != 0 {
                let bit = 63 - (word.leading_zeros() as usize);
                let slot = (w << 6) + bit;
                word &= !(1u64 << bit);
                let p_c = slot_to_price(slot);
                let sz = self.bids[slot];
                if best_bid.is_none() {
                    best_bid = Some(p_c);
                }
                worst_bid = Some(p_c);
                depth_before_last_bid = total_bid_depth;
                total_bid_depth += sz;
                if ref_bid_opt.is_none() {
                    if cum_bid + sz >= thresh - 1e-9 {
                        ref_bid_opt = Some(p_c);
                    } else {
                        cum_bid += sz;
                        shield_bid += sz;
                    }
                }
            }
        }

        // Pass 1b: Register-only bitset scan over ALL occupied YES asks ascending (0 Vec allocs)
        let mut best_ask: Option<f64> = None;
        let mut worst_ask: Option<f64> = None;
        let mut total_ask_depth = 0.0;
        let mut depth_before_last_ask = 0.0;
        let mut cum_ask = 0.0;
        let mut ref_ask_opt: Option<f64> = None;
        let mut shield_ask = 0.0;

        for (w, &word_init) in self.ask_bits.iter().enumerate() {
            let mut word = word_init;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let slot = (w << 6) + tz;
                word &= word - 1;
                let p_c = slot_to_price(slot);
                let sz = self.asks[slot];
                if best_ask.is_none() {
                    best_ask = Some(p_c);
                }
                worst_ask = Some(p_c);
                depth_before_last_ask = total_ask_depth;
                total_ask_depth += sz;
                if ref_ask_opt.is_none() {
                    if cum_ask + sz >= thresh - 1e-9 {
                        ref_ask_opt = Some(p_c);
                    } else {
                        cum_ask += sz;
                        shield_ask += sz;
                    }
                }
            }
        }

        let mut bid_shortfall = false;
        let mut ref_bid = match ref_bid_opt {
            Some(v) => v,
            None => {
                bid_shortfall = true;
                if let Some(wb) = worst_bid {
                    shield_bid = depth_before_last_bid;
                    wb
                } else {
                    shield_bid = 0.0;
                    clamp_grid(best_ask.map(|a| a - 4.0).unwrap_or(48.0), tick_deci_cent)
                }
            }
        };

        let mut ask_shortfall = false;
        let mut ref_ask = match ref_ask_opt {
            Some(v) => v,
            None => {
                ask_shortfall = true;
                if let Some(wa) = worst_ask {
                    shield_ask = depth_before_last_ask;
                    wa
                } else {
                    shield_ask = 0.0;
                    clamp_grid(best_bid.map(|b| b + 4.0).unwrap_or(52.0), tick_deci_cent)
                }
            }
        };

        if ref_bid >= ref_ask {
            let mid_anchor = 0.5 * (ref_bid + ref_ask);
            let step = if tick_deci_cent && (mid_anchor <= 10.0 || mid_anchor >= 90.0) {
                0.1
            } else {
                1.0
            };
            ref_bid = clamp_grid(mid_anchor - step, tick_deci_cent);
            ref_ask = clamp_grid((mid_anchor + step).max(ref_bid + step), tick_deci_cent);
        }

        let ref_no_bid = ((100.0 - ref_ask) * 100.0).round() / 100.0;

        // Pass 2: Fused ex-self distance-weighted LIP score over bitsets (0 Vec allocs)
        let own_bid_slot = own_yes_bid_cents.and_then(price_to_slot);
        let mut own_bid_rem = own_resting_yes_bid_sz.max(0.0);
        let mut bid_existing_score = 0.0;
        let mut capped_bid_rem = target_size_contracts;
        'bid_score: for (w, &word_init) in self.bid_bits.iter().enumerate().rev() {
            let mut word = word_init;
            while word != 0 {
                if capped_bid_rem <= 0.0 {
                    break 'bid_score;
                }
                let bit = 63 - (word.leading_zeros() as usize);
                let slot = (w << 6) + bit;
                word &= !(1u64 << bit);
                let p_c = slot_to_price(slot);
                let mut ex_sz = self.bids[slot];
                if own_bid_rem > 0.0 && own_bid_slot == Some(slot) {
                    let deduct = ex_sz.min(own_bid_rem);
                    ex_sz -= deduct;
                    own_bid_rem -= deduct;
                }
                if ex_sz <= 0.0 {
                    continue;
                }
                let eligible_sz = ex_sz.min(capped_bid_rem);
                let dist = (ref_bid - p_c).max(0.0);
                bid_existing_score += eligible_sz * discount_factor.powf(dist);
                capped_bid_rem -= eligible_sz;
            }
        }
        if own_bid_rem > 0.0 && own_yes_bid_cents.is_none() {
            bid_existing_score =
                (bid_existing_score - own_bid_rem.min(target_size_contracts)).max(0.0);
        }

        let own_ask_slot = own_yes_ask_cents.and_then(price_to_slot);
        let mut own_ask_rem = own_resting_yes_ask_sz.max(0.0);
        let mut ask_existing_score = 0.0;
        let mut capped_ask_rem = target_size_contracts;
        'ask_score: for (w, &word_init) in self.ask_bits.iter().enumerate() {
            let mut word = word_init;
            while word != 0 {
                if capped_ask_rem <= 0.0 {
                    break 'ask_score;
                }
                let tz = word.trailing_zeros() as usize;
                let slot = (w << 6) + tz;
                word &= word - 1;
                let p_c = slot_to_price(slot);
                let mut ex_sz = self.asks[slot];
                if own_ask_rem > 0.0 && own_ask_slot == Some(slot) {
                    let deduct = ex_sz.min(own_ask_rem);
                    ex_sz -= deduct;
                    own_ask_rem -= deduct;
                }
                if ex_sz <= 0.0 {
                    continue;
                }
                let eligible_sz = ex_sz.min(capped_ask_rem);
                let dist = (p_c - ref_ask).max(0.0);
                ask_existing_score += eligible_sz * discount_factor.powf(dist);
                capped_ask_rem -= eligible_sz;
            }
        }
        if own_ask_rem > 0.0 && own_yes_ask_cents.is_none() {
            ask_existing_score =
                (ask_existing_score - own_ask_rem.min(target_size_contracts)).max(0.0);
        }

        let existing_score = (bid_existing_score + ask_existing_score).max(0.0);
        let clip_eff = our_clip_contracts.max(1.0).min(target_size_contracts);
        let our_two_sided_score = 2.0 * clip_eff;
        let denom = existing_score + our_two_sided_score;
        let share = if denom > 0.0 {
            our_two_sided_score / denom
        } else {
            0.0
        };
        let period_credit_usd = period_pool_usd * share;

        Ok((
            best_bid,
            best_ask,
            round_ties_even_scaled(ref_bid, 100.0),
            round_ties_even_scaled(ref_ask, 100.0),
            ref_no_bid,
            round_ties_even_scaled(shield_bid, 100.0),
            round_ties_even_scaled(shield_ask, 100.0),
            round_ties_even_scaled(total_bid_depth, 100.0),
            round_ties_even_scaled(total_ask_depth, 100.0),
            bid_shortfall,
            ask_shortfall,
            round_ties_even_scaled(period_credit_usd, 10_000.0),
            round_ties_even_scaled(share * 100.0, 10_000.0),
        ))
    }

    /// Zero-allocation `[u64; 157]` bitset queue-ahead scanner (`< 40 ns`):
    /// - `is_yes_bid == true` (`BUY YES @ p`): sums all occupied `yes_bids[s]` strictly better (`s > s0`)
    ///   plus resting depth at `s0`, subtracting `min(level[s_own], own_resting_at_price)` whenever our
    ///   own resting order at `own_resting_price_cents` (`price_cents` if `None`) sits at or strictly
    ///   better than `price_cents` (`s_own >= s0`, eliminating phantom self-shield on retreats).
    /// - `is_yes_bid == false` (`SELL YES @ p`, i.e., `BUY NO @ (100 - p)`): sums all occupied
    ///   `yes_asks[s]` at or better (`s <= s0`), subtracting ex-self depth whenever `s_own <= s0`.
    #[pyo3(signature = (is_yes_bid, price_cents, own_resting_at_price=0.0, own_resting_price_cents=None))]
    pub fn queue_ahead_contracts(
        &self,
        is_yes_bid: bool,
        price_cents: f64,
        own_resting_at_price: f64,
        own_resting_price_cents: Option<f64>,
    ) -> PyResult<f64> {
        if !price_cents.is_finite() || !(price_cents * 100.0).is_finite() {
            return Err(PyValueError::new_err("price_cents must be finite"));
        }
        if !own_resting_at_price.is_finite() || !(0.0..=1e12).contains(&own_resting_at_price) {
            return Err(PyValueError::new_err(
                "own_resting_at_price must be finite and in [0.0, 1e12]",
            ));
        }
        if let Some(opx) = own_resting_price_cents {
            if !opx.is_finite() || !(opx * 100.0).is_finite() {
                return Err(PyValueError::new_err(
                    "own_resting_price_cents must be finite when provided",
                ));
            }
        }
        if !self.is_synced {
            return Ok(0.0);
        }

        let own_amt = own_resting_at_price.max(0.0);
        let s_own_opt: Option<usize> = if own_amt > 0.0 {
            let own_px = own_resting_price_cents.unwrap_or(price_cents);
            let own_scaled = (own_px * 100.0).round();
            if (1.0..=9_999.0).contains(&own_scaled) {
                Some(own_scaled as usize)
            } else {
                None
            }
        } else {
            None
        };

        let scaled = (price_cents * 100.0).round();
        let mut acc = 0.0_f64;

        if is_yes_bid {
            if scaled > 9_999.0 {
                return Ok(0.0);
            }
            if scaled < 1.0 {
                for w in 0..BITSET_WORDS {
                    let mut word = self.bid_bits[w];
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let slot = (w << 6) + tz;
                        let sz = self.bids[slot];
                        acc += if s_own_opt == Some(slot) {
                            (sz - own_amt).max(0.0)
                        } else {
                            sz
                        };
                        word &= word - 1;
                    }
                }
                return Ok(round_ties_even_scaled(acc, 1_000_000.0));
            }

            let s0 = scaled as usize;
            let w0 = s0 >> 6;
            let b0 = s0 & 63;
            let sz0 = self.bids[s0];
            if sz0 > 0.0 {
                acc += if s_own_opt == Some(s0) {
                    (sz0 - own_amt).max(0.0)
                } else {
                    sz0
                };
            }
            if b0 < 63 {
                let mut word = self.bid_bits[w0] & (!0u64 << (b0 + 1));
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let slot = (w0 << 6) + tz;
                    let sz = self.bids[slot];
                    acc += if s_own_opt == Some(slot) {
                        (sz - own_amt).max(0.0)
                    } else {
                        sz
                    };
                    word &= word - 1;
                }
            }
            for w in (w0 + 1)..BITSET_WORDS {
                let mut word = self.bid_bits[w];
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let slot = (w << 6) + tz;
                    let sz = self.bids[slot];
                    acc += if s_own_opt == Some(slot) {
                        (sz - own_amt).max(0.0)
                    } else {
                        sz
                    };
                    word &= word - 1;
                }
            }
        } else {
            if scaled < 1.0 {
                return Ok(0.0);
            }
            if scaled > 9_999.0 {
                for w in 0..BITSET_WORDS {
                    let mut word = self.ask_bits[w];
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let slot = (w << 6) + tz;
                        let sz = self.asks[slot];
                        acc += if s_own_opt == Some(slot) {
                            (sz - own_amt).max(0.0)
                        } else {
                            sz
                        };
                        word &= word - 1;
                    }
                }
                return Ok(round_ties_even_scaled(acc, 1_000_000.0));
            }

            let s0 = scaled as usize;
            let w0 = s0 >> 6;
            let b0 = s0 & 63;
            for w in 0..w0 {
                let mut word = self.ask_bits[w];
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let slot = (w << 6) + tz;
                    let sz = self.asks[slot];
                    acc += if s_own_opt == Some(slot) {
                        (sz - own_amt).max(0.0)
                    } else {
                        sz
                    };
                    word &= word - 1;
                }
            }
            if b0 > 0 {
                let mut word = self.ask_bits[w0] & ((1u64 << b0) - 1);
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let slot = (w0 << 6) + tz;
                    let sz = self.asks[slot];
                    acc += if s_own_opt == Some(slot) {
                        (sz - own_amt).max(0.0)
                    } else {
                        sz
                    };
                    word &= word - 1;
                }
            }
            let sz0 = self.asks[s0];
            if sz0 > 0.0 {
                acc += if s_own_opt == Some(s0) {
                    (sz0 - own_amt).max(0.0)
                } else {
                    sz0
                };
            }
        }

        Ok(round_ties_even_scaled(acc, 1_000_000.0))
    }

    /// Fused zero-dict register kernel (`< 75 ns`, `0` heap allocations) combining
    /// `[u64; 157]` bitset `queue_ahead_contracts` with Cont-Kukanov + VPIN `erfcx_cody`
    /// Inverse-Gaussian hitting probability (`maker_rebate_cents` defaults to `0.0`), returning:
    /// `(q_a_r, fill_prob_r, toxic_fill_share_r, net_ev_cents_per_ct_r, should_quote)`.
    #[pyo3(signature = (
        is_yes_bid,
        price_cents,
        own_resting_at_price,
        order_contracts,
        horizon_sec,
        uninformed_rate_per_sec,
        cancel_rate_per_sec=0.5,
        ck_depletion_eta=0.5,
        vpin=0.25,
        vpin_warn_threshold=0.55,
        toxic_arrival_psi=2.0,
        gross_edge_or_half_spread_cents=1.0,
        maker_rebate_cents=0.0,
        maker_fee_cents=0.0,
        toxic_jump_cents=3.5,
        own_resting_price_cents=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_queue_hazard_ev(
        &self,
        is_yes_bid: bool,
        price_cents: f64,
        own_resting_at_price: f64,
        order_contracts: f64,
        horizon_sec: f64,
        uninformed_rate_per_sec: f64,
        cancel_rate_per_sec: f64,
        ck_depletion_eta: f64,
        vpin: f64,
        vpin_warn_threshold: f64,
        toxic_arrival_psi: f64,
        gross_edge_or_half_spread_cents: f64,
        maker_rebate_cents: f64,
        maker_fee_cents: f64,
        toxic_jump_cents: f64,
        own_resting_price_cents: Option<f64>,
    ) -> PyResult<(f64, f64, f64, f64, bool)> {
        let q_a_r = self.queue_ahead_contracts(
            is_yes_bid,
            price_cents,
            own_resting_at_price,
            own_resting_price_cents,
        )?;
        let (fill_prob_r, _q_eff_r, _mu_q_r, _sigma_q_r, _lam_tox_r, toxic_share_r, net_ev_r, _tot_usd_r, should_quote) =
            eval_maker_queue_hazard_core(
                q_a_r,
                order_contracts,
                horizon_sec,
                uninformed_rate_per_sec,
                cancel_rate_per_sec,
                ck_depletion_eta,
                vpin,
                vpin_warn_threshold,
                toxic_arrival_psi,
                gross_edge_or_half_spread_cents,
                maker_rebate_cents,
                maker_fee_cents,
                toxic_jump_cents,
            )?;
        Ok((q_a_r, fill_prob_r, toxic_share_r, net_ev_r, should_quote))
    }
}

#[derive(Clone, Copy, Default)]
struct VpinRingSlot {
    bucket_index: usize,
    volume: f64,
    price_open: f64,
    price_close: f64,
    delta_p: f64,
    direct_buy_vol: f64,
    direct_sell_vol: f64,
    direct_known_vol: f64,
    cls_volume: f64,
    cls_buy_vol: f64,
    cls_sell_vol: f64,
    cls_imbalance: f64,
}

/// Stateful pre-allocated circular-ring VPIN engine with `0.000000` parity to `VpinToxicityEngine`,
/// maintaining `last_closed_price` continuity across ring wrap-around (`> 2,048` buckets).
#[pyclass]
pub struct FastVpinRing {
    bucket_vol: f64,
    win_n: usize,
    mode_str: String,
    agg_weight: f64,
    cdf_hist_cap: usize,
    min_cdf_hist: usize,
    s_floor: f64,
    ring_cap: usize,
    ring: Vec<VpinRingSlot>,
    ring_head: usize,
    ring_len: usize,
    vpin_hist: Vec<f64>,
    vpin_hist_head: usize,
    vpin_hist_len: usize,
    total_completed: usize,
    last_closed_px: Option<f64>,
    last_vpin: f64,
    last_sigma_dp: f64,
    cur_vol: f64,
    cur_open: Option<f64>,
    cur_close: Option<f64>,
    cur_direct_buy: f64,
    cur_direct_sell: f64,
    cur_direct_known: f64,
}

impl FastVpinRing {
    #[inline]
    fn slot_at(&self, logical_idx: usize) -> &VpinRingSlot {
        let phys = (self.ring_head + logical_idx) % self.ring_cap;
        &self.ring[phys]
    }

    #[inline]
    fn slot_at_mut(&mut self, logical_idx: usize) -> &mut VpinRingSlot {
        let phys = (self.ring_head + logical_idx) % self.ring_cap;
        &mut self.ring[phys]
    }

    fn push_raw_slot(&mut self, slot: VpinRingSlot) {
        if self.ring_len < self.ring_cap {
            let phys = (self.ring_head + self.ring_len) % self.ring_cap;
            self.ring[phys] = slot;
            self.ring_len += 1;
        } else {
            self.ring[self.ring_head] = slot;
            self.ring_head = (self.ring_head + 1) % self.ring_cap;
        }
    }

    fn push_vpin_hist(&mut self, v: f64) {
        if self.vpin_hist_len < self.cdf_hist_cap {
            let phys = (self.vpin_hist_head + self.vpin_hist_len) % self.cdf_hist_cap;
            self.vpin_hist[phys] = v;
            self.vpin_hist_len += 1;
        } else {
            self.vpin_hist[self.vpin_hist_head] = v;
            self.vpin_hist_head = (self.vpin_hist_head + 1) % self.cdf_hist_cap;
        }
    }

    fn recompute_active_window(&mut self) -> (f64, f64) {
        if self.ring_len == 0 {
            self.last_vpin = 0.0;
            self.last_sigma_dp = self.s_floor;
            return (0.0, self.s_floor);
        }

        let m_sigma = self.ring_len.min(self.win_n.max(2));
        let sigma_start = self.ring_len - m_sigma;
        let sigma_dp = if m_sigma >= 2 {
            let mut sum_dp = 0.0;
            for idx in sigma_start..self.ring_len {
                sum_dp += self.slot_at(idx).delta_p;
            }
            let mean_dp = sum_dp / (m_sigma as f64);
            let mut var_acc = 0.0;
            for idx in sigma_start..self.ring_len {
                let d = self.slot_at(idx).delta_p - mean_dp;
                var_acc += d * d;
            }
            (var_acc / ((m_sigma - 1) as f64))
                .max(0.0)
                .sqrt()
                .max(self.s_floor)
        } else {
            self.slot_at(sigma_start).delta_p.abs().max(self.s_floor)
        };

        let win_count = self.ring_len.min(self.win_n);
        let win_start = self.ring_len - win_count;
        let mode_code: u8 = match self.mode_str.as_str() {
            "bvc" => 0,
            "direct_aggressor" => 1,
            _ => 2,
        };
        let w_agg = self.agg_weight;
        let mut total_imb = 0.0;

        for idx in win_start..self.ring_len {
            let (v, dp, d_buy, d_known) = {
                let sl = self.slot_at(idx);
                (
                    sl.volume.max(0.0),
                    sl.delta_p,
                    sl.direct_buy_vol,
                    sl.direct_known_vol,
                )
            };
            let z_bvc = (dp / sigma_dp).clamp(-12.0, 12.0);
            let phi = std_norm_cdf_fast(z_bvc);
            let v_bvc_buy = v * phi;
            let raw_buy = if mode_code == 0 {
                v_bvc_buy
            } else {
                let unknown = (v - d_known).max(0.0);
                let v_dir_buy = d_buy + unknown * phi;
                if mode_code == 1 {
                    v_dir_buy
                } else {
                    w_agg * v_dir_buy + (1.0 - w_agg) * v_bvc_buy
                }
            };
            let v_buy = raw_buy.clamp(0.0, v);
            let v_sell = (v - v_buy).max(0.0);
            let imb = (v_buy - v_sell).abs();

            let r_vol = round_ties_even_scaled(v, 1_000_000.0);
            let r_buy = round_ties_even_scaled(v_buy, 1_000_000.0);
            let r_sell = round_ties_even_scaled(v_sell, 1_000_000.0);
            let r_imb = round_ties_even_scaled(imb, 1_000_000.0);
            total_imb += r_imb;

            let sl_mut = self.slot_at_mut(idx);
            sl_mut.cls_volume = r_vol;
            sl_mut.cls_buy_vol = r_buy;
            sl_mut.cls_sell_vol = r_sell;
            sl_mut.cls_imbalance = r_imb;
        }

        let vpin = (total_imb / ((win_count as f64) * self.bucket_vol)).clamp(0.0, 1.0);
        self.last_vpin = vpin;
        self.last_sigma_dp = sigma_dp;
        (vpin, sigma_dp)
    }
}

#[pymethods]
impl FastVpinRing {
    #[new]
    #[pyo3(signature = (
        bucket_volume = 500.0,
        window_n = 10,
        classification_mode = "bvc",
        aggressor_weight = 0.50,
        cdf_history_size = 200,
        min_cdf_history = None,
        sigma_floor = 1e-4,
        ring_capacity = 2048
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bucket_volume: f64,
        window_n: usize,
        classification_mode: &str,
        aggressor_weight: f64,
        cdf_history_size: usize,
        min_cdf_history: Option<usize>,
        sigma_floor: f64,
        ring_capacity: usize,
    ) -> PyResult<Self> {
        if !bucket_volume.is_finite() || !(1e-3..=1e12).contains(&bucket_volume) {
            return Err(PyValueError::new_err(format!(
                "bucket_volume must be finite and in [1e-3, 1e12], got {}",
                bucket_volume
            )));
        }
        if !(1..=10_000).contains(&window_n) {
            return Err(PyValueError::new_err(format!(
                "window_n must be in [1, 10000], got {}",
                window_n
            )));
        }
        let mode = classification_mode.trim().to_ascii_lowercase();
        if mode != "bvc" && mode != "direct_aggressor" && mode != "blended" {
            return Err(PyValueError::new_err(format!(
                "Unsupported classification_mode: {}",
                classification_mode
            )));
        }
        if !aggressor_weight.is_finite() || !(0.0..=1.0).contains(&aggressor_weight) {
            return Err(PyValueError::new_err(format!(
                "aggressor_weight must be in [0, 1], got {}",
                aggressor_weight
            )));
        }
        if !(1..=1_000_000).contains(&cdf_history_size) {
            return Err(PyValueError::new_err(format!(
                "cdf_history_size must be in [1, 1000000], got {}",
                cdf_history_size
            )));
        }
        if let Some(mch) = min_cdf_history {
            if !(1..=100_000).contains(&mch) {
                return Err(PyValueError::new_err(format!(
                    "min_cdf_history must be in [1, 100000], got {}",
                    mch
                )));
            }
        }
        if !sigma_floor.is_finite() || !(1e-12..=1e9).contains(&sigma_floor) {
            return Err(PyValueError::new_err(format!(
                "sigma_floor must be finite and in [1e-12, 1e9], got {}",
                sigma_floor
            )));
        }
        let eff_min_cdf = min_cdf_history.unwrap_or_else(|| window_n.max(10));
        let cap = ring_capacity
            .max(2_048)
            .max(window_n.saturating_mul(8))
            .min(1_000_000);
        let hist_cap = cdf_history_size.min(1_000_000);

        Ok(Self {
            bucket_vol: bucket_volume,
            win_n: window_n,
            mode_str: mode,
            agg_weight: aggressor_weight,
            cdf_hist_cap: hist_cap,
            min_cdf_hist: eff_min_cdf,
            s_floor: sigma_floor,
            ring_cap: cap,
            ring: vec![VpinRingSlot::default(); cap],
            ring_head: 0,
            ring_len: 0,
            vpin_hist: vec![0.0; hist_cap],
            vpin_hist_head: 0,
            vpin_hist_len: 0,
            total_completed: 0,
            last_closed_px: None,
            last_vpin: 0.0,
            last_sigma_dp: sigma_floor,
            cur_vol: 0.0,
            cur_open: None,
            cur_close: None,
            cur_direct_buy: 0.0,
            cur_direct_sell: 0.0,
            cur_direct_known: 0.0,
        })
    }

    #[getter]
    pub fn bucket_volume(&self) -> f64 {
        self.bucket_vol
    }

    #[getter]
    pub fn window_n(&self) -> usize {
        self.win_n
    }

    #[getter]
    pub fn classification_mode(&self) -> &str {
        &self.mode_str
    }

    #[getter]
    pub fn total_buckets_completed(&self) -> usize {
        self.total_completed
    }

    #[getter]
    pub fn current_bucket_volume(&self) -> f64 {
        self.cur_vol
    }

    #[getter]
    pub fn last_closed_price(&self) -> Option<f64> {
        self.last_closed_px
    }

    pub fn reset(&mut self) {
        self.ring_head = 0;
        self.ring_len = 0;
        self.vpin_hist_head = 0;
        self.vpin_hist_len = 0;
        self.total_completed = 0;
        self.last_closed_px = None;
        self.last_vpin = 0.0;
        self.last_sigma_dp = self.s_floor;
        self.cur_vol = 0.0;
        self.cur_open = None;
        self.cur_close = None;
        self.cur_direct_buy = 0.0;
        self.cur_direct_sell = 0.0;
        self.cur_direct_known = 0.0;
    }

    #[pyo3(signature = (price_cents, contracts, aggressor_side=None))]
    pub fn ingest_trade(
        &mut self,
        price_cents: f64,
        contracts: f64,
        aggressor_side: Option<&str>,
    ) -> PyResult<Vec<(usize, f64, f64, f64, f64, f64, f64)>> {
        if !price_cents.is_finite()
            || price_cents.abs() > 1e9
            || !contracts.is_finite()
            || contracts > 1e12
        {
            return Err(PyValueError::new_err(
                "price_cents (|p| <= 1e9) and contracts (<= 1e12) must be finite within bounds",
            ));
        }
        if contracts <= 0.0 {
            return Ok(Vec::new());
        }
        let side_code: u8 = match aggressor_side {
            Some(s) => {
                let up = s.trim().to_ascii_uppercase();
                if matches!(up.as_str(), "BUY" | "B" | "YES" | "+1" | "1") {
                    1
                } else if matches!(up.as_str(), "SELL" | "S" | "NO" | "-1") {
                    2
                } else {
                    0
                }
            }
            None => 0,
        };

        let close_eps = 1e-9 * self.bucket_vol;
        let rem_eps = 1e-12 * self.bucket_vol.min(1.0);
        let warmup = self.win_n.max(2);
        let mut rem = contracts;
        let mut closed_count: usize = 0;

        while rem > rem_eps {
            // O(1) exact whale-sweep fast-forward once 1 initial + max(win_n, 2) interior buckets settle
            if self.ring_len > 0
                && closed_count >= warmup.saturating_add(1)
                && self.cur_vol == 0.0
                && rem >= self.bucket_vol - close_eps
            {
                let m_rem = ((rem + close_eps) / self.bucket_vol).floor() as usize;
                if m_rem > 1 {
                    let template = *self.slot_at(self.ring_len - 1);
                    let steady_vpin = self.last_vpin;
                    let base_seq = self.total_completed;
                    let keep_ring = m_rem.min(self.ring_cap);
                    let first_kept_seq = base_seq + (m_rem - keep_ring);
                    for offset in 0..keep_ring {
                        let mut sl = template;
                        sl.bucket_index = first_kept_seq + offset;
                        self.push_raw_slot(sl);
                    }
                    let keep_hist = m_rem.min(self.cdf_hist_cap);
                    for _ in 0..keep_hist {
                        self.push_vpin_hist(steady_vpin);
                    }
                    self.total_completed += m_rem;
                    closed_count += m_rem;
                    rem = (rem - (m_rem as f64) * self.bucket_vol).max(0.0);
                    continue;
                }
            }

            if self.cur_open.is_none() {
                self.cur_open = Some(price_cents);
            }
            self.cur_close = Some(price_cents);

            let cap = (self.bucket_vol - self.cur_vol).max(0.0);
            let take = rem.min(cap);
            self.cur_vol += take;
            rem -= take;

            if side_code == 1 {
                self.cur_direct_buy += take;
                self.cur_direct_known += take;
            } else if side_code == 2 {
                self.cur_direct_sell += take;
                self.cur_direct_known += take;
            }

            if self.cur_vol >= self.bucket_vol - close_eps {
                let seq_idx = self.total_completed;
                self.total_completed += 1;
                let p_open = self.cur_open.unwrap_or(price_cents);
                let p_close = self.cur_close.unwrap_or(price_cents);
                let delta_p = match self.last_closed_px {
                    None => p_close - p_open,
                    Some(prev_close) => p_close - prev_close,
                };
                self.last_closed_px = Some(p_close);

                let half_v = round_ties_even_scaled(0.5 * self.bucket_vol, 1_000_000.0);
                let r_bvol = round_ties_even_scaled(self.bucket_vol, 1_000_000.0);
                let raw_slot = VpinRingSlot {
                    bucket_index: seq_idx,
                    volume: self.bucket_vol,
                    price_open: p_open,
                    price_close: p_close,
                    delta_p,
                    direct_buy_vol: self.cur_direct_buy,
                    direct_sell_vol: self.cur_direct_sell,
                    direct_known_vol: self.cur_direct_known,
                    cls_volume: r_bvol,
                    cls_buy_vol: half_v,
                    cls_sell_vol: half_v,
                    cls_imbalance: 0.0,
                };
                self.push_raw_slot(raw_slot);

                self.cur_vol = 0.0;
                self.cur_open = None;
                self.cur_close = None;
                self.cur_direct_buy = 0.0;
                self.cur_direct_sell = 0.0;
                self.cur_direct_known = 0.0;

                let (vpin_val, _) = self.recompute_active_window();
                self.push_vpin_hist(vpin_val);
                closed_count += 1;
            }
        }

        if closed_count == 0 {
            return Ok(Vec::new());
        }
        let retain = closed_count.min(self.ring_len);
        let start = self.ring_len - retain;
        let mut out = Vec::with_capacity(retain);
        for idx in start..self.ring_len {
            let sl = self.slot_at(idx);
            out.push((
                sl.bucket_index,
                sl.cls_volume,
                sl.cls_buy_vol,
                sl.cls_sell_vol,
                sl.cls_imbalance,
                sl.price_open,
                sl.price_close,
            ));
        }
        Ok(out)
    }

    #[pyo3(signature = (historical_vpins=None))]
    pub fn evaluate(&mut self, historical_vpins: Option<Vec<f64>>) -> PyResult<(f64, f64, f64, usize)> {
        if let Some(ref ext) = historical_vpins {
            if ext.len() > 1_000_000 {
                return Err(PyValueError::new_err(
                    "historical_vpins exceeds 1,000,000 element cap",
                ));
            }
            if ext.iter().any(|x| !x.is_finite()) {
                return Err(PyValueError::new_err(
                    "historical_vpins must contain finite floats",
                ));
            }
        }
        let (vpin, sigma_dp) = self.recompute_active_window();
        let vpin_cdf = if let Some(ext) = historical_vpins {
            if ext.is_empty() {
                0.0
            } else {
                let leq = ext.iter().filter(|&&h| h <= vpin + 1e-12).count();
                ((leq as f64) / (ext.len() as f64)).clamp(0.0, 1.0)
            }
        } else if self.vpin_hist_len == 0 {
            0.0
        } else {
            let mut leq: usize = 0;
            for i in 0..self.vpin_hist_len {
                let phys = (self.vpin_hist_head + i) % self.cdf_hist_cap;
                if self.vpin_hist[phys] <= vpin + 1e-12 {
                    leq += 1;
                }
            }
            let mut tot = self.vpin_hist_len;
            if self.vpin_hist_len < self.min_cdf_hist {
                let pad_n = self.min_cdf_hist - self.vpin_hist_len;
                if pad_n == 1 {
                    if 0.40 <= vpin + 1e-12 {
                        leq += 1;
                    }
                    tot += 1;
                } else {
                    for i in 0..pad_n {
                        let prior = 0.15 + (0.50 * (i as f64) / ((pad_n - 1) as f64));
                        if prior <= vpin + 1e-12 {
                            leq += 1;
                        }
                    }
                    tot += pad_n;
                }
            }
            ((leq as f64) / (tot as f64)).clamp(0.0, 1.0)
        };

        Ok((
            round_ties_even_scaled(vpin, 1_000_000.0),
            round_ties_even_scaled(vpin_cdf, 1_000_000.0),
            round_ties_even_scaled(sigma_dp, 1_000_000.0),
            self.total_completed,
        ))
    }

    pub fn buckets(&self) -> Vec<(usize, f64, f64, f64, f64, f64, f64)> {
        let mut out = Vec::with_capacity(self.ring_len);
        for idx in 0..self.ring_len {
            let sl = self.slot_at(idx);
            out.push((
                sl.bucket_index,
                sl.cls_volume,
                sl.cls_buy_vol,
                sl.cls_sell_vol,
                sl.cls_imbalance,
                sl.price_open,
                sl.price_close,
            ));
        }
        out
    }

    pub fn history(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.vpin_hist_len);
        for i in 0..self.vpin_hist_len {
            let phys = (self.vpin_hist_head + i) % self.cdf_hist_cap;
            out.push(self.vpin_hist[phys]);
        }
        out
    }
}

/// Releases the Python GIL and evaluates Bulk Volume Classification (BVC) / blended VPIN
/// across completed volume buckets in a single cache-contiguous pass.
#[pyfunction]
#[pyo3(signature = (
    delta_prices,
    volumes,
    direct_buy_vols = None,
    direct_sell_vols = None,
    direct_known_vols = None,
    window_n = 10,
    mode = "bvc",
    aggressor_weight = 0.5,
    sigma_floor = 1e-4,
    bucket_volume = None,
    historical_vpins = None
))]
#[allow(clippy::too_many_arguments)]
pub fn fast_vpin_bvc_eval<'py>(
    py: Python<'py>,
    delta_prices: Vec<f64>,
    volumes: Vec<f64>,
    direct_buy_vols: Option<Vec<f64>>,
    direct_sell_vols: Option<Vec<f64>>,
    direct_known_vols: Option<Vec<f64>>,
    window_n: usize,
    mode: &str,
    aggressor_weight: f64,
    sigma_floor: f64,
    bucket_volume: Option<f64>,
    historical_vpins: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    if delta_prices.len() > 1_000_000 || volumes.len() > 1_000_000 {
        return Err(PyValueError::new_err(
            "delta_prices / volumes length exceeds 1,000,000 safety limit",
        ));
    }
    if !sigma_floor.is_finite() || sigma_floor <= 0.0 || sigma_floor > 1e9 {
        return Err(PyValueError::new_err(
            "sigma_floor must be finite and in (0, 1e9]",
        ));
    }
    if !aggressor_weight.is_finite() {
        return Err(PyValueError::new_err("aggressor_weight must be finite"));
    }
    if let Some(bv) = bucket_volume {
        if !bv.is_finite() || bv <= 0.0 || bv > 1e12 {
            return Err(PyValueError::new_err(
                "bucket_volume must be finite and in (0, 1e12]",
            ));
        }
    }
    if delta_prices.iter().any(|x| !x.is_finite() || x.abs() > 1e9) {
        return Err(PyValueError::new_err(
            "delta_prices must contain finite floats with |dp| <= 1e9",
        ));
    }
    if volumes.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1e12) {
        return Err(PyValueError::new_err(
            "volumes must contain finite floats in [0, 1e12]",
        ));
    }
    if let Some(ref db) = direct_buy_vols {
        if db.len() > 1_000_000 || db.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1e12) {
            return Err(PyValueError::new_err(
                "direct_buy_vols must be finite, in [0, 1e12], and <= 1,000,000 elements",
            ));
        }
    }
    if let Some(ref ds) = direct_sell_vols {
        if ds.len() > 1_000_000 || ds.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1e12) {
            return Err(PyValueError::new_err(
                "direct_sell_vols must be finite, in [0, 1e12], and <= 1,000,000 elements",
            ));
        }
    }
    if let Some(ref dk) = direct_known_vols {
        if dk.len() > 1_000_000 || dk.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1e12) {
            return Err(PyValueError::new_err(
                "direct_known_vols must be finite, in [0, 1e12], and <= 1,000,000 elements",
            ));
        }
    }
    if let Some(ref hv) = historical_vpins {
        if hv.len() > 1_000_000 || hv.iter().any(|h| !h.is_finite()) {
            return Err(PyValueError::new_err(
                "historical_vpins must contain finite floats and <= 1,000,000 elements",
            ));
        }
    }

    let mut n = delta_prices.len().min(volumes.len());
    if let Some(ref db) = direct_buy_vols {
        n = n.min(db.len());
    }
    if let Some(ref ds) = direct_sell_vols {
        n = n.min(ds.len());
    }
    if let Some(ref dk) = direct_known_vols {
        n = n.min(dk.len());
    }
    let mode_norm = mode.trim().to_ascii_lowercase();
    let w_agg = aggressor_weight.clamp(0.0, 1.0);
    let win = window_n.max(1);
    let s_floor = sigma_floor.max(1e-9);

    let (vpin, sigma_dp, buy_vols, sell_vols, imbalances) = py.allow_threads(|| {
        if n == 0 {
            return (0.0, s_floor, Vec::new(), Vec::new(), Vec::new());
        }
        let sigma_dp = if n >= 2 {
            let mean_dp: f64 = delta_prices[..n].iter().sum::<f64>() / (n as f64);
            let var_dp: f64 = delta_prices[..n]
                .iter()
                .map(|dp| {
                    let d = *dp - mean_dp;
                    d * d
                })
                .sum::<f64>()
                / ((n - 1) as f64);
            var_dp.max(0.0).sqrt().max(s_floor)
        } else {
            delta_prices[0].abs().max(s_floor)
        };

        let mut buy_vols = Vec::with_capacity(n);
        let mut sell_vols = Vec::with_capacity(n);
        let mut imbalances = Vec::with_capacity(n);

        for i in 0..n {
            let v = volumes[i].max(0.0);
            let z_bvc = (delta_prices[i] / sigma_dp).clamp(-12.0, 12.0);
            let u = std_norm_cdf_fast(z_bvc).clamp(0.0, 1.0);
            let v_bvc_buy = (v * u).clamp(0.0, v);

            let v_buy = if mode_norm == "bvc" {
                v_bvc_buy
            } else {
                let d_known = direct_known_vols.as_ref().map_or(0.0, |dk| dk[i]);
                let d_buy = direct_buy_vols.as_ref().map_or(0.0, |db| db[i]);
                let unknown = (v - d_known).max(0.0);
                let v_dir_buy = d_buy + unknown * u;
                if mode_norm == "direct_aggressor" {
                    v_dir_buy
                } else {
                    w_agg * v_dir_buy + (1.0 - w_agg) * v_bvc_buy
                }
            }
            .clamp(0.0, v);

            let v_sell = (v - v_buy).max(0.0);
            let imb = (v_buy - v_sell).abs();
            buy_vols.push(v_buy);
            sell_vols.push(v_sell);
            imbalances.push(imb);
        }

        let start = n.saturating_sub(win);
        let tot_imb: f64 = imbalances[start..n].iter().sum();
        let tot_vol: f64 = volumes[start..n].iter().map(|v| v.max(0.0)).sum();
        let vpin = if tot_vol > 1e-12 {
            (tot_imb / tot_vol).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (vpin, sigma_dp, buy_vols, sell_vols, imbalances)
    });

    let out = PyDict::new_bound(py);
    out.set_item("vpin", vpin)?;
    out.set_item("sigma_dp", sigma_dp)?;
    out.set_item("buy_volumes", buy_vols)?;
    out.set_item("sell_volumes", sell_vols)?;
    out.set_item("imbalances", imbalances)?;
    Ok(out)
}

/// Releases the Python GIL and runs deterministic Xoshiro256++ event-cluster block bootstrap
/// plus Bailey & López de Prado (2014) Deflated Sharpe Ratio in microseconds.
#[pyfunction]
#[pyo3(signature = (pnls, n_resamples=5000, seed=20261129, num_trials=5))]
pub fn fast_cluster_bootstrap_sharpe<'py>(
    py: Python<'py>,
    pnls: Vec<f64>,
    n_resamples: usize,
    seed: u64,
    num_trials: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if pnls.len() > 100_000 {
        return Err(PyValueError::new_err(
            "pnls length exceeds 100,000 safety cap",
        ));
    }
    if pnls.iter().any(|x| !x.is_finite() || x.abs() > 1e12) {
        return Err(PyValueError::new_err(
            "pnls must contain finite floats with |pnl| <= 1e12",
        ));
    }
    let (ci95, med, mdd95, mdd99, raw_sr, dsr_prob) = py.allow_threads(|| {
        let k = pnls.len();
        if k == 0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        let n_boot = n_resamples.clamp(100, 100_000);
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut boot_totals = Vec::with_capacity(n_boot);
        let mut boot_mdds = Vec::with_capacity(n_boot);
        let k_u64 = k as u64;

        for _ in 0..n_boot {
            let mut cum = 0.0;
            let mut peak = 0.0;
            let mut max_dd = 0.0;
            for _ in 0..k {
                let idx = (rng.next_u64() % k_u64) as usize;
                cum += pnls[idx];
                if cum > peak {
                    peak = cum;
                }
                let dd = peak - cum;
                if dd > max_dd {
                    max_dd = dd;
                }
            }
            boot_totals.push(cum);
            boot_mdds.push(max_dd);
        }

        boot_totals.sort_by(|a, b| a.total_cmp(b));
        boot_mdds.sort_by(|a, b| a.total_cmp(b));

        let idx_05 = ((0.05 * (n_boot as f64)) as usize).min(n_boot - 1);
        let idx_50 = ((0.50 * (n_boot as f64)) as usize).min(n_boot - 1);
        let idx_95 = ((0.95 * (n_boot as f64)) as usize).min(n_boot - 1);
        let idx_99 = ((0.99 * (n_boot as f64)) as usize).min(n_boot - 1);

        let ci95 = (boot_totals[idx_05] * 10_000.0).round() / 10_000.0;
        let med = (boot_totals[idx_50] * 10_000.0).round() / 10_000.0;
        let mdd95 = (boot_mdds[idx_95] * 10_000.0).round() / 10_000.0;
        let mdd99 = (boot_mdds[idx_99] * 10_000.0).round() / 10_000.0;

        let (raw_sr, dsr_prob) = if k < 3 {
            (0.0, 0.0)
        } else {
            let mean_r: f64 = pnls.iter().sum::<f64>() / (k as f64);
            let var_r: f64 = pnls
                .iter()
                .map(|x| {
                    let d = *x - mean_r;
                    d * d
                })
                .sum::<f64>()
                / ((k - 1) as f64);
            if var_r <= 1e-15 {
                if mean_r > 0.0 {
                    (10.0, 1.0)
                } else {
                    (0.0, 0.0)
                }
            } else {
                let sd_r = var_r.sqrt();
                let sr_hat = mean_r / sd_r;
                let mut g3 = 0.0;
                let mut g4 = 0.0;
                for &x in &pnls {
                    let z = (x - mean_r) / sd_r;
                    let z2 = z * z;
                    g3 += z2 * z;
                    g4 += z2 * z2;
                }
                g3 /= k as f64;
                g4 /= k as f64;

                let m_trials = num_trials.max(1);
                let sr_0 = if m_trials == 1 {
                    0.0
                } else {
                    let sr_disp = 1.0 / ((k - 1) as f64).max(1.0).sqrt();
                    let q1 = inv_std_norm_cdf_fast(1.0 - 1.0 / (m_trials as f64));
                    let q2 =
                        inv_std_norm_cdf_fast(1.0 - 1.0 / ((m_trials as f64) * std::f64::consts::E));
                    sr_disp * ((1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2)
                };
                let denom_var =
                    (1.0 - g3 * sr_hat + 0.25 * (g4 - 1.0) * sr_hat * sr_hat).max(1e-9);
                let z_dsr = ((sr_hat - sr_0) * ((k - 1) as f64).sqrt()) / denom_var.sqrt();
                let r_sr = (sr_hat * 1_000_000.0).round() / 1_000_000.0;
                let r_dsr = (std_norm_cdf_fast(z_dsr) * 1_000_000.0).round() / 1_000_000.0;
                (r_sr, r_dsr)
            }
        };

        (ci95, med, mdd95, mdd99, raw_sr, dsr_prob)
    });

    let out = PyDict::new_bound(py);
    out.set_item("pnl_ci_lower_95_usd", ci95)?;
    out.set_item("pnl_ci_median_usd", med)?;
    out.set_item("mdd_95_usd", mdd95)?;
    out.set_item("mdd_99_usd", mdd99)?;
    out.set_item("raw_sharpe", raw_sr)?;
    out.set_item("deflated_sharpe_prob", dsr_prob)?;
    Ok(out)
}

/// Releases the GIL and projects noisy multi-strike probabilities onto either:
///   * `mutually_exclusive = true`: Weighted Logit-Simplex Bregman Projection (`sum q_i == 1`), or
///   * `mutually_exclusive = false`: `O(M)` Weighted Pool-Adjacent-Violators (`PAVA`) survival cone (`q_1 >= ... >= q_M`).
#[pyfunction]
#[pyo3(signature = (raw_probs, precision_weights=None, mutually_exclusive=true))]
pub fn fast_project_coherent_slate_probs(
    py: Python<'_>,
    raw_probs: Vec<f64>,
    precision_weights: Option<Vec<f64>>,
    mutually_exclusive: bool,
) -> PyResult<Vec<f64>> {
    let m = raw_probs.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if m > 4_096 {
        return Err(PyValueError::new_err(
            "raw_probs length exceeds 4096 safety cap",
        ));
    }
    if raw_probs.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("raw_probs must contain finite floats"));
    }
    let weights: Vec<f64> = match precision_weights {
        Some(ws) if !ws.is_empty() => {
            if ws.len() != m {
                return Err(PyValueError::new_err(
                    "precision_weights length must match raw_probs",
                ));
            }
            if ws.iter().any(|w| !w.is_finite()) {
                return Err(PyValueError::new_err(
                    "precision_weights must contain finite floats",
                ));
            }
            ws.into_iter().map(|w| w.max(1e-6)).collect()
        }
        _ => vec![1.0; m],
    };

    let projected = py.allow_threads(|| {
        let ps: Vec<f64> = raw_probs
            .into_iter()
            .map(|p| p.clamp(1e-6, 1.0 - 1e-6))
            .collect();

        if mutually_exclusive {
            if m == 1 {
                return vec![1.0];
            }
            let xs: Vec<f64> = ps.iter().map(|&p| (p / (1.0 - p)).ln()).collect();
            let x_min = xs.iter().copied().fold(f64::INFINITY, f64::min);
            let x_max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let w_max = weights.iter().copied().fold(1.0_f64, f64::max);

            let mut lo = (-30.0 - x_max) * w_max;
            let mut hi = (30.0 - x_min) * w_max;
            let mut nu = 0.5 * (lo + hi);

            for _ in 0..64 {
                let mut sum_q = 0.0;
                let mut deriv = 0.0;
                for i in 0..m {
                    let z = (xs[i] + nu / weights[i]).clamp(-60.0, 60.0);
                    let q = 1.0 / (1.0 + (-z).exp());
                    sum_q += q;
                    deriv += (q * (1.0 - q)) / weights[i];
                }
                let err = sum_q - 1.0;
                if err.abs() <= 1e-14 {
                    break;
                }
                if err < 0.0 {
                    lo = nu;
                } else {
                    hi = nu;
                }
                if deriv > 1e-15 {
                    let cand = nu - err / deriv;
                    nu = if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    };
                } else {
                    nu = 0.5 * (lo + hi);
                }
            }

            let mut qs: Vec<f64> = (0..m)
                .map(|i| {
                    let z = (xs[i] + nu / weights[i]).clamp(-60.0, 60.0);
                    1.0 / (1.0 + (-z).exp())
                })
                .collect();
            let tot: f64 = qs.iter().sum();
            if tot > 1e-15 {
                for q in &mut qs {
                    *q /= tot;
                }
            }
            qs
        } else {
            // O(M) Weighted Antitonic PAVA enforcing q_0 >= q_1 >= ... >= q_{M-1}
            let mut stack: Vec<(f64, f64, usize)> = Vec::with_capacity(m);
            for i in 0..m {
                stack.push((ps[i], weights[i], 1));
                while stack.len() >= 2 {
                    let len = stack.len();
                    if stack[len - 2].0 < stack[len - 1].0 {
                        let (v2, w2, n2) = stack.pop().unwrap();
                        let (v1, w1, n1) = stack.pop().unwrap();
                        let w_sum = w1 + w2;
                        let v_merged = (w1 * v1 + w2 * v2) / w_sum;
                        stack.push((v_merged, w_sum, n1 + n2));
                    } else {
                        break;
                    }
                }
            }
            let mut out = Vec::with_capacity(m);
            for (val, _, count) in stack {
                let c_val = val.clamp(1e-6, 1.0 - 1e-6);
                for _ in 0..count {
                    out.push(c_val);
                }
            }
            out
        }
    });

    Ok(projected)
}

/// Releases the GIL and evaluates correlated multi-leg Gaussian & Student-t copula joint
/// hit probabilities via deterministic antithetic `Xoshiro256++` Monte Carlo.
#[pyfunction]
#[pyo3(signature = (marginal_probs, corr_matrix, df=5.0, n_sims=20000, seed=42, kelly_fraction=0.25))]
pub fn fast_student_t_copula_parlay<'py>(
    py: Python<'py>,
    marginal_probs: Vec<f64>,
    corr_matrix: &Bound<'py, PyAny>,
    df: f64,
    n_sims: usize,
    seed: u64,
    kelly_fraction: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let n = marginal_probs.len();
    if !(1..=64).contains(&n) {
        return Err(PyValueError::new_err(
            "marginal_probs length must satisfy 1 <= n <= 64",
        ));
    }
    if !(2..=250_000).contains(&n_sims) {
        return Err(PyValueError::new_err(
            "n_sims must satisfy 2 <= n_sims <= 250,000",
        ));
    }
    if !df.is_finite() || !(0.5..=10_000.0).contains(&df) {
        return Err(PyValueError::new_err(
            "df must be finite and satisfy 0.5 <= df <= 10,000.0",
        ));
    }
    if !kelly_fraction.is_finite() || !(0.0..=1.0).contains(&kelly_fraction) {
        return Err(PyValueError::new_err(
            "kelly_fraction must be finite and in [0.0, 1.0]",
        ));
    }
    if marginal_probs
        .iter()
        .any(|p| !p.is_finite() || *p <= 0.0 || *p >= 1.0)
    {
        return Err(PyValueError::new_err(
            "marginal_probs must be finite floats strictly in (0.0, 1.0)",
        ));
    }

    let corr_flat: Vec<f64> = if let Ok(mat2d) = corr_matrix.extract::<Vec<Vec<f64>>>() {
        if mat2d.len() != n || mat2d.iter().any(|r| r.len() != n) {
            return Err(PyValueError::new_err(
                "corr_matrix must be square with dimension n x n",
            ));
        }
        mat2d.into_iter().flatten().collect()
    } else if let Ok(flat1d) = corr_matrix.extract::<Vec<f64>>() {
        if flat1d.len() != n * n {
            return Err(PyValueError::new_err("corr_flat length must equal n * n"));
        }
        flat1d
    } else {
        return Err(PyValueError::new_err(
            "corr_matrix must be an n x n matrix or length n*n sequence",
        ));
    };

    if corr_flat.iter().any(|c| !c.is_finite()) {
        return Err(PyValueError::new_err(
            "corr_matrix contains non-finite entries",
        ));
    }

    let sim_res: Result<(f64, f64, f64, f64), String> = py.allow_threads(|| {
        if n == 1 {
            let p0 = (marginal_probs[0].clamp(1e-9, 1.0 - 1e-9) * 1_000_000.0).round() / 1_000_000.0;
            return Ok((p0, p0, p0, p0));
        }
        let lower = cholesky_corr_fast(&corr_flat, n)?;

        let ps: Vec<f64> = marginal_probs
            .into_iter()
            .map(|p| p.clamp(1e-9, 1.0 - 1e-9))
            .collect();
        let sum_p: f64 = ps.iter().sum();
        let f_lo = (sum_p - ((n - 1) as f64)).max(0.0);
        let f_hi = ps.iter().copied().fold(1.0_f64, f64::min);
        let lo = f_lo.min(f_hi);
        let hi = f_lo.max(f_hi);
        let nu = df.clamp(0.5, 10_000.0);

        let z_thresh: Vec<f64> = ps.iter().map(|&p| inv_std_norm_cdf_fast(p)).collect();
        let t_thresh: Vec<f64> = ps.iter().map(|&p| inv_student_t_cdf_fast(p, nu)).collect();

        let n_pairs = (n_sims / 2).max(1);
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut gauss_hits: usize = 0;
        let mut t_hits: usize = 0;
        let mut z_ind = vec![0.0; n];
        let mut y = vec![0.0; n];

        for _ in 0..n_pairs {
            let mut idx = 0;
            while idx < n {
                let (z0, z1) = rng.next_std_normal_pair();
                z_ind[idx] = z0;
                if idx + 1 < n {
                    z_ind[idx + 1] = z1;
                }
                idx += 2;
            }
            for i in 0..n {
                let mut acc = 0.0;
                for k in 0..=i {
                    acc += lower[i][k] * z_ind[k];
                }
                y[i] = acc;
            }

            if (0..n).all(|i| y[i] <= z_thresh[i]) {
                gauss_hits += 1;
            }
            if (0..n).all(|i| -y[i] <= z_thresh[i]) {
                gauss_hits += 1;
            }

            let chi2 = sample_chi2(nu, &mut rng);
            let scale = (nu / chi2).sqrt();
            if (0..n).all(|i| y[i] * scale <= t_thresh[i]) {
                t_hits += 1;
            }
            if (0..n).all(|i| -y[i] * scale <= t_thresh[i]) {
                t_hits += 1;
            }
        }

        let total_draws = (2 * n_pairs) as f64;
        let g_p = ((gauss_hits as f64) / total_draws).clamp(lo, hi);
        let t_p = ((t_hits as f64) / total_draws).clamp(lo, hi);
        Ok((
            (g_p * 1_000_000.0).round() / 1_000_000.0,
            (t_p * 1_000_000.0).round() / 1_000_000.0,
            (lo * 1_000_000.0).round() / 1_000_000.0,
            (hi * 1_000_000.0).round() / 1_000_000.0,
        ))
    });
    let (gauss_prob, t_prob, f_lo, f_hi) = sim_res.map_err(PyValueError::new_err)?;

    let out = PyDict::new_bound(py);
    out.set_item("gaussian_copula_prob", gauss_prob)?;
    out.set_item("student_t_copula_prob", t_prob)?;
    out.set_item("frechet_lower", f_lo)?;
    out.set_item("frechet_upper", f_hi)?;
    Ok(out)
}

#[inline]
fn fee_adjusted_kelly_fast(
    calibrated_prob: f64,
    ask_cents: f64,
    taker_fee_coeff: f64,
    prob_std_error: f64,
    fractional_cap_kappa: f64,
) -> f64 {
    let p = calibrated_prob.clamp(1e-4, 1.0 - 1e-4);
    let raw_p = (ask_cents / 100.0).clamp(1e-4, 1.0 - 1e-4);
    let p_eff = raw_p + taker_fee_coeff * raw_p * (1.0 - raw_p);
    if p <= p_eff || p_eff >= 0.9999 {
        return 0.0;
    }
    let f_full = (p - p_eff) / (1.0 - p_eff);
    let b_odds = (1.0 - p_eff) / p_eff;
    let q = 1.0 - p;
    let edge_num = (p * b_odds - q).powi(2);
    let bm_shrink = if prob_std_error > 0.0 {
        edge_num / (edge_num + (1.0 + b_odds).powi(2) * prob_std_error.powi(2))
    } else {
        1.0
    };
    round_ties_even_scaled(f_full * bm_shrink * fractional_cap_kappa, 1_000_000.0)
}

fn decompose_bipower_slice(
    prices: &[f64],
    sample_interval_sec: f64,
) -> (f64, f64, f64, f64, f64) {
    let m = prices.len();
    let n = m - 1;
    let total_span_sec = (n as f64) * sample_interval_sec;
    let mut prev_ln = prices[0].ln();
    let mut rv = 0.0_f64;
    let mut rbv_pairs = 0.0_f64;
    let mut prev_abs_r = 0.0_f64;
    for i in 1..m {
        let cur_ln = prices[i].ln();
        let r = cur_ln - prev_ln;
        prev_ln = cur_ln;
        rv += r * r;
        let ar = r.abs();
        if i >= 2 {
            rbv_pairs += ar * prev_abs_r;
        }
        prev_abs_r = ar;
    }
    let rbv = (std::f64::consts::FRAC_PI_2) * ((n as f64) / ((n - 1) as f64)) * rbv_pairs;
    let rbv_clamped = rv.min(rbv);
    let rj = (rv - rbv_clamped).max(0.0);
    let cont_sec = (rbv_clamped / total_span_sec).max(1e-12);
    let rv_sec = (rv / total_span_sec).max(cont_sec);
    let jump_sec = rj / total_span_sec;
    let jump_share = if rv > 1e-15 { rj / rv } else { 0.0 };
    (
        rv_sec,
        cont_sec,
        jump_sec,
        cont_sec.sqrt(),
        round_ties_even_scaled(jump_share, 10_000.0),
    )
}

/// Zero-allocation stateful 15m Bitcoin CF Benchmarks BRTI + Bipower Jump-TWAP kernel (`v0.7.0`).
#[pyclass]
pub struct FastBrtiBipowerKernel {
    sample_interval_sec: f64,
    rv_ring_cap: usize,
    default_cont_sigma: f64,
    price_ring: Vec<f64>,
    rv_head: usize,
    rv_len: usize,
    last_rv_sample_ns: Option<i64>,
    brti_secs: [i64; 60],
    brti_ts_ns: [i64; 60],
    brti_px: [f64; 60],
    brti_len: usize,
}

#[pymethods]
impl FastBrtiBipowerKernel {
    #[new]
    #[pyo3(signature = (
        sample_interval_sec = 10.0,
        rv_ring_capacity = 90,
        default_cont_sigma = 0.00012
    ))]
    pub fn new(
        sample_interval_sec: f64,
        rv_ring_capacity: usize,
        default_cont_sigma: f64,
    ) -> PyResult<Self> {
        if !sample_interval_sec.is_finite() || !(1e-3..=86_400.0).contains(&sample_interval_sec) {
            return Err(PyValueError::new_err(format!(
                "sample_interval_sec must be finite and in [1e-3, 86400.0], got {}",
                sample_interval_sec
            )));
        }
        if !(1..=100_000).contains(&rv_ring_capacity) {
            return Err(PyValueError::new_err(format!(
                "rv_ring_capacity must be in [1, 100000], got {}",
                rv_ring_capacity
            )));
        }
        if !default_cont_sigma.is_finite() || !(1e-9..=10.0).contains(&default_cont_sigma) {
            return Err(PyValueError::new_err(format!(
                "default_cont_sigma must be finite and in [1e-9, 10.0], got {}",
                default_cont_sigma
            )));
        }
        Ok(Self {
            sample_interval_sec,
            rv_ring_cap: rv_ring_capacity,
            default_cont_sigma,
            price_ring: vec![0.0; rv_ring_capacity],
            rv_head: 0,
            rv_len: 0,
            last_rv_sample_ns: None,
            brti_secs: [0; 60],
            brti_ts_ns: [0; 60],
            brti_px: [0.0; 60],
            brti_len: 0,
        })
    }

    #[getter]
    pub fn sample_interval_sec(&self) -> f64 {
        self.sample_interval_sec
    }

    #[getter]
    pub fn rv_ring_capacity(&self) -> usize {
        self.rv_ring_cap
    }

    #[getter]
    pub fn default_cont_sigma(&self) -> f64 {
        self.default_cont_sigma
    }

    #[getter]
    pub fn rv_sample_count(&self) -> usize {
        self.rv_len
    }

    #[getter]
    pub fn twap_print_count(&self) -> usize {
        self.brti_len
    }

    pub fn reset(&mut self) {
        self.rv_head = 0;
        self.rv_len = 0;
        self.last_rv_sample_ns = None;
        self.brti_len = 0;
    }

    pub fn clear_twap_window(&mut self) {
        self.brti_len = 0;
    }

    pub fn push_spot_sample(&mut self, price_usd: f64) -> PyResult<()> {
        if !price_usd.is_finite() || !(1e-6..=1e12).contains(&price_usd) {
            return Err(PyValueError::new_err(
                "price_usd must be finite and in [1e-6, 1e12]",
            ));
        }
        if self.rv_len < self.rv_ring_cap {
            let phys = (self.rv_head + self.rv_len) % self.rv_ring_cap;
            self.price_ring[phys] = price_usd;
            self.rv_len += 1;
        } else {
            self.price_ring[self.rv_head] = price_usd;
            self.rv_head = (self.rv_head + 1) % self.rv_ring_cap;
        }
        Ok(())
    }

    pub fn ingest_constituent_tick(&mut self, ts_ns: i64, price_usd: f64) -> PyResult<()> {
        if ts_ns < 0 {
            return Err(PyValueError::new_err("ts_ns must be >= 0"));
        }
        if !price_usd.is_finite() || !(1e-6..=1e12).contains(&price_usd) {
            return Err(PyValueError::new_err(
                "price_usd must be finite and in [1e-6, 1e12]",
            ));
        }

        let sec = ts_ns.div_euclid(1_000_000_000);
        if self.brti_len == 0 {
            self.brti_secs[0] = sec;
            self.brti_ts_ns[0] = ts_ns;
            self.brti_px[0] = price_usd;
            self.brti_len = 1;
        } else {
            let last_idx = self.brti_len - 1;
            let last_sec = self.brti_secs[last_idx];
            if sec == last_sec {
                if ts_ns >= self.brti_ts_ns[last_idx] {
                    self.brti_ts_ns[last_idx] = ts_ns;
                    self.brti_px[last_idx] = price_usd;
                }
            } else if sec > last_sec {
                if self.brti_len < 60 {
                    let idx = self.brti_len;
                    self.brti_secs[idx] = sec;
                    self.brti_ts_ns[idx] = ts_ns;
                    self.brti_px[idx] = price_usd;
                    self.brti_len += 1;
                } else {
                    self.brti_secs.copy_within(1..60, 0);
                    self.brti_ts_ns.copy_within(1..60, 0);
                    self.brti_px.copy_within(1..60, 0);
                    self.brti_secs[59] = sec;
                    self.brti_ts_ns[59] = ts_ns;
                    self.brti_px[59] = price_usd;
                }
            } else {
                match self.brti_secs[..self.brti_len].binary_search(&sec) {
                    Ok(pos) => {
                        if ts_ns >= self.brti_ts_ns[pos] {
                            self.brti_ts_ns[pos] = ts_ns;
                            self.brti_px[pos] = price_usd;
                        }
                    }
                    Err(ins) => {
                        if self.brti_len < 60 {
                            self.brti_secs.copy_within(ins..self.brti_len, ins + 1);
                            self.brti_ts_ns.copy_within(ins..self.brti_len, ins + 1);
                            self.brti_px.copy_within(ins..self.brti_len, ins + 1);
                            self.brti_secs[ins] = sec;
                            self.brti_ts_ns[ins] = ts_ns;
                            self.brti_px[ins] = price_usd;
                            self.brti_len += 1;
                        } else if ins > 0 {
                            self.brti_secs.copy_within(1..ins, 0);
                            self.brti_ts_ns.copy_within(1..ins, 0);
                            self.brti_px.copy_within(1..ins, 0);
                            let slot = ins - 1;
                            self.brti_secs[slot] = sec;
                            self.brti_ts_ns[slot] = ts_ns;
                            self.brti_px[slot] = price_usd;
                        }
                    }
                }
            }
        }

        let step_ns = ((self.sample_interval_sec * 1_000_000_000.0).round() as i64).max(1);
        let should_sample = match self.last_rv_sample_ns {
            None => true,
            Some(prev_ns) => ts_ns >= prev_ns.saturating_add(step_ns),
        };
        if should_sample {
            self.push_spot_sample(price_usd)?;
            self.last_rv_sample_ns = Some(ts_ns);
        }
        Ok(())
    }

    #[pyo3(signature = (window_start_sec = None))]
    pub fn locked_twap_prints(&self, window_start_sec: Option<i64>) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.brti_len);
        for i in 0..self.brti_len {
            if window_start_sec.map_or(true, |ws| self.brti_secs[i] >= ws) {
                out.push(self.brti_px[i]);
            }
        }
        out
    }

    pub fn decompose_vol(&self) -> (f64, f64, f64, f64, f64) {
        if self.rv_len < 3 {
            let v = (self.default_cont_sigma * self.default_cont_sigma).max(1e-12);
            return (v, v, 0.0, v.sqrt(), 0.0);
        }
        let m = self.rv_len;
        let n = m - 1;
        let total_span_sec = (n as f64) * self.sample_interval_sec;
        let mut prev_ln = self.price_ring[self.rv_head % self.rv_ring_cap].ln();
        let mut rv = 0.0_f64;
        let mut rbv_pairs = 0.0_f64;
        let mut prev_abs_r = 0.0_f64;
        for idx in 1..m {
            let px = self.price_ring[(self.rv_head + idx) % self.rv_ring_cap];
            let cur_ln = px.ln();
            let r = cur_ln - prev_ln;
            prev_ln = cur_ln;
            rv += r * r;
            let ar = r.abs();
            if idx >= 2 {
                rbv_pairs += ar * prev_abs_r;
            }
            prev_abs_r = ar;
        }
        let rbv = (std::f64::consts::FRAC_PI_2) * ((n as f64) / ((n - 1) as f64)) * rbv_pairs;
        let rbv_clamped = rv.min(rbv);
        let rj = (rv - rbv_clamped).max(0.0);
        let cont_sec = (rbv_clamped / total_span_sec).max(1e-12);
        let rv_sec = (rv / total_span_sec).max(cont_sec);
        let jump_sec = rj / total_span_sec;
        let jump_share = if rv > 1e-15 { rj / rv } else { 0.0 };
        (
            rv_sec,
            cont_sec,
            jump_sec,
            cont_sec.sqrt(),
            round_ties_even_scaled(jump_share, 10_000.0),
        )
    }

    #[pyo3(signature = (prices, sample_interval_sec = None))]
    pub fn decompose_prices(
        &self,
        prices: Vec<f64>,
        sample_interval_sec: Option<f64>,
    ) -> PyResult<(f64, f64, f64, f64, f64)> {
        let dt = sample_interval_sec.unwrap_or(self.sample_interval_sec);
        if !dt.is_finite() || dt <= 0.0 || dt > 86_400.0 {
            return Err(PyValueError::new_err(
                "sample_interval_sec must be finite and in (0, 86400.0]",
            ));
        }
        if prices.len() < 3 || prices.len() > 1_000_000 {
            return Err(PyValueError::new_err(
                "Need 3..=1,000,000 positive spot prints",
            ));
        }
        if prices.iter().any(|p| !p.is_finite() || !(1e-6..=1e12).contains(p)) {
            return Err(PyValueError::new_err(
                "All spot prices must be finite and in [1e-6, 1e12]",
            ));
        }
        Ok(decompose_bipower_slice(&prices, dt))
    }

    #[pyo3(signature = (
        spot_bid,
        spot_ask,
        spot_bid_size,
        spot_ask_size,
        strike_usd,
        seconds_remaining,
        cont_sigma_per_sqrt_sec,
        kalshi_yes_ask_cents,
        kalshi_no_ask_cents,
        perp_mid = None,
        perp_obi_signed = 0.0,
        jump_intensity_per_min = 0.18,
        jump_mean_bps = 0.0,
        jump_std_bps = 8.5,
        locked_twap_prints = None,
        minute_in_hour = 10.0,
        tie_resolves_yes = true,
        venue = "kalshi",
        poly_fee_rate = 0.05,
        poly_maker_rebate_bps = 8.0,
        adverse_selection_bps = 0.0,
        perp_lead_weight = 0.30,
        use_internal_twap = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn price_15m_binary(
        &self,
        spot_bid: f64,
        spot_ask: f64,
        spot_bid_size: f64,
        spot_ask_size: f64,
        strike_usd: f64,
        seconds_remaining: f64,
        cont_sigma_per_sqrt_sec: f64,
        kalshi_yes_ask_cents: f64,
        kalshi_no_ask_cents: f64,
        perp_mid: Option<f64>,
        perp_obi_signed: f64,
        jump_intensity_per_min: f64,
        jump_mean_bps: f64,
        jump_std_bps: f64,
        locked_twap_prints: Option<Vec<f64>>,
        minute_in_hour: f64,
        tie_resolves_yes: bool,
        venue: &str,
        poly_fee_rate: f64,
        poly_maker_rebate_bps: f64,
        adverse_selection_bps: f64,
        perp_lead_weight: f64,
        use_internal_twap: bool,
    ) -> PyResult<(
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        String,
    )> {
        if !spot_bid.is_finite()
            || !(1e-6..=1e12).contains(&spot_bid)
            || !spot_ask.is_finite()
            || !(1e-6..=1e12).contains(&spot_ask)
            || !strike_usd.is_finite()
            || !(1e-6..=1e12).contains(&strike_usd)
        {
            return Err(PyValueError::new_err(
                "spot_bid, spot_ask, and strike_usd must be finite and in [1e-6, 1e12]",
            ));
        }
        if !spot_bid_size.is_finite()
            || spot_bid_size < 0.0
            || spot_bid_size > 1e12
            || !spot_ask_size.is_finite()
            || spot_ask_size < 0.0
            || spot_ask_size > 1e12
        {
            return Err(PyValueError::new_err(
                "spot_bid_size and spot_ask_size must be finite and in [0, 1e12]",
            ));
        }
        if !seconds_remaining.is_finite()
            || seconds_remaining.abs() > 1e9
            || !cont_sigma_per_sqrt_sec.is_finite()
            || !(0.0..=100.0).contains(&cont_sigma_per_sqrt_sec)
            || !kalshi_yes_ask_cents.is_finite()
            || !(0.0..=100.0).contains(&kalshi_yes_ask_cents)
            || !kalshi_no_ask_cents.is_finite()
            || !(0.0..=100.0).contains(&kalshi_no_ask_cents)
        {
            return Err(PyValueError::new_err(
                "seconds_remaining, cont_sigma_per_sqrt_sec, and ask cents must be finite within bounds",
            ));
        }
        if perp_mid.is_some_and(|pm| !pm.is_finite() || pm.abs() > 1e12) {
            return Err(PyValueError::new_err(
                "perp_mid must be finite and within [-1e12, 1e12]",
            ));
        }
        if !perp_obi_signed.is_finite()
            || !jump_intensity_per_min.is_finite()
            || jump_intensity_per_min < 0.0
            || jump_intensity_per_min > 1e6
            || !jump_mean_bps.is_finite()
            || jump_mean_bps.abs() > 1e6
            || !jump_std_bps.is_finite()
            || !(0.0..=1e6).contains(&jump_std_bps)
            || !minute_in_hour.is_finite()
            || minute_in_hour.abs() > 1e9
            || !poly_fee_rate.is_finite()
            || poly_fee_rate.abs() > 100.0
            || !poly_maker_rebate_bps.is_finite()
            || poly_maker_rebate_bps.abs() > 1e6
            || !adverse_selection_bps.is_finite()
            || adverse_selection_bps.abs() > 1e6
            || !perp_lead_weight.is_finite()
        {
            return Err(PyValueError::new_err(
                "auxiliary jump/fee/clock parameters must be finite within bounds",
            ));
        }
        if let Some(ref ltp) = locked_twap_prints {
            if ltp.len() > 10_000 || ltp.iter().any(|p| !p.is_finite() || !(1e-6..=1e12).contains(p)) {
                return Err(PyValueError::new_err(
                    "locked_twap_prints must contain <= 10,000 finite positive prices in [1e-6, 1e12]",
                ));
            }
        }

        // 1. Stoikov + perp lead microprice (with midpoint fallback when sizes are zero)
        let size_sum = spot_bid_size + spot_ask_size;
        let s_micro = if size_sum <= 1e-9 {
            0.5 * (spot_bid + spot_ask)
        } else {
            (spot_bid * spot_ask_size + spot_ask * spot_bid_size) / size_sum
        };
        let spread = (spot_ask - spot_bid).max(0.01);
        let obi_shift = 0.65 * 0.5 * spread * perp_obi_signed.clamp(-1.0, 1.0);
        let s_eff = match perp_mid {
            Some(pm) if pm > 0.0 => {
                let cap_b = 0.0004 * s_micro;
                let capped_basis = (pm - s_micro).clamp(-cap_b, cap_b);
                let w = perp_lead_weight.clamp(0.0, 0.60);
                round_ties_even_scaled(s_micro + w * capped_basis + obi_shift, 10_000.0)
            }
            _ => round_ties_even_scaled(s_micro + obi_shift, 10_000.0),
        };

        // 2. Kim & Hansen (2026) quarter-hour burst multiplier (rounded to 1e-4)
        let phase = minute_in_hour.rem_euclid(15.0);
        let dist_to_boundary = phase.min(15.0 - phase);
        let qh_r = dist_to_boundary / 1.25;
        let qh_mult = round_ties_even_scaled(1.0 + 0.35 * (-(qh_r * qh_r)).exp(), 10_000.0);

        let k_strike = strike_usd.max(1e-6);
        let sec_rem = seconds_remaining.max(0.0);
        let sig_sec = (cont_sigma_per_sqrt_sec * qh_mult.sqrt()).max(1e-7);
        let dist_bps = ((s_eff - k_strike) / k_strike) * 10_000.0;
        let tie_eps = if tie_resolves_yes { 0.005 } else { -0.005 };

        let twap_slice: &[f64] = if let Some(ref v) = locked_twap_prints {
            &v[v.len().saturating_sub(60)..]
        } else if use_internal_twap {
            if sec_rem >= 60.0 || self.brti_len == 0 {
                &[]
            } else if sec_rem > 0.0 {
                let rem_rounded = (sec_rem.round_ties_even() as isize).clamp(1, 60) as usize;
                let max_locked = 60usize.saturating_sub(rem_rounded);
                if max_locked == 0 {
                    &[]
                } else {
                    let min_sec_excl = self.brti_secs[self.brti_len - 1] - (max_locked as i64);
                    let mut start_idx = self.brti_len;
                    while start_idx > 0 && self.brti_secs[start_idx - 1] > min_sec_excl {
                        start_idx -= 1;
                    }
                    let cap_start = self.brti_len.saturating_sub(max_locked);
                    &self.brti_px[start_idx.max(cap_start)..self.brti_len]
                }
            } else {
                &self.brti_px[..self.brti_len]
            }
        } else {
            &[]
        };
        let k_obs = twap_slice.len();
        let sum_obs: f64 = twap_slice.iter().sum();

        let (p_yes, p_gauss) = if sec_rem <= 0.0 || (sec_rem < 60.0 && k_obs >= 60) {
            let final_avg = if k_obs > 0 {
                sum_obs / (k_obs as f64)
            } else {
                s_eff
            };
            let hit = (final_avg - k_strike + tie_eps) >= 0.0;
            let py = if hit { 0.9999 } else { 0.0001 };
            (py, py)
        } else {
            let (numer_usd, diff_var_usd2, jump_scale) = if sec_rem < 60.0 {
                if k_obs > 0 {
                    let m = (sec_rem.round_ties_even() as usize)
                        .max(1)
                        .min(60 - k_obs);
                    let tot_n = k_obs + m;
                    let numer = (sum_obs + (m as f64) * s_eff) / (tot_n as f64) - k_strike + tie_eps;
                    let sum_sq = if sec_rem < 1.0 && m == 1 {
                        sec_rem
                    } else {
                        ((m * (m + 1) * (2 * m + 1)) as f64) / 6.0
                    };
                    let s_sig = s_eff * sig_sec;
                    let dvar = (s_sig * s_sig) * (sum_sq / ((tot_n * tot_n) as f64));
                    let jscale = (m as f64) / (tot_n as f64);
                    (numer, dvar, jscale)
                } else {
                    // Unlocked in-TWAP (`0 < sec_rem < 60`): 60 - m elapsed prints anchored at s_eff
                    let m = (sec_rem.round_ties_even() as usize).max(1).min(60);
                    let numer = (s_eff - k_strike) + tie_eps;
                    let sum_sq = if sec_rem < 1.0 && m == 1 {
                        sec_rem
                    } else {
                        ((m * (m + 1) * (2 * m + 1)) as f64) / 6.0
                    };
                    let s_sig = s_eff * sig_sec;
                    let dvar = (s_sig * s_sig) * (sum_sq / 3_600.0);
                    let jscale = if sec_rem < 1.0 && m == 1 {
                        sec_rem / 60.0
                    } else {
                        (m as f64) / 60.0
                    };
                    (numer, dvar, jscale)
                }
            } else {
                let pre_twap_sec = sec_rem - 60.0;
                let eff_sec = pre_twap_sec + (73_810.0 / 3_600.0);
                let numer = (s_eff - k_strike) + tie_eps;
                let s_sig = s_eff * sig_sec;
                let dvar = (s_sig * s_sig) * eff_sec;
                (numer, dvar, 1.0)
            };

            let naive_sd_usd = (s_eff * cont_sigma_per_sqrt_sec * sec_rem.sqrt()).max(1e-6);
            let pg = std_norm_cdf_fast(numer_usd / naive_sd_usd).clamp(1e-4, 1.0 - 1e-4);

            // Exact uniform jump arrival moments (j_w1, j_w2) across pre-TWAP & in-TWAP windows
            let (j_w1, j_w2) = if sec_rem < 60.0 {
                (0.5 * jump_scale, (jump_scale * jump_scale) / 3.0)
            } else {
                ((sec_rem - 30.0) / sec_rem, (sec_rem - 40.0) / sec_rem)
            };
            let lam = (jump_intensity_per_min * (sec_rem / 60.0)).max(0.0);
            let mu_j_frac = jump_mean_bps / 10_000.0;
            let sig_j_frac = jump_std_bps / 10_000.0;
            let j_mu_usd = s_eff * mu_j_frac * j_w1;
            let j_var_usd2 = (s_eff * s_eff)
                * (j_w2 * sig_j_frac * sig_j_frac
                    + (j_w2 - j_w1 * j_w1).max(0.0) * mu_j_frac * mu_j_frac);
            let py = if lam > 12.0 {
                let tot_mean = numer_usd + lam * j_mu_usd;
                let tot_sd = (diff_var_usd2 + lam * (j_var_usd2 + j_mu_usd * j_mu_usd))
                    .max(1e-9)
                    .sqrt();
                std_norm_cdf_fast(tot_mean / tot_sd).clamp(1e-4, 1.0 - 1e-4)
            } else {
                let exp_neg_lam = (-lam).exp();
                const INV_FACT: [f64; 5] = [1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0];
                let mut lam_pow = 1.0_f64;
                let mut w_sum = 0.0_f64;
                let mut wp_sum = 0.0_f64;
                for (k_idx, &inv_f) in INV_FACT.iter().enumerate() {
                    let w_k = exp_neg_lam * lam_pow * inv_f;
                    let kf = k_idx as f64;
                    let tot_mean = numer_usd + kf * j_mu_usd;
                    let tot_sd = (diff_var_usd2 + kf * j_var_usd2).max(1e-9).sqrt();
                    let cp = std_norm_cdf_fast(tot_mean / tot_sd);
                    w_sum += w_k;
                    wp_sum += w_k * cp;
                    lam_pow *= lam;
                }
                (wp_sum / w_sum.max(1e-12)).clamp(1e-4, 1.0 - 1e-4)
            };
            (py, pg)
        };

        let p_no = 1.0 - p_yes;
        let ya_p = (kalshi_yes_ask_cents / 100.0).clamp(1e-4, 1.0 - 1e-4);
        let na_p = (kalshi_no_ask_cents / 100.0).clamp(1e-4, 1.0 - 1e-4);

        let v_norm = venue.trim().to_ascii_lowercase();
        let (taker_coeff, maker_coeff, maker_rebate_cents) = matches!(
            v_norm.as_str(),
            "polymarket" | "poly" | "poly_global" | "poly-global"
        )
        .then(|| (poly_fee_rate.max(0.0), 0.0, poly_maker_rebate_bps.max(0.0) / 100.0))
        .unwrap_or((0.07, 0.0175, 0.0));

        let taker_fee_yes = taker_coeff * ya_p * (1.0 - ya_p);
        let taker_fee_no = taker_coeff * na_p * (1.0 - na_p);
        let maker_fee_yes = maker_coeff * ya_p * (1.0 - ya_p);
        let maker_fee_no = maker_coeff * na_p * (1.0 - na_p);
        let as_cents = adverse_selection_bps / 100.0;

        let edge_taker_yes_c = (p_yes - (ya_p + taker_fee_yes)) * 100.0 - as_cents;
        let edge_taker_no_c = (p_no - (na_p + taker_fee_no)) * 100.0 - as_cents;

        let (edge_maker_yes_c, can_maker_yes) = if kalshi_yes_ask_cents > 1.0 {
            let mb = (ya_p - 0.01).max(0.01);
            (
                (p_yes - (mb + maker_fee_yes)) * 100.0 + maker_rebate_cents - as_cents,
                true,
            )
        } else {
            (
                ((p_yes - (ya_p + maker_fee_yes)) * 100.0 + maker_rebate_cents - as_cents).min(0.0),
                false,
            )
        };
        let (edge_maker_no_c, can_maker_no) = if kalshi_no_ask_cents > 1.0 {
            let mb = (na_p - 0.01).max(0.01);
            (
                (p_no - (mb + maker_fee_no)) * 100.0 + maker_rebate_cents - as_cents,
                true,
            )
        } else {
            (
                ((p_no - (na_p + maker_fee_no)) * 100.0 + maker_rebate_cents - as_cents).min(0.0),
                false,
            )
        };

        let best_kelly = fee_adjusted_kelly_fast(
            p_yes,
            kalshi_yes_ask_cents,
            taker_coeff,
            0.02,
            0.25,
        )
        .max(fee_adjusted_kelly_fast(
            p_no,
            kalshi_no_ask_cents,
            taker_coeff,
            0.02,
            0.25,
        ));

        let max_taker_c = edge_taker_yes_c.max(edge_taker_no_c);
        let best_postable_maker_c = (if can_maker_yes { edge_maker_yes_c } else { -1e9 })
            .max(if can_maker_no { edge_maker_no_c } else { -1e9 });

        let verdict = if sec_rem > 540.0 && max_taker_c < 6.0 {
            "SKIP_EARLY_COINFLIP_FEE_TRAP"
        } else if sec_rem <= 60.0 && max_taker_c >= 2.0 {
            "SNIPE_FINAL_60S_TWAP_LOCKIN"
        } else if max_taker_c >= 3.0 {
            "EXECUTE_LEAD_PERSISTENCE_IOC"
        } else if best_postable_maker_c >= 2.5 && sec_rem > 120.0 {
            "POST_PASSIVE_MAKER_QUOTE"
        } else {
            "NO_TRADE_INSIDE_FEE_BAND"
        };

        Ok((
            s_eff,
            k_strike,
            round_ties_even_scaled(dist_bps, 100.0),
            sec_rem,
            qh_mult,
            round_ties_even_scaled(p_yes, 1_000_000.0),
            round_ties_even_scaled(p_gauss, 1_000_000.0),
            round_ties_even_scaled((p_yes - p_gauss) * 100.0, 1_000.0),
            round_ties_even_scaled(edge_taker_yes_c, 1_000.0),
            round_ties_even_scaled(edge_taker_no_c, 1_000.0),
            round_ties_even_scaled(edge_maker_yes_c, 1_000.0),
            round_ties_even_scaled(edge_maker_no_c, 1_000.0),
            best_kelly,
            verdict.to_string(),
        ))
    }
}

#[inline]
fn discrete_kalshi_leg_cost_and_fee(
    c: usize,
    ask_cents: f64,
    mult: f64,
    is_maker: bool,
    cent_ceiling: bool,
) -> (f64, f64) {
    if c == 0 {
        return (0.0, 0.0);
    }
    let p = (ask_cents / 100.0).clamp(0.0001, 0.9999);
    let coeff = if is_maker { 0.0175 } else { 0.07 };
    let raw_fee = coeff * mult.max(0.0) * (c as f64) * p * (1.0 - p);
    let scale = if cent_ceiling { 100.0 } else { 10_000.0 };
    let fee_usd = if raw_fee > 0.0 {
        ((raw_fee * scale - 1e-12).ceil()) / scale
    } else {
        0.0
    };
    ((c as f64) * (ask_cents / 100.0) + fee_usd, fee_usd)
}

#[inline]
fn solve_lambda_for_total_f(
    f_tot: f64,
    p_vec: &[f64],
    pi_vec: &[f64],
    f_bar: &[f64],
    out_f: &mut [f64],
) -> f64 {
    let one_minus_f = (1.0 - f_tot).max(1e-12);
    let mut lam_hi = 0.0_f64;
    let mut lam_lo = f64::INFINITY;
    for i in 0..p_vec.len() {
        if p_vec[i] > 0.0 && f_bar[i] > 0.0 {
            let hi_i = p_vec[i] / (pi_vec[i] * one_minus_f);
            if hi_i > lam_hi {
                lam_hi = hi_i;
            }
            let lo_i = p_vec[i] / (f_bar[i] + pi_vec[i] * one_minus_f);
            if lo_i < lam_lo {
                lam_lo = lo_i;
            }
        }
    }
    if !lam_lo.is_finite() || lam_hi <= 0.0 {
        out_f.fill(0.0);
        return 1.0;
    }
    if f_tot <= 0.0 {
        out_f.fill(0.0);
        return lam_hi;
    }
    let mut lo = lam_lo.max(1e-15);
    let mut hi = lam_hi.max(lo);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let mut s = 0.0_f64;
        for i in 0..p_vec.len() {
            let fi = ((p_vec[i] / mid) - pi_vec[i] * one_minus_f).clamp(0.0, f_bar[i]);
            s += fi;
        }
        if s > f_tot {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lam = 0.5 * (lo + hi);
    for i in 0..p_vec.len() {
        out_f[i] = ((p_vec[i] / lam) - pi_vec[i] * one_minus_f).clamp(0.0, f_bar[i]);
    }
    lam
}

#[inline]
fn envelope_deriv_v_prime(
    f_tot: f64,
    p_vec: &[f64],
    p_zero: f64,
    pi_vec: &[f64],
    f_bar: &[f64],
    scratch_f: &mut [f64],
) -> f64 {
    let lam = solve_lambda_for_total_f(f_tot, p_vec, pi_vec, f_bar, scratch_f);
    let one_minus_f = (1.0 - f_tot).max(1e-12);
    let mut drag = p_zero / one_minus_f;
    for i in 0..p_vec.len() {
        let w_i = (one_minus_f + scratch_f[i] / pi_vec[i]).max(1e-12);
        drag += p_vec[i] / w_i;
    }
    lam - drag
}

/// Releases the Python GIL and solves exact Baker-McHale shrunk mutually-exclusive N-bracket
/// Kelly water-filling under per-leg/slate caps plus discrete Kalshi `ceil` fee sawtooth ascent.
#[pyfunction]
#[pyo3(signature = (
    probs,
    asks_cents,
    bankroll_usd,
    kalshi_multipliers = None,
    prob_std_errors = None,
    kappa = 0.25,
    is_maker = false,
    cent_ceiling = false,
    max_leg_budgets_usd = None,
    max_slate_budget_usd = None
))]
#[allow(clippy::too_many_arguments)]
pub fn fast_kelly_slate_waterfill<'py>(
    py: Python<'py>,
    probs: Vec<f64>,
    asks_cents: Vec<f64>,
    bankroll_usd: f64,
    kalshi_multipliers: Option<Vec<f64>>,
    prob_std_errors: Option<Vec<f64>>,
    kappa: f64,
    is_maker: bool,
    cent_ceiling: bool,
    max_leg_budgets_usd: Option<Vec<f64>>,
    max_slate_budget_usd: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = probs.len();
    if !(1..=256).contains(&n) || asks_cents.len() != n {
        return Err(PyValueError::new_err(
            "probs and asks_cents must have equal length in [1, 256]",
        ));
    }
    if probs.iter().any(|p| !p.is_finite() || *p <= 0.0 || *p >= 1.0) {
        return Err(PyValueError::new_err(
            "probs must be finite floats strictly in (0, 1)",
        ));
    }
    if asks_cents
        .iter()
        .any(|a| !a.is_finite() || *a <= 0.0 || *a >= 100.0)
    {
        return Err(PyValueError::new_err(
            "asks_cents must be finite floats strictly in (0, 100)",
        ));
    }
    if !bankroll_usd.is_finite() || bankroll_usd <= 0.0 || bankroll_usd > 1e12 {
        return Err(PyValueError::new_err(
            "bankroll_usd must be finite and in (0, 1e12]",
        ));
    }
    if !kappa.is_finite() || kappa <= 0.0 || kappa > 2.0 {
        return Err(PyValueError::new_err("kappa must be finite and in (0, 2.0]"));
    }
    if let Some(ref ms) = kalshi_multipliers {
        if ms.len() != n || ms.iter().any(|m| !m.is_finite() || *m < 0.0 || *m > 100.0) {
            return Err(PyValueError::new_err(
                "kalshi_multipliers must match length n and be finite in [0, 100]",
            ));
        }
    }
    if let Some(ref ses) = prob_std_errors {
        if ses.len() != n || ses.iter().any(|s| !s.is_finite() || *s < 0.0 || *s > 10.0) {
            return Err(PyValueError::new_err(
                "prob_std_errors must match length n and be finite in [0, 10]",
            ));
        }
    }
    if let Some(ref lbs) = max_leg_budgets_usd {
        if lbs.len() != n || lbs.iter().any(|b| !b.is_finite() || *b < 0.0 || *b > 1e12) {
            return Err(PyValueError::new_err(
                "max_leg_budgets_usd must match length n and be finite in [0, 1e12]",
            ));
        }
    }
    if let Some(sb) = max_slate_budget_usd {
        if !sb.is_finite() || sb < 0.0 || sb > 1e12 {
            return Err(PyValueError::new_err(
                "max_slate_budget_usd must be finite and in [0, 1e12]",
            ));
        }
    }

    let (
        cont_fracs_out,
        shrunk_probs_out,
        eff_asks_out,
        contracts_out,
        outlays_out,
        fees_out,
        tot_outlay_out,
        exp_growth_out,
        waterline_out,
    ) = py.allow_threads(|| {
        let mut raw_p = probs;
        let raw_sum: f64 = raw_p.iter().sum();
        if raw_sum > 1.0 + 1e-9 {
            for p in &mut raw_p {
                *p /= raw_sum;
            }
        }

        let coeff = if is_maker { 0.0175 } else { 0.07 };
        let mut mults = vec![1.0_f64; n];
        if let Some(ref ms) = kalshi_multipliers {
            for i in 0..n {
                mults[i] = ms[i].max(0.0);
            }
        }

        let mut pi_vec = vec![0.0_f64; n];
        let mut p_shrunk = vec![0.0_f64; n];
        for i in 0..n {
            let p_ask = (asks_cents[i] / 100.0).clamp(1e-4, 1.0 - 1e-4);
            let pi = (p_ask + coeff * mults[i] * p_ask * (1.0 - p_ask)).min(0.999999);
            pi_vec[i] = pi;
            let pr = raw_p[i];
            let se = prob_std_errors.as_ref().map_or(0.0, |v| v[i]);
            if pr > pi && se > 0.0 {
                let diff2 = (pr - pi) * (pr - pi);
                let gamma = diff2 / (diff2 + se * se);
                p_shrunk[i] = pi + gamma * (pr - pi);
            } else {
                p_shrunk[i] = pr;
            }
        }
        let sum_shrunk: f64 = p_shrunk.iter().sum();
        if sum_shrunk > 1.0 {
            for p in &mut p_shrunk {
                *p /= sum_shrunk;
            }
        }
        let p_zero = (1.0 - p_shrunk.iter().sum::<f64>()).max(0.0);

        let w_eff = (kappa * bankroll_usd).max(1e-6);
        let hard_bankroll_cap = bankroll_usd * 0.9999;
        let eff_total_cap = max_slate_budget_usd
            .unwrap_or(hard_bankroll_cap)
            .min(hard_bankroll_cap)
            .min(w_eff * 0.9999);

        let mut leg_caps_usd = vec![eff_total_cap; n];
        if let Some(ref lbs) = max_leg_budgets_usd {
            for i in 0..n {
                leg_caps_usd[i] = lbs[i].min(eff_total_cap);
            }
        }

        let mut f_bar = vec![0.0_f64; n];
        for i in 0..n {
            f_bar[i] = (leg_caps_usd[i] / w_eff).clamp(0.0, 0.9999);
        }
        let f_slate_bar = (eff_total_cap / w_eff).clamp(0.0, 0.9999);

        // Step 2a: O(N log N) unconstrained Kelly 1956 water-filling fast-path
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let ra = p_shrunk[a] / pi_vec[a];
            let rb = p_shrunk[b] / pi_vec[b];
            rb.total_cmp(&ra).then_with(|| a.cmp(&b))
        });

        let mut b_star = 1.0_f64;
        let mut acc_p = 0.0_f64;
        let mut acc_pi = 0.0_f64;
        for &idx in &order {
            let ratio = p_shrunk[idx] / pi_vec[idx];
            if ratio <= b_star || (acc_pi + pi_vec[idx]) >= 0.999999 {
                break;
            }
            acc_p += p_shrunk[idx];
            acc_pi += pi_vec[idx];
            b_star = (1.0 - acc_p) / (1.0 - acc_pi);
        }

        let mut f_star = vec![0.0_f64; n];
        let mut sum_f_uncon = 0.0_f64;
        let mut uncon_feasible = true;
        for i in 0..n {
            let fi = (p_shrunk[i] - b_star * pi_vec[i]).max(0.0);
            if fi > f_bar[i] + 1e-12 {
                uncon_feasible = false;
            }
            f_star[i] = fi;
            sum_f_uncon += fi;
        }
        if sum_f_uncon > f_slate_bar + 1e-12 {
            uncon_feasible = false;
        }

        let mut lam_star = if sum_f_uncon < 0.999999 {
            b_star / (1.0 - sum_f_uncon).max(1e-12)
        } else {
            b_star
        };

        // Step 2b: 40 x 40 KKT Envelope-Theorem bisection when per-leg or slate caps bind
        if !uncon_feasible {
            let f_max = f_slate_bar
                .min(f_bar.iter().sum::<f64>())
                .min(0.9999);
            if f_max <= 1e-12 {
                f_star.fill(0.0);
                lam_star = 1.0;
            } else {
                let mut scratch = vec![0.0_f64; n];
                let vp_0 = envelope_deriv_v_prime(0.0, &p_shrunk, p_zero, &pi_vec, &f_bar, &mut scratch);
                if vp_0 <= 0.0 {
                    f_star.fill(0.0);
                    lam_star = 1.0;
                } else {
                    let vp_max = envelope_deriv_v_prime(
                        f_max,
                        &p_shrunk,
                        p_zero,
                        &pi_vec,
                        &f_bar,
                        &mut scratch,
                    );
                    let f_opt = if vp_max >= 0.0 {
                        f_max
                    } else {
                        let mut lo = 0.0_f64;
                        let mut hi = f_max;
                        for _ in 0..40 {
                            let mid = 0.5 * (lo + hi);
                            let vp = envelope_deriv_v_prime(
                                mid,
                                &p_shrunk,
                                p_zero,
                                &pi_vec,
                                &f_bar,
                                &mut scratch,
                            );
                            if vp > 0.0 {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        0.5 * (lo + hi)
                    };
                    lam_star = solve_lambda_for_total_f(f_opt, &p_shrunk, &pi_vec, &f_bar, &mut f_star);
                }
            }
        }

        // Step 3: Exact discrete Kalshi `ceil` fee sawtooth integer contract ascent over {1, 2, 4}
        let mut c_vec = vec![0usize; n];
        let mut costs = vec![0.0_f64; n];
        let mut fees = vec![0.0_f64; n];
        for i in 0..n {
            if f_star[i] > 0.0 && leg_caps_usd[i] > 0.0 {
                let target_usd = (w_eff * f_star[i]).min(leg_caps_usd[i]);
                let mut ci = ((target_usd / pi_vec[i].max(0.001)).floor() as usize).min(50_000);
                while ci > 0 {
                    let (cost_i, _fee_i) = discrete_kalshi_leg_cost_and_fee(
                        ci,
                        asks_cents[i],
                        mults[i],
                        is_maker,
                        cent_ceiling,
                    );
                    if cost_i <= leg_caps_usd[i] + 1e-9 {
                        break;
                    }
                    ci -= 1;
                }
                let (cost_i, fee_i) = discrete_kalshi_leg_cost_and_fee(
                    ci,
                    asks_cents[i],
                    mults[i],
                    is_maker,
                    cent_ceiling,
                );
                c_vec[i] = ci;
                costs[i] = cost_i;
                fees[i] = fee_i;
            }
        }

        let mut total_cost: f64 = costs.iter().sum();
        while total_cost > eff_total_cap + 1e-9 {
            let mut drop_idx: Option<usize> = None;
            let mut worst_ratio = f64::INFINITY;
            for i in 0..n {
                if c_vec[i] > 0 {
                    let r = p_shrunk[i] / pi_vec[i];
                    if r < worst_ratio {
                        worst_ratio = r;
                        drop_idx = Some(i);
                    }
                }
            }
            match drop_idx {
                Some(idx) => {
                    c_vec[idx] -= 1;
                    let (nc, nf) = discrete_kalshi_leg_cost_and_fee(
                        c_vec[idx],
                        asks_cents[idx],
                        mults[idx],
                        is_maker,
                        cent_ceiling,
                    );
                    total_cost = (total_cost - costs[idx] + nc).max(0.0);
                    costs[idx] = nc;
                    fees[idx] = nf;
                }
                None => break,
            }
        }

        let eval_discrete_u = |cs: &[usize], tot_c: f64| -> f64 {
            if tot_c >= w_eff * 0.999999 {
                return f64::NEG_INFINITY;
            }
            let mut u = p_zero * (1.0 - tot_c / w_eff).max(1e-15).ln();
            for i in 0..n {
                let w_state = 1.0 + ((cs[i] as f64) - tot_c) / w_eff;
                if w_state <= 1e-15 {
                    return f64::NEG_INFINITY;
                }
                u += p_shrunk[i] * w_state.ln();
            }
            u
        };

        let mut u_cur = eval_discrete_u(&c_vec, total_cost);

        // Downward -1 polish in case floor landed right on a punitive ceil boundary
        for _ in 0..64 {
            let mut best_down: Option<(usize, f64, f64, f64)> = None;
            for i in 0..n {
                if c_vec[i] > 0 {
                    let (nc, nf) = discrete_kalshi_leg_cost_and_fee(
                        c_vec[i] - 1,
                        asks_cents[i],
                        mults[i],
                        is_maker,
                        cent_ceiling,
                    );
                    let cand_tot = (total_cost - costs[i] + nc).max(0.0);
                    c_vec[i] -= 1;
                    let cand_u = eval_discrete_u(&c_vec, cand_tot);
                    c_vec[i] += 1;
                    if cand_u > u_cur + 1e-12
                        && best_down.map_or(true, |(_, bu, _, _)| cand_u > bu)
                    {
                        best_down = Some((i, cand_u, nc, nf));
                    }
                }
            }
            if let Some((bi, bu, bcost, bfee)) = best_down {
                c_vec[bi] -= 1;
                total_cost = (total_cost - costs[bi] + bcost).max(0.0);
                costs[bi] = bcost;
                fees[bi] = bfee;
                u_cur = bu;
            } else {
                break;
            }
        }

        // Upward discrete ascent over steps {1, 2, 3, 4} to jump across ceil sawtooth steps
        const STEPS: [usize; 4] = [1, 2, 3, 4];
        for _ in 0..512 {
            let mut best_move: Option<(usize, usize, f64, f64, f64, f64)> = None;
            for i in 0..n {
                if p_shrunk[i] <= pi_vec[i] {
                    continue;
                }
                for &step in &STEPS {
                    let cand_c = c_vec[i] + step;
                    if cand_c > 50_000 {
                        continue;
                    }
                    let (nc, nf) = discrete_kalshi_leg_cost_and_fee(
                        cand_c,
                        asks_cents[i],
                        mults[i],
                        is_maker,
                        cent_ceiling,
                    );
                    if nc > leg_caps_usd[i] + 1e-9 {
                        continue;
                    }
                    let d_cost = (nc - costs[i]).max(1e-9);
                    let cand_tot = total_cost + (nc - costs[i]);
                    if cand_tot > eff_total_cap + 1e-9 {
                        continue;
                    }
                    let prev_ci = c_vec[i];
                    c_vec[i] = cand_c;
                    let cand_u = eval_discrete_u(&c_vec, cand_tot);
                    c_vec[i] = prev_ci;
                    let du = cand_u - u_cur;
                    if du > 1e-12 {
                        let score = du / d_cost;
                        if best_move.map_or(true, |(_, _, bscore, _, _, _)| score > bscore + 1e-15) {
                            best_move = Some((i, cand_c, score, cand_u, nc, nf));
                        }
                    }
                }
            }
            if let Some((bi, bc, _bscore, bu, bcost, bfee)) = best_move {
                total_cost = (total_cost - costs[bi] + bcost).max(0.0);
                c_vec[bi] = bc;
                costs[bi] = bcost;
                fees[bi] = bfee;
                u_cur = bu;
            } else {
                break;
            }
        }

        let cont_fracs: Vec<f64> = f_star
            .iter()
            .map(|&fi| round_ties_even_scaled((w_eff * fi) / bankroll_usd, 1_000_000.0))
            .collect();
        let shrunk_out: Vec<f64> = p_shrunk
            .iter()
            .map(|&p| round_ties_even_scaled(p, 1_000_000.0))
            .collect();
        let asks_out: Vec<f64> = pi_vec
            .iter()
            .map(|&pi| round_ties_even_scaled(pi, 1_000_000.0))
            .collect();
        let outlays_r: Vec<f64> = costs
            .iter()
            .map(|&c| round_ties_even_scaled(c, 1_000_000.0))
            .collect();
        let fees_r: Vec<f64> = fees
            .iter()
            .map(|&f| round_ties_even_scaled(f, 1_000_000.0))
            .collect();

        (
            cont_fracs,
            shrunk_out,
            asks_out,
            c_vec,
            outlays_r,
            fees_r,
            round_ties_even_scaled(total_cost, 1_000_000.0),
            round_ties_even_scaled(u_cur.max(0.0), 1_000_000.0),
            round_ties_even_scaled(lam_star, 1_000_000.0),
        )
    });

    let out = PyDict::new_bound(py);
    out.set_item("continuous_fractions", cont_fracs_out)?;
    out.set_item("shrunk_probs", shrunk_probs_out)?;
    out.set_item("effective_asks", eff_asks_out)?;
    out.set_item("contracts", contracts_out)?;
    out.set_item("outlays_usd", outlays_out)?;
    out.set_item("fees_usd", fees_out)?;
    out.set_item("total_outlay_usd", tot_outlay_out)?;
    out.set_item("expected_log_growth", exp_growth_out)?;
    out.set_item("waterline_lambda", waterline_out)?;
    Ok(out)
}

#[inline]
fn stable_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let ez = (-z).exp();
        1.0 / (1.0 + ez)
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn platt_penalized_loss(
    a: f64,
    b: f64,
    xs: &[f64],
    ts: &[f64],
    ws: &[f64],
    lam2: f64,
) -> f64 {
    let mut nll = 0.0_f64;
    for i in 0..xs.len() {
        let z = a * xs[i] + b;
        nll += ws[i] * (z.max(0.0) + (1.0 + (-z.abs()).exp()).ln() - ts[i] * z);
    }
    nll + 0.5 * lam2 * ((a - 1.0) * (a - 1.0) + b * b)
}

#[inline]
fn interp_pava_knots(p_raw: f64, knot_xs: &[f64], knot_ys: &[f64]) -> f64 {
    let k_len = knot_xs.len();
    let px = p_raw.clamp(0.0, 1.0);
    if k_len == 1 || px <= knot_xs[0] {
        return knot_ys[0];
    }
    if px >= knot_xs[k_len - 1] {
        return knot_ys[k_len - 1];
    }
    let hi = knot_xs.partition_point(|&kx| kx < px);
    if hi == 0 {
        knot_ys[0]
    } else if hi >= k_len {
        knot_ys[k_len - 1]
    } else if (knot_xs[hi] - px).abs() <= 1e-15 {
        knot_ys[hi]
    } else {
        let x0 = knot_xs[hi - 1];
        let x1 = knot_xs[hi];
        let y0 = knot_ys[hi - 1];
        let y1 = knot_ys[hi];
        let dx = x1 - x0;
        if dx <= 1e-15 {
            y1
        } else {
            let t = ((px - x0) / dx).clamp(0.0, 1.0);
            y0 + t * (y1 - y0)
        }
    }
}

/// Centered-Prior L2 Platt Scaling + Weighted PAVA Isotonic Blend + Epistemic Kelly Std Errors
/// + Exact Murphy (1973) 3-Term Brier Decomposition (`0.000000` Python parity).
#[pyfunction]
#[pyo3(signature = (
    train_probs,
    train_outcomes,
    eval_probs = None,
    eval_outcomes = None,
    eval_market_mids = None,
    weights = None,
    l2_reg = 0.05,
    isotonic_blend = 0.35,
    n_bins = 10
))]
#[allow(clippy::too_many_arguments)]
fn fast_platt_pava_calibrate_and_murphy<'py>(
    py: Python<'py>,
    train_probs: Vec<f64>,
    train_outcomes: Vec<f64>,
    eval_probs: Option<Vec<f64>>,
    eval_outcomes: Option<Vec<f64>>,
    eval_market_mids: Option<Vec<f64>>,
    weights: Option<Vec<f64>>,
    l2_reg: f64,
    isotonic_blend: f64,
    n_bins: isize,
) -> PyResult<Bound<'py, PyDict>> {
    let n_train = train_probs.len();
    if n_train == 0 || n_train > 100_000 {
        return Err(PyValueError::new_err(
            "train_probs must be non-empty and <= 100,000 elements",
        ));
    }
    if train_outcomes.len() != n_train {
        return Err(PyValueError::new_err(
            "train_outcomes length must match train_probs",
        ));
    }
    if train_probs.iter().any(|&p| !p.is_finite()) {
        return Err(PyValueError::new_err("train_probs must contain finite floats"));
    }
    if train_outcomes
        .iter()
        .any(|&y| !y.is_finite() || (y != 0.0 && y != 1.0))
    {
        return Err(PyValueError::new_err("train_outcomes must be in {0, 1}"));
    }
    if !l2_reg.is_finite() || !(0.0..=1e6).contains(&l2_reg) {
        return Err(PyValueError::new_err(
            "l2_reg must be finite and in [0.0, 1e6]",
        ));
    }
    if !isotonic_blend.is_finite() {
        return Err(PyValueError::new_err("isotonic_blend must be finite"));
    }
    if !(2..=50).contains(&n_bins) {
        return Err(PyValueError::new_err("n_bins must satisfy 2 <= n_bins <= 50"));
    }
    let nb = n_bins as usize;

    let mut w_vec = vec![1.0_f64; n_train];
    if let Some(ref ws) = weights {
        if ws.len() != n_train {
            return Err(PyValueError::new_err("weights length must match train_probs"));
        }
        if ws.iter().any(|&w| !w.is_finite() || !(1e-6..=1e12).contains(&w)) {
            return Err(PyValueError::new_err(
                "weights must be finite and in [1e-6, 1e12]",
            ));
        }
        let sum_w: f64 = ws.iter().sum();
        if !sum_w.is_finite() || sum_w <= 0.0 {
            return Err(PyValueError::new_err("weights sum must be positive and finite"));
        }
        let scale_w = (n_train as f64) / sum_w;
        for i in 0..n_train {
            w_vec[i] = ws[i] * scale_w;
        }
    }

    if let Some(ref ep) = eval_probs {
        if ep.is_empty() || ep.len() > 100_000 {
            return Err(PyValueError::new_err(
                "eval_probs must be non-empty and <= 100,000 elements",
            ));
        }
        if ep.iter().any(|&p| !p.is_finite()) {
            return Err(PyValueError::new_err("eval_probs must contain finite floats"));
        }
    }
    let n_eval_eff = eval_probs.as_ref().map_or(n_train, |v| v.len());

    if let Some(ref eo) = eval_outcomes {
        if eo.len() != n_eval_eff {
            return Err(PyValueError::new_err(
                "eval_outcomes length must match eval_probs (or train_probs when eval_probs is None)",
            ));
        }
        if eo.iter().any(|&y| !y.is_finite() || (y != 0.0 && y != 1.0)) {
            return Err(PyValueError::new_err("eval_outcomes must be in {0, 1}"));
        }
    }

    let n_murphy = eval_outcomes.as_ref().map_or(n_train, |v| v.len());
    if let Some(ref mids) = eval_market_mids {
        if mids.len() != n_murphy {
            return Err(PyValueError::new_err(
                "eval_market_mids length must match evaluated outcomes",
            ));
        }
        if mids.iter().any(|&m| !m.is_finite()) {
            return Err(PyValueError::new_err(
                "eval_market_mids must contain finite floats",
            ));
        }
    }

    let (
        slope_out,
        intercept_out,
        iso_blend_out,
        knot_xs_out,
        knot_ys_out,
        cal_probs_out,
        std_errs_out,
        brier_out,
        raw_brier_out,
        rel_out,
        res_out,
        unc_out,
        wbin_out,
        ece_out,
        bss_out,
    ) = py.allow_threads(|| {
        let lam2 = l2_reg.max(1e-4);
        let alpha_iso = isotonic_blend.clamp(0.0, 1.0);

        // Step 1: Centered-Prior L2 Platt Scaling with Lin-Lin-Weng Bayes targets
        let mut n_pos = 0.0_f64;
        let mut n_neg = 0.0_f64;
        let mut x_train = vec![0.0_f64; n_train];
        for i in 0..n_train {
            let pc = train_probs[i].clamp(1e-4, 1.0 - 1e-4);
            x_train[i] = (pc / (1.0 - pc)).ln();
            if train_outcomes[i] >= 0.5 {
                n_pos += w_vec[i];
            } else {
                n_neg += w_vec[i];
            }
        }
        let t_pos = (n_pos + 1.0) / (n_pos + 2.0);
        let t_neg = 1.0 / (n_neg + 2.0);
        let mut t_train = vec![0.0_f64; n_train];
        for i in 0..n_train {
            t_train[i] = if train_outcomes[i] >= 0.5 { t_pos } else { t_neg };
        }

        let mut a = 1.0_f64;
        let mut b = 0.0_f64;
        for _iter in 0..35 {
            let mut g_a = lam2 * (a - 1.0);
            let mut g_b = lam2 * b;
            let mut h_aa = lam2;
            let mut h_ab = 0.0_f64;
            let mut h_bb = lam2;
            for i in 0..n_train {
                let z = a * x_train[i] + b;
                let q = stable_sigmoid(z);
                let diff = q - t_train[i];
                let wi = w_vec[i];
                let xi = x_train[i];
                g_a += wi * diff * xi;
                g_b += wi * diff;
                let wq = wi * (q * (1.0 - q)).max(1e-12);
                h_aa += wq * xi * xi;
                h_ab += wq * xi;
                h_bb += wq;
            }
            if g_a * g_a + g_b * g_b <= 1e-16 {
                break;
            }
            let det = h_aa * h_bb - h_ab * h_ab;
            if det <= 1e-18 {
                break;
            }
            let mut da = (h_bb * g_a - h_ab * g_b) / det;
            let mut db = (-h_ab * g_a + h_aa * g_b) / det;
            let cur_loss = platt_penalized_loss(a, b, &x_train, &t_train, &w_vec, lam2);

            let test_a = (a - da).clamp(0.10, 5.0);
            let test_b = (b - db).clamp(-4.0, 4.0);
            if g_a * (test_a - a) + g_b * (test_b - b) >= -1e-18 {
                da = g_a / h_aa;
                db = g_b / h_bb;
            }

            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ls in 0..20 {
                let cand_a = (a - step * da).clamp(0.10, 5.0);
                let cand_b = (b - step * db).clamp(-4.0, 4.0);
                let move_norm = (cand_a - a).abs().max((cand_b - b).abs());
                if move_norm <= 1e-12 {
                    step = 0.0;
                    accepted = true;
                    break;
                }
                let proj_deriv = g_a * (cand_a - a) + g_b * (cand_b - b);
                let cand_loss =
                    platt_penalized_loss(cand_a, cand_b, &x_train, &t_train, &w_vec, lam2);
                if proj_deriv < 0.0 && cand_loss <= cur_loss + 1e-4 * proj_deriv {
                    a = cand_a;
                    b = cand_b;
                    accepted = true;
                    if move_norm <= 1e-10 {
                        step = 0.0;
                    }
                    break;
                }
                step *= 0.5;
            }
            if !accepted || step == 0.0 {
                break;
            }
        }
        a = a.clamp(0.10, 5.0);
        b = b.clamp(-4.0, 4.0);

        // Exact 2x2 Hessian H and H^{-1} at converged (a, b)
        let mut h_aa = lam2;
        let mut h_ab = 0.0_f64;
        let mut h_bb = lam2;
        for i in 0..n_train {
            let z = a * x_train[i] + b;
            let q = stable_sigmoid(z);
            let wq = w_vec[i] * (q * (1.0 - q)).max(1e-12);
            h_aa += wq * x_train[i] * x_train[i];
            h_ab += wq * x_train[i];
            h_bb += wq;
        }
        let det = (h_aa * h_bb - h_ab * h_ab).max(1e-18);
        let inv_aa = h_bb / det;
        let inv_ab = -h_ab / det;
        let inv_bb = h_aa / det;

        // Step 2: Weighted PAVA Isotonic Blend & Epistemic Kelly Std Errors
        let mut p_sort = vec![0.0_f64; n_train];
        for i in 0..n_train {
            p_sort[i] = train_probs[i].clamp(0.0, 1.0);
        }
        let mut order: Vec<usize> = (0..n_train).collect();
        order.sort_by(|&i1, &i2| p_sort[i1].total_cmp(&p_sort[i2]).then_with(|| i1.cmp(&i2)));

        let mut knot_xs: Vec<f64> = Vec::with_capacity(n_train);
        let mut knot_ws: Vec<f64> = Vec::with_capacity(n_train);
        let mut knot_wys: Vec<f64> = Vec::with_capacity(n_train);
        for &idx in &order {
            let px = p_sort[idx];
            let wi = w_vec[idx];
            let wyi = wi * train_outcomes[idx];
            if let Some(&last_x) = knot_xs.last() {
                if (px - last_x).abs() <= 1e-12 {
                    let last = knot_xs.len() - 1;
                    let new_w = knot_ws[last] + wi;
                    if new_w > 0.0 {
                        knot_xs[last] = (knot_xs[last] * knot_ws[last] + px * wi) / new_w;
                    } else {
                        knot_xs[last] = px;
                    }
                    knot_ws[last] = new_w;
                    knot_wys[last] += wyi;
                    continue;
                }
            }
            knot_xs.push(px);
            knot_ws.push(wi);
            knot_wys.push(wyi);
        }

        let k_len = knot_xs.len();
        let mut blocks: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(k_len);
        for k in 0..k_len {
            blocks.push((k, k, knot_ws[k], knot_wys[k]));
            while blocks.len() >= 2 {
                let nb_len = blocks.len();
                let (_, _, w_prev, wy_prev) = blocks[nb_len - 2];
                let (_, e_cur, w_cur, wy_cur) = blocks[nb_len - 1];
                if wy_prev * w_cur > wy_cur * w_prev + 1e-15 * w_prev * w_cur {
                    blocks.pop();
                    let prev = blocks.last_mut().unwrap();
                    prev.1 = e_cur;
                    prev.2 += w_cur;
                    prev.3 += wy_cur;
                } else {
                    break;
                }
            }
        }
        let mut knot_ys = vec![0.5_f64; k_len];
        for (s_idx, e_idx, bw, bwy) in blocks {
            let y_fit = (bwy / bw.max(1e-15)).clamp(1e-4, 1.0 - 1e-4);
            for k in s_idx..=e_idx {
                knot_ys[k] = y_fit;
            }
        }

        let a_r = round_ties_even_scaled(a, 1_000_000.0);
        let b_r = round_ties_even_scaled(b, 1_000_000.0);
        let alpha_iso_r = round_ties_even_scaled(alpha_iso, 1_000_000.0);
        let knot_xs_r: Vec<f64> = knot_xs
            .iter()
            .map(|&kx| round_ties_even_scaled(kx, 1_000_000.0))
            .collect();
        let knot_ys_r: Vec<f64> = knot_ys
            .iter()
            .map(|&ky| round_ties_even_scaled(ky, 1_000_000.0))
            .collect();

        let eval_slice: &[f64] = eval_probs.as_deref().unwrap_or(&train_probs);
        let mut cal_probs_r = Vec::with_capacity(eval_slice.len());
        let mut std_errs_r = Vec::with_capacity(eval_slice.len());
        for &pr in eval_slice {
            let pc = pr.clamp(1e-4, 1.0 - 1e-4);
            let xj = (pc / (1.0 - pc)).ln();
            let p_platt = stable_sigmoid(a_r * xj + b_r);
            let p_iso = interp_pava_knots(pr, &knot_xs_r, &knot_ys_r);
            let p_cal = ((1.0 - alpha_iso_r) * p_platt + alpha_iso_r * p_iso)
                .clamp(1e-4, 1.0 - 1e-4);
            let var_logit = (inv_aa * xj * xj + 2.0 * inv_ab * xj + inv_bb).max(0.0);
            let se_j = p_cal * (1.0 - p_cal) * var_logit.sqrt();
            cal_probs_r.push(round_ties_even_scaled(p_cal, 1_000_000.0));
            std_errs_r.push(round_ties_even_scaled(se_j, 1_000_000.0));
        }

        // Step 3: Murphy (1973) Exact 3-Term Brier Decomposition + ECE
        let train_cal_storage: Vec<f64>;
        let (murphy_cal, murphy_raw, murphy_y): (&[f64], &[f64], &[f64]) =
            if let Some(ref eo) = eval_outcomes {
                (&cal_probs_r, eval_slice, eo.as_slice())
            } else if eval_probs.is_none() {
                (&cal_probs_r, train_probs.as_slice(), train_outcomes.as_slice())
            } else {
                train_cal_storage = train_probs
                    .iter()
                    .map(|&pr| {
                        let pc = pr.clamp(1e-4, 1.0 - 1e-4);
                        let xj = (pc / (1.0 - pc)).ln();
                        let p_platt = stable_sigmoid(a_r * xj + b_r);
                        let p_iso = interp_pava_knots(pr, &knot_xs_r, &knot_ys_r);
                        let p_cal = ((1.0 - alpha_iso_r) * p_platt + alpha_iso_r * p_iso)
                            .clamp(1e-4, 1.0 - 1e-4);
                        round_ties_even_scaled(p_cal, 1_000_000.0)
                    })
                    .collect();
                (
                    &train_cal_storage,
                    train_probs.as_slice(),
                    train_outcomes.as_slice(),
                )
            };

        let m_cnt = murphy_y.len();
        let m_f = m_cnt as f64;
        let mut bin_n = vec![0usize; nb];
        let mut bin_sum_p = vec![0.0_f64; nb];
        let mut bin_sum_y = vec![0.0_f64; nb];
        let mut raw_bin_n = vec![0usize; nb];
        let mut raw_bin_sum_p = vec![0.0_f64; nb];
        let mut raw_bin_sum_y = vec![0.0_f64; nb];
        let mut sum_bs = 0.0_f64;
        let mut sum_bs_raw = 0.0_f64;
        let mut sum_y = 0.0_f64;

        for idx in 0..m_cnt {
            let p_c = murphy_cal[idx];
            let p_r = murphy_raw[idx].clamp(0.0, 1.0);
            let yi = murphy_y[idx];
            let diff_c = p_c - yi;
            let diff_r = p_r - yi;
            sum_bs += diff_c * diff_c;
            sum_bs_raw += diff_r * diff_r;
            sum_y += yi;
            let b_idx = ((p_c.clamp(0.0, 1.0) * (nb as f64)).floor() as usize).min(nb - 1);
            bin_n[b_idx] += 1;
            bin_sum_p[b_idx] += p_c;
            bin_sum_y[b_idx] += yi;
            let rb_idx = ((p_r * (nb as f64)).floor() as usize).min(nb - 1);
            raw_bin_n[rb_idx] += 1;
            raw_bin_sum_p[rb_idx] += p_r;
            raw_bin_sum_y[rb_idx] += yi;
        }

        let bs = sum_bs / m_f;
        let bs_raw = sum_bs_raw / m_f;
        let y_bar = sum_y / m_f;
        let unc = y_bar * (1.0 - y_bar);
        let mut rel_acc = 0.0_f64;
        let mut raw_rel_acc = 0.0_f64;
        let mut res_acc = 0.0_f64;
        let mut ece_acc = 0.0_f64;
        for k in 0..nb {
            if bin_n[k] > 0 {
                let nk_f = bin_n[k] as f64;
                let pk_bar = bin_sum_p[k] / nk_f;
                let yk_bar = bin_sum_y[k] / nk_f;
                let d_py = pk_bar - yk_bar;
                let d_yy = yk_bar - y_bar;
                rel_acc += nk_f * d_py * d_py;
                res_acc += nk_f * d_yy * d_yy;
                ece_acc += nk_f * d_py.abs();
            }
            if raw_bin_n[k] > 0 {
                let rnk_f = raw_bin_n[k] as f64;
                let rpk_bar = raw_bin_sum_p[k] / rnk_f;
                let ryk_bar = raw_bin_sum_y[k] / rnk_f;
                let rd_py = rpk_bar - ryk_bar;
                raw_rel_acc += rnk_f * rd_py * rd_py;
            }
        }
        let rel = rel_acc / m_f;
        let raw_rel = raw_rel_acc / m_f;
        let res_val = res_acc / m_f;
        let ece = ece_acc / m_f;

        let brier_r = round_ties_even_scaled(bs, 1_000_000.0);
        let raw_brier_r = round_ties_even_scaled(bs_raw, 1_000_000.0);
        let rel_r = round_ties_even_scaled(rel, 1_000_000.0);
        let raw_rel_r = round_ties_even_scaled(raw_rel, 1_000_000.0);
        let res_r = round_ties_even_scaled(res_val, 1_000_000.0);
        let unc_r = round_ties_even_scaled(unc, 1_000_000.0);
        let wbin_r = round_ties_even_scaled(brier_r - (rel_r - res_r + unc_r), 1_000_000.0);
        let ece_r = round_ties_even_scaled(ece, 1_000_000.0);

        let eval_bss = |bs_val: f64, bs_mkt: f64| -> f64 {
            if bs_mkt <= 1e-12 {
                if bs_val <= 1e-12 {
                    0.0
                } else {
                    let ratio = (bs_val / 1e-12).min(100.0);
                    -round_ties_even_scaled(ratio, 1_000_000.0)
                }
            } else {
                round_ties_even_scaled(1.0 - (bs_val / bs_mkt), 1_000_000.0)
            }
        };

        let (bss_r, raw_bss_r) = if let Some(ref mids) = eval_market_mids {
            let mut sum_mkt = 0.0_f64;
            for idx in 0..m_cnt {
                let dm = mids[idx].clamp(0.0, 1.0) - murphy_y[idx];
                sum_mkt += dm * dm;
            }
            let bs_mkt = sum_mkt / m_f;
            (eval_bss(bs, bs_mkt), eval_bss(bs_raw, bs_mkt))
        } else {
            (0.0, 0.0)
        };

        (
            a_r,
            b_r,
            alpha_iso_r,
            knot_xs_r,
            knot_ys_r,
            cal_probs_r,
            std_errs_r,
            brier_r,
            raw_brier_r,
            rel_r,
            raw_rel_r,
            res_r,
            unc_r,
            wbin_r,
            ece_r,
            bss_r,
            raw_bss_r,
        )
    });

    let out = PyDict::new_bound(py);
    out.set_item("platt_slope_a", slope_out)?;
    out.set_item("platt_intercept_b", intercept_out)?;
    out.set_item("isotonic_blend", iso_blend_out)?;
    out.set_item("pava_knot_xs", knot_xs_out)?;
    out.set_item("pava_knot_ys", knot_ys_out)?;
    out.set_item("calibrated_probs", cal_probs_out)?;
    out.set_item("prob_std_errors", std_errs_out)?;
    out.set_item("brier_score", brier_out)?;
    out.set_item("raw_brier_score", raw_brier_out)?;
    out.set_item("reliability", rel_out)?;
    out.set_item("raw_reliability", raw_rel_out)?;
    out.set_item("resolution", res_out)?;
    out.set_item("uncertainty", unc_out)?;
    out.set_item("within_bin_term", wbin_out)?;
    out.set_item("ece", ece_out)?;
    out.set_item("brier_skill_score", bss_out)?;
    out.set_item("raw_brier_skill_score", raw_bss_out)?;
    Ok(out)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_maker_queue_hazard_core(
    queue_ahead_contracts: f64,
    order_contracts: f64,
    horizon_sec: f64,
    uninformed_rate_per_sec: f64,
    cancel_rate_per_sec: f64,
    ck_depletion_eta: f64,
    vpin: f64,
    vpin_warn_threshold: f64,
    toxic_arrival_psi: f64,
    half_spread_cents: f64,
    maker_rebate_cents: f64,
    maker_fee_cents: f64,
    toxic_jump_cents: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64, f64, bool)> {
    let inputs = [
        queue_ahead_contracts,
        order_contracts,
        horizon_sec,
        uninformed_rate_per_sec,
        cancel_rate_per_sec,
        ck_depletion_eta,
        vpin,
        vpin_warn_threshold,
        toxic_arrival_psi,
        half_spread_cents,
        maker_rebate_cents,
        maker_fee_cents,
        toxic_jump_cents,
    ];
    if inputs.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(
            "All fast_maker_queue_fill_hazard inputs must be finite floats",
        ));
    }
    if !(0.0..=1e12).contains(&queue_ahead_contracts) {
        return Err(PyValueError::new_err(
            "queue_ahead_contracts must be in [0, 1e12]",
        ));
    }
    if order_contracts <= 0.0 || order_contracts > 1e12 {
        return Err(PyValueError::new_err(
            "order_contracts must be strictly positive and <= 1e12",
        ));
    }
    if horizon_sec <= 0.0 || horizon_sec > 1e9 {
        return Err(PyValueError::new_err(
            "horizon_sec must be strictly positive and <= 1e9",
        ));
    }
    if !(0.0..=1e9).contains(&uninformed_rate_per_sec) {
        return Err(PyValueError::new_err(
            "uninformed_rate_per_sec must be in [0, 1e9]",
        ));
    }
    if !(0.0..=1e9).contains(&cancel_rate_per_sec) {
        return Err(PyValueError::new_err(
            "cancel_rate_per_sec must be in [0, 1e9]",
        ));
    }
    if !(0.0..=1e6).contains(&ck_depletion_eta) {
        return Err(PyValueError::new_err("ck_depletion_eta must be >= 0.0"));
    }
    if !(0.0..=1e6).contains(&toxic_arrival_psi) {
        return Err(PyValueError::new_err("toxic_arrival_psi must be >= 0.0"));
    }
    if !(-1e6..=1e6).contains(&half_spread_cents) {
        return Err(PyValueError::new_err(
            "half_spread_cents must be in [-1e6, 1e6]",
        ));
    }
    if !(0.0..=1e6).contains(&maker_rebate_cents) {
        return Err(PyValueError::new_err(
            "maker_rebate_cents must be in [0.0, 1e6]",
        ));
    }
    if !(0.0..=1e6).contains(&maker_fee_cents) {
        return Err(PyValueError::new_err(
            "maker_fee_cents must be in [0.0, 1e6]",
        ));
    }
    if !(0.0..=1e6).contains(&toxic_jump_cents) {
        return Err(PyValueError::new_err(
            "toxic_jump_cents must be in [0.0, 1e6]",
        ));
    }

    let v_c = vpin.clamp(0.0, 1.0);
    let v_warn = vpin_warn_threshold.clamp(0.05, 0.99);
    let eta_ck = ck_depletion_eta.clamp(0.0, 1.0);
    let excess_vpin = (v_c - v_warn).max(0.0) / (1.0 - v_warn).max(0.05);
    let lam_tox = uninformed_rate_per_sec * v_c * (1.0 + toxic_arrival_psi * excess_vpin);
    let lam_trade = uninformed_rate_per_sec + lam_tox;

    let q_eff = queue_ahead_contracts + 0.5 * order_contracts;
    let eff_cancel = eta_ck * cancel_rate_per_sec * (queue_ahead_contracts / q_eff);
    let mu_q = lam_trade + eff_cancel;
    let sigma_q = (uninformed_rate_per_sec + 2.0 * lam_tox + eff_cancel)
        .max(1e-12)
        .sqrt();

    let fill_prob = if lam_trade <= 1e-12 {
        0.0_f64
    } else {
        let p_ig_queue = ig_first_passage_prob(q_eff, mu_q, sigma_q, horizon_sec);
        let q_self = 0.5 * order_contracts;
        let sigma_self = (uninformed_rate_per_sec + 2.0 * lam_tox).max(1e-12).sqrt();
        let p_ig_self = ig_first_passage_prob(q_self, lam_trade, sigma_self, horizon_sec);
        p_ig_queue.min(p_ig_self)
    };

    let toxic_fill_share = lam_tox / (uninformed_rate_per_sec + lam_tox).max(1e-9);
    let net_ev_per_ct = fill_prob
        * (half_spread_cents + maker_rebate_cents
            - maker_fee_cents
            - toxic_fill_share * toxic_jump_cents);
    let total_ev_usd = (net_ev_per_ct * order_contracts) / 100.0;
    let fill_prob_r = round_ties_even_scaled(fill_prob, 1_000_000.0);
    let q_eff_r = round_ties_even_scaled(q_eff, 1_000_000.0);
    let mu_q_r = round_ties_even_scaled(mu_q, 1_000_000.0);
    let sigma_q_r = round_ties_even_scaled(sigma_q, 1_000_000.0);
    let lam_tox_r = round_ties_even_scaled(lam_tox, 1_000_000.0);
    let toxic_share_r = round_ties_even_scaled(toxic_fill_share, 1_000_000.0);
    let net_ev_r = round_ties_even_scaled(net_ev_per_ct, 1_000_000.0);
    let total_ev_r = round_ties_even_scaled(total_ev_usd, 1_000_000.0);
    Ok((
        fill_prob_r,
        q_eff_r,
        mu_q_r,
        sigma_q_r,
        lam_tox_r,
        toxic_share_r,
        net_ev_r,
        total_ev_r,
        net_ev_r > 0.0,
    ))
}

/// Cont-Kukanov Queue Depletion + VPIN Toxic Sweep Inverse-Gaussian First-Passage Hazard
/// with Log-Space Mills-Ratio Asymptotics (`0.000000` Python parity, zero `inf * 0` NaNs).
#[pyfunction]
#[pyo3(signature = (
    queue_ahead_contracts,
    order_contracts,
    horizon_sec,
    uninformed_rate_per_sec,
    cancel_rate_per_sec = 0.5,
    ck_depletion_eta = 0.5,
    vpin = 0.25,
    vpin_warn_threshold = 0.55,
    toxic_arrival_psi = 2.0,
    half_spread_cents = 1.0,
    maker_rebate_cents = 0.25,
    maker_fee_cents = 0.0,
    toxic_jump_cents = 3.5
))]
#[allow(clippy::too_many_arguments)]
fn fast_maker_queue_fill_hazard<'py>(
    py: Python<'py>,
    queue_ahead_contracts: f64,
    order_contracts: f64,
    horizon_sec: f64,
    uninformed_rate_per_sec: f64,
    cancel_rate_per_sec: f64,
    ck_depletion_eta: f64,
    vpin: f64,
    vpin_warn_threshold: f64,
    toxic_arrival_psi: f64,
    half_spread_cents: f64,
    maker_rebate_cents: f64,
    maker_fee_cents: f64,
    toxic_jump_cents: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (
        fill_prob_r,
        q_eff_r,
        mu_q_r,
        sigma_q_r,
        lam_tox_r,
        toxic_share_r,
        net_ev_r,
        total_ev_r,
        should_quote,
    ) = eval_maker_queue_hazard_core(
        queue_ahead_contracts,
        order_contracts,
        horizon_sec,
        uninformed_rate_per_sec,
        cancel_rate_per_sec,
        ck_depletion_eta,
        vpin,
        vpin_warn_threshold,
        toxic_arrival_psi,
        half_spread_cents,
        maker_rebate_cents,
        maker_fee_cents,
        toxic_jump_cents,
    )?;

    let out = PyDict::new_bound(py);
    out.set_item("fill_prob", fill_prob_r)?;
    out.set_item("effective_queue_contracts", q_eff_r)?;
    out.set_item("depletion_drift_per_sec", mu_q_r)?;
    out.set_item("depletion_sigma_per_sqrt_sec", sigma_q_r)?;
    out.set_item("toxic_arrival_rate_per_sec", lam_tox_r)?;
    out.set_item("toxic_fill_share", toxic_share_r)?;
    out.set_item("expected_net_ev_cents_per_ct", net_ev_r)?;
    out.set_item("expected_total_ev_usd", total_ev_r)?;
    out.set_item("should_quote", should_quote)?;
    Ok(out)
}

#[pymodule]
fn mfams_fastcore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", "0.9.0")?;
    m.add("FASTCORE_ABI_REV", 902usize)?;
    m.add("BACKEND", "rust_pyo3_native")?;
    m.add_class::<FastDeciCentBook>()?;
    m.add_class::<FastVpinRing>()?;
    m.add_class::<FastBrtiBipowerKernel>()?;
    m.add_function(wrap_pyfunction!(fast_vpin_bvc_eval, m)?)?;
    m.add_function(wrap_pyfunction!(fast_cluster_bootstrap_sharpe, m)?)?;
    m.add_function(wrap_pyfunction!(fast_project_coherent_slate_probs, m)?)?;
    m.add_function(wrap_pyfunction!(fast_student_t_copula_parlay, m)?)?;
    m.add_function(wrap_pyfunction!(fast_kelly_slate_waterfill, m)?)?;
    m.add_function(wrap_pyfunction!(fast_platt_pava_calibrate_and_murphy, m)?)?;
    m.add_function(wrap_pyfunction!(fast_maker_queue_fill_hazard, m)?)?;
    Ok(())
}
