//! Analytic and published references of the RF validation cases.
//!
//! Engineering formulas are written in the `exp(j w t)` convention of the
//! sources they come from; the functions that return impedances return them
//! as `R + j X` with X > 0 inductive (the conjugate of lightsim's `exp(-i w t)`
//! phasors, see [`to_lightsim`]).

use crate::constants::{C0, ETA0, PI, TAU};
use num_complex::Complex64;

/// Euler's constant.
pub const EULER: f64 = std::f64::consts::EULER_GAMMA;

/// An engineering-convention impedance `R + j X` as lightsim reports it
/// (fields `exp(-i w t)`): `R - i X`.
pub fn to_lightsim(z: Complex64) -> Complex64 {
    z.conj()
}

/// Resonance frequencies (Hz) of a rectangular PEC cavity `a x b x d`.
pub fn cavity_frequency(a: f64, b: f64, d: f64, m: usize, n: usize, p: usize) -> f64 {
    0.5 * C0 * ((m as f64 / a).powi(2) + (n as f64 / b).powi(2) + (p as f64 / d).powi(2)).sqrt()
}

/// Conductor Q of the TE101 mode of an air-filled rectangular cavity
/// `a x b x d` (E along the side b) with walls of surface resistance `rs`
/// (Pozar, Microwave Engineering, 4th ed., eq. 6.46).
pub fn cavity_q_te101(a: f64, b: f64, d: f64, rs: f64) -> f64 {
    let k = TAU * cavity_frequency(a, b, d, 1, 0, 1) / C0;
    (k * a * d).powi(3) * b * ETA0 / (2.0 * PI * PI * rs) / (2.0 * a.powi(3) * b + 2.0 * b * d.powi(3) + a.powi(3) * d + a * d.powi(3))
}

/// Characteristic impedance of a coaxial line (ohms).
pub fn coax_z0(a: f64, b: f64, eps_r: f64) -> f64 {
    ETA0 / (TAU * eps_r.sqrt()) * (b / a).ln()
}

/// Hammerstad and Jensen's closed form for a microstrip of width `w` on a
/// substrate of height `h` and permittivity `eps_r`, zero strip thickness:
/// `(Z0, eps_eff)` (E. Hammerstad, O. Jensen, "Accurate models for microstrip
/// computer-aided design", IEEE MTT-S Digest 1980, pp. 407-409; quoted
/// accuracy 0.01 % for Z0 in air and 0.2 % for eps_eff).
pub fn hammerstad_jensen(w: f64, h: f64, eps_r: f64) -> (f64, f64) {
    let u = w / h;
    let a = 1.0 + ((u.powi(4) + (u / 52.0).powi(2)) / (u.powi(4) + 0.432)).ln() / 49.0 + (1.0 + (u / 18.1).powi(3)).ln() / 18.7;
    let b = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0)).powf(0.053);
    let eeff = 0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) * (1.0 + 10.0 / u).powf(-a * b);
    let f = 6.0 + (TAU - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    let z01 = ETA0 / TAU * (f / u + (1.0 + 4.0 / (u * u)).sqrt()).ln();
    (z01 / eeff.sqrt(), eeff)
}

/// Sine and cosine integrals `(Si(x), Ci(x))` for x > 0.
pub fn si_ci(x: f64) -> (f64, f64) {
    if x <= 4.0 {
        // power series
        let mut si = 0.0;
        let mut ci = 0.0;
        let mut term = x; // x^(2k+1)/(2k+1)!
        for k in 0..60 {
            let n = 2 * k + 1;
            si += if k % 2 == 0 { 1.0 } else { -1.0 } * term / n as f64;
            term *= x * x / ((n + 1) as f64 * (n + 2) as f64);
        }
        let mut t = 1.0; // x^(2k)/(2k)!
        for k in 1..60 {
            t *= x * x / ((2 * k - 1) as f64 * (2 * k) as f64);
            ci += if k % 2 == 1 { -1.0 } else { 1.0 } * t / (2 * k) as f64;
        }
        (si, EULER + x.ln() + ci)
    } else {
        // auxiliary functions by numerical integration of
        // f(x) = int_0^inf exp(-x t) / (1 + t^2) dt, g(x) = int_0^inf t exp(-x t) / (1 + t^2) dt
        let n = 4000;
        let tmax = 60.0 / x;
        let h = tmax / n as f64;
        let mut f = 0.0;
        let mut g = 0.0;
        for i in 0..=n {
            let t = i as f64 * h;
            let w = if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
            let e = (-x * t).exp() / (1.0 + t * t);
            f += w * e;
            g += w * t * e;
        }
        f *= h / 3.0;
        g *= h / 3.0;
        let (s, c) = x.sin_cos();
        (PI / 2.0 - f * c - g * s, f * s - g * c)
    }
}

/// Input impedance `R + j X` (engineering convention) of a centre-fed
/// dipole of total length `l` and radius `a` at frequency `f` by the
/// induced-EMF method (sinusoidal current; Balanis, Antenna Theory, 3rd ed.,
/// eqs. 8-60a, 8-60b, referred to the input by `1 / sin^2(k l / 2)`). Valid
/// for thin wires; R is accurate near the half-wave length, X less so.
pub fn dipole_induced_emf(l: f64, a: f64, f: f64) -> Complex64 {
    let k = TAU * f / C0;
    let kl = k * l;
    let (si1, ci1) = si_ci(kl);
    let (si2, ci2) = si_ci(2.0 * kl);
    let (_, ci3) = si_ci(2.0 * k * a * a / l);
    let (s, c) = kl.sin_cos();
    let r = ETA0 / TAU * (EULER + kl.ln() - ci1 + 0.5 * s * (si2 - 2.0 * si1) + 0.5 * c * (EULER + (kl / 2.0).ln() + ci2 - 2.0 * ci1));
    let x = ETA0 / (2.0 * TAU) * (2.0 * si1 + c * (2.0 * si1 - si2) - s * (2.0 * ci1 - ci2 - ci3));
    let s2 = (kl / 2.0).sin().powi(2);
    Complex64::new(r / s2, x / s2)
}

/// Directivity of a centre-fed dipole with a sinusoidal current, total
/// length `l`, at frequency `f` (broadside; 4 / Cin(2 pi) = 1.641 for a half-wave dipole).
pub fn dipole_directivity_sinusoidal(l: f64, f: f64) -> f64 {
    let kh = PI * f / C0 * l;
    let pat = |th: f64| -> f64 {
        let s = th.sin();
        if s.abs() < 1e-12 { 0.0 } else { (((kh * th.cos()).cos() - kh.cos()) / s).powi(2) }
    };
    let n = 20000;
    let mut integ = 0.0;
    for i in 0..n {
        let th = (i as f64 + 0.5) * PI / n as f64;
        integ += pat(th) * th.sin();
    }
    integ *= PI / n as f64;
    2.0 * pat(PI / 2.0) / integ
}

/// Input impedance `R + j X` (engineering convention) of a centre-fed dipole
/// of total length `l`, radius `a`, with a delta-gap source, from Hallen's
/// integral equation with the reduced kernel, pulse basis and point
/// matching on `m` segments per half (a method-of-moments reference,
/// converged when the segments are longer than about the radius).
pub fn dipole_hallen(l: f64, a: f64, f: f64, m: usize) -> Complex64 {
    dipole_hallen_currents(l, a, f, m).0
}

/// As [`dipole_hallen`], with the current (engineering convention, 1 V at the
/// gap) at the segment centres `z_n = n h / m`, n = 0..m-1 (symmetric).
pub fn dipole_hallen_currents(l: f64, a: f64, f: f64, m: usize) -> (Complex64, Vec<(f64, Complex64)>) {
    let k = TAU * f / C0;
    let h = l / 2.0;
    let dz = h / m as f64;
    let j = Complex64::i();
    // z_n = n dz, unknown currents I_0..I_{m-1} on pulses [z_n - dz/2, z_n + dz/2]
    // (symmetric), constant C; match at z_0..z_m
    let g_int = |zm: f64, z1: f64, z2: f64| -> Complex64 {
        // int_{z1}^{z2} exp(-j k R) / (4 pi R) dz', R = sqrt((zm - z')^2 + a^2)
        // = int (exp(-jkR) - 1) / (4 pi R) + (asinh((zm - z1)/a) - asinh((zm - z2)/a)) / (4 pi)
        let ana = (((zm - z1) / a).asinh() - ((zm - z2) / a).asinh()) / (4.0 * PI);
        let ng = 16;
        let (xs, ws) = gauss_legendre(ng);
        let mut s = Complex64::new(0.0, 0.0);
        let half = 0.5 * (z2 - z1);
        let mid = 0.5 * (z1 + z2);
        for q in 0..ng {
            let zp = mid + half * xs[q];
            let r = ((zm - zp).powi(2) + a * a).sqrt();
            let v = if r > 0.0 { ((-j * k * r).exp() - 1.0) / (4.0 * PI * r) } else { -j * k / (4.0 * PI) };
            s += v * ws[q] * half;
        }
        s + ana
    };
    let nu = m + 1;
    let mut mat = vec![Complex64::new(0.0, 0.0); nu * nu];
    let mut rhs = vec![Complex64::new(0.0, 0.0); nu];
    let v0 = 1.0;
    for row in 0..=m {
        let zm = row as f64 * dz;
        for n in 0..m {
            let zn = n as f64 * dz;
            let mut kk = g_int(zm, zn - dz / 2.0, zn + dz / 2.0);
            if n > 0 {
                kk += g_int(zm, -zn - dz / 2.0, -zn + dz / 2.0);
            }
            mat[row * nu + n] = kk;
        }
        // right side: -j/eta (C cos kz + V/2 sin k|z|); move C to the left
        mat[row * nu + m] = j / ETA0 * (k * zm).cos();
        rhs[row] = -j / ETA0 * (v0 / 2.0) * (k * zm).sin();
    }
    let x = solve_complex(&mut mat, &mut rhs, nu);
    (Complex64::new(v0, 0.0) / x[0], (0..m).map(|n| (n as f64 * dz, x[n])).collect())
}

/// Directivity and normalised pattern `U(theta) / U(90 deg)` of a z-directed
/// wire with the symmetric current samples of [`dipole_hallen_currents`]
/// (pulses of width `dz`), at wavenumber `k`: `(D, pattern(thetas))`.
pub fn wire_pattern(cur: &[(f64, Complex64)], dz: f64, k: f64, thetas: &[f64]) -> (f64, Vec<f64>) {
    let j = Complex64::i();
    let u = |th: f64| -> f64 {
        let (st, ct) = th.sin_cos();
        let mut s = Complex64::new(0.0, 0.0);
        for &(z, i) in cur {
            let w = if z == 0.0 { 1.0 } else { 2.0 };
            // symmetric pair: e^{jkz cos} + e^{-jkz cos} = 2 cos(k z cos)
            s += i * dz * if w == 1.0 { Complex64::new(1.0, 0.0) } else { 2.0 * Complex64::new((k * z * ct).cos(), 0.0) };
        }
        let _ = j;
        (st * s).norm_sqr()
    };
    let n = 4000;
    let mut integ = 0.0;
    for q in 0..n {
        let th = (q as f64 + 0.5) * PI / n as f64;
        integ += u(th) * th.sin();
    }
    integ *= PI / n as f64;
    let u90 = u(PI / 2.0);
    (2.0 * u90 / integ, thetas.iter().map(|&t| u(t) / u90).collect())
}

fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut xs = vec![0.0; n];
    let mut ws = vec![0.0; n];
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for kk in 2..=n {
                let p2 = ((2 * kk - 1) as f64 * x * p1 - (kk - 1) as f64 * p0) / kk as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                let dp2 = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                ws[i] = 2.0 / ((1.0 - x * x) * dp2 * dp2);
                break;
            }
        }
        xs[i] = x;
    }
    (xs, ws)
}

fn solve_complex(a: &mut [Complex64], b: &mut [Complex64], n: usize) -> Vec<Complex64> {
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].norm().partial_cmp(&a[j * n + c].norm()).unwrap()).unwrap();
        if p != c {
            for q in 0..n {
                a.swap(c * n + q, p * n + q);
            }
            b.swap(c, p);
        }
        let d = a[c * n + c];
        for r in c + 1..n {
            let f = a[r * n + c] / d;
            for q in c..n {
                let v = a[c * n + q];
                a[r * n + q] -= f * v;
            }
            let bv = b[c];
            b[r] -= f * bv;
        }
    }
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for q in r + 1..n {
            s -= a[r * n + q] * x[q];
        }
        x[r] = s / a[r * n + r];
    }
    x
}

/// Riccati-Bessel functions `psi_n(x) = x j_n(x)` and `xi_n(x) = x h_n^(1)(x)`
/// and their derivatives, n = 1..=nmax.
fn riccati(x: f64, nmax: usize) -> (Vec<f64>, Vec<f64>, Vec<Complex64>, Vec<Complex64>) {
    // psi by downward recurrence (Miller), chi = -x y_n by upward recurrence
    let start = nmax + 20 + (x as usize) * 2;
    let mut jn = vec![0.0; start + 2];
    jn[start + 1] = 0.0;
    jn[start] = 1e-300;
    for n in (1..=start).rev() {
        jn[n - 1] = (2 * n + 1) as f64 / x * jn[n] - jn[n + 1];
    }
    let scale = (x.sin() / x) / jn[0];
    let j: Vec<f64> = jn.iter().map(|v| v * scale).collect();
    let mut y = vec![0.0; nmax + 2];
    y[0] = -x.cos() / x;
    y[1] = -x.cos() / (x * x) - x.sin() / x;
    for n in 1..=nmax {
        y[n + 1] = (2 * n + 1) as f64 / x * y[n] - y[n - 1];
    }
    let mut psi = vec![0.0; nmax + 1];
    let mut dpsi = vec![0.0; nmax + 1];
    let mut xi = vec![Complex64::new(0.0, 0.0); nmax + 1];
    let mut dxi = vec![Complex64::new(0.0, 0.0); nmax + 1];
    for n in 1..=nmax {
        psi[n] = x * j[n];
        dpsi[n] = x * j[n - 1] - n as f64 * j[n];
        let h = Complex64::new(j[n], y[n]);
        let hm = Complex64::new(j[n - 1], y[n - 1]);
        xi[n] = x * h;
        dxi[n] = x * hm - n as f64 * h;
    }
    (psi, dpsi, xi, dxi)
}

/// Mie series of a perfectly conducting sphere of size parameter
/// `x = k a`: `(Q_sca, Q_back)` with `Q_sca = sigma_sca / (pi a^2)` and
/// `Q_back = sigma_back / (pi a^2)` (radar cross section in the
/// backscattering direction) (Bohren and Huffman, Absorption and Scattering
/// of Light by Small Particles, sec. 4.4 and 4.8, with the coefficients of a
/// perfect conductor `a_n = psi_n' / xi_n'`, `b_n = psi_n / xi_n`).
pub fn mie_pec(x: f64) -> (f64, f64) {
    let nmax = (x + 4.05 * x.powf(1.0 / 3.0) + 2.0).ceil() as usize + 4;
    let (psi, dpsi, xi, dxi) = riccati(x, nmax);
    let mut qs = 0.0;
    let mut back = Complex64::new(0.0, 0.0);
    for n in 1..=nmax {
        let an = dpsi[n] / dxi[n];
        let bn = psi[n] / xi[n];
        let f = (2 * n + 1) as f64;
        qs += f * (an.norm_sqr() + bn.norm_sqr());
        back += f * if n % 2 == 0 { 1.0 } else { -1.0 } * (an - bn);
    }
    (2.0 / (x * x) * qs, back.norm_sqr() / (x * x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_against_known_values() {
        // half-wave thin dipole: 73.1 + j 42.5 ohm (induced EMF)
        let z = dipole_induced_emf(0.5, 1e-6, C0);
        assert!((z.re - 73.13).abs() < 0.2 && (z.im - 42.5).abs() < 0.3, "{z}");
        let d = dipole_directivity_sinusoidal(0.5, C0);
        assert!((d - 1.6409).abs() < 1e-3, "{d}");
        // Si, Ci
        let (s, c) = si_ci(1.0);
        assert!((s - 0.946_083_070_367_183).abs() < 1e-9 && (c - 0.337_403_922_900_968).abs() < 1e-9);
        let (s, c) = si_ci(10.0);
        assert!((s - 1.658_347_594_218_874).abs() < 1e-7 && (c + 0.045_456_433_004_455).abs() < 1e-7, "{s} {c}");
        // PEC sphere: Rayleigh limit Q_back = 9 x^4 (sigma_b = 9 pi a^2 x^4 / pi a^2... ) and large-sphere limit 1
        let x = 0.05;
        let (qs, qb) = mie_pec(x);
        assert!((qs / (10.0 / 3.0 * x.powi(4)) - 1.0).abs() < 0.01, "{qs}");
        assert!((qb / (9.0 * x.powi(4)) - 1.0).abs() < 0.01, "{qb}");
        let (_, qb) = mie_pec(60.0);
        assert!((qb - 1.0).abs() < 0.1, "{qb}");
        // microstrip, eps_r = 2.2, w/h = 3: Z0 ~ 50 ohm-ish, eps_eff between 1.6 and 2.2
        let (z0, ee) = hammerstad_jensen(3.0, 1.0, 2.2);
        assert!(z0 > 45.0 && z0 < 55.0 && ee > 1.7 && ee < 2.0, "{z0} {ee}");
        // coax 50 ohm air line: b/a = 2.3
        assert!((coax_z0(1.0, 2.3, 1.0) - 49.94).abs() < 0.05);
        // Hallen MoM, thin half-wave dipole: close to 73 + j 42
        // (a finite radius raises R above the thin limit: about 80 + j 45 at
        // a = 1e-4 lambda); the solution is converged in the segments
        let z = dipole_hallen(0.5, 1e-4, C0, 100);
        let z2 = dipole_hallen(0.5, 1e-4, C0, 200);
        assert!(z.re > 75.0 && z.re < 88.0 && z.im > 35.0 && z.im < 50.0, "{z}");
        assert!((z - z2).norm() / z2.norm() < 0.01, "{z} {z2}");
    }
}
