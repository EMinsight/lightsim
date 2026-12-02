//! The linear electro-optic (Pockels) effect with the full third-rank
//! tensor.
//!
//! The impermeability `eta = eps_r^-1` of a crystal in a static (or RF) field
//! changes as `Delta eta_ij = sum_k r_ijk E_k`. `r` is stored in Voigt
//! notation, `r[I][k]` with `I = 1..6 <-> (xx, yy, zz, yz, xz, xy)`, in the
//! crystal frame given by the crystal class (IEEE standard axes), and is
//! rotated to the simulation frame as a full third-rank tensor. The
//! perturbed permittivity is the exact inverse `eps' = (eps^-1 + Delta eta)^-1`
//! with every off-diagonal term kept; to first order in the field
//! `Delta eps = -eps Delta eta eps`.
//!
//! Plane waves in a homogeneous crystal: the indices of the two waves
//! travelling along a unit vector `k` are `n = 1 / sqrt(mu)`, `mu` the
//! eigenvalues of the impermeability projected on the plane normal to `k`
//! (the index ellipsoid: D is transverse and `E = eta D / eps0`). This is
//! exact for any tensor and is the reference of the bulk validation case.

use crate::tensor::{self, Mat3};
use anyhow::{Result, bail};

/// Voigt pairs (i, j) of rows 0..6.
pub const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Voigt row of the pair (i, j).
pub fn voigt(i: usize, j: usize) -> usize {
    match (i.min(j), i.max(j)) {
        (0, 0) => 0,
        (1, 1) => 1,
        (2, 2) => 2,
        (1, 2) => 3,
        (0, 2) => 4,
        _ => 5,
    }
}

/// Pockels tensor `r[I][k]` (m/V), Voigt rows, field components x, y, z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pockels {
    pub r: [[f64; 3]; 6],
}

impl Pockels {
    pub fn zero() -> Pockels {
        Pockels { r: [[0.0; 3]; 6] }
    }

    /// Trigonal 3m (LiNbO3, LiTaO3), mirror plane normal to x:
    /// r13 = r23, r22 = -r12 = -r61, r33, r42 = r51.
    pub fn class_3m(r13: f64, r22: f64, r33: f64, r51: f64) -> Pockels {
        Pockels {
            r: [[0.0, -r22, r13], [0.0, r22, r13], [0.0, 0.0, r33], [0.0, r51, 0.0], [r51, 0.0, 0.0], [-r22, 0.0, 0.0]],
        }
    }

    /// Tetragonal 4mm (BaTiO3 below 120 C, PZT): r13 = r23, r33, r42 = r51.
    pub fn class_4mm(r13: f64, r33: f64, r42: f64) -> Pockels {
        Pockels { r: [[0.0, 0.0, r13], [0.0, 0.0, r13], [0.0, 0.0, r33], [0.0, r42, 0.0], [r42, 0.0, 0.0], [0.0, 0.0, 0.0]] }
    }

    /// Cubic -43m (GaAs, InP): r41 = r52 = r63.
    pub fn class_43m(r41: f64) -> Pockels {
        Pockels { r: [[0.0; 3], [0.0; 3], [0.0; 3], [r41, 0.0, 0.0], [0.0, r41, 0.0], [0.0, 0.0, r41]] }
    }

    /// Full tensor r_ijk (symmetric in i, j).
    pub fn full(&self) -> [[[f64; 3]; 3]; 3] {
        let mut t = [[[0.0; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] = self.r[voigt(i, j)];
            }
        }
        t
    }

    /// The tensor in a rotated frame: `r'_ijk = R_ia R_jb R_kc r_abc`.
    pub fn rotated(&self, rot: &Mat3) -> Pockels {
        let t = self.full();
        let mut out = Pockels::zero();
        for (row, &(i, j)) in VOIGT.iter().enumerate() {
            for k in 0..3 {
                let mut s = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            s += rot[i][a] * rot[j][b] * rot[k][c] * t[a][b][c];
                        }
                    }
                }
                out.r[row][k] = s;
            }
        }
        out
    }

    /// `Delta eta_ij = sum_k r_ijk E_k` (symmetric 3x3).
    pub fn delta_eta(&self, e: &[f64; 3]) -> Mat3 {
        let mut d = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let r = &self.r[voigt(i, j)];
                d[i][j] = r[0] * e[0] + r[1] * e[1] + r[2] * e[2];
            }
        }
        d
    }

    /// Exact perturbed permittivity `(eps^-1 + Delta eta)^-1`.
    pub fn perturbed_eps(&self, eps: &Mat3, e: &[f64; 3]) -> Mat3 {
        tensor::inv(&tensor::add(&tensor::inv(eps), &self.delta_eta(e)))
    }

    /// First-order permittivity change `-eps Delta eta eps` (linear in E).
    pub fn delta_eps_linear(&self, eps: &Mat3, e: &[f64; 3]) -> Mat3 {
        tensor::scale(&tensor::mul(&tensor::mul(eps, &self.delta_eta(e)), eps), -1.0)
    }

    /// The same keeping only the diagonal of the index ellipsoid in the
    /// simulation frame (what the earlier diagonal-only code computed):
    /// `Delta eps_ii = -eps_ii^2 Delta eta_ii`, off-diagonal terms dropped.
    pub fn delta_eps_diagonal_only(&self, eps: &Mat3, e: &[f64; 3]) -> Mat3 {
        let d = self.delta_eta(e);
        tensor::diag([-eps[0][0] * eps[0][0] * d[0][0], -eps[1][1] * eps[1][1] * d[1][1], -eps[2][2] * eps[2][2] * d[2][2]])
    }
}

/// Indices (ascending) and D-polarisations of the two plane waves along the
/// unit vector `k` in a crystal of permittivity `eps` (exact index ellipsoid).
pub fn plane_wave_indices(eps: &Mat3, k: &[f64; 3]) -> ([f64; 2], [[f64; 3]; 2]) {
    let eta = tensor::inv(eps);
    // orthonormal basis (u, v) of the plane normal to k
    let kn = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
    let kk = [k[0] / kn, k[1] / kn, k[2] / kn];
    let trial = if kk[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let dot = trial[0] * kk[0] + trial[1] * kk[1] + trial[2] * kk[2];
    let mut u = [trial[0] - dot * kk[0], trial[1] - dot * kk[1], trial[2] - dot * kk[2]];
    let un = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    u = [u[0] / un, u[1] / un, u[2] / un];
    let v = [kk[1] * u[2] - kk[2] * u[1], kk[2] * u[0] - kk[0] * u[2], kk[0] * u[1] - kk[1] * u[0]];
    let q = |a: &[f64; 3], b: &[f64; 3]| {
        let eb = tensor::matvec(&eta, b);
        a[0] * eb[0] + a[1] * eb[1] + a[2] * eb[2]
    };
    let (a, b, c) = (q(&u, &u), q(&v, &v), q(&u, &v));
    let tr = 0.5 * (a + b);
    let dd = (0.25 * (a - b) * (a - b) + c * c).sqrt();
    let (mu_hi, mu_lo) = (tr + dd, tr - dd);
    // eigenvector of [[a, c], [c, b]] for mu_hi
    let th = 0.5 * (2.0 * c).atan2(a - b);
    let (s, co) = th.sin_cos();
    let d_hi = [co * u[0] + s * v[0], co * u[1] + s * v[1], co * u[2] + s * v[2]];
    let d_lo = [-s * u[0] + co * v[0], -s * u[1] + co * v[1], -s * u[2] + co * v[2]];
    // larger impermeability -> smaller index
    ([1.0 / mu_hi.sqrt(), 1.0 / mu_lo.sqrt()], [d_hi, d_lo])
}

/// A Pockels crystal: optical indices, static permittivity, coefficients
/// in the crystal frame.
#[derive(Clone, Debug)]
pub struct Crystal {
    pub name: String,
    pub pockels: Pockels,
    /// Relative static (RF, clamped) permittivity, crystal frame (diagonal).
    pub eps_static: [f64; 3],
    /// Ordinary and extraordinary indices at `wavelength` (uniaxial along z).
    pub n_o: f64,
    pub n_e: f64,
    pub reference: String,
}

impl Crystal {
    /// Optical permittivity, crystal frame.
    pub fn eps_optical(&self) -> Mat3 {
        tensor::diag([self.n_o * self.n_o, self.n_o * self.n_o, self.n_e * self.n_e])
    }
}

/// Congruent LiNbO3, Zelmon, Small & Jundt, J. Opt. Soc. Am. B 14, 3319
/// (1997), 21 C, 0.4-5 um: n^2 = 1 + sum B_i lam^2 / (lam^2 - C_i), lam in um.
pub fn linbo3_index(wavelength: f64) -> (f64, f64) {
    let l2 = (wavelength * 1e6).powi(2);
    let s = |t: [(f64, f64); 3]| (1.0 + t.iter().map(|(b, c)| b * l2 / (l2 - c)).sum::<f64>()).sqrt();
    (s([(2.6734, 0.01764), (1.2290, 0.05914), (12.614, 474.60)]), s([(2.9804, 0.02047), (0.5981, 0.0666), (8.9543, 416.08)]))
}

/// Room-temperature indices of LiTaO3 measured by W. L. Bond, J. Appl.
/// Phys. 36, 1674 (1965), 0.45-4.0 um: (wavelength um, n_o, n_e).
const LITAO3_BOND: [(f64, f64, f64); 22] = [
    (0.45, 2.2420, 2.2468),
    (0.50, 2.2160, 2.2205),
    (0.60, 2.1834, 2.1878),
    (0.70, 2.1652, 2.1696),
    (0.80, 2.1538, 2.1578),
    (0.90, 2.1454, 2.1493),
    (1.00, 2.1391, 2.1432),
    (1.20, 2.1305, 2.1341),
    (1.40, 2.1236, 2.1273),
    (1.60, 2.1174, 2.1213),
    (1.80, 2.1120, 2.1170),
    (2.00, 2.1066, 2.1115),
    (2.20, 2.1009, 2.1053),
    (2.40, 2.0951, 2.0993),
    (2.60, 2.0891, 2.0936),
    (2.80, 2.0825, 2.0871),
    (3.00, 2.0755, 2.0799),
    (3.20, 2.0680, 2.0727),
    (3.40, 2.0601, 2.0649),
    (3.60, 2.0513, 2.0561),
    (3.80, 2.0424, 2.0473),
    (4.00, 2.0335, 2.0377),
];

/// LiTaO3 (n_o, n_e) at `wavelength` (m): cubic interpolation (the four
/// nearest points) of Bond's measured table, 0.45-4.0 um.
pub fn litao3_index(wavelength: f64) -> Result<(f64, f64)> {
    let l = wavelength * 1e6;
    let t = &LITAO3_BOND;
    if !(t[0].0 - 1e-9..=t[t.len() - 1].0 + 1e-9).contains(&l) {
        bail!("LiTaO3 dispersion (Bond 1965) covers 0.45-4.0 um, not {l} um: give its indices");
    }
    let l = l.clamp(t[0].0, t[t.len() - 1].0);
    let i = t.partition_point(|p| p.0 <= l).clamp(2, t.len() - 2) - 2;
    let pts = &t[i..i + 4];
    let lag = |f: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
        (0..4)
            .map(|a| {
                let w: f64 = (0..4).filter(|&b| b != a).map(|b| (l - pts[b].0) / (pts[a].0 - pts[b].0)).product();
                w * f(&pts[a])
            })
            .sum()
    };
    Ok((lag(&|p| p.1), lag(&|p| p.2)))
}

/// Library crystals at a wavelength (m). `index`: optional (n_o, n_e) that
/// replaces the library dispersion (required where the library has none).
pub fn crystal(name: &str, wavelength: f64, index: Option<(f64, f64)>) -> Result<Crystal> {
    let key = name.to_ascii_lowercase().replace(['_', '-', ' '], "");
    let c = match key.as_str() {
        "linbo3" | "ln" | "lithiumniobate" => {
            let (n_o, n_e) = index.unwrap_or_else(|| linbo3_index(wavelength));
            Crystal {
                name: "LiNbO3".into(),
                // clamped (high-frequency) coefficients, Zhu et al., Adv. Opt. Photon. 13, 242 (2021), Table 1
                pockels: Pockels::class_3m(9.6e-12, 6.8e-12, 30.9e-12, 32.6e-12),
                eps_static: [44.0, 44.0, 27.9],
                n_o,
                n_e,
                reference: "Pockels coefficients and static permittivity: Zhu et al., Adv. Opt. Photon. 13, 242 (2021), Table 1 (clamped); \
                            indices: Zelmon, Small & Jundt, J. Opt. Soc. Am. B 14, 3319 (1997)"
                    .into(),
            }
        }
        "litao3" | "lt" | "lithiumtantalate" => {
            let (n_o, n_e) = match index {
                Some(v) => v,
                None => litao3_index(wavelength)?,
            };
            Crystal {
                name: "LiTaO3".into(),
                // unclamped r13, r33 at 1558 nm: Casson et al., J. Opt. Soc. Am. B 21, 1948 (2004);
                // r22 and r51 are not given there and are set to zero
                pockels: Pockels::class_3m(6.84e-12, 0.0, 27.1e-12, 0.0),
                eps_static: [41.1, 41.1, 43.0],
                n_o,
                n_e,
                reference: "r13 = 6.84 pm/V, r33 = 27.1 pm/V at 1558 nm (unclamped): Casson et al., J. Opt. Soc. Am. B 21, 1948 (2004); \
                            r22 and r51 not included (zero); static permittivity 41.1 normal to the optic axis (11.4 GHz, 295 K): \
                            Jacob et al., IEEE Trans. Microw. Theory Tech. 52, 536 (2004); 43 along it: C. Wang et al., Nature 629, 784 (2024); \
                            indices: Bond, J. Appl. Phys. 36, 1674 (1965), 0.45-4.0 um, interpolated"
                    .into(),
            }
        }
        _ => bail!("no electro-optic data for {name:?} (LiNbO3, LiTaO3; or give the tensor explicitly)"),
    };
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn litao3_dispersion() {
        // the table's own points, and a smooth value between them
        for &(l, o, e) in &LITAO3_BOND {
            let (no, ne) = litao3_index(l * 1e-6).unwrap();
            assert!((no - o).abs() < 1e-12 && (ne - e).abs() < 1e-12, "{l}");
        }
        let (no, ne) = litao3_index(1.55e-6).unwrap();
        assert!((no - 2.1189).abs() < 1e-4 && (ne - 2.1227).abs() < 1e-4, "{no} {ne}");
        assert!(litao3_index(5e-6).is_err());
        let c = crystal("LiTaO3", 1.55e-6, None).unwrap();
        assert!((c.n_e - ne).abs() < 1e-15 && c.eps_static == [41.1, 41.1, 43.0]);
        assert_eq!(crystal("LiTaO3", 1.55e-6, Some((2.1, 2.2))).unwrap().n_e, 2.2);
    }

    #[test]
    fn rotation_round_trip_and_voigt_symmetry() {
        let p = Pockels::class_3m(9.6e-12, 6.8e-12, 30.9e-12, 32.6e-12);
        let r = tensor::mul(&tensor::axis_rotation(0, 23.0), &tensor::axis_rotation(2, -41.0));
        let q = p.rotated(&r).rotated(&tensor::transpose(&r));
        for i in 0..6 {
            for k in 0..3 {
                assert!((q.r[i][k] - p.r[i][k]).abs() < 1e-24);
            }
        }
        // Delta eta transforms as a second-rank tensor
        let e = [1.0e6, -2.0e6, 0.5e6];
        let er = tensor::matvec(&r, &e);
        let a = p.rotated(&r).delta_eta(&er);
        let b = tensor::rotate2(&r, &p.delta_eta(&e));
        for i in 0..3 {
            for j in 0..3 {
                assert!((a[i][j] - b[i][j]).abs() < 1e-18);
            }
        }
    }

    #[test]
    fn uniaxial_plane_waves() {
        let (n_o, n_e) = (2.21, 2.14);
        let eps = tensor::diag([n_o * n_o, n_o * n_o, n_e * n_e]);
        let (n, _) = plane_wave_indices(&eps, &[1.0, 0.0, 0.0]);
        assert!((n[0] - n_e).abs() < 1e-14 && (n[1] - n_o).abs() < 1e-14);
        // 30 deg from the optic axis: 1/n^2 = cos^2/n_o^2 + sin^2/n_e^2
        let t = 30f64.to_radians();
        let (n, _) = plane_wave_indices(&eps, &[t.sin(), 0.0, t.cos()]);
        let ne_t = 1.0 / (t.cos().powi(2) / (n_o * n_o) + t.sin().powi(2) / (n_e * n_e)).sqrt();
        assert!((n[0] - ne_t).abs() < 1e-13 && (n[1] - n_o).abs() < 1e-13, "{n:?} {ne_t}");
    }

    #[test]
    fn linbo3_dispersion() {
        let (o, e) = linbo3_index(1.55e-6);
        assert!((o - 2.2111).abs() < 2e-3 && (e - 2.1376).abs() < 2e-3, "{o} {e}");
    }
}
