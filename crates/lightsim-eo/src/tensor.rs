//! Small dense 3x3 linear algebra: products, inverses, symmetric
//! eigen-decomposition (Jacobi) and rotations between the crystal frame and
//! the simulation frame.
//!
//! Convention: a rotation `R` maps crystal-frame components to
//! simulation-frame components, `v_sim = R v_cr`; the rows of `R` are the
//! simulation axes written in crystal coordinates. Second-rank tensors
//! transform as `T_sim = R T_cr R^T`, third-rank tensors as
//! `r_sim[i][j][k] = R_ia R_jb R_kc r_cr[a][b][c]`.

use anyhow::{Result, bail};

pub type Mat3 = [[f64; 3]; 3];

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn diag(d: [f64; 3]) -> Mat3 {
    [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
}

pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

pub fn transpose(a: &Mat3) -> Mat3 {
    let mut t = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = a[j][i];
        }
    }
    t
}

pub fn add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = *a;
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] += b[i][j];
        }
    }
    c
}

pub fn sub(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = *a;
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] -= b[i][j];
        }
    }
    c
}

pub fn scale(a: &Mat3, s: f64) -> Mat3 {
    let mut c = *a;
    for r in c.iter_mut() {
        for v in r.iter_mut() {
            *v *= s;
        }
    }
    c
}

pub fn matvec(a: &Mat3, v: &[f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

pub fn det(a: &Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Inverse by the adjugate (the tensors here are well conditioned).
pub fn inv(a: &Mat3) -> Mat3 {
    let d = det(a);
    let mut b = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (i1, i2) = ((j + 1) % 3, (j + 2) % 3);
            let (j1, j2) = ((i + 1) % 3, (i + 2) % 3);
            b[i][j] = (a[i1][j1] * a[i2][j2] - a[i1][j2] * a[i2][j1]) / d;
        }
    }
    b
}

/// `R T R^T`.
pub fn rotate2(r: &Mat3, t: &Mat3) -> Mat3 {
    mul(&mul(r, t), &transpose(r))
}

/// Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix
/// by cyclic Jacobi rotations (exact to rounding for 3x3).
pub fn sym_eig(a: &Mat3) -> ([f64; 3], Mat3) {
    let mut m = *a;
    let mut v = IDENTITY;
    for _ in 0..64 {
        let off = m[0][1].powi(2) + m[0][2].powi(2) + m[1][2].powi(2);
        let scale = m[0][0].powi(2) + m[1][1].powi(2) + m[2][2].powi(2);
        if off <= 1e-34 * scale.max(1e-300) {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if m[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            // m <- J^T m J with J the (p, q) rotation
            for k in 0..3 {
                let (mkp, mkq) = (m[k][p], m[k][q]);
                m[k][p] = c * mkp - s * mkq;
                m[k][q] = s * mkp + c * mkq;
            }
            for k in 0..3 {
                let (mpk, mqk) = (m[p][k], m[q][k]);
                m[p][k] = c * mpk - s * mqk;
                m[q][k] = s * mpk + c * mqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| m[a][a].partial_cmp(&m[b][b]).unwrap());
    let vals = [m[idx[0]][idx[0]], m[idx[1]][idx[1]], m[idx[2]][idx[2]]];
    let mut vecs = [[0.0; 3]; 3];
    for (c, &i) in idx.iter().enumerate() {
        for k in 0..3 {
            vecs[k][c] = v[k][i];
        }
    }
    (vals, vecs)
}

/// Rotation by `deg` degrees about simulation axis `axis` (0, 1, 2),
/// right-handed (active rotation of vectors).
pub fn axis_rotation(axis: usize, deg: f64) -> Mat3 {
    let (s, c) = deg.to_radians().sin_cos();
    match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn axis_index(c: char) -> Result<usize> {
    Ok(match c {
        'x' | 'X' => 0,
        'y' | 'Y' => 1,
        'z' | 'Z' => 2,
        _ => bail!("axis must be x, y or z, got {c}"),
    })
}

/// Rotation from the crystal axes that lie along the simulation axes, e.g.
/// `["z", "x", "y"]`: crystal z along simulation x, crystal x along
/// simulation y, crystal y along simulation z (propagation). A leading `-`
/// flips an axis (`"-x"`). The result must be a proper rotation.
pub fn from_axes(axes: &[String; 3]) -> Result<Mat3> {
    let mut r = [[0.0; 3]; 3];
    for (row, a) in axes.iter().enumerate() {
        let a = a.trim();
        let (sign, name) = if let Some(rest) = a.strip_prefix('-') { (-1.0, rest) } else { (1.0, a.strip_prefix('+').unwrap_or(a)) };
        let c = name.chars().next().ok_or_else(|| anyhow::anyhow!("empty crystal axis"))?;
        if name.len() != 1 {
            bail!("crystal axis must be x, y, z (optionally signed), got {a}");
        }
        r[row][axis_index(c)?] = sign;
    }
    let d = det(&r);
    if (d - 1.0).abs() > 1e-12 {
        bail!("crystal axes {axes:?} do not form a right-handed frame (det {d})");
    }
    Ok(r)
}

/// Named crystal cuts of thin-film devices (propagation along simulation z,
/// simulation y normal to the film):
/// * `x-cut` (propagation along crystal y): optic axis z in-plane along x;
/// * `x-cut-z-prop`: optic axis along the propagation direction;
/// * `z-cut` (propagation along crystal x): optic axis vertical;
/// * `y-cut` (propagation along crystal x): optic axis in-plane along x.
pub fn cut(name: &str) -> Result<Mat3> {
    let axes: [&str; 3] = match name {
        "x-cut" | "x-cut-y-prop" => ["z", "x", "y"],
        "x-cut-z-prop" => ["-y", "x", "z"],
        "z-cut" | "z-cut-x-prop" => ["y", "z", "x"],
        "z-cut-y-prop" => ["-x", "z", "y"],
        "y-cut" | "y-cut-x-prop" => ["z", "y", "-x"],
        _ => bail!("unknown crystal cut {name:?} (x-cut, x-cut-z-prop, z-cut, z-cut-y-prop, y-cut)"),
    };
    from_axes(&axes.map(String::from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_and_eig() {
        let a = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let b = mul(&a, &inv(&a));
        for i in 0..3 {
            for j in 0..3 {
                assert!((b[i][j] - IDENTITY[i][j]).abs() < 1e-14);
            }
        }
        let (w, v) = sym_eig(&a);
        for c in 0..3 {
            let x = [v[0][c], v[1][c], v[2][c]];
            let y = matvec(&a, &x);
            for k in 0..3 {
                assert!((y[k] - w[c] * x[k]).abs() < 1e-13);
            }
        }
        assert!(w[0] <= w[1] && w[1] <= w[2]);
    }

    #[test]
    fn cuts_are_rotations() {
        for c in ["x-cut", "x-cut-z-prop", "z-cut", "z-cut-y-prop", "y-cut"] {
            let r = cut(c).unwrap();
            assert!((det(&r) - 1.0).abs() < 1e-14, "{c}");
        }
        // x-cut: optic axis (crystal z) along simulation x
        let r = cut("x-cut").unwrap();
        assert_eq!(matvec(&r, &[0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]);
    }
}
