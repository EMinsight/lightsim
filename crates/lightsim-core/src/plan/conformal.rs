//! Conformal phase of the plan compiler: perfect conductors whose surface
//! cuts the grid cells (media with `conductor.conformal`, see
//! [`crate::rf::Conductor`] and [`ConformalPlan`]).
//!
//! # Scheme
//!
//! Dey and Mittra's update of Faraday's law on the metal-free part of each
//! cut face (S. Dey and R. Mittra, IEEE Microwave Guided Wave Lett. 7, 273
//! (1997)):
//!
//! ```text
//! H_f^{n+1/2} = H_f^{n-1/2} - (dt / (mu A_f)) sum_{e in f} (+-) l_e E_e^n
//! ```
//!
//! `l_e` is the length of edge `e` outside the metal, `A_f` the area of face
//! `f` outside it (the surface inside a face taken as straight chords between
//! the points where it crosses the face's edges). Edges entirely inside the
//! metal are held at zero; every other E sample keeps the regular update.
//! The scheme conserves a discrete energy (weights `eps l_e A*_e` for E and
//! `mu A_f l*_f` for H), but a face with a small free area has a large local
//! frequency, so taken as it is it needs a smaller time step.
//!
//! # Stability rule
//!
//! Benkler, Chavannes and Kuster (IEEE Trans. Antennas Propag. 54, 1843
//! (2006)) read the cut face as a regular Yee face with an effective
//! permittivity `eps h / l` on its edges and permeability `mu A_f / A`,
//! whose local Courant step is `dt_A sqrt((A_f / A) / max_e (l_e / h_e))`,
//! `dt_A` the Courant step of the uncut face (`1 / (c sqrt(1/h_b^2 +
//! 1/h_c^2))`, its two sides). For a given step `dt` a face is stable when
//!
//! ```text
//! A_f / A >= (dt / dt_A)^2 max_{e in f} (l_e / h_e)
//! ```
//!
//! and a face below that bound gets its area raised to it. lightsim keeps the
//! grid's own step (the Courant step of the smallest cell times the
//! simulation's Courant factor, 0.99 by default), so the conformal update
//! costs no time steps; what it gives up is geometric precision in the faces
//! whose free area is raised (on a uniform cubic grid at Courant factor q the
//! bound is `(2/3) q^2 max(l / h)`, 0.65 at q = 0.99). A lower Courant factor
//! buys precision at the cost of proportionally more steps (q = 0.5: 0.17).
//! `dt_A` is taken in vacuum (a dielectric around the metal would allow a
//! little more).
//!
//! # Surface impedance (metal with a conductivity)
//!
//! The free part of a cut face is bounded by the metal along a chord (from
//! where its boundary enters the metal to where it leaves it); there the
//! tangential E is `Z_s J_s` instead of zero. The chord's term enters the
//! face's update with the weight `W = L_c / sin(theta)` ([`chord_weight`];
//! see [`ConformalImpedance`] for the scheme): `sin(theta)` is measured on
//! the geometry, from how far the surface's crossing of the line through
//! the chord's middle (along its in-plane normal) moves when the line is
//! shifted by a quarter cell along the face normal. Edges in the metal or
//! on its surface are held as for a perfect conductor.

use super::materials::Materials;
use super::*;
use crate::geometry::Shape;

/// A face of H component `a` at global cell `g` cut by conformal metal: free
/// lengths of its edges in the order of [`ConformalPlan`] and its effective
/// free area.
pub(super) struct CutFace {
    pub a: usize,
    pub g: [usize; 3],
    pub l: [f64; 4],
    pub area: f64,
    /// Surface impedance (conformal metal with a conductivity, see
    /// [`ConformalImpedance`]): the weight `W = sum L_c / sin(theta)` of the
    /// face's chords along such metal (m; 0: none), the metal's medium, and
    /// whether a chord's `sin(theta)` was floored.
    pub zw: f64,
    pub zm: usize,
    pub zfloor: bool,
}

/// Geometry of the conformal metal in one slab.
#[derive(Default)]
pub(super) struct ConfGeom {
    pub faces: Vec<CutFace>,
    pub raised: usize,
    pub min_fraction: [f64; 2],
}

/// Sub-intervals sampled along a segment to find where the metal surface
/// crosses it (features thinner than an eighth of a cell can be missed).
const NS: usize = 8;

/// Where the metal crosses the segment `p0 -> p1`: whether `p0` is metal and
/// the crossing fractions in increasing order (bisection to 2^-40 of a
/// sub-interval).
fn crossings(metal: &dyn Fn([f64; 3]) -> bool, p0: [f64; 3], p1: [f64; 3]) -> (bool, Vec<f64>) {
    let at = |t: f64| -> [f64; 3] { [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])] };
    let mut st = [false; NS + 1];
    for (q, s) in st.iter_mut().enumerate() {
        *s = metal(at(q as f64 / NS as f64));
    }
    let mut cuts = vec![];
    for q in 0..NS {
        if st[q] == st[q + 1] {
            continue;
        }
        let (mut lo, mut hi) = (q as f64 / NS as f64, (q + 1) as f64 / NS as f64);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if metal(at(mid)) == st[q] {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        cuts.push(0.5 * (lo + hi));
    }
    (st[0], cuts)
}

/// Free fraction of a segment from its crossings, snapped to 0 and 1 within
/// 1e-6, and a point fraction inside its longest free piece.
fn free_fraction(start_metal: bool, cuts: &[f64]) -> (f64, f64) {
    let mut pts = vec![0.0];
    pts.extend_from_slice(cuts);
    pts.push(1.0);
    let (mut free, mut best, mut tmid) = (0.0, -1.0, 0.5);
    let mut m = start_metal;
    for w in pts.windows(2) {
        if !m {
            let len = w[1] - w[0];
            free += len;
            if len > best {
                best = len;
                tmid = 0.5 * (w[0] + w[1]);
            }
        }
        m = !m;
    }
    let f = if free < 1e-6 { 0.0 } else if free > 1.0 - 1e-6 { 1.0 } else { free };
    (f, tmid)
}

/// The surface-impedance weight of a cut face of component `a` (see
/// [`ConformalImpedance`]): `W = sum L_c / max(sin(theta), CONF_Z_SIN_MIN)`
/// over the chords of its free polygon that lie along conformal metal with
/// a conductivity, the medium of that metal (the chord with the largest
/// weight decides), and whether a `sin(theta)` was floored. `events` are
/// the crossings of the face boundary in walking order (`true`: the walk
/// enters the metal); a chord runs from an entry to the next exit, with the
/// free side on its left about `+a`. `sin(theta)` is measured on the
/// geometry: where the surface crosses the line through the chord's middle
/// along its in-plane normal, at offsets `+-delta` along `a` (central
/// difference of the crossing's shift; one-sided against the middle's own
/// crossing when one side has none).
fn chord_weight(metal_of: &dyn Fn([f64; 3]) -> Option<usize>, lossy: &dyn Fn(usize) -> bool, a: usize, events: &[(bool, [f64; 3])], dual_a: f64, side: f64) -> (f64, usize, bool) {
    let n = events.len();
    let (mut w, mut best, mut zm, mut floored) = (0.0, 0.0, usize::MAX, false);
    if n < 2 {
        return (w, zm, floored);
    }
    let metal = |p: [f64; 3]| metal_of(p).is_some();
    let mut ea = [0.0; 3];
    ea[a] = 1.0;
    for i in 0..n {
        let (enter, p0) = events[i];
        let (next_enter, p1) = events[(i + 1) % n];
        if !enter || next_enter {
            continue;
        }
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let lc = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if lc <= 1e-9 * side {
            continue;
        }
        let t = [d[0] / lc, d[1] / lc, d[2] / lc];
        // in-plane normal towards the free side: a x t
        let nu = [ea[1] * t[2] - ea[2] * t[1], ea[2] * t[0] - ea[0] * t[2], ea[0] * t[1] - ea[1] * t[0]];
        let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
        // the metal of the chord: just inside it, on the metal side
        let eps = 1e-3 * side;
        let pin = [mid[0] - eps * nu[0], mid[1] - eps * nu[1], mid[2] - eps * nu[2]];
        let Some(mi) = metal_of(pin).or_else(|| metal_of(p0)).or_else(|| metal_of(p1)) else { continue };
        if !lossy(mi) {
            continue;
        }
        let delta = 0.25 * dual_a;
        let reach = 2.0 * side.max(dual_a);
        let cross = |off: f64| -> Option<f64> {
            let base = [mid[0] + off * ea[0], mid[1] + off * ea[1], mid[2] + off * ea[2]];
            surface_along(&metal, base, nu, reach)
        };
        let (sp, s0, sm) = (cross(delta), cross(0.0), cross(-delta));
        let slope = match (sp, sm, s0) {
            (Some(p), Some(m), _) => Some((p - m) / (2.0 * delta)),
            (Some(p), None, Some(z)) => Some((p - z) / delta),
            (None, Some(m), Some(z)) => Some((z - m) / delta),
            _ => None,
        };
        // (LIGHTSIM_RF_BREAK=conformal_sin: the chord's own length, no
        // 1 / sin(theta): each face then counts only the part sin(theta)
        // of the current crossing it, 85 % of a circle's loss)
        let sin_t = if crate::rf::broken("conformal_sin") { 1.0 } else { slope.map(|q| 1.0 / (1.0 + q * q).sqrt()).unwrap_or(1.0) };
        let st = if sin_t < CONF_Z_SIN_MIN {
            floored = true;
            CONF_Z_SIN_MIN
        } else {
            sin_t
        };
        let wc = lc / st;
        w += wc;
        if wc > best {
            best = wc;
            zm = mi;
        }
    }
    (w, zm, floored)
}

/// Where the metal surface crosses the line `base + s nu` nearest to
/// `s = 0` within `|s| <= reach` (steps of reach / 16, then bisection).
fn surface_along(metal: &dyn Fn([f64; 3]) -> bool, base: [f64; 3], nu: [f64; 3], reach: f64) -> Option<f64> {
    let at = |s: f64| metal([base[0] + s * nu[0], base[1] + s * nu[1], base[2] + s * nu[2]]);
    let s0 = at(0.0);
    let step = reach / 16.0;
    for k in 1..=16 {
        let mut found: Option<f64> = None;
        for dir in [1.0, -1.0] {
            let (lo, hi) = (dir * (k - 1) as f64 * step, dir * k as f64 * step);
            if at(hi) == s0 {
                continue;
            }
            // bisection on [lo, hi] (state s0 at lo)
            let (mut u, mut v) = (lo, hi);
            for _ in 0..40 {
                let m = 0.5 * (u + v);
                if at(m) == s0 {
                    u = m;
                } else {
                    v = m;
                }
            }
            let x = 0.5 * (u + v);
            if found.map(|f: f64| x.abs() < f.abs()).unwrap_or(true) {
                found = Some(x);
            }
        }
        if found.is_some() {
            return found;
        }
    }
    None
}

/// The conformal geometry of this slab: hold the edges inside conformal
/// metal, give the free edges the rasteriser held back their medium, and
/// list the cut faces with their free lengths and effective areas.
pub(super) fn geometry(s: &Setup, m: &mut Materials, tol: f64) -> Result<Option<ConfGeom>> {
    let media = &s.media;
    let is_conf = |mi: usize| media[mi].conductor.as_ref().map(|c| c.conformal).unwrap_or(false);
    let conf_bodies: Vec<&Shape> = s.structures.iter().filter(|st| is_conf(st.medium)).map(|st| st.shape).collect();
    if conf_bodies.is_empty() {
        return Ok(None);
    }
    let lossy = |mi: usize| media[mi].conductor.as_ref().map(|c| c.conformal && c.conductivity > 0.0).unwrap_or(false);
    if s.inv.is_some() {
        bail!("conformal metal needs a 3-D simulation (use a periodic axis of one or a few cells for a 2-D problem)");
    }
    let grid = s.grid;
    let (x0, nxl, n, dt) = (s.x0, s.nxl, s.n, s.dt);
    // the conformal medium at a point: the last structure holding it decides
    // (closed bodies for conductors, strictly inside for anything else)
    let all: Vec<(&Shape, usize, bool)> = s.structures.iter().map(|st| (st.shape, st.medium, media[st.medium].conductor.is_some())).collect();
    let metal_of = |p: [f64; 3]| -> Option<usize> {
        for (sh, mi, is_c) in all.iter().rev() {
            if *is_c {
                if super::rf::inside_closed(sh, p, tol) {
                    return is_conf(*mi).then_some(*mi);
                }
            } else if super::rf::inside_strict(sh, p, tol) {
                return None;
            }
        }
        None
    };
    let metal = |p: [f64; 3]| metal_of(p).is_some();
    let any_lossy = (0..media.len()).any(|mi| lossy(mi) && s.structures.iter().any(|st| st.medium == mi));
    // node-index box around the bodies (a margin of cells), x limited to the
    // planes this slab reads
    let mut lo = [usize::MAX; 3];
    let mut hi = [0usize; 3];
    for sh in &conf_bodies {
        let (bmin, bmax) = sh.bbox();
        for q in 0..3 {
            let a = grid.cell_index(q, bmin[q] - tol).saturating_sub(1);
            let b = (grid.cell_index(q, bmax[q] + tol) + 3).min(n[q] + 1);
            lo[q] = lo[q].min(a);
            hi[q] = hi[q].max(b);
        }
    }
    lo[0] = lo[0].max(x0);
    hi[0] = hi[0].min(x0 + nxl + 1);
    let mut geo = ConfGeom { faces: vec![], raised: 0, min_fraction: [1.0, 1.0] };
    if lo[0] >= hi[0] {
        return Ok(Some(geo));
    }
    let mm = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let vol = mm[0] * mm[1] * mm[2];
    let ridx = |g: [usize; 3]| ((g[0] - lo[0]) * mm[1] + (g[1] - lo[1])) * mm[2] + (g[2] - lo[2]);
    let inside_box = |g: [usize; 3]| (0..3).all(|q| g[q] >= lo[q] && g[q] < hi[q]);
    let node = |g: [usize; 3]| [grid.node(0, g[0]), grid.node(1, g[1]), grid.node(2, g[2])];
    // free fraction of every edge in the box (edges outside it are free); -1
    // marks edges that do not exist (past the last node)
    let mut frac: [Vec<f64>; 3] = [vec![-1.0; vol], vec![-1.0; vol], vec![-1.0; vol]];
    let mut tfree: [Vec<f64>; 3] = [vec![0.5; vol], vec![0.5; vol], vec![0.5; vol]];
    // (planes of constant x in parallel: each fills its own part of the arrays)
    let plane = mm[1] * mm[2];
    for d in 0..3 {
        frac[d].par_chunks_mut(plane).zip(tfree[d].par_chunks_mut(plane)).enumerate().for_each(|(ii, (fc, tc))| {
            let i = lo[0] + ii;
            for j in lo[1]..hi[1] {
                for k in lo[2]..hi[2] {
                    let g = [i, j, k];
                    if g[d] >= n[d] {
                        continue;
                    }
                    let mut g1 = g;
                    g1[d] += 1;
                    let (sm, cuts) = crossings(&metal, node(g), node(g1));
                    let (f, t) = free_fraction(sm, &cuts);
                    let o = (j - lo[1]) * mm[2] + (k - lo[2]);
                    fc[o] = f;
                    tc[o] = t;
                }
            }
        });
    }
    let fr = |d: usize, g: [usize; 3]| -> f64 { if inside_box(g) { frac[d][ridx(g)] } else { 1.0 } };
    // a tangential E sample on a PEC-like low face stays zero (wall conditions)
    let on_wall = |a: usize, g: [usize; 3]| -> bool {
        (0..3).any(|q| q != a && g[q] == 0 && matches!(s.sim.boundaries.axis(q)[0], Boundary::Pec | Boundary::Pml { .. } | Boundary::Absorber { .. }))
    };
    let under = |p: [f64; 3]| -> usize {
        s.structures.iter().rev().find(|st| media[st.medium].conductor.is_none() && crate::raster::center_inside(st.shape, p, tol)).map(|st| st.medium).unwrap_or(s.background)
    };
    // E samples of this slab: hold those inside the metal, free the others
    for d in 0..3 {
        for i in lo[0]..hi[0].min(x0 + nxl) {
            for j in lo[1]..hi[1].min(n[1]) {
                for k in lo[2]..hi[2].min(n[2]) {
                    let g = [i, j, k];
                    if g[d] >= n[d] {
                        continue;
                    }
                    let o = s.lidx(i - x0, j, k);
                    let f = frac[d][ridx(g)];
                    let mut g1 = g;
                    g1[d] += 1;
                    let (p0, p1) = (node(g), node(g1));
                    if f == 0.0 {
                        let pm = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
                        let mi = metal_of(pm).or_else(|| metal_of(p0)).unwrap_or(m.med_local[d][o] as usize);
                        super::rf::set_e(s, m, d, o, 1.0, 0.0);
                        m.med_local[d][o] = mi as u16;
                        continue;
                    }
                    let mi = m.med_local[d][o] as usize;
                    if !is_conf(mi) || m.cb_local[d][o] != 0.0 || on_wall(d, g) {
                        continue;
                    }
                    let t = tfree[d][ridx(g)];
                    let pf = [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])];
                    let mu = under(pf);
                    let md = &media[mu];
                    if md.pec {
                        continue;
                    }
                    let eps = md.eps[d];
                    let (ca, cb) = e_update_coefficients(md, d, eps as Real, dt);
                    super::rf::set_e(s, m, d, o, ca, cb);
                    m.eps_local[d][o] = eps as Real;
                    m.med_local[d][o] = mu as u16;
                }
            }
        }
    }
    // cut faces of this slab
    for a in 0..3 {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let mut eb = [0usize; 3];
        eb[b] = 1;
        let mut ec = [0usize; 3];
        ec[c] = 1;
        let add = |g: [usize; 3], e: [usize; 3]| [g[0] + e[0], g[1] + e[1], g[2] + e[2]];
        for i in lo[0]..hi[0].min(x0 + nxl).min(n[0]) {
            for j in lo[1]..hi[1].min(n[1]) {
                for k in lo[2]..hi[2].min(n[2]) {
                    let g = [i, j, k];
                    let (hb, hc) = (grid.cell_size(b, g[b]), grid.cell_size(c, g[c]));
                    let fl = [fr(c, g), fr(c, add(g, eb)), fr(b, g), fr(b, add(g, ec))];
                    if fl.iter().any(|v| *v < 0.0) {
                        continue;
                    }
                    if fl.iter().all(|v| *v == 1.0) || fl.iter().all(|v| *v == 0.0) {
                        continue;
                    }
                    // free area: walk the face boundary P0 -> P1 -> P2 -> P3
                    // (counter-clockwise about +a); the crossings where the
                    // walk enters and leaves the metal are the ends of the
                    // chords of the free polygon along the metal surface
                    let pc = [node(g), node(add(g, eb)), node(add(add(g, eb), ec)), node(add(g, ec))];
                    let mut poly: Vec<[f64; 2]> = vec![];
                    let mut events: Vec<(bool, [f64; 3])> = vec![];
                    for q in 0..4 {
                        let (pa, pb) = (pc[q], pc[(q + 1) % 4]);
                        let (sm, cuts) = crossings(&metal, pa, pb);
                        if !sm {
                            poly.push([pa[b], pa[c]]);
                        }
                        let mut inm = sm;
                        for t in cuts {
                            poly.push([pa[b] + t * (pb[b] - pa[b]), pa[c] + t * (pb[c] - pa[c])]);
                            events.push((!inm, [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), pa[2] + t * (pb[2] - pa[2])]));
                            inm = !inm;
                        }
                    }
                    let a0 = hb * hc;
                    let mut af = 0.0;
                    if poly.len() >= 3 {
                        for q in 0..poly.len() {
                            let (u, v) = (poly[q], poly[(q + 1) % poly.len()]);
                            af += u[0] * v[1] - v[0] * u[1];
                        }
                        af = (0.5 * af).abs().min(a0);
                    }
                    // stability rule: A_f / A >= (dt / dt_A)^2 max(l / h), dt_A
                    // the Courant step of the face (2-D, its two sides)
                    let dta = 1.0 / (C0 * (1.0 / (hb * hb) + 1.0 / (hc * hc)).sqrt());
                    let lmax = fl.iter().cloned().fold(0.0, f64::max);
                    // (LIGHTSIM_RF_BREAK=conformal_floor: no floor, the plain
                    // Dey-Mittra areas, for the stability study)
                    let rlim = if crate::rf::broken("conformal_floor") { 0.0 } else { (dt / dta).powi(2) * lmax };
                    let frac0 = af / a0;
                    let fe = frac0.max(rlim);
                    if fe > frac0 {
                        geo.raised += 1;
                    }
                    geo.min_fraction[0] = geo.min_fraction[0].min(frac0);
                    geo.min_fraction[1] = geo.min_fraction[1].min(fe);
                    let l = [fl[0] * hc, fl[1] * hc, fl[2] * hb, fl[3] * hb];
                    let (zw, zm, zfloor) = if any_lossy { chord_weight(&metal_of, &lossy, a, &events, grid.cell_size(a, g[a].min(n[a] - 1)), hb.max(hc)) } else { (0.0, usize::MAX, false) };
                    geo.faces.push(CutFace { a, g, l, area: fe * a0, zw, zm, zfloor });
                }
            }
        }
    }
    Ok(Some(geo))
}

/// The E sample one step along axis `q` from the sample at global `g`
/// (storage index `sidx`), under the wall rule of that axis: storage index,
/// global index along `q`, and whether it is a sample of the arrays (false:
/// a mirror ghost that reads the sample itself). None: a zero ghost.
fn step_index(s: &Setup, bounds: &boundaries::BoundaryCodes, sidx: u64, g: [usize; 3], q: usize) -> Result<Option<(u64, usize, bool)>> {
    let n = s.n;
    if q == 0 {
        // the slab's high ghost plane (filled before the H update)
        return Ok(Some((sidx + s.plane as u64, g[0] + 1, true)));
    }
    let stride = if q == 1 { s.nz as u64 } else { 1 };
    if g[q] + 1 < n[q] {
        return Ok(Some((sidx + stride, g[q] + 1, true)));
    }
    let code = if q == 1 { bounds.bc_y[1] } else { bounds.bc_z[1] };
    match code {
        0 => Ok(None),
        1 => Ok(Some((sidx - (n[q] as u64 - 1) * stride, 0, true))),
        2 => Ok(Some((sidx, g[q], false))),
        _ => bail!("conformal metal next to a Bloch-periodic wall is not supported"),
    }
}

/// Indices, weights and fused-step corrections of the cut faces (after every
/// phase that sets E coefficients).
pub(super) fn finish(s: &Setup, plan: &Plan, bounds: &boundaries::BoundaryCodes, geo: ConfGeom) -> Result<ConformalPlan> {
    if plan.bloch {
        bail!("conformal metal with complex (Bloch) fields is not supported");
    }
    Ok(faces_plan(s, plan, bounds, geo, true)?.unwrap())
}

/// The held H faces of surface-impedance bodies ([`Plan::sibc_hold`]) in
/// the layout of the conformal pass (faces with no free edge). Faces the
/// conformal pass does not support (in a PML, on a symmetry or Bloch wall)
/// are left free, and so is everything in a complex-field (Bloch) plan.
pub(super) fn finish_hold(s: &Setup, plan: &Plan, bounds: &boundaries::BoundaryCodes, faces: Vec<CutFace>) -> Result<Option<ConformalPlan>> {
    if plan.bloch || faces.is_empty() {
        return Ok(None);
    }
    let geo = ConfGeom { faces, raised: 0, min_fraction: [1.0, 1.0] };
    Ok(faces_plan(s, plan, bounds, geo, false)?.filter(|cp| !cp.h.is_empty()))
}

/// The plan of a list of faces: `strict` refuses faces the pass does not
/// support, otherwise they are dropped.
#[allow(clippy::unnecessary_cast)] // Real is f64 in the f64 build
fn faces_plan(s: &Setup, plan: &Plan, bounds: &boundaries::BoundaryCodes, geo: ConfGeom, strict: bool) -> Result<Option<ConformalPlan>> {
    let (x0, nxl) = (s.x0, s.nxl);
    let in_pml = |g: [usize; 3]| -> bool {
        plan.pml.iter().any(|p| {
            let gl = [g[0] - x0, g[1], g[2]];
            (0..3).all(|q| gl[q] >= p.start[q] && gl[q] < p.start[q] + p.size[q])
        })
    };
    let mut cp = ConformalPlan { raised: geo.raised, min_fraction: geo.min_fraction, ..Default::default() };
    // surface impedance of lossy conformal metal: the ladder of each medium
    let mut ladders: BTreeMap<usize, crate::rf::impedance::Ladder> = BTreeMap::new();
    for f in geo.faces.iter().filter(|f| f.zw > 0.0) {
        if let std::collections::btree_map::Entry::Vacant(e) = ladders.entry(f.zm) {
            let md = &s.media[f.zm];
            let c = md.conductor.as_ref().unwrap();
            let band = super::rf::band_of(s.sim, c.band, &format!("conductor '{}'", md.name))?;
            let sig = c.conductivity * if crate::rf::broken("surface_resistance") { 4.0 } else { 1.0 };
            e.insert(crate::rf::impedance::Ladder::fit(crate::rf::impedance::ImpedanceModel::Thick { sigma: sig }, band[0], band[1], s.dt)?);
        }
    }
    let kz = ladders.values().map(|l| l.cells.len()).max().unwrap_or(0);
    let mut zp = ConformalImpedance { k: kz, ..Default::default() };
    // (target, face, coefficient) of the fused-step corrections, per E component
    let mut targets: [Vec<(u64, u32, Real)>; 3] = [vec![], vec![], vec![]];
    let mut faces = geo.faces;
    faces.sort_by_key(|f| f.a);
    // (non-strict: the faces the pass does not support are dropped)
    let unsupported = |f: &CutFace| -> Option<String> {
        let (a, g) = (f.a, f.g);
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        if in_pml(g) {
            return Some(format!("conformal metal must stay out of the PML (cut face of H{} at cell {g:?})", ["x", "y", "z"][a]));
        }
        if g[0] == 0 && matches!(plan.ghost_h_lo, GhostRule::Mirror { .. }) {
            return Some("conformal metal on the low x symmetry plane is not supported".into());
        }
        for q in [b, c] {
            if q > 0 && g[q] == 0 && (if q == 1 { bounds.bc_y[0] } else { bounds.bc_z[0] }) >= 2 {
                return Some("conformal metal on a low symmetry or Bloch wall is not supported".into());
            }
            if q > 0 && g[q] + 1 >= s.n[q] && (if q == 1 { bounds.bc_y[1] } else { bounds.bc_z[1] }) >= 3 {
                return Some("conformal metal next to a Bloch-periodic wall is not supported".into());
            }
        }
        None
    };
    if strict {
        if let Some(msg) = faces.iter().find_map(&unsupported) {
            bail!("{msg}");
        }
    } else {
        faces.retain(|f| unsupported(f).is_none());
    }
    for (fi, f) in faces.iter().enumerate() {
        let (a, g) = (f.a, f.g);
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let sh = s.sidx(g[0] - x0, g[1], g[2]);
        let ch = plan.ch.as_ref().map(|c| c[a][sh as usize]).unwrap_or(plan.ch_scalar) as f64;
        let ib = s.inv_p_full[b][g[b]] as f64;
        let ic = s.inv_p_full[c][g[c]] as f64;
        let ar = f.area;
        let w = [ch * (-ib + f.l[0] / ar), ch * (ib - f.l[1] / ar), ch * (ic - f.l[2] / ar), ch * (-ic + f.l[3] / ar)];
        let nb = step_index(s, bounds, sh, g, b)?;
        let nc = step_index(s, bounds, sh, g, c)?;
        let e = [sh, nb.map(|x| x.0).unwrap_or(sh), sh, nc.map(|x| x.0).unwrap_or(sh)];
        let wv = [w[0], if nb.is_some() { w[1] } else { 0.0 }, w[2], if nc.is_some() { w[3] } else { 0.0 }];
        // the face's surface-impedance row
        if f.zw > 0.0 {
            let lad = &ladders[&f.zm];
            let dt = s.dt;
            let g = ch * f.zw / (ar * ETA0);
            let mut rt = lad.r0;
            let mut rho = vec![0.0; kz];
            let mut x = vec![0.0; kz];
            for (k, &(r, p)) in lad.cells.iter().enumerate() {
                let al = p * dt / 2.0;
                x[k] = 2.0 * al / (1.0 + al);
                rho[k] = r / (1.0 + al);
                rt += rho[k];
            }
            let dd = 1.0 / (1.0 + g * rt / 2.0);
            zp.slot.push((zp.coef.len() / (2 * kz + 2)) as u32);
            zp.coef.push(dd as Real);
            zp.coef.push((dd * g * lad.r0) as Real);
            zp.coef.extend(rho.iter().map(|r| (dd * g * r) as Real));
            zp.coef.extend(x.iter().map(|v| *v as Real));
            zp.floored += f.zfloor as usize;
        } else {
            zp.slot.push(u32::MAX);
        }
        cp.nf[a] += 1;
        cp.h.push(sh);
        cp.e.extend_from_slice(&e);
        cp.w.extend(wv.iter().map(|v| *v as Real));
        // fused step: dH enters the E update of the face's own four edges
        // E_c(g): -inv_d[b][g_b] cb ; E_c(g + e_b): +inv_d[b][g_b + 1] cb
        // E_b(g): +inv_d[c][g_c] cb ; E_b(g + e_c): -inv_d[c][g_c + 1] cb
        let cbv = |d: usize, idx: u64| plan.cb[d][idx as usize] as f64;
        let mut push = |d: usize, idx: u64, k: f64| {
            let lp = (idx as usize / s.plane) as i64 - 1;
            if lp < 0 || lp >= nxl as i64 || k == 0.0 {
                return;
            }
            targets[d].push((idx, fi as u32, k as Real));
        };
        push(c, sh, -(s.inv_d_full[b][g[b]] as f64) * cbv(c, sh));
        if let Some((idx, gq, true)) = nb {
            let gd = gq.min(s.n[b] - 1);
            push(c, idx, (s.inv_d_full[b][gd] as f64) * cbv(c, idx));
        }
        push(b, sh, (s.inv_d_full[c][g[c]] as f64) * cbv(b, sh));
        if let Some((idx, gq, true)) = nc {
            let gd = gq.min(s.n[c] - 1);
            push(b, idx, -(s.inv_d_full[c][gd] as f64) * cbv(b, idx));
        }
    }
    for (d, t) in targets.iter_mut().enumerate() {
        t.sort_by_key(|x| (x.0, x.1));
        let mut last = u64::MAX;
        for &(idx, fi, k) in t.iter() {
            if idx != last {
                cp.t_idx.push(idx);
                cp.t_start.push(cp.t_face.len() as u32);
                cp.ne[d] += 1;
                last = idx;
            }
            cp.t_face.push(fi);
            cp.t_k.push(k);
        }
    }
    cp.t_start.push(cp.t_face.len() as u32);
    if !zp.coef.is_empty() {
        cp.z = Some(zp);
    }
    Ok(Some(cp))
}
