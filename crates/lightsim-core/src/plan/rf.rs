//! RF phase of the plan compiler (see [`crate::rf`]): closed conductor
//! bodies, metal sheets, the surface impedance of finite-conductivity metals
//! (as rows of the sheet update) and lumped ports (lossy E update and E
//! injection). Runs right after the materials phase; a simulation without
//! conductor media, metal sheets or ports is not touched.

use super::materials::Materials;
use super::*;
use crate::geometry::Shape;
use crate::rf::impedance::{ImpedanceModel, Ladder};
use crate::rf::ports::{PortGeometry, PortPlan};
use crate::sheet::{SheetList, SheetPlan};

/// What the RF phase hands to the rest of the compiler.
#[derive(Default)]
pub(super) struct RfMaterials {
    /// Sheet rows `(h, chi_0, poles)` and the cell lists that use them (row
    /// indices local to `rows`).
    pub rows: Vec<(f64, f64, Vec<[f64; 3]>)>,
    pub lists: Vec<SheetList>,
    pub ports: Vec<PortPlan>,
    pub injections: Vec<Injection>,
    /// Conformal metal of this slab (see [`super::conformal`]).
    pub conf: Option<super::conformal::ConfGeom>,
    /// H faces inside surface-impedance bodies, held at zero (see
    /// [`Plan::sibc_hold`]): faces with no free edge.
    pub hold: Vec<super::conformal::CutFace>,
}

impl RfMaterials {
    fn row(&mut self, lad: &Ladder, dt: f64) -> Result<u32> {
        let (h, chi0, poles) = lad.sheet_row(dt)?;
        self.rows.push((h, chi0, poles));
        Ok((self.rows.len() - 1) as u32)
    }
}

/// Whether point `p` lies inside the closed shape (on its surface counts).
pub(super) fn inside_closed(shape: &Shape, p: [f64; 3], tol: f64) -> bool {
    match shape {
        Shape::Box { min, max } => (0..3).all(|a| p[a] >= min[a] - tol && p[a] <= max[a] + tol),
        Shape::PolySlab { vertices, axis, slab_min, slab_max } => {
            if p[*axis] < *slab_min - tol || p[*axis] > *slab_max + tol {
                return false;
            }
            let (u, v) = crate::geometry::plane_axes(*axis);
            let q = [p[u], p[v]];
            if crate::geometry::point_in_polygon(vertices, q[0], q[1]) {
                return true;
            }
            let n = vertices.len();
            (0..n).any(|i| {
                let (a, b) = (vertices[i], vertices[(i + 1) % n]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l2 = dx * dx + dy * dy;
                let t = if l2 > 0.0 { (((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                ((q[0] - a[0] - t * dx).powi(2) + (q[1] - a[1] - t * dy).powi(2)).sqrt() <= tol
            })
        }
        other => other.contains(p),
    }
}

/// Whether point `p` lies strictly inside the shape (farther than `tol`
/// from its surface, for boxes and polygon slabs).
pub(super) fn inside_strict(shape: &Shape, p: [f64; 3], tol: f64) -> bool {
    match shape {
        Shape::Box { min, max } => (0..3).all(|a| p[a] > min[a] + tol && p[a] < max[a] - tol),
        Shape::PolySlab { axis, slab_min, slab_max, .. } => {
            p[*axis] > *slab_min + tol && p[*axis] < *slab_max - tol && inside_closed(shape, p, -tol)
        }
        other => other.contains(p),
    }
}

pub(super) fn band_of(sim: &Simulation, own: Option<[f64; 2]>, what: &str) -> Result<[f64; 2]> {
    own.or_else(|| crate::rf::source_band(sim)).ok_or_else(|| anyhow::anyhow!("{what}: no band for the surface-impedance fit (give `band`, or a pulsed source)"))
}

/// Update one local E sample in both the local and the storage arrays.
pub(super) fn set_e(s: &Setup, m: &mut Materials, a: usize, o: usize, ca: Real, cb: Real) {
    m.cb_local[a][o] = cb;
    m.ca_local[a][o] = ca;
    m.cb[a][o + s.plane] = cb;
    if let Some(caa) = m.ca.as_mut() {
        caa[a][o + s.plane] = ca;
    }
}

#[allow(clippy::unnecessary_cast)] // Real is f64 in the f64 build
pub(super) fn apply(s: &Setup, m: &mut Materials) -> Result<RfMaterials> {
    let sim = s.sim;
    let media = &s.media;
    let cond_media: Vec<usize> = (0..media.len()).filter(|&i| media[i].conductor.is_some()).collect();
    let mut out = RfMaterials::default();
    if cond_media.is_empty() && sim.metal_sheets.is_empty() && sim.lumped_ports.is_empty() {
        return Ok(out);
    }
    for &mi in &cond_media {
        let md = &media[mi];
        let c = md.conductor.as_ref().unwrap();
        if !md.pec {
            bail!("medium '{}' has conductor options but pec = false: a conductor medium must be a PEC medium", md.name);
        }
        if !(c.conductivity >= 0.0 && c.conductivity.is_finite()) {
            bail!("medium '{}': the conductor's conductivity must be finite and >= 0", md.name);
        }
    }
    let grid = s.grid;
    let (x0, nxl, ny, nz, n, dt) = (s.x0, s.nxl, s.ny, s.nz, s.n, s.dt);
    let tol = 1e-6 * grid.min_cell_size().iter().cloned().fold(f64::INFINITY, f64::min);
    let cdt = C0 * dt;
    // ports need the lossy update
    if !sim.lumped_ports.is_empty() && m.ca.is_none() {
        let (nxl, plane) = (s.nxl, s.plane);
        m.ca = Some([
            storage_from_local(&m.ca_local[0], nxl, plane, 1.0),
            storage_from_local(&m.ca_local[1], nxl, plane, 1.0),
            storage_from_local(&m.ca_local[2], nxl, plane, 1.0),
        ]);
    }

    // ---- closed conductor bodies ----
    // (conformal bodies have their own phase, after the staircased ones)
    let bodies: Vec<(&Shape, usize)> = s.structures.iter().filter(|st| media[st.medium].conductor.as_ref().map(|c| !c.conformal).unwrap_or(false)).map(|st| (st.shape, st.medium)).collect();
    let all: Vec<(&Shape, usize, bool)> = s.structures.iter().map(|st| (st.shape, st.medium, media[st.medium].conductor.is_some())).collect();
    // conductor medium of a global E sample (None: not inside a body). A body
    // holds the samples inside it or on its surface; a structure painted
    // after it takes back the samples strictly inside that structure (a
    // hollow conductor), not those on the shared face.
    // The conductor medium of a grid node: the last structure (in painting
    // order) that holds it, a conductor body holding the nodes inside it or on
    // its surface, any other structure only those strictly inside it (so a
    // body painted over a conductor hollows it out but leaves the shared face
    // to the metal).
    let node_body = |p: [f64; 3]| -> Option<usize> {
        for (sh, mi, is_c) in all.iter().rev() {
            if *is_c {
                if inside_closed(sh, p, tol) {
                    return Some(*mi);
                }
            } else if inside_strict(sh, p, tol) {
                return None;
            }
        }
        None
    };
    let open_faces = crate::rf::broken("open_faces");
    // The conductor of an E sample: an edge of the grid is held when both of
    // its end nodes belong to one conductor body (bodies of one metal must
    // overlap or meet on a node plane to be connected). The conductor is then defined by its
    // nodes, and every free E sample along an axis sits at a free node, which
    // keeps the transverse fields of a line consistent with its longitudinal
    // ones (on a staircased curved conductor, judging each sample by its own
    // centre would hold edges that leave a free node at a fixed potential, and
    // slows the TEM wave of a coaxial line by several per cent).
    let body_of = |a: usize, g: [usize; 3]| -> Option<usize> {
        if g.iter().zip(n.iter()).any(|(gi, ni)| gi >= ni) {
            return None;
        }
        if open_faces {
            let p = grid.position3(Component::e(a), g);
            return all.iter().rev().find(|(sh, _, _)| crate::raster::center_inside(sh, p, tol)).filter(|x| x.2).map(|x| x.1);
        }
        let p0 = [grid.node(0, g[0]), grid.node(1, g[1]), grid.node(2, g[2])];
        let mut p1 = p0;
        p1[a] = grid.node(a, g[a] + 1);
        node_body(p0)?;
        node_body(p1)?;
        // both ends in one body: two bodies one cell apart (the terminals of a
        // gap) are not bridged
        all.iter().rev().find(|(sh, _, c)| *c && inside_closed(sh, p0, tol) && inside_closed(sh, p1, tol)).map(|b| b.1)
    };
    // a tangential E sample on a PEC-like low face stays zero (wall conditions)
    let on_wall = |a: usize, g: [usize; 3]| -> bool {
        (0..3).any(|q| q != a && g[q] == 0 && matches!(sim.boundaries.axis(q)[0], Boundary::Pec | Boundary::Pml { .. } | Boundary::Absorber { .. }))
    };
    let mut rows_of_medium: BTreeMap<usize, u32> = BTreeMap::new();
    if !bodies.is_empty() {
        for a in 0..3 {
            let comp = Component::e(a);
            // index ranges of the bodies' bounding boxes (local x)
            for (sh, mi) in &bodies {
                let (bmin, bmax) = sh.bbox();
                let mut lo = [0usize; 3];
                let mut hi = [0usize; 3];
                for q in 0..3 {
                    let (l, h) = grid.index_range(comp, q, bmin[q] - tol, bmax[q] + tol);
                    lo[q] = l;
                    hi[q] = h;
                }
                let (ilo, ihi) = (lo[0].max(x0), hi[0].min(x0 + nxl));
                for gi in ilo..ihi {
                    for j in lo[1]..hi[1] {
                        for k in lo[2]..hi[2] {
                            let g = [gi, j, k];
                            if body_of(a, g) != Some(*mi) {
                                continue;
                            }
                            let o = s.lidx(gi - x0, j, k);
                            set_e(s, m, a, o, 1.0, 0.0);
                            m.med_local[a][o] = *mi as u16;
                        }
                    }
                }
            }
        }
        // samples the rasteriser held for a conductor medium (centre inside a
        // half-open body) but whose edge is not held: back to the medium under
        // them
        let under = |p: [f64; 3]| -> usize {
            s.structures.iter().rev().find(|st| media[st.medium].conductor.is_none() && crate::raster::center_inside(st.shape, p, tol)).map(|st| st.medium).unwrap_or(s.background)
        };
        for a in 0..3 {
            for li in 0..nxl {
                for j in 0..ny {
                    for k in 0..nz {
                        let o = s.lidx(li, j, k);
                        let mi = m.med_local[a][o] as usize;
                        if media[mi].conductor.as_ref().map(|c| c.conformal).unwrap_or(true) || m.cb_local[a][o] != 0.0 {
                            continue;
                        }
                        let g = [x0 + li, j, k];
                        if body_of(a, g).is_some() || on_wall(a, g) {
                            continue;
                        }
                        let mu = under(grid.position3(Component::e(a), g));
                        let md = &media[mu];
                        if md.pec {
                            continue;
                        }
                        let eps = md.eps[a];
                        let (ca, cb) = e_update_coefficients(md, a, eps as Real, dt);
                        set_e(s, m, a, o, ca, cb);
                        m.eps_local[a][o] = eps as Real;
                        m.med_local[a][o] = mu as u16;
                    }
                }
            }
        }
        // surface impedance on the faces of finite-conductivity bodies
        for &mi in &cond_media {
            let c = media[mi].conductor.as_ref().unwrap();
            if c.conductivity == 0.0 || !bodies.iter().any(|b| b.1 == mi) {
                continue;
            }
            let band = band_of(sim, c.band, &format!("conductor '{}'", media[mi].name))?;
            let sig = c.conductivity * if crate::rf::broken("surface_resistance") { 4.0 } else { 1.0 };
            let lad = Ladder::fit(ImpedanceModel::Thick { sigma: sig }, band[0], band[1], dt)?;
            let row = out.row(&lad, dt)?;
            rows_of_medium.insert(mi, row);
        }
        let sibc_faces = crate::rf::broken("sibc_corner");
        if !rows_of_medium.is_empty() {
            for a in 0..3 {
                let comp = Component::e(a);
                let mut per_row: BTreeMap<u32, SheetList> = BTreeMap::new();
                for li in 0..nxl {
                    for j in 0..ny {
                        for k in 0..nz {
                            let g = [x0 + li, j, k];
                            let Some(mi) = body_of(a, g) else { continue };
                            let Some(&row) = rows_of_medium.get(&mi) else { continue };
                            if on_wall(a, g) {
                                continue;
                            }
                            let mut inv_d_sum = 0.0;
                            let mut eps_out = 0.0;
                            let mut n_out = 0;
                            // outward sides per transverse axis and their 1 / d
                            let mut sides: Vec<(usize, f64)> = vec![];
                            for q in (0..3).filter(|&q| q != a) {
                                for dir in [-1i64, 1] {
                                    let gq = g[q] as i64 + dir;
                                    if gq < 0 || gq >= n[q] as i64 {
                                        continue;
                                    }
                                    let mut gn = g;
                                    gn[q] = gq as usize;
                                    if body_of(a, gn).is_some() {
                                        continue;
                                    }
                                    inv_d_sum += s.inv_d_full[q][g[q]] as f64;
                                    sides.push((q, s.inv_d_full[q][g[q]] as f64));
                                    // permittivity of the outside sample (this slab, else the
                                    // medium at its position)
                                    let e_out = if gn[0] >= x0 && gn[0] < x0 + nxl {
                                        m.eps_local[a][s.lidx(gn[0] - x0, gn[1], gn[2])] as f64
                                    } else {
                                        let mo = m.med_local[a][s.lidx(li, j, k)] as usize;
                                        media[mo].eps[a].max(1.0)
                                    };
                                    eps_out += e_out;
                                    n_out += 1;
                                }
                            }
                            if n_out == 0 {
                                continue;
                            }
                            // a node with one outward side on each transverse axis (a
                            // convex corner, or a step of a staircased curved surface)
                            // carries its current across the chord of the step,
                            // sqrt(d_u^2 + d_v^2), as rf.tem_mode counts it, not along
                            // the two faces (d_u + d_v): k = sqrt(1/d_u^2 + 1/d_v^2)
                            // (LIGHTSIM_RF_BREAK=sibc_corner: the sum of the faces)
                            if sides.len() == 2 && sides[0].0 != sides[1].0 && !sibc_faces {
                                inv_d_sum = (sides[0].1 * sides[0].1 + sides[1].1 * sides[1].1).sqrt();
                            }
                            let eps = (eps_out / n_out as f64).max(1e-3);
                            let o = s.lidx(li, j, k);
                            let cbv = (cdt / eps) as Real;
                            set_e(s, m, a, o, 1.0, cbv);
                            let e = per_row.entry(row).or_insert_with(|| SheetList { comp, row, idx: vec![], k: vec![], area: vec![] });
                            e.idx.push(s.sidx(li, j, k));
                            e.k.push((inv_d_sum / eps) as Real);
                            e.area.push(0.0);
                        }
                    }
                }
                out.lists.extend(per_row.into_values());
            }
            // H samples inside the surface-impedance bodies: held at zero
            // (LIGHTSIM_RF_BREAK=sibc_shunt leaves them free, as before:
            // updated from the surface E, the first cell inside shunts the
            // surface impedance with the inductance mu0 d)
            if !crate::rf::broken("sibc_shunt") {
                out.hold = held_faces(s, &bodies, &rows_of_medium, tol, &body_of, &on_wall);
            }
        }
    }

    // ---- conformal metal bodies ----
    out.conf = super::conformal::geometry(s, m, tol)?;

    // ---- metal sheets ----
    for ms in &sim.metal_sheets {
        ms.check(s.inv)?;
        let ax = ms.axis;
        let p = grid.nearest_node(ax, ms.position);
        let (u, v) = crate::sheet::in_plane(ax);
        let row = if ms.conductivity > 0.0 {
            let band = band_of(sim, ms.band, &format!("metal sheet '{}'", ms.name))?;
            let lad = Ladder::fit(ImpedanceModel::Sheet { sigma: ms.conductivity, thickness: ms.thickness }, band[0], band[1], dt)?;
            Some(out.row(&lad, dt)?)
        } else {
            None
        };
        let d = 1.0 / s.inv_d_full[ax][p] as f64;
        for b in [u, v] {
            let comp = Component::e(b);
            let mut l = SheetList { comp, row: row.unwrap_or(0), idx: vec![], k: vec![], area: vec![] };
            let rng = |q: usize| -> (usize, usize) {
                if q == ax {
                    if q == 0 { if p < x0 || p >= x0 + nxl { (0, 0) } else { (p - x0, p - x0 + 1) } } else { (p, p + 1) }
                } else if q == 0 {
                    (0, nxl)
                } else {
                    (0, n[q])
                }
            };
            let (ri, rj, rk) = (rng(0), rng(1), rng(2));
            for li in ri.0..ri.1 {
                for j in rj.0..rj.1 {
                    for k in rk.0..rk.1 {
                        let g = [x0 + li, j, k];
                        if g[b] + 1 > n[b] {
                            continue;
                        }
                        // both end nodes of the edge inside the patch (or on its edge)
                        let (pu0, pv0) = (grid.node(u, g[u]), grid.node(v, g[v]));
                        let (pu1, pv1) = if b == u { (grid.node(u, g[u] + 1), pv0) } else { (pu0, grid.node(v, g[v] + 1)) };
                        if !(ms.contains([pu0, pv0], tol) && ms.contains([pu1, pv1], tol)) {
                            continue;
                        }
                        let o = s.lidx(li, j, k);
                        let cbv = m.cb_local[b][o];
                        if cbv == 0.0 {
                            continue;
                        }
                        if row.is_none() {
                            set_e(s, m, b, o, 1.0, 0.0);
                        } else {
                            l.idx.push(s.sidx(li, j, k));
                            l.k.push((cbv as f64 / cdt / d) as Real);
                            l.area.push(0.0);
                        }
                    }
                }
            }
            if !l.idx.is_empty() {
                out.lists.push(l);
            }
        }
    }

    // ---- lumped ports ----
    for p in &sim.lumped_ports {
        p.check()?;
        let geom = PortGeometry::new(grid, p)?;
        let a = p.axis;
        let comp = Component::e(a);
        let cols = geom.columns(grid);
        let mut idx = vec![];
        let mut coef = vec![];
        for (j, w) in &cols {
            let gc = w / p.resistance * if crate::rf::broken("port_resistance") { 2.0 } else { 1.0 };
            let area = geom.face(grid, *j);
            let sig_e = gc * geom.length / area;
            for ia in geom.ia.0..geom.ia.1 {
                let g = geom.index(ia, *j);
                if g[0] < x0 || g[0] >= x0 + nxl {
                    continue;
                }
                let o = s.lidx(g[0] - x0, g[1], g[2]);
                if m.cb_local[a][o] == 0.0 {
                    bail!("port '{}': edge {g:?} lies inside a conductor (the gap must be free between the terminals)", p.name);
                }
                let md = &media[m.med_local[a][o] as usize];
                if md.is_dispersive() || !is_plain_medium(md) {
                    bail!("port '{}': the gap lies in medium '{}'; a port gap must be a plain (non-dispersive) dielectric", p.name, md.name);
                }
                let eps = m.eps_local[a][o] as f64;
                let f = (md.sigma[a].max(0.0) + sig_e) * dt / (2.0 * EPS0 * eps);
                let cbv = C0 * dt / eps / (1.0 + f);
                set_e(s, m, a, o, ((1.0 - f) / (1.0 + f)) as Real, cbv as Real);
                if p.excite {
                    idx.push(s.sidx(g[0] - x0, g[1], g[2]));
                    coef.push((-(cbv / (C0 * EPS0)) * p.sign() * sig_e / geom.length) as Real);
                }
            }
        }
        if p.excite && !idx.is_empty() {
            let sig = p.signal.clone().unwrap();
            let amps: Vec<Real> = (0..s.nsteps).map(|nn| (p.amplitude * sig.value((nn as f64 + 0.5) * dt)) as Real).collect();
            let ne = idx.len();
            out.injections.push(Injection { comp, idx, coef, coef_im: None, group: vec![0; ne], ngroups: 1, amps });
        }
        out.ports.push(PortPlan { port: p.clone(), geom });
    }
    Ok(out)
}

/// The H faces inside surface-impedance bodies (see [`Plan::sibc_hold`]):
/// faces of this slab between two metal cells (cells whose twelve edges are
/// all held by a conductor body) with a surface-impedance E sample on their
/// rim. `body_of` is the edge rule of [`apply`], `on_wall` its wall rule.
fn held_faces(
    s: &Setup,
    bodies: &[(&Shape, usize)],
    rows_of_medium: &BTreeMap<usize, u32>,
    tol: f64,
    body_of: &dyn Fn(usize, [usize; 3]) -> Option<usize>,
    on_wall: &dyn Fn(usize, [usize; 3]) -> bool,
) -> Vec<super::conformal::CutFace> {
    let (grid, n, x0, nxl) = (s.grid, s.n, s.x0, s.nxl);
    // node-index box of the surface-impedance bodies (faces: x limited to
    // this slab), and a cache of the edge rule one node around it
    let mut lo = [usize::MAX; 3];
    let mut hi = [0usize; 3];
    for (sh, mi) in bodies {
        if !rows_of_medium.contains_key(mi) {
            continue;
        }
        let (bmin, bmax) = sh.bbox();
        for q in 0..3 {
            lo[q] = lo[q].min(grid.cell_index(q, bmin[q] - tol).saturating_sub(1));
            hi[q] = hi[q].max((grid.cell_index(q, bmax[q] + tol) + 2).min(n[q]));
        }
    }
    let (flo, fhi) = (lo[0].max(x0), hi[0].min(x0 + nxl));
    if flo >= fhi || (1..3).any(|q| lo[q] >= hi[q]) {
        return vec![];
    }
    let clo = [flo.saturating_sub(2), lo[1].saturating_sub(2), lo[2].saturating_sub(2)];
    let chi = [(fhi + 2).min(n[0]), (hi[1] + 2).min(n[1]), (hi[2] + 2).min(n[2])];
    let cm = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
    let cidx = |g: [usize; 3]| ((g[0] - clo[0]) * cm[1] + (g[1] - clo[1])) * cm[2] + (g[2] - clo[2]);
    let in_cache = |g: [usize; 3]| (0..3).all(|q| g[q] >= clo[q] && g[q] < chi[q]);
    let mut cache: [Vec<i32>; 3] = [vec![-2; cm[0] * cm[1] * cm[2]], vec![-2; cm[0] * cm[1] * cm[2]], vec![-2; cm[0] * cm[1] * cm[2]]];
    for a in 0..3 {
        for i in clo[0]..chi[0] {
            for j in clo[1]..chi[1] {
                for k in clo[2]..chi[2] {
                    let g = [i, j, k];
                    cache[a][cidx(g)] = body_of(a, g).map(|m| m as i32).unwrap_or(-1);
                }
            }
        }
    }
    let med = |a: usize, g: [usize; 3]| -> Option<usize> {
        if in_cache(g) {
            let v = cache[a][cidx(g)];
            (v >= 0).then_some(v as usize)
        } else {
            body_of(a, g)
        }
    };
    // a surface-impedance E sample (the rule of the sheet lists of `apply`)
    let sibc_edge = |a: usize, g: [usize; 3]| -> bool {
        if (0..3).any(|q| g[q] >= n[q]) {
            return false;
        }
        let Some(mi) = med(a, g) else { return false };
        if !rows_of_medium.contains_key(&mi) || on_wall(a, g) {
            return false;
        }
        (0..3).filter(|&q| q != a).any(|q| {
            [-1i64, 1].iter().any(|dir| {
                let gq = g[q] as i64 + dir;
                if gq < 0 || gq >= n[q] as i64 {
                    return false;
                }
                let mut gn = g;
                gn[q] = gq as usize;
                med(a, gn).is_none()
            })
        })
    };
    // sample index i along axis q, wrapped across a periodic wall (None: past a wall)
    let wrap = |q: usize, i: usize| -> Option<usize> {
        if i < n[q] {
            Some(i)
        } else if i == n[q] && s.periodic[q] {
            Some(0)
        } else {
            None
        }
    };
    // a cell (lower corner node gc) whose twelve edges are all metal
    let metal_cell = |gc: [usize; 3]| -> bool {
        if (0..3).any(|q| gc[q] >= n[q]) {
            return false;
        }
        (0..3).all(|a| {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            [(0, 0), (1, 0), (0, 1), (1, 1)].iter().all(|&(ob, oc)| {
                let mut g = gc;
                match (wrap(b, gc[b] + ob), wrap(c, gc[c] + oc)) {
                    (Some(jb), Some(jc)) => {
                        g[b] = jb;
                        g[c] = jc;
                        med(a, g).is_some()
                    }
                    _ => false,
                }
            })
        })
    };
    let mut faces = vec![];
    for a in 0..3 {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        for i in flo..fhi {
            for j in lo[1]..hi[1] {
                for k in lo[2]..hi[2] {
                    let g = [i, j, k];
                    // the cell below the face along a (across a periodic wall at 0)
                    let gma = if g[a] > 0 {
                        g[a] - 1
                    } else if s.periodic[a] {
                        n[a] - 1
                    } else {
                        continue;
                    };
                    let (mut gm, mut gb, mut gc) = (g, g, g);
                    gm[a] = gma;
                    let rim_b = wrap(b, g[b] + 1).map(|v| {
                        gb[b] = v;
                        sibc_edge(c, gb)
                    });
                    let rim_c = wrap(c, g[c] + 1).map(|v| {
                        gc[c] = v;
                        sibc_edge(b, gc)
                    });
                    let rim = sibc_edge(c, g) || sibc_edge(b, g) || rim_b == Some(true) || rim_c == Some(true);
                    if rim && metal_cell(g) && metal_cell(gm) {
                        faces.push(super::conformal::CutFace { a, g, l: [0.0; 4], area: 1.0, zw: 0.0, zm: usize::MAX, zfloor: false });
                    }
                }
            }
        }
    }
    faces
}

/// Add the RF rows and lists to the plan's sheets (padding the poles of
/// every row to the largest count).
pub(super) fn merge_sheets(sheet: &mut Option<SheetPlan>, rows: Vec<(f64, f64, Vec<[f64; 3]>)>, lists: Vec<SheetList>) {
    if lists.is_empty() {
        return;
    }
    let base = sheet.as_ref().map(|sp| sp.cond.len() / crate::sheet::SHEET_COND).unwrap_or(0);
    let np_old = sheet.as_ref().map(|sp| sp.np).unwrap_or(0);
    let np = rows.iter().map(|r| r.2.len()).max().unwrap_or(0).max(np_old);
    let mut sp = sheet.take().unwrap_or(SheetPlan { np, coefs: vec![], cond: vec![], lists: vec![] });
    if np > np_old && base > 0 {
        // re-pad the existing rows with inert poles
        let mut coefs = Vec::with_capacity(base * np * 3);
        for r in 0..base {
            coefs.extend_from_slice(&sp.coefs[r * np_old * 3..(r + 1) * np_old * 3]);
            for _ in np_old..np {
                coefs.extend_from_slice(&[1.0, 0.0, 0.0]);
            }
        }
        sp.coefs = coefs;
    }
    sp.np = np;
    for (h, chi0, poles) in rows {
        for q in 0..np {
            let c = poles.get(q).copied().unwrap_or([1.0, 0.0, 0.0]);
            sp.coefs.extend(c.iter().map(|v| *v as Real));
        }
        sp.cond.push(h as Real);
        sp.cond.push(chi0 as Real);
    }
    for mut l in lists {
        l.row += base as u32;
        sp.lists.push(l);
    }
    *sheet = Some(sp);
}
