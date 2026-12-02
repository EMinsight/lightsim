//! Ray casts through the structures: the media met along lines parallel to
//! an axis, from which the mesher takes faces (snap lines), thin layers,
//! gaps and traces (feature rule) and metal faces (thirds rule).

use crate::geometry::{Shape, plane_axes};

/// One crossing of a structure by a ray: the structure covers `[lo, hi]`
/// along the ray. `planar_*` says whether the face at that end is a plane
/// normal to the ray (box faces, slab tops and bottoms, polygon edges normal
/// to the ray, cylinder caps), which is where a mesh line helps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chord {
    pub lo: f64,
    pub hi: f64,
    pub planar_lo: bool,
    pub planar_hi: bool,
}

/// The chords of `shape` along axis `a` through the transverse point `p`
/// (`p[a]` is ignored).
pub fn chords(shape: &Shape, a: usize, p: [f64; 3], out: &mut Vec<Chord>) {
    out.clear();
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    match shape {
        Shape::Box { min, max } | Shape::IndexGrid { min, max, .. } => {
            if p[b] >= min[b] && p[b] <= max[b] && p[c] >= min[c] && p[c] <= max[c] && max[a] > min[a] {
                out.push(Chord { lo: min[a], hi: max[a], planar_lo: true, planar_hi: true });
            }
        }
        Shape::Sphere { center, radius } => {
            let d2 = (p[b] - center[b]).powi(2) + (p[c] - center[c]).powi(2);
            let s2 = radius * radius - d2;
            if s2 > 0.0 {
                let s = s2.sqrt();
                out.push(Chord { lo: center[a] - s, hi: center[a] + s, planar_lo: false, planar_hi: false });
            }
        }
        Shape::Cylinder { center, radius, length, axis } => {
            let ax = *axis;
            if ax == a {
                let d2 = (p[b] - center[b]).powi(2) + (p[c] - center[c]).powi(2);
                if d2 <= radius * radius {
                    out.push(Chord { lo: center[a] - 0.5 * length, hi: center[a] + 0.5 * length, planar_lo: true, planar_hi: true });
                }
            } else {
                // the ray is normal to the cylinder axis
                if (p[ax] - center[ax]).abs() > 0.5 * length {
                    return;
                }
                let other = if ax == b { c } else { b };
                let s2 = radius * radius - (p[other] - center[other]).powi(2);
                if s2 > 0.0 {
                    let s = s2.sqrt();
                    out.push(Chord { lo: center[a] - s, hi: center[a] + s, planar_lo: false, planar_hi: false });
                }
            }
        }
        Shape::PolySlab { vertices, axis, slab_min, slab_max } => {
            let ax = *axis;
            let (u, v) = plane_axes(ax);
            if ax == a {
                if crate::geometry::point_in_polygon(vertices, p[u], p[v]) && slab_max > slab_min {
                    out.push(Chord { lo: *slab_min, hi: *slab_max, planar_lo: true, planar_hi: true });
                }
                return;
            }
            if p[ax] < *slab_min || p[ax] > *slab_max {
                return;
            }
            // the ray runs along u (a == u) or v (a == v) in the polygon plane
            let along_u = a == u;
            let q = if along_u { p[v] } else { p[u] };
            let mut xs: Vec<(f64, bool)> = vec![];
            let n = vertices.len();
            for i in 0..n {
                let (p0, p1) = (vertices[i], vertices[(i + 1) % n]);
                let (s0, t0, s1, t1) = if along_u { (p0[0], p0[1], p1[0], p1[1]) } else { (p0[1], p0[0], p1[1], p1[0]) };
                // half-open rule on the transverse coordinate t
                if (t0 <= q && t1 > q) || (t1 <= q && t0 > q) {
                    let f = (q - t0) / (t1 - t0);
                    let s = s0 + f * (s1 - s0);
                    // an edge normal to the ray has a constant s
                    let planar = (s1 - s0).abs() <= 1e-12 * (s0.abs() + s1.abs()).max(1e-30);
                    xs.push((s, planar));
                }
            }
            xs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            for pair in xs.chunks(2) {
                if pair.len() == 2 && pair[1].0 > pair[0].0 {
                    out.push(Chord { lo: pair[0].0, hi: pair[1].0, planar_lo: pair[0].1, planar_hi: pair[1].1 });
                }
            }
        }
    }
}

/// A stretch of one medium along a ray, with the structures on its two
/// sides (index into the structure list, `None` = background or the end of
/// the region).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub lo: f64,
    pub hi: f64,
    /// Medium index (`usize::MAX` = background).
    pub medium: usize,
    /// The structure that owns this stretch (`None` = background).
    pub owner: Option<usize>,
    pub planar_lo: bool,
    pub planar_hi: bool,
    /// The stretch touches the end of the region on that side.
    pub open_lo: bool,
    pub open_hi: bool,
    /// The end on that side is a zero-thickness metal sheet that the ray
    /// crosses (see [`split_at_sheets`]).
    pub sheet_lo: bool,
    pub sheet_hi: bool,
}

/// The media along a ray over `[lo, hi]`: structures painted in order (later
/// ones win), background in between, neighbouring stretches of one medium
/// merged. `shapes` are (shape, medium index) in painting order; only those
/// listed in `candidates` are cast.
pub fn paint(shapes: &[(&Shape, usize)], candidates: &[usize], a: usize, p: [f64; 3], lo: f64, hi: f64) -> Vec<Run> {
    // breakpoints from all chords
    let mut chs: Vec<(usize, Chord)> = vec![];
    let mut buf = vec![];
    for &s in candidates {
        chords(shapes[s].0, a, p, &mut buf);
        for ch in &buf {
            let (l, h) = (ch.lo.max(lo), ch.hi.min(hi));
            if h > l {
                chs.push((s, Chord { lo: l, hi: h, planar_lo: ch.planar_lo && ch.lo >= lo, planar_hi: ch.planar_hi && ch.hi <= hi }));
            }
        }
    }
    let mut bps: Vec<f64> = vec![lo, hi];
    for (_, c) in &chs {
        bps.push(c.lo);
        bps.push(c.hi);
    }
    bps.sort_by(|x, y| x.partial_cmp(y).unwrap());
    bps.dedup();
    let mut runs: Vec<Run> = vec![];
    for w in bps.windows(2) {
        let mid = 0.5 * (w[0] + w[1]);
        // the last structure (in painting order) whose chord covers mid
        let mut owner: Option<usize> = None;
        for (s, c) in &chs {
            if c.lo <= mid && c.hi >= mid && owner.is_none_or(|o| *s >= o) {
                owner = Some(*s);
            }
        }
        let medium = owner.map(|s| shapes[s].1).unwrap_or(usize::MAX);
        // planarity of the two ends: a face of the owner or of the neighbour
        let face = |x: f64| chs.iter().any(|(_, c)| (c.lo == x && c.planar_lo) || (c.hi == x && c.planar_hi));
        let r = Run { lo: w[0], hi: w[1], medium, owner, planar_lo: face(w[0]), planar_hi: face(w[1]), open_lo: w[0] <= lo, open_hi: w[1] >= hi, sheet_lo: false, sheet_hi: false };
        match runs.last_mut() {
            Some(last) if last.medium == r.medium => {
                last.hi = r.hi;
                last.planar_hi = r.planar_hi;
                last.open_hi = r.open_hi;
                if last.owner.is_none() {
                    last.owner = r.owner;
                }
            }
            _ => runs.push(r),
        }
    }
    runs
}

/// Split the stretches of a ray at the planes of zero-thickness metal sheets
/// that it crosses (`cuts`, sorted or not): a sheet inside a stretch cuts it
/// in two, a sheet on the boundary of two stretches marks both. Either way
/// the stretches on the two sides of a sheet end on a conductor, so a
/// substrate between a strip and its ground plane, or the air between two
/// plates, is a layer or gap of the feature rule.
pub fn split_at_sheets(runs: Vec<Run>, cuts: &[f64]) -> Vec<Run> {
    let mut out = runs;
    for &x in cuts {
        let mut next = Vec::with_capacity(out.len() + 1);
        for r in out {
            if x > r.lo && x < r.hi {
                next.push(Run { hi: x, planar_hi: true, open_hi: false, sheet_hi: true, ..r });
                next.push(Run { lo: x, planar_lo: true, open_lo: false, sheet_lo: true, ..r });
            } else {
                let mut r = r;
                if r.hi == x {
                    r.sheet_hi = true;
                }
                if r.lo == x {
                    r.sheet_lo = true;
                }
                next.push(r);
            }
        }
        out = next;
    }
    out
}

/// Transverse sample points of a structure for rays along `a`: the centre of
/// its bounding box and points just inside its corners (3 x 3), plus for a
/// polygon slab cast along its own axis, points inside the polygon.
pub fn probe_points(shape: &Shape, a: usize) -> Vec<[f64; 3]> {
    let (bl, bh) = shape.bbox();
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let at = |lo: f64, hi: f64, f: f64| lo + f * (hi - lo);
    let fr = [0.5, 0.02, 0.98, 0.25, 0.75];
    let mut out = vec![];
    for &fb in &fr[..3] {
        for &fc in &fr[..3] {
            let mut p = [0.0; 3];
            p[b] = at(bl[b], bh[b], fb);
            p[c] = at(bl[c], bh[c], fc);
            p[a] = 0.5 * (bl[a] + bh[a]);
            out.push(p);
        }
    }
    if let Shape::PolySlab { vertices, axis, .. } = shape {
        // points on the polygon's own rows: a ray at each fifth of the box
        // and at the middle of every edge, nudged inside
        let (u, v) = plane_axes(*axis);
        if *axis != a {
            // the transverse axis inside the polygon plane
            let t = if a == u { v } else { u };
            let ti = if a == u { 1 } else { 0 };
            let mut ts: Vec<f64> = fr.iter().map(|&f| at(bl[t], bh[t], f)).collect();
            let n = vertices.len();
            let step = (n / 24).max(1);
            for i in (0..n).step_by(step) {
                let (p0, p1) = (vertices[i], vertices[(i + 1) % n]);
                ts.push(0.5 * (p0[ti] + p1[ti]));
            }
            let mid_axis = 0.5 * (bl[*axis] + bh[*axis]);
            for tv in ts {
                let mut p = [0.0; 3];
                p[t] = tv;
                p[*axis] = mid_axis;
                out.push(p);
            }
        } else {
            // along the slab axis: points inside the polygon
            let n = vertices.len();
            let cx = vertices.iter().map(|q| q[0]).sum::<f64>() / n.max(1) as f64;
            let cy = vertices.iter().map(|q| q[1]).sum::<f64>() / n.max(1) as f64;
            let step = (n / 12).max(1);
            for i in (0..n).step_by(step) {
                let q = vertices[i];
                for f in [0.05, 0.5] {
                    let (x, y) = (q[0] + f * (cx - q[0]), q[1] + f * (cy - q[1]));
                    if crate::geometry::point_in_polygon(vertices, x, y) {
                        let mut p = [0.0; 3];
                        p[u] = x;
                        p[v] = y;
                        out.push(p);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_and_polygon_chords() {
        let b = Shape::Box { min: [0.0, 0.0, 0.0], max: [1.0, 2.0, 0.2] };
        let mut out = vec![];
        chords(&b, 0, [0.0, 1.0, 0.1], &mut out);
        assert_eq!(out, vec![Chord { lo: 0.0, hi: 1.0, planar_lo: true, planar_hi: true }]);
        chords(&b, 0, [0.0, 3.0, 0.1], &mut out);
        assert!(out.is_empty());
        // an L-shaped polygon cast along x at y = 0.5 and along y
        let l = Shape::PolySlab { vertices: vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]], axis: 2, slab_min: 0.0, slab_max: 0.22 };
        chords(&l, 0, [0.0, 1.5, 0.1], &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].hi - 1.0).abs() < 1e-12 && out[0].planar_hi);
        chords(&l, 2, [0.5, 0.5, 0.0], &mut out);
        assert_eq!(out[0].hi, 0.22);
        // a slanted edge is not planar
        let tri = Shape::PolySlab { vertices: vec![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], axis: 2, slab_min: 0.0, slab_max: 1.0 };
        chords(&tri, 0, [0.0, 1.0, 0.5], &mut out);
        assert!(out[0].planar_lo && !out[0].planar_hi);
    }

    #[test]
    fn painting_finds_the_gap_between_two_wires() {
        let w1 = Shape::Box { min: [-1.0, 0.0, 0.0], max: [1.0, 0.5, 0.22] };
        let w2 = Shape::Box { min: [-1.0, 0.7, 0.0], max: [1.0, 1.2, 0.22] };
        let shapes = vec![(&w1, 0usize), (&w2, 0usize)];
        let runs = paint(&shapes, &[0, 1], 1, [0.0, 0.0, 0.1], -2.0, 3.0);
        let gap: Vec<&Run> = runs.iter().filter(|r| r.medium == usize::MAX && !r.open_lo && !r.open_hi).collect();
        assert_eq!(gap.len(), 1);
        assert!((gap[0].hi - gap[0].lo - 0.2).abs() < 1e-12);
        assert!(gap[0].planar_lo && gap[0].planar_hi);
    }

    #[test]
    fn later_structures_win() {
        let big = Shape::Box { min: [0.0; 3], max: [10.0, 1.0, 1.0] };
        let small = Shape::Box { min: [4.0, 0.0, 0.0], max: [5.0, 1.0, 1.0] };
        let shapes = vec![(&big, 1usize), (&small, 2usize)];
        let runs = paint(&shapes, &[0, 1], 0, [0.0, 0.5, 0.5], -1.0, 11.0);
        let media: Vec<usize> = runs.iter().map(|r| r.medium).collect();
        assert_eq!(media, vec![usize::MAX, 1, 2, 1, usize::MAX]);
    }
}
