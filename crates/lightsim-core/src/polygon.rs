//! Polygon booleans and offsets for layouts: the union of a layer, derived
//! layers (`WG - ETCH`, `A & B`), and the grown or shrunk outline of a layer
//! (over- and under-etch) with mitred, rounded or bevelled corners.
//!
//! A *region* is a list of polygons, each a list of rings: the outer ring
//! first and its holes after it. A polygon of one ring may also be a GDSII
//! "keyhole" polygon, whose holes are reached through a cut. Every polygon is
//! filled by the even-odd rule on its own, and the region is the union of its
//! polygons, whatever the orientation of the rings.
//!
//! Results are lists of shapes: the outer ring counterclockwise, the holes
//! clockwise, without the cut lines of keyhole polygons. The work is done by
//! the integer engine of the `i_overlay` crate on a grid fine enough for the
//! coordinates given (a 64-bit grid, scaled to the extent of the input).

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::simplify::SimplifyShape;
use i_overlay::float::single::SingleFloatOverlay;
use i_overlay::mesh::float::outline::offset::OutlineOffset;
use i_overlay::mesh::float::style::{LineJoin, OutlineStyle};

/// A closed ring of vertices (the last vertex is not repeated).
pub type Ring = Vec<[f64; 2]>;
/// An outer ring and its holes.
pub type Polygon = Vec<Ring>;

/// A boolean operation between two regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Intersection,
    Difference,
    Xor,
}

impl BoolOp {
    /// `or`/`+`/`union`, `and`/`&`/`intersection`, `not`/`-`/`difference`, `xor`/`^`.
    pub fn parse(s: &str) -> Option<BoolOp> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "or" | "+" | "|" | "union" => BoolOp::Union,
            "and" | "&" | "*" | "intersection" | "intersect" => BoolOp::Intersection,
            "not" | "-" | "difference" | "diff" => BoolOp::Difference,
            "xor" | "^" => BoolOp::Xor,
            _ => return None,
        })
    }
}

/// Corner style of an offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Join {
    /// Sharp corners: the offset edges are extended until they meet (corners
    /// sharper than about 5 degrees are clipped).
    Miter,
    /// Circular arcs of radius |distance| around convex corners (isotropic
    /// growth); `tolerance` is the largest distance between an arc and the
    /// chords that replace it, down to steps of 0.35 degrees (the area of a
    /// rounded corner is then within 2e-4 of the disc's).
    Round { tolerance: f64 },
    /// Corners cut straight.
    Bevel,
}

fn signed_area(r: &[[f64; 2]]) -> f64 {
    let n = r.len();
    let mut s = 0.0;
    for i in 0..n {
        let a = r[i];
        let b = r[(i + 1) % n];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

/// The region as shapes of the even-odd fill of each polygon, then their
/// union: each polygon is first resolved by itself (even-odd), its outer
/// rings oriented counterclockwise and holes clockwise, and the whole
/// region merged by the non-zero rule.
pub fn normalize(polys: &[Polygon]) -> Vec<Polygon> {
    let mut rings: Vec<Ring> = Vec::new();
    for p in polys {
        let p: Vec<Ring> = p.iter().filter(|r| r.len() >= 3).cloned().collect();
        if p.is_empty() {
            continue;
        }
        // resolve the polygon alone: keyholes, self-touching rings, holes
        let shapes = p.simplify_shape_as::<i64>(FillRule::EvenOdd);
        for s in shapes {
            rings.extend(s);
        }
    }
    if rings.is_empty() {
        return Vec::new();
    }
    // the rings now carry their orientation (outer CCW, holes CW): union by
    // the non-zero rule keeps holes open unless another polygon covers them
    rings.simplify_shape_as::<i64>(FillRule::NonZero)
}

/// `a op b` for two regions.
pub fn boolean(a: &[Polygon], b: &[Polygon], op: BoolOp) -> Vec<Polygon> {
    let a = normalize(a);
    let b = normalize(b);
    let flat = |s: &[Polygon]| -> Vec<Ring> { s.iter().flat_map(|p| p.iter().cloned()).collect() };
    let (fa, fb) = (flat(&a), flat(&b));
    if fb.is_empty() {
        return match op {
            BoolOp::Intersection => Vec::new(),
            _ => a,
        };
    }
    if fa.is_empty() {
        return match op {
            BoolOp::Union | BoolOp::Xor => b,
            _ => Vec::new(),
        };
    }
    let rule = match op {
        BoolOp::Union => OverlayRule::Union,
        BoolOp::Intersection => OverlayRule::Intersect,
        BoolOp::Difference => OverlayRule::Difference,
        BoolOp::Xor => OverlayRule::Xor,
    };
    fa.overlay_as::<i64>(&fb, rule, FillRule::NonZero)
}

/// The region grown by `distance` (shrunk when negative): every edge moves
/// outwards along its normal by `distance`, holes shrink as the material
/// grows, and features thinner than twice a negative distance disappear.
pub fn offset(polys: &[Polygon], distance: f64, join: Join) -> Vec<Polygon> {
    let shapes = normalize(polys);
    if distance == 0.0 || shapes.is_empty() {
        return shapes;
    }
    let lj = match join {
        Join::Miter => LineJoin::Miter(0.01 * std::f64::consts::PI),
        Join::Round { tolerance } => {
            // segment length L over radius R with a sagitta of `tolerance`:
            // L = 2 sqrt(2 R t - t^2) ~ 2 sqrt(2 R t)
            let r = distance.abs();
            let t = tolerance.clamp(1e-12 * r.max(1e-300), r);
            let l = 2.0 * (2.0 * r * t - t * t).max(0.0).sqrt();
            LineJoin::Round((l / r).clamp(1e-3, 1.0))
        }
        Join::Bevel => LineJoin::Bevel,
    };
    let style = OutlineStyle::new(distance).line_join(lj);
    shapes.outline_as::<i64>(&style)
}

/// Area of a region (holes subtracted, overlaps counted once).
pub fn area(polys: &[Polygon]) -> f64 {
    normalize(polys).iter().flat_map(|p| p.iter()).map(|r| signed_area(r)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Polygon {
        vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]
    }

    #[test]
    fn offsets_of_a_rectangle() {
        let r = rect(0.0, 0.0, 2.0, 1.0);
        let g = offset(&[r.clone()], 0.1, Join::Miter);
        assert!((area(&g) - 2.2 * 1.2).abs() < 1e-9, "{}", area(&g));
        let s = offset(&[r.clone()], -0.1, Join::Miter);
        assert!((area(&s) - 1.8 * 0.8).abs() < 1e-9, "{}", area(&s));
        let rr = offset(&[r], 0.1, Join::Round { tolerance: 1e-7 });
        let exact = 2.0 + 2.0 * 0.1 * 3.0 + std::f64::consts::PI * 0.01;
        // arcs in steps of at least 0.35 degrees: the four quarter discs within 2e-4
        assert!((area(&rr) - exact).abs() < 2e-4 * std::f64::consts::PI * 0.01, "{} vs {exact}", area(&rr));
    }

    #[test]
    fn keyhole_and_holes() {
        // a 4 x 4 square with a 2 x 2 hole, drawn as a keyhole polygon
        let k: Vec<Polygon> = vec![vec![vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 1.0], [1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0], [0.0, 1.0]]]];
        assert!((area(&k) - 12.0).abs() < 1e-9);
        let g = offset(&k, 0.25, Join::Miter);
        assert!((area(&g) - (4.5 * 4.5 - 1.5 * 1.5)).abs() < 1e-9, "{}", area(&g));
        let d = boolean(&[rect(0.0, 0.0, 4.0, 4.0)], &[rect(1.0, 1.0, 3.0, 3.0)], BoolOp::Difference);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].len(), 2);
        assert!((area(&d) - 12.0).abs() < 1e-9);
        let i = boolean(&[rect(0.0, 0.0, 2.0, 2.0)], &[rect(1.0, 1.0, 3.0, 3.0)], BoolOp::Intersection);
        assert!((area(&i) - 1.0).abs() < 1e-9);
        // two overlapping polygons of one layer, opposite orientations
        let mut cw = rect(1.0, 0.0, 3.0, 1.0);
        cw[0].reverse();
        assert!((area(&[rect(0.0, 0.0, 2.0, 1.0), cw]) - 3.0).abs() < 1e-9);
    }
}
