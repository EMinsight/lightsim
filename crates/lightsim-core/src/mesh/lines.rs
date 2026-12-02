//! One-dimensional line builder of the geometry-aware mesh.
//!
//! Input: an axis `[lo, hi]`, a default step, spacing targets (intervals
//! with a largest step), fixed lines (coordinates that must be nodes) and a
//! grading bound. Output: node coordinates such that
//!
//! * every fixed line is a node (lines closer than the merge tolerance are
//!   merged first);
//! * the cells follow the finest applicable target, which is spread away
//!   from each interval by at most `grading - 1` per unit length (a spacing
//!   function with slope `grading - 1`, so neighbouring cells differ by about
//!   that factor);
//! * the ratio of any two neighbouring cells is at most `grading`, across
//!   fixed lines too: a pass that finds a larger ratio adds the smaller cell
//!   as a target and builds again, and the stretches between fixed lines
//!   where the rounding of the cell count made the larger cell stop rounding
//!   down (they fill with cells at most `strict_slack` times the spacing
//!   function from then on), so the passes converge: cells only shrink;
//! * with a mirror plane the nodes are exact mirror images over the common
//!   extent of the two sides.
//!
//! Between two consecutive fixed lines the nodes equidistribute
//! `integral dx / h(x)` (the classic graded-mesh map), with the number of
//! cells the smallest that keeps every cell within 5 % of `h`.

/// A spacing target: inside `[lo, hi]` the cells are at most `step`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub lo: f64,
    pub hi: f64,
    pub step: f64,
    /// Index of the rule that asked for it (see [`super::Reason`]).
    pub reason: usize,
}

/// A coordinate that must be a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fixed {
    pub x: f64,
    /// Hard lines (region ends, sheet planes, mirror planes) win when lines
    /// are merged; soft lines (structure faces) move to the hard one or to the
    /// mean of their group.
    pub hard: bool,
    pub reason: usize,
}

/// Everything the builder needs for one axis.
#[derive(Clone, Debug)]
pub struct AxisPlan {
    pub lo: f64,
    pub hi: f64,
    pub default_step: f64,
    pub default_reason: usize,
    pub targets: Vec<Target>,
    pub fixed: Vec<Fixed>,
    pub grading: f64,
    /// Fixed lines closer than this are merged.
    pub merge_tol: f64,
    /// No cell below this (except where two hard lines are closer).
    pub min_step: f64,
    /// Mirror plane; `None` detects a mirror symmetry about the centre of the
    /// axis (targets and fixed lines symmetric to rounding) and uses it.
    pub symmetry: Option<f64>,
    /// Reason index given to the cells added by the grading fix.
    pub grading_reason: usize,
}

/// The nodes of one axis and how they were made.
#[derive(Clone, Debug)]
pub struct AxisLines {
    pub nodes: Vec<f64>,
    /// The targets in force at the end (input targets, mirrored copies and
    /// the cells added to keep the grading bound).
    pub targets: Vec<Target>,
    /// The fixed lines after merging.
    pub fixed: Vec<Fixed>,
    /// The mirror plane used, if any.
    pub symmetry: Option<f64>,
    /// Passes of the grading fix.
    pub passes: usize,
}

impl AxisPlan {
    /// The spacing function: the finest target spread with slope `g`.
    fn spacing(&self, targets: &[Target], x: f64) -> (f64, usize) {
        let g = (self.grading - 1.0).max(1e-3) * SLOPE_MARGIN;
        let mut best = (self.default_step, self.default_reason);
        for t in targets {
            let d = if x < t.lo {
                t.lo - x
            } else if x > t.hi {
                x - t.hi
            } else {
                0.0
            };
            let s = t.step + g * d;
            if s < best.0 {
                best = (s, t.reason);
            }
        }
        best
    }
}

/// The spacing function rises a little slower than the grading bound, so
/// that the cells of a smooth stretch stay inside it after the rounding of
/// the cell count.
const SLOPE_MARGIN: f64 = 0.9;
/// A segment's cell count is the smallest that keeps cells within this factor
/// of the spacing function.
const COUNT_SLACK: f64 = 0.05;
const ROUND_SLACK: f64 = 1.2;
/// Fixed lines closer than this fraction of the local target cell are
/// merged (hard lines win, soft lines move to their mean). Half a cell: a
/// pair of lines closer than that would leave a cell below half its target,
/// which would halve the time step of the whole grid; the lines the rules
/// place on purpose (a face at a cell centre, the thirds rule) are a whole
/// cell apart.
pub const MERGE_FRACTION: f64 = 0.5;
const MAX_PASSES: usize = 40;

/// The spacing function of a plan with its final targets, and the rule that
/// sets it, at `x` (used by the mesh report).
pub fn spacing_at(plan: &AxisPlan, targets: &[Target], x: f64) -> (f64, usize) {
    plan.spacing(targets, x)
}

/// Build the nodes of one axis.
pub fn build_axis(plan: &AxisPlan) -> AxisLines {
    let (lo, hi) = (plan.lo, plan.hi);
    let span = hi - lo;
    let eps = 1e-12 * span.abs().max(1e-30);
    if span <= 0.0 {
        return AxisLines { nodes: vec![lo, hi], targets: vec![], fixed: vec![], symmetry: None, passes: 0 };
    }
    let mut targets: Vec<Target> = plan
        .targets
        .iter()
        .filter_map(|t| {
            let (a, b) = (t.lo.max(lo), t.hi.min(hi));
            (b >= a && t.step > 0.0 && t.step.is_finite()).then_some(Target { lo: a, hi: b, ..*t })
        })
        .collect();
    let mut fixed: Vec<Fixed> = plan.fixed.iter().copied().filter(|f| f.x > lo + eps && f.x < hi - eps).collect();
    // the mirror plane: given, or detected about the centre
    let sym = match plan.symmetry {
        Some(c) if c > lo && c < hi => Some(c),
        Some(_) => None,
        None => {
            let c = 0.5 * (lo + hi);
            symmetric_about(c, &targets, &fixed, 1e-9 * span).then_some(c)
        }
    };
    if let Some(c) = sym {
        let mirrored: Vec<Target> = targets.iter().map(|t| Target { lo: 2.0 * c - t.hi, hi: 2.0 * c - t.lo, ..*t }).collect();
        targets.extend(mirrored.into_iter().filter_map(|t| {
            let (a, b) = (t.lo.max(lo), t.hi.min(hi));
            (b >= a).then_some(Target { lo: a, hi: b, ..t })
        }));
        let mf: Vec<Fixed> = fixed.iter().map(|f| Fixed { x: 2.0 * c - f.x, ..*f }).filter(|f| f.x > lo + eps && f.x < hi - eps).collect();
        fixed.extend(mf);
        fixed.push(Fixed { x: c, hard: true, reason: plan.default_reason });
        // the end of the shorter side, mirrored onto the longer side
        let m = (c - lo).min(hi - c);
        if hi - c > c - lo + eps {
            fixed.push(Fixed { x: c + m, hard: true, reason: plan.default_reason });
        } else if c - lo > hi - c + eps {
            fixed.push(Fixed { x: c - m, hard: true, reason: plan.default_reason });
        }
    }
    let merge_tol = plan.merge_tol.max(eps);
    // lines closer than MERGE_FRACTION of the local target cell are merged:
    // a cell much smaller than its neighbours' target would set the time
    // step of the whole grid (the Courant limit follows the smallest cell)
    let local_tol = |x: f64| merge_tol.max(MERGE_FRACTION * plan.spacing(&targets, x).0);
    let mut lines = merge_fixed(lo, hi, &fixed, &local_tol, plan.default_reason);
    if let Some(c) = sym {
        symmetrise_lines(&mut lines, c, merge_tol);
    }
    let floor = plan.min_step.max(0.0);
    let mut passes = 0;
    let mut nodes;
    // segments (between fixed lines) that may not round their cell count
    // down: a segment whose rounding stretched a cell into a grading
    // violation fills strictly from then on (no cell above the spacing
    // function), so the targets the fix adds are honoured and the passes
    // converge (cells only shrink from pass to pass)
    let mut strict = vec![false; lines.len().saturating_sub(1)];
    loop {
        passes += 1;
        let (n, stretched) = fill(plan, &targets, &lines, sym, floor, &strict);
        nodes = n;
        let found = grading_violations(&nodes, plan.grading, plan.grading_reason);
        if found.is_empty() || passes >= MAX_PASSES {
            break;
        }
        for (i, _) in &found {
            // the two cells of the violation: their segments fill strictly
            for (a, b) in [(nodes[i - 1], nodes[*i]), (nodes[*i], nodes[i + 1])] {
                if let Some(k) = lines.windows(2).position(|w| a >= w[0].x && b <= w[1].x)
                    && stretched[k]
                {
                    strict[k] = true;
                }
            }
        }
        let extra: Vec<Target> = found.into_iter().map(|(_, t)| t).collect();
        targets.extend(extra);
    }
    AxisLines { nodes, targets, fixed: lines, symmetry: sym, passes }
}

/// Whether the targets and fixed lines are mirror symmetric about `c`.
fn symmetric_about(c: f64, targets: &[Target], fixed: &[Fixed], tol: f64) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= tol;
    let tsym = targets.iter().all(|t| {
        targets.iter().any(|u| close(u.lo, 2.0 * c - t.hi) && close(u.hi, 2.0 * c - t.lo) && (u.step - t.step).abs() <= 1e-9 * t.step)
    });
    let fsym = fixed.iter().all(|f| fixed.iter().any(|g| close(g.x, 2.0 * c - f.x)));
    tsym && fsym
}

/// Sort and merge fixed lines; the region ends are hard lines.
fn merge_fixed(lo: f64, hi: f64, fixed: &[Fixed], tol: &dyn Fn(f64) -> f64, end_reason: usize) -> Vec<Fixed> {
    let mut all: Vec<Fixed> = fixed.to_vec();
    all.push(Fixed { x: lo, hard: true, reason: end_reason });
    all.push(Fixed { x: hi, hard: true, reason: end_reason });
    all.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());
    let mut out: Vec<Fixed> = vec![];
    let mut group: Vec<Fixed> = vec![];
    let flush = |group: &mut Vec<Fixed>, out: &mut Vec<Fixed>| {
        if group.is_empty() {
            return;
        }
        let ends: Vec<&Fixed> = group.iter().filter(|f| f.x == lo || f.x == hi).collect();
        if ends.len() >= 2 {
            // an axis shorter than the merge tolerance: its two ends stay
            out.push(*ends[0]);
            out.push(*ends[ends.len() - 1]);
            group.clear();
            return;
        }
        let hard: Vec<&Fixed> = group.iter().filter(|f| f.hard).collect();
        let pick = if let Some(e) = ends.first() {
            **e
        } else if let Some(h) = hard.first() {
            **h
        } else {
            let x = group.iter().map(|f| f.x).sum::<f64>() / group.len() as f64;
            Fixed { x, hard: false, reason: group[0].reason }
        };
        out.push(pick);
        group.clear();
    };
    for f in all {
        if let Some(first) = group.first()
            && f.x - first.x > tol(0.5 * (f.x + first.x))
        {
            flush(&mut group, &mut out);
        }
        group.push(f);
    }
    flush(&mut group, &mut out);
    out.dedup_by(|a, b| (a.x - b.x).abs() <= 0.0);
    out
}

/// Make the lines within the common extent exact mirror images about `c`.
fn symmetrise_lines(lines: &mut Vec<Fixed>, c: f64, tol: f64) {
    let lo = lines[0].x;
    let hi = lines[lines.len() - 1].x;
    let m = (c - lo).min(hi - c);
    let right: Vec<Fixed> = lines.iter().copied().filter(|f| f.x >= c - tol && f.x <= c + m + tol).collect();
    let mut out: Vec<Fixed> = lines.iter().copied().filter(|f| f.x < c - m - tol || f.x > c + m + tol).collect();
    for f in &right {
        let d = (f.x - c).max(0.0);
        out.push(Fixed { x: c + d, ..*f });
        if d > 0.0 {
            out.push(Fixed { x: c - d, ..*f });
        }
    }
    // keep the region ends exact
    for f in out.iter_mut() {
        if (f.x - lo).abs() <= tol {
            f.x = lo;
        }
        if (f.x - hi).abs() <= tol {
            f.x = hi;
        }
    }
    out.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());
    out.dedup_by(|a, b| a.x == b.x);
    *lines = out;
}

/// Nodes from the fixed lines and the spacing function, and for each
/// segment between two fixed lines whether its cell count was rounded down
/// (its cells stretched above the spacing function).
fn fill(plan: &AxisPlan, targets: &[Target], lines: &[Fixed], sym: Option<f64>, floor: f64, strict: &[bool]) -> (Vec<f64>, Vec<bool>) {
    let h = |x: f64| plan.spacing(targets, x).0;
    let mut nodes = vec![lines[0].x];
    let mut segs: Vec<Vec<f64>> = Vec::with_capacity(lines.len());
    let mut stretched = Vec::with_capacity(lines.len());
    for (k, w) in lines.windows(2).enumerate() {
        let slack = strict.get(k).copied().unwrap_or(false).then(|| strict_slack(plan.grading));
        let (seg, st) = fill_segment(w[0].x, w[1].x, &h, floor, slack);
        segs.push(seg);
        stretched.push(st);
    }
    if let Some(c) = sym {
        // exact mirror images: segment k to the left of c takes the nodes of
        // segment k to its right when the two have the same ends
        let ic = lines.iter().position(|f| f.x == c);
        if let Some(ic) = ic {
            let mut k = 0;
            while ic > k && ic + k + 1 < lines.len() {
                let (l0, l1) = (lines[ic - k - 1].x, lines[ic - k].x);
                let (r0, r1) = (lines[ic + k].x, lines[ic + k + 1].x);
                if (2.0 * c - l0 - r1).abs() > 0.0 || (2.0 * c - l1 - r0).abs() > 0.0 {
                    break;
                }
                let right = &segs[ic + k];
                let left: Vec<f64> = right.iter().rev().skip(1).map(|x| 2.0 * c - x).chain(std::iter::once(l1)).collect();
                segs[ic - k - 1] = left;
                k += 1;
            }
        }
    }
    for s in segs {
        nodes.extend(s);
    }
    (nodes, stretched)
}

/// How far above the spacing function the cells of a strict segment may be:
/// a cell next to a smaller cell `c` sees the spacing function rise from `c`
/// with slope `SLOPE_MARGIN (g - 1)` over half its own size, so a cell of
/// `sigma` times that stays within the bound `g` when
/// `sigma <= g / (1 + SLOPE_MARGIN g (g - 1) / 2)`; at least 1 (a cell at
/// the spacing function is always allowed).
fn strict_slack(g: f64) -> f64 {
    (g / (1.0 + 0.5 * SLOPE_MARGIN * g * (g - 1.0))).max(1.0) * (1.0 - 1e-9)
}

/// Interior nodes of `[a, b]` plus `b`, and whether the cell count was
/// rounded down. `strict = Some(sigma)`: no cell above `sigma` times the
/// spacing function (a segment whose rounding broke the grading bound).
fn fill_segment(a: f64, b: f64, h: &dyn Fn(f64) -> f64, floor: f64, strict: Option<f64>) -> (Vec<f64>, bool) {
    let len = b - a;
    // cumulative integral of 1/h on a fine sampling
    let mut xs = vec![a];
    let mut phi = vec![0.0];
    let mut x = a;
    while x < b {
        let st = (h(x) / 16.0).min(b - x).max(len * 1e-7);
        let xn = (x + st).min(b);
        let mid = 0.5 * (x + xn);
        let p = phi.last().unwrap() + (xn - x) / h(mid);
        xs.push(xn);
        phi.push(p);
        x = xn;
        if xs.len() > 200_000_000 {
            break;
        }
    }
    let total = *phi.last().unwrap();
    // the nearest whole count if it keeps cells within ROUND_SLACK of the
    // spacing function (a short segment between two fixed lines then stays
    // one cell a little above the spacing instead of two slivers), else
    // the smallest count within COUNT_SLACK
    let near = total.round().max(1.0);
    let mut n = if let Some(sigma) = strict {
        ((total / sigma).ceil() as usize).max(1)
    } else if total / near <= ROUND_SLACK {
        near as usize
    } else {
        ((total - COUNT_SLACK).ceil() as usize).max(1)
    };
    // (a strict segment keeps the grading bound before the guard: its
    // cells may go below `floor`, to half of it at worst)
    if floor > 0.0 && strict.is_none() {
        n = n.min(((len / floor) * (1.0 + 1e-9)).floor().max(1.0) as usize);
    }
    let stretched = total > n as f64 * (1.0 + 1e-9);
    let mut out = Vec::with_capacity(n);
    let mut j = 0;
    for k in 1..n {
        let target = total * k as f64 / n as f64;
        while j + 1 < phi.len() && phi[j + 1] < target {
            j += 1;
        }
        let (p0, p1) = (phi[j], phi[j + 1]);
        let t = if p1 > p0 { (target - p0) / (p1 - p0) } else { 0.0 };
        out.push(xs[j] + t * (xs[j + 1] - xs[j]));
    }
    out.push(b);
    (out, stretched)
}

/// The nodes `i` where the neighbour ratio is above `grading`, each with a
/// target that brings it back under: the smaller cell's size over the
/// smaller cell, which the spacing function spreads to the larger one.
fn grading_violations(nodes: &[f64], grading: f64, reason: usize) -> Vec<(usize, Target)> {
    let mut out = vec![];
    let lim = grading * (1.0 + 1e-9);
    for i in 1..nodes.len().saturating_sub(1) {
        let (c0, c1) = (nodes[i] - nodes[i - 1], nodes[i + 1] - nodes[i]);
        if c1 > lim * c0 {
            out.push((i, Target { lo: nodes[i - 1], hi: nodes[i], step: c0, reason }));
        } else if c0 > lim * c1 {
            out.push((i, Target { lo: nodes[i], hi: nodes[i + 1], step: c1, reason }));
        }
    }
    out
}

/// Largest ratio of neighbouring cells and the index of the larger cell's
/// left node.
pub fn worst_grading(nodes: &[f64]) -> (f64, usize) {
    let mut best = (1.0, 0);
    for i in 1..nodes.len().saturating_sub(1) {
        let (c0, c1) = (nodes[i] - nodes[i - 1], nodes[i + 1] - nodes[i]);
        let r = (c1 / c0).max(c0 / c1);
        if r > best.0 {
            best = (r, if c1 > c0 { i } else { i - 1 });
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(lo: f64, hi: f64, step: f64) -> AxisPlan {
        AxisPlan {
            lo,
            hi,
            default_step: step,
            default_reason: 0,
            targets: vec![],
            fixed: vec![],
            grading: 1.3,
            merge_tol: 1e-6 * (hi - lo),
            min_step: 0.0,
            symmetry: None,
            grading_reason: 1,
        }
    }
    fn cells(n: &[f64]) -> Vec<f64> {
        n.windows(2).map(|w| w[1] - w[0]).collect()
    }
    fn fx(x: f64) -> Fixed {
        Fixed { x, hard: false, reason: 2 }
    }

    #[test]
    fn uniform_axis_without_rules() {
        let a = build_axis(&plan(0.0, 1.0, 0.1));
        assert_eq!(a.nodes.len(), 11);
        for c in cells(&a.nodes) {
            assert!((c - 0.1).abs() < 1e-9);
        }
        assert_eq!(a.nodes[0], 0.0);
        assert_eq!(*a.nodes.last().unwrap(), 1.0);
    }

    #[test]
    fn fixed_lines_are_nodes_and_grading_holds() {
        let mut p = plan(0.0, 10.0, 0.5);
        // a thin layer [3.0, 3.07] and a lone face at 7.31
        p.fixed = vec![fx(3.0), fx(3.07), fx(7.31)];
        p.targets = vec![Target { lo: 3.0, hi: 3.07, step: 0.07 / 3.0, reason: 3 }];
        let a = build_axis(&p);
        for x in [3.0, 3.07, 7.31] {
            assert!(a.nodes.iter().any(|n| (n - x).abs() < 1e-12), "no node at {x}");
        }
        let (r, _) = worst_grading(&a.nodes);
        assert!(r <= 1.3 + 1e-9, "worst grading {r}");
        // three cells across the layer
        let inside = a.nodes.iter().filter(|&&n| n > 3.0 + 1e-12 && n < 3.07 - 1e-12).count();
        assert_eq!(inside, 2);
    }

    #[test]
    fn close_lines_are_merged() {
        let mut p = plan(0.0, 1.0, 0.1);
        p.merge_tol = 1e-3;
        p.fixed = vec![fx(0.5), fx(0.5004), Fixed { x: 0.2004, hard: true, reason: 5 }, fx(0.2), fx(0.7), fx(0.73)];
        let a = build_axis(&p);
        assert!(a.nodes.iter().any(|n| (n - 0.5002).abs() < 1e-12), "soft lines merge to their mean");
        assert!(a.nodes.iter().any(|n| (n - 0.2004).abs() < 1e-12), "the hard line wins");
        assert!(!a.nodes.iter().any(|n| (n - 0.2).abs() < 1e-9));
        // 0.7 and 0.73 are closer than half the 0.1 target: merged, no sliver
        assert!(a.nodes.iter().any(|n| (n - 0.715).abs() < 1e-12));
        assert!(a.nodes.windows(2).all(|w| w[1] - w[0] >= 0.05 - 1e-12));
    }

    #[test]
    fn mirror_plane_gives_exact_mirror_images() {
        let mut p = plan(-1.0, 3.0, 0.1);
        p.symmetry = Some(0.0);
        p.fixed = vec![fx(0.33), fx(0.41)];
        p.targets = vec![Target { lo: 0.33, hi: 0.41, step: 0.02, reason: 3 }];
        let a = build_axis(&p);
        let i0 = a.nodes.iter().position(|&x| x == 0.0).expect("node on the plane");
        let mut k = 1;
        while i0 >= k && a.nodes[i0 - k] > -1.0 {
            assert_eq!(a.nodes[i0 - k], -a.nodes[i0 + k], "pair {k}");
            k += 1;
        }
        assert!(a.nodes.iter().any(|&x| x == -0.33) && a.nodes.iter().any(|&x| x == -0.41));
        assert!(worst_grading(&a.nodes).0 <= 1.3 + 1e-9);
    }

    #[test]
    fn symmetry_is_detected_about_the_centre() {
        let mut p = plan(0.0, 2.0, 0.1);
        p.fixed = vec![fx(0.6), fx(0.7), fx(1.3), fx(1.4)];
        p.targets = vec![
            Target { lo: 0.6, hi: 0.7, step: 0.01, reason: 3 },
            Target { lo: 1.3, hi: 1.4, step: 0.01, reason: 3 },
        ];
        let a = build_axis(&p);
        assert_eq!(a.symmetry, Some(1.0));
        let n = a.nodes.len();
        for k in 0..n {
            assert!((a.nodes[k] + a.nodes[n - 1 - k] - 2.0).abs() < 1e-15, "node {k}");
        }
    }

    #[test]
    fn min_step_guard_holds() {
        let mut p = plan(0.0, 1.0, 0.1);
        p.min_step = 0.004;
        p.targets = vec![Target { lo: 0.5, hi: 0.51, step: 0.004, reason: 3 }];
        p.fixed = vec![fx(0.5), fx(0.51)];
        let a = build_axis(&p);
        let mn = cells(&a.nodes).into_iter().fold(f64::INFINITY, f64::min);
        assert!(mn >= 0.004 * (1.0 - 1e-9), "smallest cell {mn}");
    }

    #[test]
    fn grading_holds_for_random_fixed_lines() {
        // a deterministic scatter of faces, some very close together
        let mut s: u64 = 12345;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..30 {
            let mut p = plan(0.0, 5.0, 0.2);
            p.merge_tol = 1e-4;
            for _ in 0..(3 + case % 7) {
                let x = 5.0 * rnd();
                p.fixed.push(fx(x));
                if rnd() < 0.4 {
                    let t = 0.002 + 0.05 * rnd();
                    p.fixed.push(fx(x + t));
                    p.targets.push(Target { lo: x, hi: x + t, step: t / 3.0, reason: 3 });
                }
            }
            let a = build_axis(&p);
            let (r, i) = worst_grading(&a.nodes);
            assert!(r <= 1.3 + 1e-9, "case {case}: grading {r} at node {i} after {} passes", a.passes);
            for f in &a.fixed {
                assert!(a.nodes.iter().any(|n| n == &f.x), "case {case}: fixed line {} lost", f.x);
            }
            for w in a.nodes.windows(2) {
                assert!(w[1] > w[0]);
            }
        }
    }
}
