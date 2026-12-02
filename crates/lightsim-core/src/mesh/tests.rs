//! Tests of the geometry mesh on simulations.

use super::*;
use crate::geometry::{Shape, Structure};
use crate::grid::MeshSpec;
use crate::spec::{Boundaries, Simulation};

const UM: f64 = 1e-6;

fn sim(min: [f64; 3], max: [f64; 3], g: GeometryMesh) -> Simulation {
    Simulation::new(min, max, MeshSpec::Geometry(g), Boundaries::all_pml(), 1e-13)
}
fn geo(wl: f64) -> GeometryMesh {
    GeometryMesh { wavelength: wl, ..Default::default() }
}
fn geo_nodes(wl: f64) -> GeometryMesh {
    GeometryMesh { wavelength: wl, face_lines: FaceLines::Node, ..Default::default() }
}
fn bx(min: [f64; 3], max: [f64; 3], medium: &str) -> Structure {
    Structure { name: String::new(), shape: Shape::Box { min, max }, medium: medium.into() }
}
fn region_nodes(s: &Simulation, a: usize) -> Vec<f64> {
    let g = s.build_grid().unwrap();
    let (lo, hi) = (s.region.min[a], s.region.max[a]);
    g.edges(a).iter().copied().filter(|&x| x >= lo - 1e-15 && x <= hi + 1e-15).collect()
}
fn has(nodes: &[f64], x: f64) -> bool {
    nodes.iter().any(|n| (n - x).abs() <= 1e-15 * x.abs().max(1e-6))
}
fn cells_in(nodes: &[f64], lo: f64, hi: f64) -> usize {
    nodes.windows(2).filter(|w| w[0] >= lo - 1e-15 && w[1] <= hi + 1e-15).count()
}

#[test]
fn faces_are_snapped_and_thin_layers_resolved() {
    // a 220 nm silicon slab on oxide, cut by a 60 nm oxide spacer layer
    let mut s = sim([-UM, -UM, -UM], [UM, UM, UM], geo_nodes(1.55 * UM));
    s.structures.push(bx([-2.0 * UM, -2.0 * UM, -2.0 * UM], [2.0 * UM, 2.0 * UM, 0.0], "SiO2"));
    s.structures.push(bx([-2.0 * UM, -0.25 * UM, 0.0], [2.0 * UM, 0.25 * UM, 0.22 * UM], "Si"));
    s.structures.push(bx([-2.0 * UM, -2.0 * UM, 0.30 * UM], [2.0 * UM, 2.0 * UM, 0.36 * UM], "Si3N4"));
    let z = region_nodes(&s, 2);
    for x in [0.0, 0.22 * UM, 0.30 * UM, 0.36 * UM] {
        assert!(has(&z, x), "no node at z = {x:e}: {z:?}");
    }
    let y = region_nodes(&s, 1);
    assert!(has(&y, -0.25 * UM) && has(&y, 0.25 * UM));
    // the 60 nm layer and the 80 nm gap below it get at least three cells
    assert!(cells_in(&z, 0.30 * UM, 0.36 * UM) >= 3);
    assert!(cells_in(&z, 0.22 * UM, 0.30 * UM) >= 3);
    for a in 0..3 {
        let n = region_nodes(&s, a);
        assert!(lines::worst_grading(&n).0 <= 1.3 + 1e-9, "axis {a}");
    }
}

#[test]
fn faces_at_cell_centres() {
    // the default: a dielectric face sits at the centre of a cell
    let mut s = sim([-UM, -UM, -UM], [UM, UM, UM], geo(1.55 * UM));
    s.structures.push(bx([-2.0 * UM, -0.25 * UM, -0.11 * UM], [2.0 * UM, 0.31 * UM, 0.11 * UM], "Si"));
    for (a, faces) in [(1, [-0.25 * UM, 0.31 * UM]), (2, [-0.11 * UM, 0.11 * UM])] {
        let n = region_nodes(&s, a);
        for f in faces {
            let i = n.iter().position(|&x| x > f).unwrap();
            assert!((0.5 * (n[i - 1] + n[i]) - f).abs() < 1e-6 * (n[i] - n[i - 1]), "axis {a}: face {f:e} not centred in [{:e}, {:e}]", n[i - 1], n[i]);
        }
        assert!(lines::worst_grading(&n).0 <= 1.3 + 1e-9);
    }
}

#[test]
fn gap_between_two_wires_is_found() {
    // two silicon wires 100 nm apart: the gap gets three cells or more
    let mut s = sim([-UM, -1.5 * UM, -0.5 * UM], [1.0 * UM, 1.5 * UM, 0.7 * UM], geo_nodes(1.55 * UM));
    s.structures.push(bx([-2.0 * UM, -0.55 * UM, 0.0], [2.0 * UM, -0.05 * UM, 0.22 * UM], "Si"));
    s.structures.push(bx([-2.0 * UM, 0.05 * UM, 0.0], [2.0 * UM, 0.55 * UM, 0.22 * UM], "Si"));
    let y = region_nodes(&s, 1);
    assert!(has(&y, -0.05 * UM) && has(&y, 0.05 * UM));
    let n = cells_in(&y, -0.05 * UM, 0.05 * UM);
    assert!(n >= 3, "{n} cells in the gap");
    // symmetric structures: the mesh is mirror symmetric about y = 0
    let m = y.len();
    for k in 0..m {
        assert!((y[k] + y[m - 1 - k]).abs() <= 1e-21, "node {k}: {} vs {}", y[k], y[m - 1 - k]);
    }
    let rep = report::mesh_report(&s).unwrap();
    assert!(rep.reasons.iter().any(|r| r.rule == "feature" && r.detail.starts_with("gap")), "{:?}", rep.reasons);
}

#[test]
fn thirds_rule_at_metal_edges() {
    // a PEC strip 40 um wide over a ground plane, at 10 GHz
    let mut g = geo(3e-2);
    g.feature_cells = Some(4.0);
    let mut s = sim([-200e-6, -1e-3, -100e-6], [200e-6, 1e-3, 400e-6], g);
    s.structures.push(bx([-1.0, -1.0, -1.0], [1.0, 1.0, 0.0], "pec"));
    s.structures.push(bx([-20e-6, -2e-3, 100e-6], [20e-6, 2e-3, 102e-6], "pec"));
    let x = region_nodes(&s, 0);
    // no line on the strip edge, lines h/3 inside and 2h/3 outside it
    assert!(!has(&x, 20e-6), "a line on the edge");
    let i = x.iter().position(|&v| v > 20e-6).unwrap();
    let (inside, outside) = (x[i - 1], x[i]);
    let h = outside - inside;
    assert!(((20e-6 - inside) - h / 3.0).abs() < 1e-6 * h, "edge at {} of its cell", (20e-6 - inside) / h);
    // the 40 um strip gets at least feature_cells cells
    assert!(cells_in(&x, -20e-6, 20e-6) >= 3);
    // the strip is 2 um thick, thinner than two cells: its faces are plain lines
    // (or merged by the guard)
    let rep = report::mesh_report(&s).unwrap();
    assert!(rep.worst_grading <= 1.3 + 1e-9);
}

#[test]
fn conductor_skin_band() {
    // a resistive slab (sigma 1e6 S/m) at 1 GHz: skin depth 0.5 mm
    let mut s = sim([-0.02, -0.02, -0.02], [0.02, 0.02, 0.02], geo(0.3));
    s.media.push(crate::materials::Medium::conductor(1.0, 1e6).with_name("resistive"));
    s.structures.push(bx([-0.01, -1.0, -1.0], [0.01, 1.0, 1.0], "resistive"));
    let x = region_nodes(&s, 0);
    let d = 1.0 / (std::f64::consts::PI * 1e9 * 4e-7 * std::f64::consts::PI * 1e6).sqrt();
    // within one skin depth under the face the cells are at most d / 2 (+5 %)
    let worst = x.windows(2).filter(|w| w[0] >= 0.01 - d && w[1] <= 0.01).map(|w| w[1] - w[0]).fold(0.0, f64::max);
    assert!(worst <= 0.5 * d * 1.06, "cells of {worst:e} under the surface, skin depth {d:e}");
    // deep inside the conductor the cells are large again
    let mid = x.windows(2).filter(|w| w[1] > -1e-9 && w[0] < 1e-9).map(|w| w[1] - w[0]).fold(0.0, f64::max);
    assert!(mid > 4.0 * d, "cells of {mid:e} in the middle");
}

#[test]
fn two_d_and_symmetry_plane() {
    let mut g = geo_nodes(1.55 * UM);
    g.symmetry = [None, Some(0.0), None];
    let mut s = sim([-UM, -0.6 * UM, 0.0], [1.0 * UM, 1.4 * UM, 0.1 * UM], g).two_d(2, crate::spec::Polarization::Te);
    s.structures.push(bx([-2.0 * UM, 0.1 * UM, -1.0], [2.0 * UM, 0.32 * UM, 1.0], "Si"));
    let grid = s.build_grid().unwrap();
    assert_eq!(grid.n()[2], 1);
    let y = region_nodes(&s, 1);
    let i0 = y.iter().position(|&v| v == 0.0).expect("node on the plane");
    for k in 1..=i0 {
        assert_eq!(y[i0 - k], -y[i0 + k]);
    }
    assert!(has(&y, -0.1 * UM) && has(&y, -0.32 * UM));
}

#[test]
fn auto_meshes_are_unchanged() {
    // the Auto path is not touched: same nodes as graded_axis_about directly
    let auto = MeshSpec::Auto { wavelength: 1.55 * UM, steps_per_wavelength: 20.0, grading: 1.3, min_step: None, max_step: None, overrides: vec![], symmetry: [None; 3] };
    let mut s = Simulation::new([-UM; 3], [UM; 3], auto, Boundaries::all_pml(), 1e-13);
    s.structures.push(bx([-2.0 * UM, -0.25 * UM, 0.0], [2.0 * UM, 0.25 * UM, 0.22 * UM], "Si"));
    let g = s.build_grid().unwrap();
    // Auto's own rule: the Si step over the structure's extent (x: the whole axis)
    let st = 1.55 * UM / (3.476 * 20.0);
    let nodes = crate::grid::graded_axis_about(-UM, 1.0 * UM, None, 1.55 * UM / 20.0, &[(-UM, 1.0 * UM, st)], 1.3);
    assert_eq!(&g.x[12..g.x.len() - 12], &nodes[..]);
    let nodes = crate::grid::graded_axis_about(-UM, 1.0 * UM, None, 1.55 * UM / 20.0, &[(-0.25 * UM, 0.25 * UM, st)], 1.3);
    assert_eq!(&g.y[12..g.y.len() - 12], &nodes[..]);
}

#[test]
fn json_round_trip_and_defaults() {
    let j = r#"{"type": "geometry", "wavelength": 1.55e-6}"#;
    let m: MeshSpec = serde_json::from_str(j).unwrap();
    match &m {
        MeshSpec::Geometry(g) => {
            assert_eq!(g.steps_per_wavelength, 20.0);
            assert!(g.snap && g.metal_edges);
            assert_eq!(g.feature_cells, None);
            assert_eq!(g.feature_cells(), 3.0);
        }
        _ => panic!("not a geometry mesh"),
    }
    let back: MeshSpec = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
    assert_eq!(back, m);
    let r = r#"{"type": "geometry", "wavelength": 1e-6, "refine": [{"axis": "y", "min": 0, "max": 1e-7, "step": 1e-8}]}"#;
    let m: MeshSpec = serde_json::from_str(r).unwrap();
    if let MeshSpec::Geometry(g) = m {
        assert_eq!(g.refine[0].axis, 1);
    }
}


// -- scenes for the grading and sliver properties ------------------------------

fn metal_sheet(name: &str, axis: usize, pos: f64, min: [f64; 3], max: [f64; 3]) -> crate::rf::MetalSheet {
    crate::rf::MetalSheet { name: name.into(), axis, position: pos, min: Some(min), max: Some(max), polygon: None, conductivity: 0.0, thickness: 0.0, band: None }
}

fn rf_metal(name: &str, sigma: f64) -> crate::materials::Medium {
    crate::materials::Medium { pec: true, conductor: Some(crate::rf::Conductor { conductivity: sigma, band: None, conformal: false }), ..crate::materials::Medium::vacuum() }.with_name(name)
}

/// A microstrip line (eps 2.2, 0.794 mm substrate on a PEC wall, a strip
/// sheet 2.46 mm wide), meshed for `f`.
fn microstrip(g: GeometryMesh) -> Simulation {
    let (hs, w) = (0.794e-3, 2.46e-3);
    let mut b = Boundaries::all(crate::spec::Boundary::Pmc);
    b.z[0] = crate::spec::Boundary::Pec;
    b.x = [crate::spec::Boundary::Periodic, crate::spec::Boundary::Periodic];
    let mut s = Simulation::new([0.0, -6.0 * w, 0.0], [0.4e-3, 6.0 * w, 12.0 * hs], MeshSpec::Geometry(g), b, 1e-12);
    s.media.push(crate::materials::Medium::from_index(2.2f64.sqrt()).with_name("sub"));
    s.structures.push(bx([-1.0, -1.0, -1.0], [1.0, 1.0, hs], "sub"));
    s.metal_sheets.push(metal_sheet("strip", 2, hs, [-1.0, -w / 2.0, hs], [1.0, w / 2.0, hs]));
    s
}

/// A probe-fed patch: ground and patch sheets, a substrate box, a lumped port.
fn rf_patch(g: GeometryMesh) -> Simulation {
    let mm = 1e-3;
    let st = 1.524 * mm;
    let mut s = Simulation::new([-100.0 * mm, -100.0 * mm, -50.0 * mm], [100.0 * mm, 100.0 * mm, 100.0 * mm], MeshSpec::Geometry(g), Boundaries::all_pml(), 1e-9);
    s.media.push(crate::materials::Medium::from_index(3.38f64.sqrt()).with_name("sub"));
    s.structures.push(bx([-30.0 * mm, -30.0 * mm, 0.0], [30.0 * mm, 30.0 * mm, st], "sub"));
    s.metal_sheets.push(metal_sheet("ground", 2, 0.0, [-30.0 * mm, -30.0 * mm, 0.0], [30.0 * mm, 30.0 * mm, 0.0]));
    s.metal_sheets.push(metal_sheet("patch", 2, st, [-16.0 * mm, -20.0 * mm, st], [16.0 * mm, 20.0 * mm, st]));
    s.lumped_ports.push(crate::rf::LumpedPort {
        name: "probe".into(),
        min: [-6.0 * mm, 0.0, 0.0],
        max: [-6.0 * mm, 0.0, st],
        axis: 2,
        direction: crate::sources::Direction::Plus,
        resistance: 50.0,
        excite: false,
        signal: None,
        amplitude: 1.0,
        freqs: vec![2e9],
    });
    s
}

/// A cavity in a copper body (surface impedance), PEC walls outside.
fn copper_cavity(g: GeometryMesh) -> Simulation {
    let (a, b, c, w) = (22.86e-3, 10.16e-3, 30e-3, 3e-3);
    let mut s = Simulation::new([-w; 3], [a + w, b + w, c + w], MeshSpec::Geometry(g), Boundaries::all(crate::spec::Boundary::Pec), 1e-9);
    s.media.push(rf_metal("cu", 5.8e7));
    s.structures.push(bx([-2.0 * w; 3], [a + 2.0 * w, b + 2.0 * w, c + 2.0 * w], "cu"));
    s.structures.push(bx([0.0; 3], [a, b, c], "vacuum"));
    s
}

/// A silicon wire, a 40 nm nitride film and a PEC strip (the CFL scene).
fn film_scene(g: GeometryMesh) -> Simulation {
    let mut s = sim([-0.6 * UM, -0.6 * UM, -0.4 * UM], [0.6 * UM, 0.6 * UM, 0.6 * UM], g);
    s.structures.push(bx([-2.0 * UM, -0.2 * UM, -0.11 * UM], [2.0 * UM, 0.2 * UM, 0.11 * UM], "Si"));
    s.structures.push(bx([-2.0 * UM, -2.0 * UM, 0.2 * UM], [2.0 * UM, 2.0 * UM, 0.24 * UM], "Si3N4"));
    s.structures.push(bx([-0.3 * UM, -0.5 * UM, 0.4 * UM], [0.3 * UM, -0.3 * UM, 0.45 * UM], "pec"));
    s
}

/// Electrodes on a thin film with a resistive (skin band) or PEC metal.
fn electrodes(g: GeometryMesh, metal: &str) -> Simulation {
    let mut s = sim([-60.0 * UM, -60.0 * UM, -10.0 * UM], [60.0 * UM, 60.0 * UM, 20.0 * UM], g);
    s.media.push(crate::materials::Medium::conductor(1.0, 4.1e7).with_name("gold"));
    s.media.push(crate::materials::Medium::from_index(5.0).with_name("ln"));
    s.structures.push(bx([-1.0, -1.0, -1.0], [1.0, 1.0, -4.7 * UM], "Si"));
    s.structures.push(bx([-1.0, -1.0, -4.7 * UM], [1.0, 1.0, 0.0], "SiO2"));
    s.structures.push(bx([-1.0, -1.0, 0.0], [1.0, 1.0, 0.6 * UM], "ln"));
    for (y0, y1) in [(-5.0 * UM, 5.0 * UM), (10.0 * UM, 40.0 * UM), (-40.0 * UM, -10.0 * UM)] {
        s.structures.push(bx([-1.0, y0, 0.6 * UM], [1.0, y1, 1.4 * UM], metal));
    }
    s
}

/// Deterministic scatter of boxes of several media, some of them metal.
fn random_scene(seed: u64, g: GeometryMesh) -> Simulation {
    let mut st = seed;
    let mut rnd = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut s = sim([-2.0 * UM; 3], [2.0 * UM; 3], g);
    let media = ["Si", "SiO2", "Si3N4", "pec"];
    for _ in 0..(3 + (seed % 5) as usize) {
        let mut mn = [0.0; 3];
        let mut mx = [0.0; 3];
        for a in 0..3 {
            let c = 4.0 * UM * (rnd() - 0.5);
            let w = UM * (0.02 + 1.5 * rnd() * rnd());
            mn[a] = c - w / 2.0;
            mx[a] = c + w / 2.0;
        }
        let m = media[(rnd() * 4.0) as usize % 4];
        s.structures.push(bx(mn, mx, m));
    }
    s
}

fn scenes() -> Vec<(String, Simulation)> {
    let mut out = vec![];
    for &gr in &[1.1, 1.2, 1.3, 1.5, 2.0] {
        for fl in [FaceLines::Centre, FaceLines::Node, FaceLines::Free] {
            let g = |wl: f64| GeometryMesh { wavelength: wl, grading: gr, face_lines: fl, ..Default::default() };
            let tag = format!("grading {gr} {fl:?}");
            out.push((format!("film {tag}"), film_scene(GeometryMesh { steps_per_wavelength: 12.0, ..g(1.0 * UM) })));
            out.push((format!("microstrip {tag}"), microstrip(g(3e-2))));
            out.push((format!("microstrip fc12 {tag}"), microstrip(GeometryMesh { feature_cells: Some(12.0), ..g(1.5e-2) })));
            out.push((format!("patch {tag}"), rf_patch(g(0.1))));
            out.push((format!("copper cavity {tag}"), copper_cavity(g(0.03))));
            out.push((format!("electrodes pec {tag}"), electrodes(g(3e-3), "pec")));
            out.push((format!("electrodes gold {tag}"), electrodes(g(3e-3), "gold")));
            out.push((format!("electrodes guard {tag}"), electrodes(GeometryMesh { min_step: Some(0.2 * UM), ..g(3e-3) }, "gold")));
            for seed in 0..6 {
                out.push((format!("random {seed} {tag}"), random_scene(seed, g(1.55 * UM))));
            }
        }
    }
    out
}

#[test]
fn grading_bound_and_no_slivers_over_all_scenes() {
    let mut worst_ratio_seen: f64 = 0.0;
    let mut smallest_fraction: f64 = f64::INFINITY;
    for (name, s) in scenes() {
        let MeshSpec::Geometry(g) = &s.mesh else { unreachable!() };
        let media = s.media_table().unwrap();
        let (builds, _, _) = build_geometry(&s, g, &media).unwrap();
        for (a, b) in builds.iter().enumerate() {
            let Some(b) = b else { continue };
            let n = &b.lines.nodes;
            let (r, i) = lines::worst_grading(n);
            assert!(r <= g.grading + 1e-9, "{name}: axis {a}: neighbour ratio {r} > {} at {:e} after {} passes", g.grading, n[i], b.lines.passes);
            worst_ratio_seen = worst_ratio_seen.max(r / g.grading);
            // no cell below half of the local target cell (the spacing
            // function with the final targets), except between two hard
            // lines (region ends, sheet planes, port ends, user lines) that
            // the simulation itself puts closer than that
            let hard: Vec<f64> = b.lines.fixed.iter().filter(|f| f.hard).map(|f| f.x).collect();
            for w in n.windows(2) {
                let h = lines::spacing_at(&b.plan, &b.lines.targets, 0.5 * (w[0] + w[1])).0;
                let frac = (w[1] - w[0]) / h;
                if hard.contains(&w[0]) && hard.contains(&w[1]) {
                    continue;
                }
                smallest_fraction = smallest_fraction.min(frac);
                assert!(frac >= 0.5 - 1e-6, "{name}: axis {a}: cell {:e} at {:e} is {frac} of the local target {h:e}", w[1] - w[0], w[0]);
            }
        }
    }
    eprintln!("worst ratio / grading {worst_ratio_seen:.6}, smallest cell / local target {smallest_fraction:.3}");
}

#[test]
fn broad_pec_faces_get_lines_that_hold_them() {
    // a PEC ground block under a substrate, a closed copper block above it
    // (both thicker than two cells and wider than two along x and y)
    let mut s = sim([-20e-3, -20e-3, -5e-3], [20e-3, 20e-3, 10e-3], geo(0.1));
    s.media.push(crate::materials::Medium::from_index(2.0).with_name("sub"));
    s.media.push(rf_metal("cu", 5.8e7));
    s.structures.push(bx([-1.0, -1.0, -1.0], [1.0, 1.0, -1.6e-3], "pec"));
    s.structures.push(bx([-1.0, -1.0, -1.6e-3], [1.0, 1.0, 0.0], "sub"));
    s.structures.push(bx([-15e-3, -15e-3, 4e-3], [15e-3, 15e-3, 1.0], "cu"));
    let z = region_nodes(&s, 2);
    let h = |x: f64| {
        let i = z.iter().position(|&v| v > x).unwrap();
        z[i] - z[i - 1]
    };
    // the plain PEC block holds [min, max): its upper face's line sits a
    // tiny step inside, so the samples on it are held
    assert!(z.iter().any(|&v| v < -1.6e-3 && v > -1.6e-3 - 1e-3 * h(-1.6e-3)), "{z:?}");
    // the closed body: a line on its face
    assert!(has(&z, 4e-3));
    let rep = report::mesh_report(&s).unwrap();
    assert!(rep.reasons.iter().any(|r| r.rule == "metal face"));
}

#[test]
fn feature_cells_grow_with_the_resolution_by_default() {
    let g = |spw: f64, fc: Option<f64>| GeometryMesh { wavelength: 1e-6, steps_per_wavelength: spw, feature_cells: fc, ..Default::default() };
    // max(3, round(3 spw / 20)); a value given is used as given
    for (spw, want) in [(8.0, 3.0), (10.0, 3.0), (20.0, 3.0), (23.0, 3.0), (24.0, 4.0), (40.0, 6.0), (80.0, 12.0)] {
        assert_eq!(g(spw, None).feature_cells(), want, "{spw} cells per wavelength");
    }
    assert_eq!(g(80.0, Some(3.0)).feature_cells(), 3.0);
    assert_eq!(g(10.0, Some(0.0)).feature_cells(), 0.0);
    // the default stays off the JSON, a given value is written
    let j = serde_json::to_string(&MeshSpec::Geometry(g(40.0, None))).unwrap();
    assert!(!j.contains("feature_cells"), "{j}");
    let j = serde_json::to_string(&MeshSpec::Geometry(g(40.0, Some(5.0)))).unwrap();
    assert!(j.contains("\"feature_cells\":5.0"), "{j}");
    // a 60 nm film at 40 cells per wavelength gets six cells across, at 20 three
    for (spw, cells) in [(20.0, 3), (40.0, 6)] {
        let mut s = sim([-UM, -UM, -UM], [UM, UM, UM], GeometryMesh { wavelength: 1.55 * UM, steps_per_wavelength: spw, face_lines: FaceLines::Node, ..Default::default() });
        s.structures.push(bx([-2.0 * UM, -2.0 * UM, 0.30 * UM], [2.0 * UM, 2.0 * UM, 0.36 * UM], "Si3N4"));
        let z = region_nodes(&s, 2);
        assert_eq!(cells_in(&z, 0.30 * UM, 0.36 * UM), cells, "{spw} cells per wavelength");
    }
}

#[test]
fn polygon_sheet_inner_edges_and_sheet_port_plane() {
    // the measured patch of the RF benchmarks: patch and feed line as one
    // polygon, against the same metal as two rectangles; an edge-fed port on
    // the plane y = -20 mm, where the line ends
    let mm = 1e-3;
    let (pw, pl, lw, lx, st, yp) = (12.45 * mm, 16.0 * mm, 2.46 * mm, 2.09 * mm, 0.794 * mm, -20.0 * mm);
    let outline = vec![[0.0, 0.0], [lx, 0.0], [lx, yp], [lx + lw, yp], [lx + lw, 0.0], [pw, 0.0], [pw, pl], [0.0, pl]];
    let scene = |polygon: bool, spw: f64| -> Simulation {
        let g = GeometryMesh { wavelength: crate::constants::C0 / 14e9, steps_per_wavelength: spw, ..Default::default() };
        let mut b = Boundaries::all_pml();
        b.z[0] = crate::spec::Boundary::Pec;
        let mut s = Simulation::new([-12.0 * mm, yp - mm, 0.0], [pw + 12.0 * mm, pl + 12.0 * mm, 12.0 * mm], MeshSpec::Geometry(g), b, 1e-9);
        s.media.push(crate::materials::Medium::from_index(2.2f64.sqrt()).with_name("sub"));
        s.structures.push(bx([-1.0, -1.0, 0.0], [1.0, 1.0, st], "sub"));
        if polygon {
            let mut sh = metal_sheet("patch", 2, st, [0.0; 3], [0.0; 3]);
            (sh.min, sh.max, sh.polygon) = (None, None, Some(outline.clone()));
            s.metal_sheets.push(sh);
        } else {
            s.metal_sheets.push(metal_sheet("patch", 2, st, [0.0, 0.0, st], [pw, pl, st]));
            s.metal_sheets.push(metal_sheet("line", 2, st, [lx, yp, st], [lx + lw, 0.0, st]));
        }
        s.lumped_ports.push(crate::rf::LumpedPort {
            name: "feed".into(),
            min: [lx, yp, 0.0],
            max: [lx + lw, yp, st],
            axis: 2,
            direction: crate::sources::Direction::Plus,
            resistance: 50.0,
            excite: false,
            signal: None,
            amplitude: 1.0,
            freqs: vec![8e9],
        });
        s
    };
    for spw in [20.0, 40.0] {
        let (p, r) = (scene(true, spw), scene(false, spw));
        for a in 0..3 {
            assert_eq!(region_nodes(&p, a), region_nodes(&r, a), "axis {a} at {spw} cells per wavelength: the polygon's inner edges get the rectangles' lines");
        }
        // the thirds rule at the feed line's sides: a line a third of a cell inside
        let x = region_nodes(&p, 0);
        for (edge, side) in [(lx, 1.0), (lx + lw, -1.0)] {
            let i = x.iter().position(|&v| v > edge).unwrap();
            let h = x[i] - x[i - 1];
            let inside = if side > 0.0 { x[i] - edge } else { edge - x[i - 1] };
            assert!((inside / h - 1.0 / 3.0).abs() < 1e-6, "edge {edge:e}: {inside:e} of {h:e}");
        }
        // the port plane is a mesh line
        assert!(has(&region_nodes(&p, 1), yp), "no line on the port plane at {spw} cells per wavelength");
    }
}

// -- adaptive indicator ---------------------------------------------------------

/// A one-frequency field of component `c` on `grid`, `f(position)` at every
/// sample of the grid's cells.
fn field_of(grid: &crate::grid::Grid, c: crate::grid::Component, f: &dyn Fn([f64; 3]) -> f64) -> crate::results::ComplexField {
    let n = grid.n();
    let mut re = vec![];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                re.push(f(grid.position3(c, [i, j, k])) as crate::Real);
            }
        }
    }
    let im = vec![0.0; re.len()];
    crate::results::ComplexField { comp: c.name().into(), origin: [0; 3], dims: [1, n[0], n[1], n[2]], re, im }
}

#[test]
fn indicator_weighs_e_and_h_alike_and_is_second_order() {
    use crate::grid::{Component, Grid};
    use crate::results::DftResult;
    use adapt::{Indicator, indicator};
    let k = std::f64::consts::TAU / 1.0;
    let total = |h: f64, comps: &[Component]| {
        let n = (4.0 / h).round() as usize;
        let g = Grid::uniform([0.0; 3], [n, 1, 1], [h, 1.0, 1.0]);
        let fields = comps.iter().map(|&c| field_of(&g, c, &|p| (k * p[0]).sin())).collect();
        let d = DftResult { freqs: vec![1.0], fields, stride: 0 };
        let e = indicator(&g, &d, Indicator::Restriction, Some(2), None);
        e[0].iter().sum::<f64>()
    };
    // E and eta0 H (what the engine stores) count alike: the same field in
    // either gives the same share
    let (te, th) = (total(0.05, &[Component::Ey]), total(0.05, &[Component::Hz]));
    assert!((te / th - 1.0).abs() < 0.05, "E {te:.3e} vs H {th:.3e}");
    // the restriction divided by the spacing: h^2 |f''|^2 / 4 per unit
    // energy, i.e. (k h)^2 k^2 / 4, quartered by halving the cells
    let (t1, t2) = (total(0.05, &[Component::Ey]), total(0.025, &[Component::Ey]));
    let want = (k * 0.05).powi(2) * k * k / 4.0;
    assert!((t1 / want - 1.0).abs() < 0.05, "{t1:.4e} vs {want:.4e}");
    assert!((t1 / t2 - 4.0).abs() < 0.2, "ratio {}", t1 / t2);
}

#[test]
fn indicator_leaves_out_stencils_across_media_and_weighs_by_permittivity() {
    use crate::grid::Component;
    use crate::materials::Medium;
    use crate::results::DftResult;
    use adapt::{Indicator, SampleMedia, indicator};
    // a dielectric (eps 4) over x > 0.5 um; the normal component jumps there
    let mut s = Simulation::new([0.0, 0.0, 0.0], [1.0 * UM, 0.1 * UM, 0.1 * UM], MeshSpec::Uniform { dx: [0.02 * UM; 3] }, Boundaries::all(crate::spec::Boundary::Pec), 1e-14);
    s.media.push(Medium { eps: [4.0; 3], ..Medium::vacuum() }.with_name("d"));
    s.structures.push(bx([0.5 * UM, -1.0, -1.0], [2.0, 1.0, 1.0], "d"));
    let g = s.build_grid().unwrap();
    let media = SampleMedia::new(&s, &g, &[Component::Ey, Component::Ex]).unwrap();
    // Ey (tangential to the x planes): a jump at the interface only
    let step = |p: [f64; 3]| if p[0] < 0.5 * UM { 1.0 } else { 0.25 };
    let d = DftResult { freqs: vec![1.0], fields: vec![field_of(&g, Component::Ey, &step)], stride: 0 };
    let plain = indicator(&g, &d, Indicator::Restriction, None, None);
    let with = indicator(&g, &d, Indicator::Restriction, None, Some(&media));
    assert!(plain[0].iter().sum::<f64>() > 0.0);
    assert_eq!(with[0].iter().sum::<f64>(), 0.0, "the stencils across the interface are left out");
    let jump = indicator(&g, &d, Indicator::Jump, None, Some(&media));
    assert_eq!(jump[0].iter().sum::<f64>(), 0.0);
    // a smooth field on both sides: the dielectric's samples weigh eps = 4
    // times as much as the vacuum's, in the shares and in the energy
    let k = std::f64::consts::TAU / (0.3 * UM);
    let wave = |p: [f64; 3]| (k * p[0]).sin();
    let d = DftResult { freqs: vec![1.0], fields: vec![field_of(&g, Component::Ey, &wave)], stride: 0 };
    let e = indicator(&g, &d, Indicator::Restriction, None, Some(&media));
    let n = e[0].len();
    let (lo, hi): (f64, f64) = (e[0][2..n / 2 - 2].iter().sum(), e[0][n / 2 + 2..n - 2].iter().sum());
    assert!((hi / lo - 4.0).abs() < 0.4, "dielectric / vacuum shares {}", hi / lo);
}

#[test]
fn ringdown_starts_when_the_sources_end() {
    use crate::grid::Component;
    use crate::monitors::Monitor;
    use crate::sources::{Source, TimeSignal};
    use adapt::{FIELD_MONITOR, pass_simulation_from, ringdown_start};
    let mut s = sim([0.0; 3], [2.0 * UM; 3], geo(1.55 * UM));
    s.run_time = 1e-12;
    let sig = TimeSignal::gaussian(2e14, 2e13);
    let end = sig.end_time();
    s.sources.push(Source::PointDipole { name: "d".into(), position: [UM; 3], polarization: Component::Ez, signal: sig, amplitude: 1.0 });
    assert_eq!(ringdown_start(&s).unwrap(), end);
    let m = geo(1.55 * UM);
    let p = pass_simulation_from(&s, &m, 2e14, Some(end));
    let Some(Monitor::DftField { apodization, freqs, .. }) = p.monitors.iter().find(|x| x.name() == FIELD_MONITOR) else { panic!("no indicator monitor") };
    assert_eq!(apodization.start, Some(end));
    assert_eq!(freqs, &vec![2e14]);
    // a run that ends before the ring-down: refused
    s.run_time = 1.1 * end;
    assert!(ringdown_start(&s).is_err());
}

#[test]
fn perfect_conductor_out_to_a_wall_is_no_feature() {
    use crate::spec::Boundary;
    // a cavity in a metal block that fills the region out to its PEC walls
    let cavity = |metal: crate::materials::Medium, spw: f64| -> Simulation {
        let (a, w) = (20e-3, 3e-3);
        let g = GeometryMesh { wavelength: 30e-3, steps_per_wavelength: spw, ..Default::default() };
        let mut s = Simulation::new([-w; 3], [a + w; 3], MeshSpec::Geometry(g), Boundaries::all(Boundary::Pec), 1e-9);
        s.media.push(metal);
        s.structures.push(bx([-1.0; 3], [1.0; 3], "m"));
        s.structures.push(bx([0.0; 3], [a; 3], "vacuum"));
        s
    };
    let pec = rf_metal("m", 0.0);
    let sibc = rf_metal("m", 5.8e7);
    for (spw, want) in [(20.0, 2), (40.0, 4)] {
        let n = region_nodes(&cavity(pec.clone(), spw), 0);
        // the 3 mm wall: two cells, or the default cells where they are
        // smaller (0.75 mm at 40), not the feature cells (3, 6)
        assert_eq!(cells_in(&n, -3e-3, 0.0), want, "spw {spw}: {:?}", &n[..6]);
        // the surface-impedance body keeps its feature cells
        let fc = GeometryMesh { steps_per_wavelength: spw, ..Default::default() }.feature_cells() as usize;
        let n = region_nodes(&cavity(sibc.clone(), spw), 0);
        assert_eq!(cells_in(&n, -3e-3, 0.0), fc, "spw {spw}");
    }
    // a hollow perfect conductor in open space: its walls stay features
    let (a, w) = (20e-3, 3e-3);
    let g = GeometryMesh { wavelength: 30e-3, steps_per_wavelength: 40.0, ..Default::default() };
    let mut s = Simulation::new([-3.0 * w; 3], [a + 3.0 * w; 3], MeshSpec::Geometry(g), Boundaries::all_pml(), 1e-9);
    s.media.push(pec.clone());
    s.structures.push(bx([-w; 3], [a + w; 3], "m"));
    s.structures.push(bx([0.0; 3], [a; 3], "vacuum"));
    let n = region_nodes(&s, 0);
    assert_eq!(cells_in(&n, -3e-3, 0.0), 6);
}
