//! Gates, circuits, detectors, sources and the end-to-end JSON document.

use crate::circuit::{Component, Model, clements};
use crate::linalg::{Rng, haar_unitary};
use crate::spectral::Grid;
use crate::{C64, Mat};
use std::f64::consts::PI;

use super::Suite;

pub(super) fn cases(s: &mut Suite, rng: &mut Rng) {
    // -------------------------------------------------------------- gates
    {
        use crate::gates::{characterise, library::*};
        let r = characterise(&cnot_postselected(None, None)).unwrap();
        s.case(
            "gates",
            "post-selected CNOT (Ralph et al. 2002): success 1/9",
            1e-12,
            || (r.success_probability, 1.0 / 9.0),
        );
        s.case(
            "gates",
            "post-selected CNOT: process fidelity 1",
            1e-12,
            || (r.process_fidelity.unwrap(), 1.0),
        );
        let n = characterise(&nls()).unwrap();
        s.case(
            "gates",
            "KLM nonlinear sign gate: success 1/4",
            1e-12,
            || (n.success_probability, 0.25),
        );
        s.case(
            "gates",
            "KLM nonlinear sign gate: fidelity 1",
            1e-12,
            || (n.process_fidelity.unwrap(), 1.0),
        );
        let f1 = characterise(&fusion_type1()).unwrap();
        s.case(
            "gates",
            "type-I fusion (Browne-Rudolph): success 1/2",
            1e-12,
            || (f1.success_probability, 0.5),
        );
        s.case(
            "gates",
            "type-I fusion: fidelity 1 with feed-forward",
            1e-12,
            || (f1.process_fidelity.unwrap(), 1.0),
        );
        let f2 = characterise(&fusion_type2(None, None)).unwrap();
        s.case(
            "gates",
            "type-II fusion: success 1/2 over the logical basis",
            1e-12,
            || (f2.success_probability, 0.5),
        );
        let (bs, be) = bsm_statistics(&bsm_circuit(None, None), None).unwrap();
        s.case(
            "gates",
            "dual-rail Bell-state measurement: success 1/2",
            1e-12,
            || (bs, 0.5),
        );
        s.case(
            "gates",
            "dual-rail Bell-state measurement: error 0",
            1e-12,
            || (be, 0.0),
        );
        let (pg, fg) = ghz3_from_bell_pairs().unwrap();
        s.case(
            "gates",
            "GHZ-3 from two Bell pairs by type-I fusion: success 1/2",
            1e-12,
            || (pg, 0.5),
        );
        s.case(
            "gates",
            "GHZ-3 from two Bell pairs: fidelity 1",
            1e-12,
            || (fg, 1.0),
        );
        let bs_d = crate::detectors::Detector::threshold().with_efficiency(0.9);
        let (bse, _) = bsm_statistics(
            &bsm_circuit(None, None),
            Some(&[bs_d.clone(), bs_d.clone(), bs_d.clone(), bs_d]),
        )
        .unwrap();
        s.case(
            "gates",
            "Bell measurement with threshold detectors of efficiency 0.9: success 0.9^2 / 2",
            1e-12,
            || (bse, 0.81 / 2.0),
        );
    }
    // ------------------------------------------------------------ circuits
    {
        let u = haar_unitary(6, rng);
        let d = clements(&u).unwrap();
        s.case(
            "circuits",
            "Clements decomposition of a 6x6 Haar unitary: reconstruction error",
            1e-9,
            || (crate::linalg::dist(&d.unitary(), &u), 0.0),
        );
        let bs = Component::from(Model::BeamSplitter {
            cross: 0.5,
            loss_db: 0.0,
            dcross_df: 0.0,
            f0: 0.0,
        });
        s.case(
            "circuits",
            "Clements mesh built from 50:50 couplers and phase shifters reproduces U",
            1e-9,
            || {
                (
                    crate::linalg::dist(&d.to_circuit(&bs).transfer(1.9e14).unwrap(), &u),
                    0.0,
                )
            },
        );
        // all-pass ring analytic transmission on resonance: ((r - a)/(1 - r a))^2
        let f0 = crate::circuit::C0 / 1.55e-6;
        let (kap2, loss, len, neff) = (0.08f64, 300.0, 120e-6, 2.0);
        let ring = Component::from(Model::RingAllPass {
            length: len,
            neff,
            ng: Some(neff),
            kappa2: kap2,
            loss_db_per_m: loss,
            f0,
        });
        // a resonance: neff f L / c integer
        let m = (neff * f0 * len / crate::circuit::C0).round();
        let fres = m * crate::circuit::C0 / (neff * len);
        let a = 10f64.powf(-loss * len / 20.0);
        let rr = (1.0 - kap2).sqrt();
        s.case(
            "circuits",
            "all-pass ring transmission on resonance = ((r - a)/(1 - r a))^2",
            1e-12,
            || {
                (
                    ring.transfer(fres).unwrap()[(0, 0)].norm_sqr(),
                    ((rr - a) / (1.0 - rr * a)).powi(2),
                )
            },
        );
        let (k2, a2) =
            crate::circuit::ring_from_resonance(f0, 1e5, None, Some(0.5), 200e9).unwrap();
        s.case(
            "circuits",
            "ring from resonance data, critical coupling (escape 1/2): kappa^2 = 1 - a^2",
            1e-12,
            || (k2, 1.0 - a2 * a2),
        );
    }
    // ------------------------------------------------------------ detectors
    {
        let d = crate::detectors::Detector::threshold().with_efficiency(0.7);
        s.case(
            "detectors",
            "threshold detector, 3 photons, efficiency 0.7: P(click) = 1 - 0.3^3",
            1e-12,
            || (d.p(1, 3), 1.0 - 0.3f64.powi(3)),
        );
        let m = crate::detectors::Detector {
            efficiency: 1.0,
            dark_mean: 0.0,
            resolution: crate::detectors::Resolution::Multiplexed { bins: 2 },
        };
        s.case(
            "detectors",
            "2-bin multiplexed detector, 2 photons: P(2 clicks) = 1/2",
            1e-12,
            || (m.p(2, 2), 0.5),
        );
        let dk = crate::detectors::Detector::ideal().with_dark_probability(0.01);
        s.case(
            "detectors",
            "dark counts: P(0 | 0 photons) = 1 - p_dark",
            1e-12,
            || (dk.p(0, 0), 0.99),
        );
    }
    // -------------------------------------------------------------- sources
    {
        let fsr = 200e9;
        let f0 = 1.934e14;
        let ring = crate::sources::RingSfwm {
            f_pump: f0,
            f_signal: f0 + fsr,
            f_idler: f0 - fsr,
            q_pump: 2e5,
            q_signal: 2e5,
            q_idler: 2e5,
            escape_pump: 0.7,
            escape_signal: 0.7,
            escape_idler: 0.7,
            length: 2.2e-4,
            ng: 1.9,
            gamma: 1.0,
        };
        let pulse = crate::sources::Pulse {
            energy: 1e-12,
            duration: 0.4e-9,
            detuning: 0.0,
        };
        let jsa = ring.jsa(&pulse, 161, 16.0).unwrap();
        let td = ring.pairs_time_domain(&pulse, 40000);
        s.case(
            "sources",
            "SFWM ring: pairs per pulse from the JSA vs the time-domain integral (relative)",
            0.01,
            || ((jsa.mean_pairs - td).abs() / td, 0.0),
        );
        let long = crate::sources::Pulse {
            energy: 1e-12,
            duration: 8e-9,
            detuning: 0.0,
        };
        let tau = long.duration / (2.0 * (2.0f64.ln()).sqrt());
        let p_peak = long.energy / (PI.sqrt() * tau);
        let cw = ring.cw_pair_rate(p_peak) * tau * (PI / 2.0).sqrt();
        s.case("sources", "SFWM ring: long-pulse limit = CW pair rate (Langevin low-gain flux) x duration (relative)", 0.02, || ((ring.pairs_time_domain(&long, 40000) - cw).abs() / cw, 0.0));
        // the best purity a single ring with equal linewidths reaches with a Gaussian pump
        // is about 0.92 (Helt, Yang, Liscidini, Sipe, Opt. Lett. 35, 3006 (2010)); scan the pulse duration
        let kap = PI * f0 / 2e5;
        let best = [0.02, 0.04, 0.07, 0.1, 0.15, 0.3]
            .iter()
            .map(|x| {
                let pl = crate::sources::Pulse {
                    energy: 1e-12,
                    duration: x / kap,
                    detuning: 0.0,
                };
                ring.jsa(&pl, 121, 20.0).unwrap().schmidt().purity
            })
            .fold(0.0, f64::max);
        s.case(
            "sources",
            "SFWM ring, equal linewidths, Gaussian pump: best purity over durations = 0.92",
            0.01,
            || (best, 0.92),
        );
        // heralded statistics: single-mode TMSV marginal g2 = 2
        let mut single = jsa.clone();
        single.amp = Mat::zeros(3, 3);
        single.amp[(1, 1)] = C64::new(1.0, 0.0);
        single.grid_s = Grid::internal(3);
        single.grid_i = Grid::internal(3);
        single.mean_pairs = 0.05;
        let h = crate::sources::heralded_statistics(&single, 4, 1.0, 1.0, 0.0, 0.0);
        s.case(
            "sources",
            "single-Schmidt-mode pair source: unheralded g2 = 2",
            1e-9,
            || (h.g2_marginal, 2.0),
        );
        s.case(
            "sources",
            "single-mode pair source with an ideal threshold herald: heralding efficiency 1",
            1e-12,
            || (h.heralding_efficiency, 1.0),
        );
        s.case(
            "sources",
            "single-mode pair source, threshold herald: heralded g2 = 2 mu / (1 + mu)",
            1e-9,
            || (h.g2_heralded, 2.0 * 0.05 / 1.05),
        );
        let e = crate::sources::Emitter {
            f0: 3.3e14,
            t1: 100e-12,
            gamma_star: 2e9,
            p1: 1.0,
            p2: 0.0,
        };
        let fw = 1.0 / (2.0 * PI * e.t2());
        let grid = Grid::uniform(e.f0, 400.0 * fw, 801);
        let ph = e.photon(0, &grid, 600);
        s.case(
            "sources",
            "emitter with pure dephasing: photon purity = T2/(2 T1) (Bylander 2003)",
            0.02,
            || (ph.purity(&grid), e.indistinguishability()),
        );
        s.case(
            "sources",
            "emitter two-photon admixture p2 = 0.01: g2 = 2 p2 / (p1 + 2 p2)^2",
            1e-12,
            || {
                (
                    crate::sources::Emitter {
                        p1: 0.98,
                        p2: 0.01,
                        ..e.clone()
                    }
                    .g2(),
                    0.02 / 1.0,
                )
            },
        );
    }
    // ------------------------------------------------------------- end-to-end document
    {
        let doc = serde_json::json!({
            "circuit": {"kind": "modes", "modes": 2, "elements": [{"modes": [0, 1], "model": "beam_splitter", "cross": 0.5}]},
            "tasks": [{"type": "fock", "input": {"1,1": [1.0, 0.0]}, "measure": [1, 200]}]
        });
        let r = crate::spec::run(&doc, std::path::Path::new("."), &mut |_| {}).unwrap();
        s.case(
            "spec",
            "JSON document: qINTERCONNECT-style mask [1, 200] on HOM output: P = 0",
            1e-14,
            || {
                (
                    r["results"][0]["probability_of_success"].as_f64().unwrap(),
                    0.0,
                )
            },
        );
    }
}
