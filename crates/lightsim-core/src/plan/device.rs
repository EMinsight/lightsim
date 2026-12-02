//! Device-independent preparation of a [`Plan`] for the fused GPU step,
//! shared by the CUDA backend (`lightsim-cuda`) and the portable backend
//! (`lightsim-wgpu`): the per-cell material table, the width of its index,
//! and the E sources equivalent to the H sources. Pure functions of the
//! plan; each backend uploads the results in its own layout.
//!
//! Single precision only (the GPU backends do not build against an `f64`
//! core).

use super::{BC_BLOCH, BC_MIRROR, BC_PERIODIC, GhostRule, Injection, Plan};
use crate::Component;
use rayon::prelude::*;
use std::collections::HashMap;

/// Per-cell material index and coefficient table [cbx, cby, cbz, cax, cay,
/// caz] (six floats per row) from the plan's storage-layout arrays. Rows
/// are numbered in order of first occurrence in storage order.
pub fn material_table(plan: &Plan) -> (Vec<u32>, Vec<f32>) {
    let len = plan.storage_len();
    let plane = plan.plane();
    let ca = plan.ca.as_ref();
    let key = |s: usize| -> [u32; 6] {
        let c = |a: usize| ca.map(|v| v[a][s]).unwrap_or(1.0);
        [plan.cb[0][s].to_bits(), plan.cb[1][s].to_bits(), plan.cb[2][s].to_bits(), c(0).to_bits(), c(1).to_bits(), c(2).to_bits()]
    };
    // per plane: local unique keys (run-length cached), then merge
    let nplanes = len / plane;
    let locals: Vec<(Vec<[u32; 6]>, Vec<u32>)> = (0..nplanes)
        .into_par_iter()
        .map(|p| {
            let mut keys: Vec<[u32; 6]> = vec![];
            let mut map: HashMap<[u32; 6], u32> = HashMap::new();
            let mut idx = vec![0u32; plane];
            let mut last_k = [u32::MAX; 6];
            let mut last_i = 0u32;
            for (o, slot) in idx.iter_mut().enumerate() {
                let k = key(p * plane + o);
                if k == last_k {
                    *slot = last_i;
                    continue;
                }
                let id = *map.entry(k).or_insert_with(|| {
                    keys.push(k);
                    (keys.len() - 1) as u32
                });
                last_k = k;
                last_i = id;
                *slot = id;
            }
            (keys, idx)
        })
        .collect();
    let mut gmap: HashMap<[u32; 6], u32> = HashMap::new();
    let mut gkeys: Vec<[u32; 6]> = vec![];
    let remaps: Vec<Vec<u32>> = locals
        .iter()
        .map(|(keys, _)| {
            keys.iter()
                .map(|k| {
                    *gmap.entry(*k).or_insert_with(|| {
                        gkeys.push(*k);
                        (gkeys.len() - 1) as u32
                    })
                })
                .collect()
        })
        .collect();
    let mut mat = vec![0u32; len];
    mat.par_chunks_mut(plane).zip(locals.par_iter()).zip(remaps.par_iter()).for_each(|((out, (_, idx)), rm)| {
        for (o, v) in out.iter_mut().zip(idx.iter()) {
            *o = rm[*v as usize];
        }
    });
    let tab: Vec<f32> = gkeys.iter().flat_map(|k| k.iter().map(|b| f32::from_bits(*b))).collect();
    (mat, tab)
}

/// The kernels' `mat_mode` for a table of `n_materials` rows: the narrowest
/// index width that holds it (0 = one material, no per-cell array; 1 = u8,
/// 2 = u16, 4 = u32).
pub fn mat_mode(n_materials: usize) -> u32 {
    if n_materials <= 1 {
        0
    } else if n_materials <= 256 {
        1
    } else if n_materials <= 65536 {
        2
    } else {
        4
    }
}

/// E corrections equivalent to the H injections (the discrete curl of the
/// H correction), or why there are none (an injection at a slab boundary or
/// in or next to a PML region). `bloch_wrap`: an injection whose curl
/// crosses a Bloch boundary gets the Bloch phase (complex coefficients
/// only); without it such an injection is refused.
pub fn derived_e_injections(plan: &Plan, bloch_wrap: bool) -> Result<Vec<Injection>, String> {
    let (nxl, ny, nz) = (plan.nxl, plan.ny(), plan.nz());
    let plane = ny * nz;
    let n = [nxl, ny, nz];
    let lo_rule = |a: usize| -> u32 {
        match a {
            0 => match plan.ghost_h_lo {
                GhostRule::Periodic { .. } => BC_PERIODIC,
                GhostRule::Mirror { .. } => BC_MIRROR,
                GhostRule::Neighbor => 99,
                GhostRule::Zero => 0,
            },
            1 => plan.bc_y[0],
            _ => plan.bc_z[0],
        }
    };
    let in_pml = |i: usize, j: usize, k: usize| -> bool {
        plan.pml.iter().any(|p| {
            let g = [i, j, k];
            (0..3).all(|a| g[a] >= p.start[a] && g[a] < p.start[a] + p.size[a])
        })
    };
    // With a deferred plane-0 E update (periodic or neighbour low ghost) the
    // plane-0 kernel runs after the H injections and already sees them. A
    // 2-D plan whose invariant axis is x defers nothing: its single x-plane
    // is the whole grid, updated by the 2-D kernel.
    let deferred = matches!(plan.ghost_h_lo, GhostRule::Periodic { .. } | GhostRule::Neighbor) && plan.step2d().map(|k| k.deferred).unwrap_or(true);
    let mut out = vec![];
    for inj in &plan.inj_h {
        // (E comp, sidx, group) -> (re, im)
        let mut acc: HashMap<(usize, u64, u32), (f64, f64)> = HashMap::new();
        let ha = inj.comp.axis();
        for (e, &s) in inj.idx.iter().enumerate() {
            let s = s as usize;
            let i = s / plane - 1;
            let j = (s % plane) / nz;
            let k = s % nz;
            if in_pml(i, j, k) {
                return Err("H injection inside a PML region".into());
            }
            let cre = inj.coef[e] as f64;
            let cim = inj.coef_im.as_ref().map(|v| v[e] as f64).unwrap_or(0.0);
            let g = if inj.ngroups > 1 { inj.group[e] } else { 0 };
            // the two E components whose curl contains H_ha, with the axis of
            // the derivative and the sign of the "self" term
            let terms: [(usize, usize, f64); 2] = match ha {
                0 => [(1, 2, 1.0), (2, 1, -1.0)],  // Hx: Ey (+d_z), Ez (-d_y)
                1 => [(0, 2, -1.0), (2, 0, 1.0)],  // Hy: Ex (-d_z), Ez (+d_x)
                _ => [(0, 1, 1.0), (1, 0, -1.0)],  // Hz: Ex (+d_y), Ey (-d_x)
            };
            for (ec, dax, sgn) in terms {
                let g3 = [i, j, k];
                let q = g3[dax];
                // (position, weight, crosses a Bloch boundary)
                let mut targets: Vec<(usize, f64, bool)> = vec![(q, sgn, false)];
                if q + 1 < n[dax] {
                    targets.push((q + 1, -sgn, false));
                } else {
                    match lo_rule(dax) {
                        // x: with a Bloch phase the low ghost is deferred
                        // (below), so the phase never reaches this list
                        BC_PERIODIC => targets.push((0, -sgn, false)),
                        BC_BLOCH if bloch_wrap => targets.push((0, -sgn, true)),
                        BC_BLOCH => return Err("H injection across a Bloch boundary".into()),
                        99 => return Err("H injection on the last plane of a slab".into()),
                        _ => {}
                    }
                }
                if q == 0 && lo_rule(dax) == BC_MIRROR {
                    targets.push((0, sgn, false));
                }
                for (qq, w, wrap) in targets {
                    let mut t3 = g3;
                    t3[dax] = qq;
                    if deferred && t3[0] == 0 {
                        continue;
                    }
                    let st = ((t3[0] + 1) * ny + t3[1]) * nz + t3[2];
                    if in_pml(t3[0], t3[1], t3[2]) {
                        return Err("H injection adjacent to a PML region".into());
                    }
                    let inv = plan.inv_d[dax][qq] as f64;
                    let cb = plan.cb[ec][st] as f64;
                    let wgt = w * cb * inv;
                    // H(-1) = exp(-i k L) H(n-1): the complex coefficient
                    // (cre - i cim) picks up the phase (cos - i sin)
                    let (cre, cim) = if wrap {
                        if inj.coef_im.is_none() {
                            return Err("real-coefficient H injection across a Bloch boundary".into());
                        }
                        let (c, sn) = plan.bloch_phase[dax];
                        (c * cre - sn * cim, c * cim + sn * cre)
                    } else {
                        (cre, cim)
                    };
                    let ent = acc.entry((ec, st as u64, g)).or_insert((0.0, 0.0));
                    ent.0 += cre * wgt;
                    ent.1 += cim * wgt;
                }
            }
        }
        // one injection per E component, sharing the H injection's amplitudes
        for ec in 0..3 {
            let mut v: Vec<(u64, f64, f64, u32)> =
                acc.iter().filter(|((c, _, _), _)| *c == ec).map(|((_, s, g), (r, im))| (*s, *r, *im, *g)).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by_key(|e| (e.3, e.0));
            out.push(Injection {
                comp: Component::e(ec),
                idx: v.iter().map(|e| e.0).collect(),
                coef: v.iter().map(|e| e.1 as f32).collect(),
                coef_im: inj.coef_im.as_ref().map(|_| v.iter().map(|e| e.2 as f32).collect()),
                group: v.iter().map(|e| e.3).collect(),
                ngroups: inj.ngroups,
                amps: inj.amps.clone(),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The serial reference: one pass in storage order.
    fn material_table_serial(plan: &Plan) -> (Vec<u32>, Vec<f32>) {
        let ca = plan.ca.as_ref();
        let mut map: HashMap<[u32; 6], u32> = HashMap::new();
        let mut keys: Vec<[u32; 6]> = vec![];
        let mut mat = vec![0u32; plan.storage_len()];
        for (s, slot) in mat.iter_mut().enumerate() {
            let c = |a: usize| ca.map(|v| v[a][s]).unwrap_or(1.0);
            let k = [plan.cb[0][s].to_bits(), plan.cb[1][s].to_bits(), plan.cb[2][s].to_bits(), c(0).to_bits(), c(1).to_bits(), c(2).to_bits()];
            *slot = *map.entry(k).or_insert_with(|| {
                keys.push(k);
                (keys.len() - 1) as u32
            });
        }
        (mat, keys.iter().flat_map(|k| k.iter().map(|b| f32::from_bits(*b))).collect())
    }

    /// The parallel per-plane table numbers the rows as the serial pass does,
    /// on the plan of every simulation of the validation cases.
    #[test]
    fn material_table_matches_serial_order() {
        use crate::{CompileOptions, Results, Simulation, compile};
        let plans = std::cell::Cell::new(0usize);
        let runner = |sim: &Simulation| -> anyhow::Result<Results> {
            let plan = compile(sim, &CompileOptions::default())?;
            let (a, b) = (material_table(&plan), material_table_serial(&plan));
            assert!(a.0 == b.0 && a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits()) && a.1.len() == b.1.len());
            plans.set(plans.get() + 1);
            // the first simulation of each case is enough
            anyhow::bail!("checked")
        };
        for (_, case) in crate::validation::all_cases() {
            let _ = case(&runner);
        }
        assert!(plans.get() > 50, "{} plans", plans.get());
    }

    #[test]
    fn mat_mode_widths() {
        assert_eq!([0, 1, 256, 257, 65536, 65537].map(mat_mode), [0, 0, 1, 2, 2, 4]);
    }
}
