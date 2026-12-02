//! Kernels of the gradient engine (`crates/lightsim-wgpu/src/autodiff.rs`),
//! the counterparts of `kernels/cuda/src/autodiff.rs` (CUDA): same formulas, same
//! order of operations. Nothing here runs in a plain simulation; the engine
//! also dispatches the plain step's `inject` with `scale = -1` (the time
//! reversal removes the sources of a step) and `gather_box`.
//!
//! * `scatter_box` — write a box of a field from a packed buffer (design
//!   coefficient updates)
//! * `dft_multi`, `gather_multi`, `scatter_multi` — all the boxes of a
//!   monitor in one dispatch (design-region DFT fields, objective samples,
//!   record and replay of the PML shell). The cell -> box lookup is a
//!   per-cell table built by the host (`cell_s` storage index, `cell_b` =
//!   box << 3 | component), not a search loop: naga's MSL translation of
//!   loops whose result is used after them is unreliable (see `unroll!`)
//! * `product` — adjoint product of two DFT fields
//! * `accumulate` — per-step coefficient sums of the reverse pass
//! * `disp_pre`, `disp_post`, `pole_grad` — time reversal of dispersive
//!   cells and the pole-coefficient gradients
//! * `nl_post`, `nl_adj_pre`, `nl_adj_post` — chi2 / chi3 cells
//! * `pml_phi`, `pml_h`, `pml_e` — the transposed CPML of the adjoint step
//!
//! The scalar formulas are those of `lightsim_core::autodiff::cell` (see the
//! CUDA file for the derivations).

use super::*;

/// field[box(t)] = buf[off + t]   (the inverse of `gather_box`).
#[spirv(compute(threads(256)))]
pub fn scatter_box(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PBox,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] buf: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, _, _, _, s);
    st!(field, s, ld!(buf, p.off + t));
}

/// The value of component `comp` (0..6 = Ex, Ey, Ez, Hx, Hy, Hz) at `s`.
#[inline(always)]
fn pick(comp: u32, s: u32, ex: &[f32], ey: &[f32], ez: &[f32], hx: &[f32], hy: &[f32], hz: &[f32]) -> f32 {
    if comp == 0 {
        ld!(ex, s)
    } else if comp == 1 {
        ld!(ey, s)
    } else if comp == 2 {
        ld!(ez, s)
    } else if comp == 3 {
        ld!(hx, s)
    } else if comp == 4 {
        ld!(hy, s)
    } else {
        ld!(hz, s)
    }
}

/// Running DFT of all the monitor boxes of a run in one dispatch (1-D over
/// the cells of all boxes together). `desc` holds per box (first cell,
/// cells); the accumulators of box b start at `nfreq * first(b)`, laid out
/// `[freq][cell]`. `off` is this step's row of the phasor tables.
#[spirv(compute(threads(256)))]
pub fn dft_multi(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdMulti,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ex: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ey: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ez: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hy: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] re: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] im: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] desc: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] cell_s: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] cell_b: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] phasor_e: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] phasor_h: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.total {
        return;
    }
    let cb = ld!(cell_b, t);
    let comp = cb & 7;
    let b = cb >> 3;
    let first = ld!(desc, 2 * b);
    let ncell = ld!(desc, 2 * b + 1);
    let v = pick(comp, ld!(cell_s, t), ex, ey, ez, hx, hy, hz);
    let base = p.nfreq * first + (t - first);
    let mut f = 0u32;
    while f < p.nfreq {
        let (c, sn) = if comp < 3 {
            (ld!(phasor_e, p.off + 2 * f), ld!(phasor_e, p.off + 2 * f + 1))
        } else {
            (ld!(phasor_h, p.off + 2 * f), ld!(phasor_h, p.off + 2 * f + 1))
        };
        let o = base + f * ncell;
        st!(re, o, ld!(re, o) + v * c);
        st!(im, o, ld!(im, o) + v * sn);
        f += 1;
    }
}

/// out[off + t] = (component of t's box)[cell_s[t]] over all the boxes of a
/// time monitor.
#[spirv(compute(threads(256)))]
pub fn gather_multi(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdMulti,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ex: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ey: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ez: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hy: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] cell_s: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] cell_b: &[u32],
) {
    let t = lin(gid, nwg);
    if t >= p.total {
        return;
    }
    let comp = ld!(cell_b, t) & 7;
    st!(out, p.off + t, pick(comp, ld!(cell_s, t), ex, ey, ez, hx, hy, hz));
}

/// (component of t's box)[cell_s[t]] = buf[off + t] (or 0 with `zero`) for
/// the boxes of E (`which & 1`) or H (`which & 2`) components: the inverse
/// of `gather_multi`, which replays the recorded PML shell.
#[spirv(compute(threads(256)))]
pub fn scatter_multi(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdMulti,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ex: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ey: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ez: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hx: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hz: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] buf: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] cell_s: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] cell_b: &[u32],
) {
    let t = lin(gid, nwg);
    if t >= p.total {
        return;
    }
    let comp = ld!(cell_b, t) & 7;
    if (comp < 3 && (p.which & 1) == 0) || (comp >= 3 && (p.which & 2) == 0) {
        return;
    }
    let s = ld!(cell_s, t);
    let mut v = 0.0f32;
    if p.zero == 0 {
        v = ld!(buf, p.off + t);
    }
    if comp == 0 {
        st!(ex, s, v);
    } else if comp == 1 {
        st!(ey, s, v);
    } else if comp == 2 {
        st!(ez, s, v);
    } else if comp == 3 {
        st!(hx, s, v);
    } else if comp == 4 {
        st!(hy, s, v);
    } else {
        st!(hz, s, v);
    }
}

/// acc[t] += Re((cr + i ci) (a_re + i a_im)[a_off + t] (b_re + i b_im)[b_off + t]):
/// the adjoint product of two DFT fields over a box at one frequency.
#[spirv(compute(threads(256)))]
pub fn product(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdProduct,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] acc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] a_re: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] a_im: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] b_re: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] b_im: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let ar = ld!(a_re, p.a_off + t);
    let ai = ld!(a_im, p.a_off + t);
    let br = ld!(b_re, p.b_off + t);
    let bi = ld!(b_im, p.b_off + t);
    let pr = ar * br - ai * bi;
    let pi = ar * bi + ai * br;
    st!(acc, t, ld!(acc, t) + (p.cr * pr - p.ci * pi));
}

/// Coefficient sums of one reverse step over a box:
/// p1[t] += lam[s] (snap[t] - ca[s] fwd[s]) (compensated, `comp`),
/// p2[t] += lam[s] fwd[s] (lossy plans only, `has_ca != 0`).
#[spirv(compute(threads(256)))]
pub fn accumulate(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdAcc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] p1: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] comp: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] p2: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] lam: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] snap: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ca: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, _, _, _, s);
    let l = ld!(lam, s);
    let e = ld!(fwd, s);
    let mut a = 1.0f32;
    if p.has_ca != 0 {
        a = ld!(ca, s);
    }
    let x = l * (ld!(snap, t) - a * e);
    let y = x - ld!(comp, t);
    let old = ld!(p1, t);
    let sum = old + y;
    st!(comp, t, (sum - old) - y);
    st!(p1, t, sum);
    if p.has_ca != 0 {
        st!(p2, t, ld!(p2, t) + l * e);
    }
}

/// Time reversal of dispersive cells, before the linear E reversal:
/// E += scale D with, per pole, D += P(n+1) - P(n) (second order) or
/// P(n+1) - P(n+1) / c0 (first order, c1 = 0).
#[spirv(compute(threads(256)))]
pub fn disp_pre(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pol: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pprev: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] coefs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] scale: &[f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let m = ld!(matid, t);
    let np = p.npole;
    let mut d = 0.0f32;
    unroll!(q < np, {
        let c = (m * np + q) * 3;
        let o = q * n + t;
        let pn = ld!(pol, o);
        if ld!(coefs, c + 1) != 0.0 {
            d += pn - ld!(pprev, o);
        } else {
            d += pn - pn / ld!(coefs, c);
        }
    });
    st!(field, s, ld!(field, s) + ld!(scale, t) * d);
}

/// Time reversal of dispersive cells, after the linear E reversal returned
/// g: E(n) = g / (1 - scale / ca sum_first c2 / c0), then the pole states
/// before the step (second order: P(n), P(n-1) = (P(n+1) - c0 P(n) - c2 E(n))
/// / c1; first order: P(n) = (P(n+1) - c2 E(n)) / c0).
#[spirv(compute(threads(256)))]
pub fn disp_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pol: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pprev: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] coefs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] scale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] ca: &[f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let m = ld!(matid, t);
    let np = p.npole;
    let mut kappa = 0.0f32;
    unroll!(q < np, {
        let c = (m * np + q) * 3;
        if ld!(coefs, c + 1) == 0.0 {
            kappa += ld!(coefs, c + 2) / ld!(coefs, c);
        }
    });
    let mut a = 1.0f32;
    if p.has_ca != 0 {
        a = ld!(ca, s);
    }
    let e = ld!(field, s) / (1.0 - ld!(scale, t) / a * kappa);
    st!(field, s, e);
    unroll!(q < np, {
        let c = (m * np + q) * 3;
        let o = q * n + t;
        let pn = ld!(pol, o);
        let pc = ld!(pprev, o);
        if ld!(coefs, c + 1) != 0.0 {
            st!(pol, o, pc);
            st!(pprev, o, (pn - ld!(coefs, c) * pc - ld!(coefs, c + 2) * e) / ld!(coefs, c + 1));
        } else {
            st!(pol, o, (pn - ld!(coefs, c + 2) * e) / ld!(coefs, c));
            st!(pprev, o, 0.0);
        }
    });
}

/// Pole-coefficient gradients of the dispersive cells of one component
/// after the E reversal (`lightsim_core::autodiff::cell::pole_coef_step`):
/// `lam` the scaled adjoint E (the cotangent of E(n+1) is `ascale lam`),
/// `field` E(n), `pol` / `pprev` P(n) / P(n-1); `gp` / `gpp` carry the pole
/// cotangents `[pole][entry]`, `acc` sums dL/d(c0, c1, c2) `[pole][3][entry]`.
#[spirv(compute(threads(256)))]
pub fn pole_grad(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lam: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] coefs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] scale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ascale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] pol: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] pprev: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] gp: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] gpp: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] acc: &mut [f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let m = ld!(matid, t);
    let np = p.npole;
    let a = ld!(ascale, t) * ld!(lam, s);
    let e = ld!(field, s);
    let sc = ld!(scale, t);
    unroll!(q < np, {
        let c = (m * np + q) * 3;
        let c0 = ld!(coefs, c);
        let c1 = ld!(coefs, c + 1);
        let c2 = ld!(coefs, c + 2);
        if !(c0 == 1.0 && c1 == 0.0 && c2 == 0.0) {
            let o = q * n + t;
            let w = ld!(gp, o) - sc * a;
            let g = c0 * w + sc * a + ld!(gpp, o);
            st!(gpp, o, c1 * w);
            st!(gp, o, g);
            let r = q * 3 * n + t;
            st!(acc, r, ld!(acc, r) + w * ld!(pol, o));
            st!(acc, r + n, ld!(acc, r + n) + w * ld!(pprev, o));
            st!(acc, r + 2 * n, ld!(acc, r + 2 * n) + w * e);
        }
    });
}

/// chi2 / chi3 cells after the linear E reversal (see `ad_nl_post` in the
/// CUDA kernels): solve D(e) + (ca - 1) e = D(e1) - e1 + ca g for e = E(n)
/// (Newton from g) and store fe = dE(n+1)/dE(n), fl = dE(n+1)/dE_lin.
/// Cells with `mask == 0` (inside a PML) stay as they are, fe = 0, fl = 1.
#[spirv(compute(threads(256)))]
pub fn nl_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] e1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] c2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] c3: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ca: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] fe: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] fl: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    if ld!(mask, t) == 0 {
        st!(fe, t, 0.0);
        st!(fl, t, 1.0);
        return;
    }
    let s = ld!(idx, t);
    let a = ld!(c2, t);
    let b = ld!(c3, t);
    let mut cav = 1.0f32;
    if p.has_ca != 0 {
        cav = ld!(ca, s);
    }
    let x1 = ld!(e1, t);
    let g = ld!(field, s);
    let rhs = (x1 + a * x1 * x1 + b * x1 * x1 * x1) - x1 + cav * g;
    let mut e = g;
    unroll_with!(it, 6u32, {
        let _ = it;
        let f = (e + a * e * e + b * e * e * e) + (cav - 1.0) * e - rhs;
        let fp = (1.0 + 2.0 * a * e + 3.0 * b * e * e) + cav - 1.0;
        e -= f / fp;
    }, 0 1 2 3 4 5);
    st!(field, s, e);
    let d1 = 1.0 + 2.0 * a * x1 + 3.0 * b * x1 * x1;
    st!(fe, t, ((1.0 + 2.0 * a * e + 3.0 * b * e * e) - 1.0) / d1);
    st!(fl, t, 1.0 / d1);
}

/// Adjoint of a chi2 / chi3 step, before the linear transposed step:
/// save = fe lam (what E(n) receives directly), lam <- fl lam.
#[spirv(compute(threads(256)))]
pub fn nl_adj_pre(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lam: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fe: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] fl: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] save: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    let l = ld!(lam, s);
    st!(save, t, ld!(fe, t) * l);
    st!(lam, s, ld!(fl, t) * l);
}

/// Adjoint of a chi2 / chi3 step, after the linear transposed step: lam += save.
#[spirv(compute(threads(256)))]
pub fn nl_adj_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lam: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] save: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    st!(lam, s, ld!(lam, s) + ld!(save, t));
}

// ---------------------------------------------------------------------------
// Transposed CPML (adjoint step of the reverse pass; see `AdjointPml` in
// lightsim-core and the CUDA kernels): with (b, c) the cyclic components of
// a slab normal to `axis`,
//
//   phi_b <- bE phi_b + e_b,       w_b = (1/kappaE - 1) e_b + aE phi_b   (E cells)
//   h_c -= ch d(w_b),              h_b += ch d(w_c)
//   theta_b <- bH theta_b + h_b,   v_b = (1/kappaH - 1) h_b + aH theta_b (H cells)
//   e_c += cb d(v_b),              e_b -= cb d(v_c)
//
// with w, v zero outside the slab. Every invocation writes its own cell only.
// ---------------------------------------------------------------------------

/// phi_b[t] = pb[q] phi_b[t] + fb[cell], phi_c likewise, over a slab.
#[spirv(compute(threads(256)))]
pub fn pml_phi(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdPhi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] fc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] phi_b: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] phi_c: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pb: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, i, j, k, s);
    let along = if p.axis == 0 {
        i
    } else if p.axis == 1 {
        j
    } else {
        k
    };
    let b = ld!(pb, along - p.a0);
    st!(phi_b, t, b * ld!(phi_b, t) + ld!(fb, s));
    st!(phi_c, t, b * ld!(phi_c, t) + ld!(fc, s));
}

/// Slab-local offset of cell (i, j, k).
#[inline(always)]
fn slab_t(p: &PAdPml, i: u32, j: u32, k: u32) -> u32 {
    ((i - p.sx0) * p.sly + (j - p.sy0)) * p.slz + (k - p.sz0)
}

/// The two convolved terms of the transposed CPML at slab-local index
/// `ts`, slab position `q` and storage index `s`:
/// `wb = (1/kappa - 1) fb + a pb`, `wc` likewise (`pkinv`, `pa`: the slab
/// coefficients).
macro_rules! ad_pml_terms {
    ($pkinv:ident, $pa:ident, $ts:ident, $q:expr, $s:expr; $fb:ident, $fc:ident, $pb:ident, $pc:ident; $wb:ident, $wc:ident) => {
        let q = $q;
        let km1 = ld!($pkinv, q) - 1.0;
        let a = ld!($pa, q);
        $wb = km1 * ld!($fb, $s) + a * ld!($pb, $ts);
        $wc = km1 * ld!($fc, $s) + a * ld!($pc, $ts);
    };
}

/// Transposed E-side CPML on the adjoint H:
/// h_c -= ch (w_b(s + a) - w_b(s)) / dp,  h_b += ch (w_c(s + a) - w_c(s)) / dp,
/// over the slab plus the layer below it.
#[spirv(compute(threads(256)))]
pub fn pml_h(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdPml,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ec: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] phi_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] phi_c: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] chb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] chc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] pa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] pkinv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] id_a: &[f32],
) {
    box_thread!(gid, nwg, p.[bx0, by0, bz0, blx, bly, blz]; t, i, j, k, s);
    let (along, stride) = axis_step!(p.axis, i, j, k, p.ny, p.nz);
    let lo = p.a0;
    let hi = p.a0 + p.la;
    let mut wb0 = 0.0f32;
    let mut wc0 = 0.0f32;
    let mut wb1 = 0.0f32;
    let mut wc1 = 0.0f32;
    if along >= lo && along < hi {
        let ts = slab_t(p, i, j, k);
        ad_pml_terms!(pkinv, pa, ts, along - lo, s; eb, ec, phi_b, phi_c; wb0, wc0);
    }
    if along + 1 >= lo && along + 1 < hi && along + 1 < p.n_along {
        // the neighbour one layer up: same transverse position
        let ts = if p.axis == 0 {
            slab_t(p, i + 1, j, k)
        } else if p.axis == 1 {
            slab_t(p, i, j + 1, k)
        } else {
            slab_t(p, i, j, k + 1)
        };
        ad_pml_terms!(pkinv, pa, ts, along + 1 - lo, s + stride; eb, ec, phi_b, phi_c; wb1, wc1);
    }
    let inv = ld!(id_a, along);
    let mut cb_ = p.ch_scalar;
    let mut cc_ = p.ch_scalar;
    if p.ch_mode == 1 {
        cb_ = ld!(chb, s);
        cc_ = ld!(chc, s);
    }
    st!(hc, s, ld!(hc, s) - cc_ * (wb1 - wb0) * inv);
    st!(hb, s, ld!(hb, s) + cb_ * (wc1 - wc0) * inv);
}

/// Transposed H-side CPML on the adjoint E:
/// e_c += cb (v_b(s) - v_b(s - a)) / dd,  e_b -= cb (v_c(s) - v_c(s - a)) / dd,
/// over the slab plus the layer above it.
#[spirv(compute(threads(256)))]
pub fn pml_e(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PAdPml,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] eb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ec: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] hb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] th_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] th_c: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] cbb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] cbc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] pa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] pkinv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] id_a: &[f32],
) {
    box_thread!(gid, nwg, p.[bx0, by0, bz0, blx, bly, blz]; t, i, j, k, s);
    let (along, stride) = axis_step!(p.axis, i, j, k, p.ny, p.nz);
    let lo = p.a0;
    let hi = p.a0 + p.la;
    let mut vb0 = 0.0f32;
    let mut vc0 = 0.0f32;
    let mut vbm = 0.0f32;
    let mut vcm = 0.0f32;
    if along >= lo && along < hi {
        let ts = slab_t(p, i, j, k);
        ad_pml_terms!(pkinv, pa, ts, along - lo, s; hb, hc, th_b, th_c; vb0, vc0);
    }
    if along >= 1 && along - 1 >= lo && along - 1 < hi {
        let ts = if p.axis == 0 {
            slab_t(p, i - 1, j, k)
        } else if p.axis == 1 {
            slab_t(p, i, j - 1, k)
        } else {
            slab_t(p, i, j, k - 1)
        };
        ad_pml_terms!(pkinv, pa, ts, along - 1 - lo, s - stride; hb, hc, th_b, th_c; vbm, vcm);
    }
    let inv = ld!(id_a, along);
    st!(ec, s, ld!(ec, s) + ld!(cbc, s) * (vb0 - vbm) * inv);
    st!(eb, s, ld!(eb, s) - ld!(cbb, s) * (vc0 - vcm) * inv);
}
