//! lightsim's double-precision kernels: the gain media, whose populations
//! are f64 (a step moves a tiny fraction of the atoms). Arithmetic of
//! `gain_pre` / `gain_post` in kernels/cuda/src/materials.rs and of
//! `gain2_pre` / `gain2_post` in kernels/cuda/src/gain2.rs (CPU: `gain_rates`,
//! `gain2::pre_cell`, `gain2::rates_cell`). Built into its own module by
//! `scripts/build_spirv.sh` (capability Float64).

#![no_std]
#![allow(unused_unsafe)]
#![allow(clippy::too_many_arguments)]

include!("../../src/prelude.rs");

/// Four-level gain, before the linear E update:
/// P^{n+1} = c0 P^n + c1 P^{n-1} + c2 (N1 - N2) E^n.
#[spirv(compute(threads(256)))]
pub fn gain_pre(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] row: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tab: &[f64],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pop: &[f64],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] pol: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] pp: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] dp: &mut [f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let e = ld!(field, ld!(idx, t));
    let k = ld!(row, t) * 8;
    let drive = (ld!(tab, k + 2) * (ld!(pop, n + t) - ld!(pop, 2 * n + t))) as f32;
    let p0 = ld!(pol, t);
    let pn = ld!(tab, k) as f32 * p0 + ld!(tab, k + 1) as f32 * ld!(pp, t) + drive * e;
    st!(prev, t, e);
    st!(pp, t, p0);
    st!(pol, t, pn);
    st!(dp, t, pn - p0);
}

/// Four-level gain, after the linear E update: E -= scale dP, then the rate
/// equations with the work the field did.
#[spirv(compute(threads(256)))]
pub fn gain_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] row: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tab: &[f64],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] scale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] dp: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] pop: &mut [f64],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let d = ld!(dp, t);
    let e1 = ld!(field, s) - ld!(scale, t) * d;
    st!(field, s, e1);
    let k = ld!(row, t) * 8;
    let work = 0.5 * (ld!(prev, t) as f64 + e1 as f64) * d as f64;
    let n0 = ld!(pop, t);
    let n1 = ld!(pop, n + t);
    let n2 = ld!(pop, 2 * n + t);
    let n3 = ld!(pop, 3 * n + t);
    let up = ld!(tab, k + 3) * work;
    let f32_ = ld!(tab, k + 4) * n3;
    let f21 = ld!(tab, k + 5) * n2;
    let f10 = ld!(tab, k + 6) * n1;
    let fp = ld!(tab, k + 7) * n0;
    st!(pop, t, n0 + f10 - fp);
    st!(pop, n + t, n1 + f21 - f10 - up);
    st!(pop, 2 * n + t, n2 + f32_ - f21 + up);
    st!(pop, 3 * n + t, n3 + fp - f32_);
}

/// Two-electron gain, before the linear E update (`gain2::pre_cell`); `st`
/// holds `[E^n, Pa, Pa_prev, Pb, Pb_prev, dPa, dPb][cell]`.
#[spirv(compute(threads(256)))]
pub fn gain2_pre(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] row: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tab: &[f64],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pop: &[f64],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] st_: &mut [f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let e = ld!(field, ld!(idx, t));
    let k = ld!(row, t) * 13;
    let da = (ld!(tab, k + 2) * (ld!(pop, n + t) - ld!(pop, 2 * n + t))) as f32;
    let db = (ld!(tab, k + 5) * (ld!(pop, t) - ld!(pop, 3 * n + t))) as f32;
    st!(st_, t, e);
    let pa = ld!(st_, n + t);
    let pb = ld!(st_, 3 * n + t);
    let pan = ld!(tab, k) as f32 * pa + ld!(tab, k + 1) as f32 * ld!(st_, 2 * n + t) + da * e;
    let pbn = ld!(tab, k + 3) as f32 * pb + ld!(tab, k + 4) as f32 * ld!(st_, 4 * n + t) + db * e;
    st!(st_, 2 * n + t, pa);
    st!(st_, n + t, pan);
    st!(st_, 4 * n + t, pb);
    st!(st_, 3 * n + t, pbn);
    st!(st_, 5 * n + t, pan - pa);
    st!(st_, 6 * n + t, pbn - pb);
}

/// Two-electron gain, after the linear E update (`gain2::rates_cell`).
#[spirv(compute(threads(256)))]
pub fn gain2_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] row: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tab: &[f64],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] scale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] st_: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] pop: &mut [f64],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let dpa = ld!(st_, 5 * n + t);
    let dpb = ld!(st_, 6 * n + t);
    let e1 = ld!(field, s) - ld!(scale, t) * (dpa + dpb);
    st!(field, s, e1);
    let k = ld!(row, t) * 13;
    let eavg = 0.5 * (ld!(st_, t) as f64 + e1 as f64);
    let work_a = eavg * dpa as f64;
    let work_b = eavg * dpb as f64;
    let n0 = ld!(pop, t);
    let n1 = ld!(pop, n + t);
    let n2 = ld!(pop, 2 * n + t);
    let n3 = ld!(pop, 3 * n + t);
    let inv = ld!(tab, k + 12);
    let ua = ld!(tab, k + 6) * work_a;
    let ub = ld!(tab, k + 7) * work_b;
    let f30 = ld!(tab, k + 8) * n3 * (1.0 - n0 * inv);
    let f32_ = ld!(tab, k + 9) * n3 * (1.0 - n2 * inv);
    let f21 = ld!(tab, k + 10) * n2 * (1.0 - n1 * inv);
    let f10 = ld!(tab, k + 11) * n1 * (1.0 - n0 * inv);
    st!(pop, t, n0 + f30 + f10 - ub);
    st!(pop, n + t, n1 + f21 - ua - f10);
    st!(pop, 2 * n + t, n2 + f32_ + ua - f21);
    st!(pop, 3 * n + t, n3 + ub - f32_ - f30);
}
