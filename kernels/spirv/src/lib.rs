#![allow(unused_unsafe)]
//! lightsim FDTD kernels for Vulkan, written in Rust and compiled to SPIR-V
//! with rust-gpu (`scripts/build_spirv.sh`). The host engine
//! (`crates/lightsim-wgpu`) loads the module through wgpu (Vulkan, or Metal through naga's MSL translation) and dispatches
//! the entry points by name: buffers come through bind group 0
//! (binding `n` = the `n`-th buffer argument), scalars through one immediate (push)
//! constant block per kernel, defined in `crates/lightsim-wgpu/src/params.rs`
//! and included here, so the host and the kernels share one layout.
//!
//! The arithmetic is that of the CUDA kernels in `kernels/cuda/src/main.rs` and of
//! the CPU engine (same operations in the same order); see those files for
//! the derivations. Storage layout (all per-cell arrays):
//!
//! ```text
//! s(i, j, k) = ((i + 1) * ny + j) * nz + k,   i in -1..=nx,  j in 0..ny,  k in 0..nz
//! ```
//!
//! with one ghost plane on each side of x, filled by the host. y/z boundary
//! codes: 0 zero, 1 periodic, 2 mirror, 3 Bloch (complex fields as two real
//! sets; `*o` buffers hold the other part).
//!
//! Launch shapes: 1-D kernels run `LOCAL` threads per workgroup over a
//! linear index `gid.y * nwg.x * LOCAL + gid.x` (the host splits large
//! counts over two dimensions); the 3-D updates run workgroups over
//! (ceil(ny nz / LOCAL), 1, nx) or a 2-D split of the first dimension, with
//! one x plane per `gid.z`.

#![no_std]
#![allow(clippy::too_many_arguments)]

include!("prelude.rs");

/// Loops whose results are used after them are unrolled: naga's MSL
/// translation (Metal) of rust-gpu's loops gets them wrong in two ways (a
/// top-tested loop loses the last iteration's value of a variable read after
/// it; a bottom-tested loop re-evaluates its exit test with the incremented
/// counter and stops one iteration early). `unroll!(q < n, { body })` runs
/// `body` for q = 0, 1, .. while q < n, for n up to `MAX_UNROLL` (the host
/// refuses plans with more poles), as straight-line code.
macro_rules! unroll_with {
    ($q:ident, $n:expr, $body:block, $($k:literal)*) => {
        $(
            {
                let $q: u32 = $k;
                if $q < $n $body
            }
        )*
    };
}
macro_rules! unroll {
    ($q:ident < $n:expr, $body:block) => {
        let n_: u32 = $n;
        unroll_with!($q, n_, $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
}
macro_rules! unroll8 {
    ($q:ident, $body:block) => {
        unroll_with!($q, 8u32, $body, 0 1 2 3 4 5 6 7)
    };
}
macro_rules! unroll4 {
    ($q:ident, $body:block) => {
        unroll_with!($q, 4u32, $body, 0 1 2 3)
    };
}
macro_rules! unroll3 {
    ($q:ident, $body:block) => {
        unroll_with!($q, 3u32, $body, 0 1 2)
    };
}

/// H~ <- H~ - ch curl(E) over one x plane per gid.z.
#[spirv(compute(threads(256)))]
pub fn update_h(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PUpdateH,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hx: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] hz: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ex: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ey: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ez: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] chx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] chy: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] chz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] idx_p: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] idy_p: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] idz_p: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] exo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] eyo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] ezo: &[f32],
) {
    let ny = p.ny;
    let nz = p.nz;
    let plane = ny * nz;
    let jk = gid.y * nwg.x * LOCAL + gid.x;
    let i = gid.z;
    if jk >= plane || i >= p.nx {
        return;
    }
    let j = jk / nz;
    let k = jk - j * nz;
    let s = (i + 1) * plane + jk;
    let ex0 = ld!(ex, s);
    let ey0 = ld!(ey, s);
    let ez0 = ld!(ez, s);
    // +x neighbours: the ghost plane i = nx is maintained by the host
    let ey_xp = ld!(ey, s + plane);
    let ez_xp = ld!(ez, s + plane);
    let mut ex_yp = 0.0f32;
    let mut ez_yp = 0.0f32;
    if j + 1 < ny {
        ex_yp = ld!(ex, s + nz);
        ez_yp = ld!(ez, s + nz);
    } else if p.bc_yhi == 1 {
        ex_yp = ld!(ex, s - (ny - 1) * nz);
        ez_yp = ld!(ez, s - (ny - 1) * nz);
    } else if p.bc_yhi == 2 {
        ex_yp = ex0;
        ez_yp = ez0;
    } else if p.bc_yhi == 3 {
        let w = s - (ny - 1) * nz;
        ex_yp = p.bcy * ld!(ex, w) + p.bsy * ld!(exo, w);
        ez_yp = p.bcy * ld!(ez, w) + p.bsy * ld!(ezo, w);
    }
    let mut ex_zp = 0.0f32;
    let mut ey_zp = 0.0f32;
    if k + 1 < nz {
        ex_zp = ld!(ex, s + 1);
        ey_zp = ld!(ey, s + 1);
    } else if p.bc_zhi == 1 {
        ex_zp = ld!(ex, s - (nz - 1));
        ey_zp = ld!(ey, s - (nz - 1));
    } else if p.bc_zhi == 2 {
        ex_zp = ex0;
        ey_zp = ey0;
    } else if p.bc_zhi == 3 {
        let w = s - (nz - 1);
        ex_zp = p.bcz * ld!(ex, w) + p.bsz * ld!(exo, w);
        ey_zp = p.bcz * ld!(ey, w) + p.bsz * ld!(eyo, w);
    }
    let dxi = ld!(idx_p, i);
    let dyi = ld!(idy_p, j);
    let dzi = ld!(idz_p, k);
    let curl_x = (ez_yp - ez0) * dyi - (ey_zp - ey0) * dzi;
    let curl_y = (ex_zp - ex0) * dzi - (ez_xp - ez0) * dxi;
    let curl_z = (ey_xp - ey0) * dxi - (ex_yp - ex0) * dyi;
    if p.ch_mode == 1 {
        st!(hx, s, ld!(hx, s) - ld!(chx, s) * curl_x);
        st!(hy, s, ld!(hy, s) - ld!(chy, s) * curl_y);
        st!(hz, s, ld!(hz, s) - ld!(chz, s) * curl_z);
    } else {
        st!(hx, s, ld!(hx, s) - p.ch_scalar * curl_x);
        st!(hy, s, ld!(hy, s) - p.ch_scalar * curl_y);
        st!(hz, s, ld!(hz, s) - p.ch_scalar * curl_z);
    }
}

/// E <- ca E + cb curl(H~) (ca = 1 unless `lossy`) over one x plane per gid.z.
#[spirv(compute(threads(256)))]
pub fn update_e(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PUpdateE,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ex: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ey: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ez: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hy: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] cbx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] cby: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] cbz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] cax: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] cay: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] caz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] idx_d: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] idy_d: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] idz_d: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] hxo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] hyo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] hzo: &[f32],
) {
    let ny = p.ny;
    let nz = p.nz;
    let plane = ny * nz;
    let jk = gid.y * nwg.x * LOCAL + gid.x;
    let i = gid.z;
    if jk >= plane || i >= p.nx {
        return;
    }
    let j = jk / nz;
    let k = jk - j * nz;
    let s = (i + 1) * plane + jk;
    let hx0 = ld!(hx, s);
    let hy0 = ld!(hy, s);
    let hz0 = ld!(hz, s);
    // -x neighbours: the ghost plane i = -1 is maintained by the host
    let hy_xm = ld!(hy, s - plane);
    let hz_xm = ld!(hz, s - plane);
    let mut hx_ym = 0.0f32;
    let mut hz_ym = 0.0f32;
    if j > 0 {
        hx_ym = ld!(hx, s - nz);
        hz_ym = ld!(hz, s - nz);
    } else if p.bc_ylo == 1 {
        hx_ym = ld!(hx, s + (ny - 1) * nz);
        hz_ym = ld!(hz, s + (ny - 1) * nz);
    } else if p.bc_ylo == 2 {
        hx_ym = -hx0;
        hz_ym = -hz0;
    } else if p.bc_ylo == 3 {
        let w = s + (ny - 1) * nz;
        hx_ym = p.bcy * ld!(hx, w) - p.bsy * ld!(hxo, w);
        hz_ym = p.bcy * ld!(hz, w) - p.bsy * ld!(hzo, w);
    }
    let mut hx_zm = 0.0f32;
    let mut hy_zm = 0.0f32;
    if k > 0 {
        hx_zm = ld!(hx, s - 1);
        hy_zm = ld!(hy, s - 1);
    } else if p.bc_zlo == 1 {
        hx_zm = ld!(hx, s + (nz - 1));
        hy_zm = ld!(hy, s + (nz - 1));
    } else if p.bc_zlo == 2 {
        hx_zm = -hx0;
        hy_zm = -hy0;
    } else if p.bc_zlo == 3 {
        let w = s + (nz - 1);
        hx_zm = p.bcz * ld!(hx, w) - p.bsz * ld!(hxo, w);
        hy_zm = p.bcz * ld!(hy, w) - p.bsz * ld!(hyo, w);
    }
    let dxi = ld!(idx_d, i);
    let dyi = ld!(idy_d, j);
    let dzi = ld!(idz_d, k);
    let curl_x = (hz0 - hz_ym) * dyi - (hy0 - hy_zm) * dzi;
    let curl_y = (hx0 - hx_zm) * dzi - (hz0 - hz_xm) * dxi;
    let curl_z = (hy0 - hy_xm) * dxi - (hx0 - hx_ym) * dyi;
    if p.lossy != 0 {
        st!(ex, s, ld!(cax, s) * ld!(ex, s) + ld!(cbx, s) * curl_x);
        st!(ey, s, ld!(cay, s) * ld!(ey, s) + ld!(cby, s) * curl_y);
        st!(ez, s, ld!(caz, s) * ld!(ez, s) + ld!(cbz, s) * curl_z);
    } else {
        st!(ex, s, ld!(ex, s) + ld!(cbx, s) * curl_x);
        st!(ey, s, ld!(ey, s) + ld!(cby, s) * curl_y);
        st!(ez, s, ld!(ez, s) + ld!(cbz, s) * curl_z);
    }
}

/// Box coordinates of linear box index `t` and its storage index.
#[inline(always)]
fn box_cell(t: u32, x0: u32, y0: u32, z0: u32, ly: u32, lz: u32, ny: u32, nz: u32) -> (u32, u32, u32, u32) {
    let kk = t % lz;
    let jj = (t / lz) % ly;
    let ii = t / (lz * ly);
    let i = x0 + ii;
    let j = y0 + jj;
    let k = z0 + kk;
    (i, j, k, ((i + 1) * ny + j) * nz + k)
}

/// The thread of a 1-D launch over the box `(x0, y0, z0) + (lx, ly, lz)`
/// of the push constants `p` (field names given): declares `t` and the box
/// cell `(i, j, k)` with storage index `s`; returns past the box.
macro_rules! box_thread {
    ($gid:ident, $nwg:ident, $p:ident.[$x0:ident, $y0:ident, $z0:ident, $lx:ident, $ly:ident, $lz:ident];
     $t:ident, $i:tt, $j:tt, $k:tt, $s:ident) => {
        let $t = lin($gid, $nwg);
        if $t >= $p.$lx * $p.$ly * $p.$lz {
            return;
        }
        let ($i, $j, $k, $s) = box_cell($t, $p.$x0, $p.$y0, $p.$z0, $p.$ly, $p.$lz, $p.ny, $p.nz);
    };
}

/// `(along, stride)`: the position of cell (`i`, `j`, `k`) along `axis`
/// and the storage stride of one step along it.
macro_rules! axis_step {
    ($axis:expr, $i:ident, $j:ident, $k:ident, $ny:expr, $nz:expr) => {
        if $axis == 0 {
            ($i, $ny * $nz)
        } else if $axis == 1 {
            ($j, $nz)
        } else {
            ($k, 1u32)
        }
    };
}

/// CPML correction of the E update in one slab normal to `axis` (see
/// `pml_e` in kernels/cuda/src/main.rs): E_b -= cb_b ((1/kappa - 1) d_a H_c + psi_b),
/// E_c += cb_c ((1/kappa - 1) d_a H_b + psi_c).
#[spirv(compute(threads(256)))]
pub fn pml_e(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PPml,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] eb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ec: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] hb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] cbb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] cbc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] psi_b: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] psi_c: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] pb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] pa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] pkinv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] id_a: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, i, j, k, s);
    let (along, stride) = axis_step!(p.axis, i, j, k, p.ny, p.nz);
    let q = along - p.a0;
    let b = ld!(pb, q);
    let a = ld!(pa, q);
    let km1 = ld!(pkinv, q) - 1.0;
    let inv = ld!(id_a, along);
    // low wall along y/z has no ghost; the PEC wall there has cb = 0
    let has_prev = p.axis == 0 || along > 0;
    let mut hc_prev = 0.0f32;
    let mut hb_prev = 0.0f32;
    if has_prev {
        hc_prev = ld!(hc, s - stride);
        hb_prev = ld!(hb, s - stride);
    }
    let d_hc = (ld!(hc, s) - hc_prev) * inv;
    let d_hb = (ld!(hb, s) - hb_prev) * inv;
    let pbv = b * ld!(psi_b, t) + a * d_hc;
    let pcv = b * ld!(psi_c, t) + a * d_hb;
    st!(psi_b, t, pbv);
    st!(psi_c, t, pcv);
    st!(eb, s, ld!(eb, s) - ld!(cbb, s) * (km1 * d_hc + pbv));
    st!(ec, s, ld!(ec, s) + ld!(cbc, s) * (km1 * d_hb + pcv));
}

/// CPML correction of the H update in one slab normal to `axis`:
/// H_b += ch ((1/kappa - 1) d_a E_c + psi_b), H_c -= ch ((1/kappa - 1) d_a E_b + psi_c).
#[spirv(compute(threads(256)))]
pub fn pml_h(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PPml,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hc: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ec: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] chb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] chc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] psi_b: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] psi_c: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] pb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] pa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] pkinv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] id_a: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, i, j, k, s);
    let (along, stride) = axis_step!(p.axis, i, j, k, p.ny, p.nz);
    let q = along - p.a0;
    let b = ld!(pb, q);
    let a = ld!(pa, q);
    let km1 = ld!(pkinv, q) - 1.0;
    let inv = ld!(id_a, along);
    let has_next = p.axis == 0 || along + 1 < p.n_along;
    let mut ec_next = 0.0f32;
    let mut eb_next = 0.0f32;
    if has_next {
        ec_next = ld!(ec, s + stride);
        eb_next = ld!(eb, s + stride);
    }
    let d_ec = (ec_next - ld!(ec, s)) * inv;
    let d_eb = (eb_next - ld!(eb, s)) * inv;
    let pbv = b * ld!(psi_b, t) + a * d_ec;
    let pcv = b * ld!(psi_c, t) + a * d_eb;
    st!(psi_b, t, pbv);
    st!(psi_c, t, pcv);
    let mut cb_ = p.ch_scalar;
    let mut cc_ = p.ch_scalar;
    if p.ch_mode == 1 {
        cb_ = ld!(chb, s);
        cc_ = ld!(chc, s);
    }
    st!(hb, s, ld!(hb, s) + cb_ * (km1 * d_ec + pbv));
    st!(hc, s, ld!(hc, s) - cc_ * (km1 * d_eb + pcv));
}

/// field[idx[e]] += coef[e] amps[amp_off + g(e)] (mode 0), or the real
/// (mode 1) / imaginary (mode 2) part of a complex source term. With
/// `scale != 1` (modes 0 and 1): `scale` times the term, rounded first
/// (the gradient engine's time reversal removes the sources of a step with
/// -1); the plain terms keep their own expressions, which a factor of 1
/// would change after contraction.
#[spirv(compute(threads(256)))]
pub fn inject(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PInject,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] coef: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] coef_im: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] group: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] amps: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    let mut g = 0u32;
    if p.grouped != 0 {
        g = ld!(group, t);
    }
    if p.scale != 1.0 {
        if p.mode == 0 {
            st!(field, s, ld!(field, s) + p.scale * (ld!(coef, t) * ld!(amps, p.amp_off + g)));
        } else {
            let ar = ld!(amps, p.amp_off + 2 * g);
            let ai = ld!(amps, p.amp_off + 2 * g + 1);
            st!(field, s, ld!(field, s) + p.scale * (ld!(coef, t) * ar + ld!(coef_im, t) * ai));
        }
    } else if p.mode == 0 {
        st!(field, s, ld!(field, s) + ld!(coef, t) * ld!(amps, p.amp_off + g));
    } else {
        let ar = ld!(amps, p.amp_off + 2 * g);
        let ai = ld!(amps, p.amp_off + 2 * g + 1);
        if p.mode == 1 {
            st!(field, s, ld!(field, s) + (ld!(coef, t) * ar + ld!(coef_im, t) * ai));
        } else {
            st!(field, s, ld!(field, s) + (ld!(coef, t) * ai - ld!(coef_im, t) * ar));
        }
    }
}

/// Running DFT over a box: re/im[f][cell] += field * (cos, sin)[f], the
/// phasor row at `off`.
#[spirv(compute(threads(256)))]
pub fn dft_accumulate(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PBox,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] re: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] im: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] phasor: &[f32],
) {
    let t = lin(gid, nwg);
    let ncell = p.lx * p.ly * p.lz;
    if t >= ncell {
        return;
    }
    let (_, _, _, s) = box_cell(t, p.x0, p.y0, p.z0, p.ly, p.lz, p.ny, p.nz);
    let v = ld!(field, s);
    let mut f = 0u32;
    while f < p.nfreq {
        let c = ld!(phasor, p.off + 2 * f);
        let sn = ld!(phasor, p.off + 2 * f + 1);
        let o = f * ncell + t;
        st!(re, o, ld!(re, o) + v * c);
        st!(im, o, ld!(im, o) + v * sn);
        f += 1;
    }
}

/// out[off + t] = field[box(t)].
#[spirv(compute(threads(256)))]
pub fn gather_box(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PBox,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, _, _, _, s);
    st!(out, p.off + t, ld!(field, s));
}

/// Ghost planes within one array (periodic, mirror):
/// f[dst_off + t] = a f[src_off + t]. (One binding: a buffer bound twice,
/// once writable, is not allowed.)
#[spirv(compute(threads(256)))]
pub fn plane_copy(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PCopy,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] f: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    st!(f, p.dst_off + t, p.a * ld!(f, p.src_off + t));
}

/// Bloch ghost of one part: f[dst_off + t] = a f[src_off + t] + b other[src_off + t].
#[spirv(compute(threads(256)))]
pub fn bloch_plane(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PCopy,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] f: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] other: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    st!(f, p.dst_off + t, p.a * ld!(f, p.src_off + t) + p.b * ld!(other, p.src_off + t));
}

/// Per workgroup: the sum of squares of `ENERGY_CHUNK` consecutive elements
/// from `off` (field energy for the shutoff test), as (m, sum (v / m)^2)
/// with m the largest |v| at `out_off + 2 group`: the squares of fields
/// above 1.8e19 overflow single precision, so the host forms m^2 sum in
/// double precision.
#[spirv(compute(threads(256)))]
pub fn energy_partial(
    #[spirv(workgroup_id)] wid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(local_invocation_index)] lid: u32,
    #[spirv(push_constant)] p: &PEnergy,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] f: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(workgroup)] sh: &mut [f32; 256],
) {
    let g = wid.y * nwg.x + wid.x;
    let base = g * ENERGY_CHUNK;
    if base >= p.n {
        // (uniform per workgroup: a whole group past the end returns)
        return;
    }
    let mut mx = 0.0f32;
    unroll_with!(r, 16u32, {
        let t = base + r * LOCAL + lid;
        if t < p.n {
            let v = ld!(f, p.off + t);
            let a = if v < 0.0 { -v } else { v };
            if a > mx {
                mx = a;
            }
        }
    }, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    sh[lid as usize] = mx;
    unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync() };
    let mut w = LOCAL / 2;
    while w > 0 {
        if lid < w && sh[(lid + w) as usize] > sh[lid as usize] {
            sh[lid as usize] = sh[(lid + w) as usize];
        }
        unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync() };
        w /= 2;
    }
    let m = sh[0];
    unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync() };
    let inv = if m > 0.0 { 1.0 / m } else { 0.0 };
    let mut acc = 0.0f32;
    unroll_with!(r, 16u32, {
        let t = base + r * LOCAL + lid;
        if t < p.n {
            let v = ld!(f, p.off + t) * inv;
            acc += v * v;
        }
    }, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    sh[lid as usize] = acc;
    unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync() };
    let mut w = LOCAL / 2;
    while w > 0 {
        if lid < w {
            sh[lid as usize] += sh[(lid + w) as usize];
        }
        unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync() };
        w /= 2;
    }
    if lid == 0 {
        st!(out, p.out_off + 2 * g, m);
        st!(out, p.out_off + 2 * g + 1, sh[0]);
    }
}

/// Magnetic conductivity: H~ *= da on the lossy cells of one component.
#[spirv(compute(threads(256)))]
pub fn hloss_scale(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] da: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    st!(field, s, ld!(field, s) * ld!(da, t));
}

/// Dispersive media, step 1 (before the E update): P^{n+1} = c0 P^n +
/// c1 P^{n-1} + c2 E^n per pole, dp = sum (P^{n+1} - P^n).
#[spirv(compute(threads(256)))]
pub fn disp_update(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pol: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pprev: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] coefs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] dp: &mut [f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let e = ld!(field, s);
    let m = ld!(matid, t);
    let np = p.npole;
    let mut acc = 0.0f32;
    unroll!(q < np, {
        let c = (m * np + q) * 3;
        let o = q * n + t;
        let p0 = ld!(pol, o);
        let pn = ld!(coefs, c) * p0 + ld!(coefs, c + 1) * ld!(pprev, o) + ld!(coefs, c + 2) * e;
        acc += pn - p0;
        st!(pprev, o, p0);
        st!(pol, o, pn);
    });
    st!(dp, t, acc);
}

/// Dispersive media, step 2 (after the E update): E -= scale dp.
#[spirv(compute(threads(256)))]
pub fn disp_apply(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dp: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scale: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    st!(field, s, ld!(field, s) - ld!(scale, t) * ld!(dp, t));
}

/// Nonlinear media, step 1: save E^n at the listed cells.
#[spirv(compute(threads(256)))]
pub fn nl_save(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    st!(prev, t, ld!(field, ld!(idx, t)));
}

/// Nonlinear media, step 2: implicit chi2/chi3 solve (Newton, four steps
/// from the linearised guess; see `nl_solve` in the CPU engine).
#[spirv(compute(threads(256)))]
pub fn nl_apply(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] c2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] c3: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    let e = ld!(prev, t);
    let d = ld!(field, s) - e;
    let a = ld!(c2, t);
    let b = ld!(c3, t);
    let mut u = d / (1.0 + 2.0 * a * e + 3.0 * b * e * e);
    unroll4!(it, {
        let f = u + a * (2.0 * e * u + u * u) + b * (3.0 * e * e * u + 3.0 * e * u * u + u * u * u) - d;
        let fp = 1.0 + a * (2.0 * e + 2.0 * u) + b * (3.0 * e * e + 6.0 * e * u + 3.0 * u * u);
        u -= f / fp;
    });
    st!(field, s, e + u);
}

// ---------------------------------------------------------------------------
// Off-diagonal permittivity tensors, oriented and gyrotropic poles, complex
// tensors (the neighbour pattern of `tensor_apply` in kernels/cuda/src/main.rs).
// ---------------------------------------------------------------------------

/// dD = (E_lin - ca E^n) cdt / cb over `n` storage cells from `s0` (the
/// tensor buffers hold storage planes [p0, p1): element `off + t`).
#[spirv(compute(threads(256)))]
pub fn tensor_dd(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PTensorDd,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] en: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ca: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = p.s0 + t;
    let b = ld!(cb, s);
    let mut a = 1.0f32;
    if p.has_ca != 0 {
        a = ld!(ca, s);
    }
    let mut v = 0.0f32;
    if b != 0.0 {
        v = (ld!(field, s) - a * ld!(en, p.off + t)) * (p.cdt / b);
    }
    st!(dd, p.off + t, v);
}

/// Index in a plane-range buffer of neighbour `w` (0..8) of the E_a cell at
/// storage plane `pi`, row `j`, column `k`: offsets {0, +e_a} x {0, -e_b}
/// with b = a + 1 (w < 4) or a + 2; -1 outside a non-periodic range.
#[inline(always)]
fn nb_index(a: u32, w: u32, pi: i32, j: i32, k: i32, lo: i32, hi: i32, ny: i32, nz: i32, wrap: u32) -> i32 {
    let second = w >= 4;
    let b = if second { (a + 2) % 3 } else { (a + 1) % 3 };
    let up = (w & 1) != 0;
    let dn = (w & 2) != 0;
    let mut x = pi + (if up && a == 0 { 1 } else { 0 }) - (if dn && b == 0 { 1 } else { 0 });
    let mut y = j + (if up && a == 1 { 1 } else { 0 }) - (if dn && b == 1 { 1 } else { 0 });
    let mut z = k + (if up && a == 2 { 1 } else { 0 }) - (if dn && b == 2 { 1 } else { 0 });
    let mut ok = true;
    if x < lo || x >= hi {
        if (wrap & 1) != 0 {
            x = if x < lo { x + (hi - lo) } else { x - (hi - lo) };
        } else {
            ok = false;
        }
    }
    if y < 0 || y >= ny {
        if (wrap & 2) != 0 {
            y = if y < 0 { y + ny } else { y - ny };
        } else {
            ok = false;
        }
    }
    if z < 0 || z >= nz {
        if (wrap & 4) != 0 {
            z = if z < 0 { z + nz } else { z - nz };
        } else {
            ok = false;
        }
    }
    if ok { (x - lo) * ny * nz + y * nz + z } else { -1 }
}

/// 0/1 weights (a == 0, a == 1, a == 2) for an axis a in 0..3, from integer
/// arithmetic (no comparison or select for a driver to fold into a branch).
#[inline(always)]
fn axis_weights(a: u32) -> (f32, f32, f32) {
    let w1 = a & 1;
    let w2 = (a >> 1) & 1;
    let w0 = 1 - (w1 | w2);
    (w0 as f32, w1 as f32, w2 as f32)
}

/// The four-point neighbour averages of the tensor media (`tensor_apply`,
/// `gyro_apply`, `herm_apply`): the thread of a 1-D launch over the `p.n`
/// listed cells (returns past the list) declares `t`, the cell's storage
/// index `s`, its plane and indices (`pi`, `j`, `k`), `lo` (`p.p0`), `ny`,
/// `nz`, optionally the axis binding, then the zero accumulators, and runs
/// `$first` / `$second` for each present neighbour of component a+1 / a+2
/// at index `o` (`nb_index`).
macro_rules! tensor_neighbours {
    ($gid:ident, $nwg:ident, $p:ident, $idx:ident; $t:ident, $s:ident, $ny:ident, $nz:ident, $pi:ident, $j:ident, $k:ident, $lo:ident;
     $(let $a:ident = $av:expr;)? [$($acc:ident),*]; $axis:expr; |$o:ident| $first:block $second:block) => {
        let $t = lin($gid, $nwg);
        if $t >= $p.n {
            return;
        }
        let $s = ld!($idx, $t);
        let $ny = $p.ny as i32;
        let $nz = $p.nz as i32;
        let plane = $p.ny * $p.nz;
        let $pi = ($s / plane) as i32;
        let rem = ($s % plane) as i32;
        let $j = rem / $nz;
        let $k = rem % $nz;
        let $lo = $p.p0 as i32;
        let hi = $p.p1 as i32;
        $(let $a = $av;)?
        $(let mut $acc = 0.0f32;)*
        unroll8!(w, {
            let $o = nb_index($axis, w, $pi, $j, $k, $lo, hi, $ny, $nz, $p.wrap);
            if $o >= 0 {
                if w >= 4 $second else $first
            }
        });
    };
}

/// E_a += 0.25 (c1 <dD_b> + c2 <dD_c> + m1 <E_b> + m2 <E_c>) and the
/// oriented poles (see `tensor_apply` in kernels/cuda/src/main.rs).
#[spirv(compute(threads(256)))]
pub fn tensor_apply(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PTensor,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] c1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] c2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dd1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dd2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] m1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] m2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] en1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] en2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] en_own: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] opm: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] oscale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] optab: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] ost: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] osp: &mut [f32],
) {
    tensor_neighbours!(gid, nwg, p, idx; t, s, ny, nz, pi, j, k, lo; let a = p.axis; [acc1, acc2, ae1, ae2]; a; |o| {
        acc1 += ld!(dd1, o);
        if p.lossy != 0 {
            ae1 += ld!(en1, o);
        }
    } {
        acc2 += ld!(dd2, o);
        if p.lossy != 0 {
            ae2 += ld!(en2, o);
        }
    });
    let mut v = ld!(c1, t) * acc1 + ld!(c2, t) * acc2;
    if p.lossy != 0 {
        v += ld!(m1, t) * ae1 + ld!(m2, t) * ae2;
    }
    st!(field, s, ld!(field, s) + 0.25 * v);
    if p.np != 0 {
        let row = ld!(opm, t);
        if row != u32::MAX {
            let own = ld!(en_own, (pi - lo) * ny * nz + j * nz + k);
            let eb1 = 0.25 * ae1;
            let eb2 = 0.25 * ae2;
            // E^n at the cell in x, y, z order (the own component along a,
            // the averages across) with 0/1 weights instead of a three-way
            // branch on a: the NVIDIA Vulkan driver compiled that branch
            // wrongly (components y and z got another component's ordering).
            // The weights are exact (v * 1 + w * 0 = v), so the values and
            // the order of the sum below stay those of the CPU engine.
            let (m0, m1, m2) = axis_weights(a);
            let ex = own * m0 + eb2 * m1 + eb1 * m2;
            let ey = eb1 * m0 + own * m1 + eb2 * m2;
            let ez = eb2 * m0 + eb1 * m1 + own * m2;
            let mut ds = 0.0f32;
            unroll!(pp < p.np, {
                let tb = (row * p.np + pp) * 6;
                let drive = ld!(optab, tb + 3) * ex + ld!(optab, tb + 4) * ey + ld!(optab, tb + 5) * ez;
                let o = pp * p.n + t;
                let s0 = ld!(ost, o);
                let sn = ld!(optab, tb) * s0 + ld!(optab, tb + 1) * ld!(osp, o) + ld!(optab, tb + 2) * drive;
                st!(osp, o, s0);
                st!(ost, o, sn);
                ds += ld!(optab, tb + 3 + a) * (sn - s0);
            });
            st!(field, s, ld!(field, s) - ld!(oscale, t) * ds);
        }
    }
}

/// Gyrotropic poles (see `gyro_apply` in kernels/cuda/src/materials.rs):
/// P^{n+1} = A P^n + B P^{n-1} + C E^n per pole, E_a -= scale sum dP_a.
#[spirv(compute(threads(256)))]
pub fn gyro_apply(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PTensor,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] en_own: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] en1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] en2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] row: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] scale: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] tab: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] pol: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] pp: &mut [f32],
) {
    tensor_neighbours!(gid, nwg, p, idx; t, s, ny, nz, pi, j, k, lo; let a = p.axis; [ae1, ae2]; a; |o| {
        ae1 += ld!(en1, o);
    } {
        ae2 += ld!(en2, o);
    });
    let own = ld!(en_own, (pi - lo) * ny * nz + j * nz + k);
    let eb1 = 0.25 * ae1;
    let eb2 = 0.25 * ae2;
    let ev = if a == 0 {
        [own, eb1, eb2]
    } else if a == 1 {
        [eb2, own, eb1]
    } else {
        [eb1, eb2, own]
    };
    let n = p.n;
    let r = ld!(row, t);
    let mut dp = 0.0f32;
    unroll!(pl < p.np, {
        let tb = (r * p.np + pl) * 27;
        let o0 = (pl * 3) * n + t;
        let pc = [ld!(pol, o0), ld!(pol, o0 + n), ld!(pol, o0 + 2 * n)];
        let pm = [ld!(pp, o0), ld!(pp, o0 + n), ld!(pp, o0 + 2 * n)];
        unroll3!(rr, {
            let mut v = 0.0f32;
            unroll3!(cc, {
                v += ld!(tab, tb + rr * 3 + cc) * pc[cc as usize] + ld!(tab, tb + 9 + rr * 3 + cc) * pm[cc as usize] + ld!(tab, tb + 18 + rr * 3 + cc) * ev[cc as usize];
            });
            let o = o0 + rr * n;
            st!(pp, o, pc[rr as usize]);
            st!(pol, o, v);
            if rr == a {
                dp += v - pc[rr as usize];
            }
        });
    });
    st!(field, s, ld!(field, s) - ld!(scale, t) * dp);
}

/// Complex (Hermitian) tensors: the off-diagonal coupling of both parts
/// (see `crate::herm` in lightsim-core): with the four-point averages of
/// dD of the real (r) and imaginary (i) parts,
/// E_r += kr1 r1 + kr2 r2 - ki1 i1 - ki2 i2, E_i += kr1 i1 + kr2 i2 + ki1 r1 + ki2 r2.
#[spirv(compute(threads(256)))]
pub fn herm_apply(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PTensor,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] er: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ei: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] kr1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] kr2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ki1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ki2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] dr1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] dr2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] di1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] di2: &[f32],
) {
    tensor_neighbours!(gid, nwg, p, idx; t, s, ny, nz, pi, j, k, lo; [r1, r2, i1, i2]; p.axis; |o| {
        r1 += ld!(dr1, o);
        i1 += ld!(di1, o);
    } {
        r2 += ld!(dr2, o);
        i2 += ld!(di2, o);
    });
    let (r1, r2, i1, i2) = (0.25 * r1, 0.25 * r2, 0.25 * i1, 0.25 * i2);
    let (a1, a2, b1, b2) = (ld!(kr1, t), ld!(kr2, t), ld!(ki1, t), ld!(ki2, t));
    st!(er, s, ld!(er, s) + (a1 * r1 + a2 * r2 - b1 * i1 - b2 * i2));
    st!(ei, s, ld!(ei, s) + (a1 * i1 + a2 * i2 + b1 * r1 + b2 * r2));
}

// ---------------------------------------------------------------------------
// Zero-thickness sheets (see `sheet_pre_cell` / `sheet_post_cell` in
// lightsim-core's media/sheet.rs).
// ---------------------------------------------------------------------------

/// Sheet cells before the linear E update: save E^n, advance the poles,
/// dp = sum (P^{n+1} - P^n).
#[spirv(compute(threads(256)))]
pub fn sheet_pre(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PSheet,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] coefs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pol: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pp: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] dp: &mut [f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let e = ld!(field, ld!(idx, t));
    st!(prev, t, e);
    let mut acc = 0.0f32;
    unroll!(q < p.np, {
        let c = p.coff + q * 3;
        let o = q * n + t;
        let p0 = ld!(pol, o);
        let pn = ld!(coefs, c) * p0 + ld!(coefs, c + 1) * ld!(pp, o) + ld!(coefs, c + 2) * e;
        acc += pn - p0;
        st!(pp, o, p0);
        st!(pol, o, pn);
    });
    st!(dp, t, acc);
}

/// Sheet cells after the linear E update:
/// E = (E_lin - k dp - k (h - chi0) E^n) / (1 + k (h + chi0)).
#[spirv(compute(threads(256)))]
pub fn sheet_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PSheet,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] dp: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] kk: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    let k = ld!(kk, t);
    let elin = ld!(field, s);
    st!(field, s, (elin - k * ld!(dp, t) - k * (p.h - p.chi0) * ld!(prev, t)) / (1.0 + k * (p.h + p.chi0)));
}

// ---------------------------------------------------------------------------
// Conformal metal and held faces (see `conformal_h`, `conformal_z` and
// `hold_h` in lightsim-core's engine/cpu.rs).
// ---------------------------------------------------------------------------

/// The Dey-Mittra correction of the cut faces of one H component:
/// H_a[h[f]] += ((w0 E_c[e0] + w1 E_c[e1]) + w2 E_b[e2]) + w3 E_b[e3].
#[spirv(compute(threads(256)))]
pub fn conformal_h(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PConf,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ha: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ec: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hidx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] eidx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] wt: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let f = p.f0 + t;
    let q = 4 * f;
    let s = ld!(wt, q) * ld!(ec, ld!(eidx, q)) + ld!(wt, q + 1) * ld!(ec, ld!(eidx, q + 1));
    let s = s + ld!(wt, q + 2) * ld!(eb, ld!(eidx, q + 2));
    let d = s + ld!(wt, q + 3) * ld!(eb, ld!(eidx, q + 3));
    let h = ld!(hidx, f);
    st!(ha, h, ld!(ha, h) + d);
}

/// The surface impedance of lossy conformal metal on the faces of one H
/// component (after `conformal_h`).
#[spirv(compute(threads(256)))]
pub fn conformal_z(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PConf,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ha: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hidx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] slot: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] coef: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] state: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let f = p.f0 + t;
    let r = ld!(slot, f);
    if r == u32::MAX {
        return;
    }
    let k = p.k;
    let c = r * (2 * k + 2);
    let so = r * (k + 1);
    let h = ld!(hidx, f);
    let hs = ld!(ha, h);
    let ho = ld!(state, so);
    let mut acc = ld!(coef, c) * (hs - ho) - ld!(coef, c + 1) * ho;
    unroll!(q < k, {
        acc += ld!(coef, c + 2 + q) * (ld!(state, so + 1 + q) - ho);
    });
    let hn = ho + acc;
    let hm = 0.5 * (hn + ho);
    unroll!(q2 < k, {
        let sv = ld!(state, so + 1 + q2);
        st!(state, so + 1 + q2, sv + ld!(coef, c + 2 + k + q2) * (hm - sv));
    });
    st!(state, so, hn);
    st!(ha, h, hn);
}

/// Held faces: H_a[h[f]] = 0.
#[spirv(compute(threads(256)))]
pub fn hold_h(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PConf,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ha: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hidx: &[u32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    st!(ha, ld!(hidx, p.f0 + t), 0.0);
}

// ---------------------------------------------------------------------------
// chi3 with a Raman response (see `raman_save` / `raman_apply` in
// kernels/cuda/src/materials.rs).
// ---------------------------------------------------------------------------

/// Save E^n and advance Q^{n+1} = c0 Q^n + c1 Q^{n-1} + c2 (E^n)^2.
#[spirv(compute(threads(256)))]
pub fn raman_save(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] coefs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] q: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] qp: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let e = ld!(field, ld!(idx, t));
    let c = ld!(matid, t) * 3;
    st!(prev, t, e);
    let q0 = ld!(q, t);
    let qn = ld!(coefs, c) * q0 + ld!(coefs, c + 1) * ld!(qp, t) + ld!(coefs, c + 2) * (e * e);
    st!(qp, t, q0);
    st!(q, t, qn);
}

/// Implicit solve for E^{n+1} of a chi3 cell with a Raman part (`raman_solve`).
#[spirv(compute(threads(256)))]
pub fn raman_apply(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] c2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] c3: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] cr: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] qp: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    let e = ld!(prev, t);
    let a = ld!(c2, t);
    let b = ld!(c3, t);
    let r = ld!(cr, t);
    let q1 = ld!(q, t);
    let d = ld!(field, s) - e - r * e * (q1 - ld!(qp, t));
    let l = 1.0 + r * q1;
    let mut u = d / (l + 2.0 * a * e + 3.0 * b * e * e);
    unroll4!(it, {
        let f = u * l + a * (2.0 * e * u + u * u) + b * (3.0 * e * e * u + 3.0 * e * u * u + u * u * u) - d;
        let fp = l + a * (2.0 * e + 2.0 * u) + b * (3.0 * e * e + 6.0 * e * u + 3.0 * u * u);
        u -= f / fp;
    });
    st!(field, s, e + u);
}

/// Plug-in media: out[t] = field[idx[t]].
#[spirv(compute(threads(256)))]
pub fn list_gather(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    st!(out, t, ld!(field, ld!(idx, t)));
}

/// Plug-in media: field[idx[t]] = vals[t].
#[spirv(compute(threads(256)))]
pub fn list_scatter(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PList,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vals: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    st!(field, ld!(idx, t), ld!(vals, t));
}

// ---------------------------------------------------------------------------
// The fixed-angle (broadband oblique incidence) engine: the coupling of the
// transformed fields (see kernels/cuda/src/fixed_angle.rs and
// lightsim_core::engine::fixed_angle). Edge modes along the propagation
// axis: 0 zero, 1 mirror with factor `edge_f`.
// ---------------------------------------------------------------------------

/// Coordinate along `axis` of interior cell `c` (x slowest).
#[inline(always)]
fn coord(c: u32, axis: u32, ny: u32, nz: u32) -> u32 {
    if axis == 0 {
        c / (ny * nz)
    } else if axis == 1 {
        (c / nz) % ny
    } else {
        c % nz
    }
}

/// F[s] = (d_q H_u at time n) - sigma (conduction current of E_p^n).
#[spirv(compute(threads(256)))]
pub fn fa_pass_f(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPass,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] f: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hu: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ho: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ep: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] cb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ca: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] invq: &[f32],
) {
    let c = lin(gid, nwg);
    if c >= p.ncell {
        return;
    }
    let s = p.ny * p.nz + c;
    let jq = coord(c, p.axis, p.ny, p.nz);
    let h0 = ld!(hu, s);
    let o0 = ld!(ho, s);
    let mut an = 0.0f32;
    let mut ao = 0.0f32;
    // (along x the ghost plane holds the neighbour, refreshed by the host)
    if jq > 0 || p.axis == 0 {
        an = ld!(hu, s - p.sa);
        ao = ld!(ho, s - p.sa);
    } else if p.periodic != 0 {
        let w = s + (p.na - 1) * p.sa;
        an = ld!(hu, w);
        ao = ld!(ho, w);
    } else if p.edge_mode == 1 {
        an = p.edge_f * h0;
        ao = p.edge_f * o0;
    }
    let d = 0.5 * ((h0 - an) + (o0 - ao)) * ld!(invq, jq);
    let mut jc = 0.0f32;
    if p.has_ca != 0 {
        let cbv = ld!(cb, s);
        if cbv != 0.0 {
            jc = (1.0 - ld!(ca, s)) / cbv * ld!(ep, s);
        }
    }
    st!(f, s, d - p.sigma * jc);
}

/// `(along, start, sw)` of the fixed-angle CPML kernels: the position of
/// cell (`i`, `j`, `k`) along the slab axis `p.w`, the slab's first
/// position and the storage stride along the axis.
macro_rules! fa_slab_axis {
    ($p:ident, $i:ident, $j:ident, $k:ident) => {
        if $p.w == 0 {
            ($i, $p.x0, $p.ny * $p.nz)
        } else if $p.w == 1 {
            ($j, $p.y0, $p.nz)
        } else {
            ($k, $p.z0, 1)
        }
    };
}

/// CPML part of d_w H_u at time n in F, one slab.
#[spirv(compute(threads(256)))]
pub fn fa_pml_f(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPml,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] f: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hu: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ho: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] psi: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] eb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ea: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ek: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] invw: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, i, j, k, s);
    let (along, start, sw) = fa_slab_axis!(p, i, j, k);
    let qq = along - start;
    let h0 = ld!(hu, s);
    let o0 = ld!(ho, s);
    let mut ln = 0.0f32;
    let mut lo = 0.0f32;
    if along > 0 || p.w == 0 {
        ln = ld!(hu, s - sw);
        lo = ld!(ho, s - sw);
    } else if p.edge_mode == 1 {
        ln = p.edge_f * h0;
        lo = p.edge_f * o0;
    }
    let inv = ld!(invw, along);
    let dn = (h0 - ln) * inv;
    let dold = (o0 - lo) * inv;
    let p0 = ld!(psi, t);
    let pn = ld!(eb, qq) * p0 + ld!(ea, qq) * dn;
    st!(psi, t, pn);
    st!(f, s, ld!(f, s) + ((ld!(ek, qq) - 1.0) * 0.5 * (dn + dold) + 0.5 * (p0 + pn)));
}

/// x[idx[e]] += fac[e] a (source-plane corrections).
#[spirv(compute(threads(256)))]
pub fn fa_corr(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaCorr,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fac: &[f32],
) {
    let t = lin(gid, nwg);
    if t >= p.n {
        return;
    }
    let s = ld!(idx, t);
    st!(x, s, ld!(x, s) + ld!(fac, t) * p.a);
}

/// F[s] -= sigma jw J^n at the dispersive cells of E_p.
#[spirv(compute(threads(256)))]
pub fn fa_pole_j(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPole,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] f: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ep: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] jw: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ys: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] tab: &[f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let m = ld!(matid, t);
    let np = p.npole;
    let en = ld!(ep, s);
    let mut jn = 0.0f32;
    unroll!(q < np, {
        let c = (m * np + q) * 9;
        jn += ld!(tab, c + 6) * ld!(ys, (q * 2) * n + t) + ld!(tab, c + 7) * ld!(ys, (q * 2 + 1) * n + t) + ld!(tab, c + 8) * en;
    });
    st!(f, s, ld!(f, s) - p.sigma * ld!(jw, t) * jn);
}

/// Back substitution and Sherman-Morrison correction of one line (the
/// forward sweep has left d' in place).
#[inline(always)]
fn line_back(x: &mut [f32], cp: &[f32], zs: &[f32], r: f32, base: u32, su: u32, n: u32) {
    let mut next = ld!(x, base + (n - 1) * su);
    let mut i = n - 1;
    while i > 0 {
        i -= 1;
        let si = base + i * su;
        let y = ld!(x, si) - ld!(cp, si) * next;
        st!(x, si, y);
        next = y;
    }
    let fct = ld!(x, base) + r * ld!(x, base + (n - 1) * su);
    let mut i = 0u32;
    while i < n {
        let si = base + i * su;
        st!(x, si, ld!(x, si) - fct * ld!(zs, si));
        i += 1;
    }
}

/// One line of the tilt axis per thread (`fa_line_h`, `fa_line_e`):
/// declares `n`, `su`, `base` (the line's first cell), `sv` and `tv`, runs
/// the forward sweep of the line's tridiagonal system with the right-hand
/// side `$rhs` of cell `i` (storage index `si`) computed on the fly, then
/// `line_back`. Returns past the last line.
macro_rules! line_solve {
    ($gid:ident, $nwg:ident, $p:ident, $x:ident, $lo:ident, $idn:ident, $cp:ident, $zs:ident, $rl:ident;
     |$i:ident, $si:ident, $n:ident, $su:ident, $base:ident, $sv:ident, $tv:ident| $rhs:block) => {
        let l = lin($gid, $nwg);
        if l >= $p.nlines {
            return;
        }
        let $n = $p.n;
        let $su = $p.su;
        let $base = $p.off + (l / $p.n2) * $p.st1 + (l % $p.n2) * $p.st2;
        let ($sv, $tv) = ($p.sv, $p.tv);
        let mut prev = 0.0f32;
        let mut $i = 0u32;
        while $i < $n {
            let $si = $base + $i * $su;
            let rhs = $rhs;
            let d = (rhs - ld!($lo, $si) * prev) * ld!($idn, $si);
            st!($x, $si, d);
            prev = d;
            $i += 1;
        }
        line_back($x, $cp, $zs, ld!($rl, l), $base, $su, $n);
    };
}

/// Q_q update along one line of the tilt axis per thread.
#[spirv(compute(threads(256)))]
pub fn fa_line_h(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaLine,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hq: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] wo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] f: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ca: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ch: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] idu: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] lo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] cp: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] idn: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] zs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] rl: &[f32],
) {
    line_solve!(gid, nwg, p, hq, lo, idn, cp, zs, rl; |i, si, n, su, base, sv, tv| {
        let sm = base + ((i + n - 1) % n) * su;
        let ip1 = (i + 1) % n;
        let sp = base + ip1 * su;
        let c0 = ld!(cb, si);
        let c1 = ld!(cb, sp);
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        if c0 != 0.0 {
            let mut a0 = 1.0f32;
            if p.has_ca != 0 {
                a0 = ld!(ca, si);
            }
            e0 = 2.0 * c0 / (tv * (1.0 + a0));
        }
        if c1 != 0.0 {
            let mut a1 = 1.0f32;
            if p.has_ca != 0 {
                a1 = ld!(ca, sp);
            }
            e1 = 2.0 * c1 / (tv * (1.0 + a1));
        }
        let mut chq = p.chs;
        if p.has_ch != 0 {
            chq = ld!(ch, si);
        }
        let k = chq * sv * sv / tv;
        let hc = 0.5 * chq * sv;
        let w0 = ld!(wo, si);
        let wm = ld!(wo, sm);
        let wp = ld!(wo, sp);
        ld!(hq, si) - 0.25 * k * (e0 * (wm + w0) + e1 * (w0 + wp)) - 0.5 * hc * (e0 * (w0 - wm) * ld!(idu, i) + e1 * (wp - w0) * ld!(idu, ip1))
            + chq * sv * 0.5 * (e0 * ld!(f, si) + e1 * ld!(f, sp))
    });
}

/// P_p update along one line of the tilt axis per thread.
#[spirv(compute(threads(256)))]
pub fn fa_line_e(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaLine,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ep: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] yo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] kb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ch: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ipu: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] lo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] cp: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] idn: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] zs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] rl: &[f32],
) {
    line_solve!(gid, nwg, p, ep, lo, idn, cp, zs, rl; |i, si, n, su, base, sv, tv| {
        let im1 = (i + n - 1) % n;
        let sm = base + im1 * su;
        let sp = base + ((i + 1) % n) * su;
        let mut chi = p.chs;
        let mut chm = p.chs;
        if p.has_ch != 0 {
            chi = ld!(ch, si);
            chm = ld!(ch, sm);
        }
        let r_hi = chi / tv;
        let r_lo = chm / tv;
        let cbp = ld!(cb, si);
        let k = cbp * sv * sv / tv;
        let hc = 0.5 * cbp * sv;
        let y0 = ld!(yo, si);
        let ym = ld!(yo, sm);
        let yp = ld!(yo, sp);
        let g_hi = (yp - y0) * ld!(ipu, i) - ld!(kb, si);
        let g_lo = (y0 - ym) * ld!(ipu, im1) - ld!(kb, sm);
        ld!(ep, si) - 0.25 * k * (r_hi * (y0 + yp) + r_lo * (ym + y0)) - 0.5 * hc * (r_hi * g_hi + r_lo * g_lo)
    });
}

/// K[s] = d_p E_u at time n + d_p E_u at time n + 1, at the H cells.
#[spirv(compute(threads(256)))]
pub fn fa_pass_k(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPass,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] kb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eu: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] invp: &[f32],
) {
    let c = lin(gid, nwg);
    if c >= p.ncell {
        return;
    }
    let s = p.ny * p.nz + c;
    let jp = coord(c, p.axis, p.ny, p.nz);
    let e0 = ld!(eu, s);
    let o0 = ld!(eo, s);
    let mut an = 0.0f32;
    let mut ao = 0.0f32;
    if jp + 1 < p.na || p.axis == 0 {
        an = ld!(eu, s + p.sa);
        ao = ld!(eo, s + p.sa);
    } else if p.periodic != 0 {
        let w = s - (p.na - 1) * p.sa;
        an = ld!(eu, w);
        ao = ld!(eo, w);
    } else if p.edge_mode == 1 {
        an = p.edge_f * e0;
        ao = p.edge_f * o0;
    }
    st!(kb, s, ((an - e0) + (ao - o0)) * ld!(invp, jp));
}

/// CPML part of d_w E_u (times n and n + 1) in K, one slab.
#[spirv(compute(threads(256)))]
pub fn fa_pml_k(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPml,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] kb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eu: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] psi: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ha: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] hk: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] invw: &[f32],
) {
    box_thread!(gid, nwg, p.[x0, y0, z0, lx, ly, lz]; t, i, j, k, s);
    let (along, start, sw) = fa_slab_axis!(p, i, j, k);
    let qq = along - start;
    let e0 = ld!(eu, s);
    let o0 = ld!(eo, s);
    let mut hn = 0.0f32;
    let mut ho = 0.0f32;
    if along + 1 < p.nw || p.w == 0 {
        hn = ld!(eu, s + sw);
        ho = ld!(eo, s + sw);
    } else if p.edge_mode == 1 {
        hn = p.edge_f * e0;
        ho = p.edge_f * o0;
    }
    let inv = ld!(invw, along);
    let dn = (hn - e0) * inv;
    let dold = (ho - o0) * inv;
    let p0 = ld!(psi, t);
    let pn = ld!(hb, qq) * p0 + ld!(ha, qq) * dn;
    st!(psi, t, pn);
    st!(kb, s, ld!(kb, s) + ((ld!(hk, qq) - 1.0) * (dn + dold) + p0 + pn));
}

/// Before the P_p solves: E*[s] -= w (J^n + J0) / 2 at the dispersive cells
/// of one component (`is_u`: the tilt component, final after division by
/// 1 + w g / 2).
#[spirv(compute(threads(256)))]
pub fn fa_poles_pre(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPole,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] e: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] wt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ys: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] tab: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] gsum: &[f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let m = ld!(matid, t);
    let np = p.npole;
    let y = ld!(eo, s);
    let mut j = 0.0f32;
    unroll!(q < np, {
        let c = (m * np + q) * 9;
        let y0 = ld!(ys, (q * 2) * n + t);
        let y1 = ld!(ys, (q * 2 + 1) * n + t);
        j += ld!(tab, c + 6) * y0 + ld!(tab, c + 7) * y1 + ld!(tab, c + 8) * y;
        j += ld!(tab, c + 6) * (ld!(tab, c) * y0 + ld!(tab, c + 1) * y1 + ld!(tab, c + 4) * y) + ld!(tab, c + 7) * (ld!(tab, c + 2) * y0 + ld!(tab, c + 3) * y1 + ld!(tab, c + 5) * y);
    });
    let wv = ld!(wt, t);
    let mut x = ld!(e, s) - 0.5 * wv * j;
    if p.is_u != 0 {
        x /= 1.0 + 0.5 * wv * ld!(gsum, m);
    }
    st!(e, s, x);
}

/// After the solves: y^{n+1} = M y^n + v (E^n + E^{n+1}).
#[spirv(compute(threads(256)))]
pub fn fa_poles_post(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFaPole,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] e: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] idx: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] matid: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ys: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] tab: &[f32],
) {
    let t = lin(gid, nwg);
    let n = p.n;
    if t >= n {
        return;
    }
    let s = ld!(idx, t);
    let m = ld!(matid, t);
    let np = p.npole;
    let sum = ld!(eo, s) + ld!(e, s);
    unroll!(q < np, {
        let c = (m * np + q) * 9;
        let i0 = (q * 2) * n + t;
        let i1 = (q * 2 + 1) * n + t;
        let y0 = ld!(ys, i0);
        let y1 = ld!(ys, i1);
        st!(ys, i0, ld!(tab, c) * y0 + ld!(tab, c + 1) * y1 + ld!(tab, c + 4) * sum);
        st!(ys, i1, ld!(tab, c + 2) * y0 + ld!(tab, c + 3) * y1 + ld!(tab, c + 5) * sum);
    });
}
/// One thread: c[0] += 1. The host records it at the end of every
/// submission and compares the count with the submissions it made when it
/// reads results back: a submission the driver dropped (a GPU reset, which
/// some drivers report to no one) leaves the count short.
#[spirv(compute(threads(1)))]
pub fn sentinel(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] c: &mut [u32]) {
    st!(c, 0u32, ld!(c, 0u32) + 1);
}

pub mod fused;

pub mod autodiff;
