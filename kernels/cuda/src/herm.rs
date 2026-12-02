//! Device kernel of the complex (Hermitian) permittivity tensors
//! (`lightsim_core::herm`): the off-diagonal coupling of the real and
//! imaginary field sets. Launched only for plans with such media
//! (`crates/lightsim-cuda/src/herm.rs`); dD is formed by `tensor_dd`.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
pub mod herm_kernels {
    use super::*;

    /// E_a,re += kR1 <dDr_b> + kR2 <dDr_c> - kI1 <dDi_b> - kI2 <dDi_c>,
    /// E_a,im += kR1 <dDi_b> + kR2 <dDi_c> + kI1 <dDr_b> + kI2 <dDr_c>, with
    /// b = a+1, c = a+2 and <.> the four-point averages of `tensor_apply`
    /// over storage planes [p0, p1) (`herm::averages` in the CPU engine).
    #[kernel]
    pub unsafe fn herm_apply(
        fr: *mut f32,
        fi: *mut f32,
        idx: *const u64,
        kr1: *const f32,
        kr2: *const f32,
        ki1: *const f32,
        ki2: *const f32,
        dr1: *const f32,
        dr2: *const f32,
        di1: *const f32,
        di2: *const f32,
        n: u32,
        axis: u32,
        ny: u32,
        nz: u32,
        p0: u32,
        p1: u32,
        wrap: u32,
    ) {
        let t = global_index!();
        if t >= n as usize {
            return;
        }
        unsafe {
            let s = *idx.add(t) as usize;
            tensor_neighbours!(s, ny, nz, p0, p1, axis, wrap; pi, j, k, lo, nyi, nzi, a; [r1, r2, i1, i2]; |second, o| {
                if second {
                    r2 += *dr2.add(o);
                    i2 += *di2.add(o);
                } else {
                    r1 += *dr1.add(o);
                    i1 += *di1.add(o);
                }
            });
            let (r1, r2, i1, i2) = (0.25 * r1, 0.25 * r2, 0.25 * i1, 0.25 * i2);
            let a1 = *kr1.add(t);
            let a2 = *kr2.add(t);
            let b1 = *ki1.add(t);
            let b2 = *ki2.add(t);
            *fr.add(s) += a1 * r1 + a2 * r2 - b1 * i1 - b2 * i2;
            *fi.add(s) += a1 * i1 + a2 * i2 + b1 * r1 + b2 * r2;
        }
    }
}
