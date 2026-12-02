//! Device kernels of the 3-D electrostatic (anisotropic Poisson) solver on
//! the FDTD grid lines (`lightsim_eo::grid3d`): the matrix-free finite-volume
//! operator and the vector steps of Jacobi-preconditioned conjugate
//! gradients, in f64. Nodes are numbered x-major, `m = (i ny + j) nz + k`;
//! `gx`, `gy`, `gz` hold the conductance of the edge from a node to its +x,
//! +y, +z neighbour (0 past the last node, so the -y / -z neighbour of a
//! node on the low face reads a zero conductance and needs no bounds test).

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{DynamicSharedArray, kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
pub mod eo_statics_kernels {
    use super::*;

    /// y = A x on the free nodes (fixed nodes: y = 0).
    #[kernel]
    pub unsafe fn eo_apply(x: *const f64, y: *mut f64, gx: *const f64, gy: *const f64, gz: *const f64, fixed: *const u8, n: u64, sx: u64, sy: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            let mu = m as usize;
            if *fixed.add(mu) != 0 {
                *y.add(mu) = 0.0;
                return;
            }
            let xm = *x.add(mu);
            let mut s = 0.0f64;
            let st = [sx as usize, sy as usize, 1usize];
            let g = [gx, gy, gz];
            for a in 0..3 {
                let ga = *g[a].add(mu);
                if ga != 0.0 {
                    s += ga * (xm - *x.add(mu + st[a]));
                }
                if mu >= st[a] {
                    let gb = *g[a].add(mu - st[a]);
                    if gb != 0.0 {
                        s += gb * (xm - *x.add(mu - st[a]));
                    }
                }
            }
            *y.add(mu) = s;
        }
    }

    /// Partial dot products: out[block] = sum over a grid-stride range of a b
    /// (`stride` = threads in the grid; dynamic shared memory: one f64 per
    /// thread, a power-of-two block).
    #[kernel]
    pub unsafe fn eo_dot(a: *const f64, b: *const f64, out: *mut f64, n: u64, stride: u64) {
        let tid = thread::threadIdx_x() as usize;
        let bd = thread::blockDim_x() as u64;
        let mut i = (thread::blockIdx_x() as u64) * bd + tid as u64;
        let mut s = 0.0f64;
        unsafe {
            while i < n {
                s += *a.add(i as usize) * *b.add(i as usize);
                i += stride;
            }
            let smem: *mut f64 = DynamicSharedArray::<f64>::get();
            *smem.add(tid) = s;
            thread::sync_threads();
            let mut h = (bd as usize) / 2;
            while h > 0 {
                if tid < h {
                    *smem.add(tid) += *smem.add(tid + h);
                }
                thread::sync_threads();
                h /= 2;
            }
            if tid == 0 {
                *out.add(thread::blockIdx_x() as usize) = *smem;
            }
        }
    }

    /// x += alpha p, r -= alpha ap, z = r dinv.
    #[kernel]
    pub unsafe fn eo_step(x: *mut f64, r: *mut f64, z: *mut f64, p: *const f64, ap: *const f64, dinv: *const f64, alpha: f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            let mu = m as usize;
            *x.add(mu) += alpha * *p.add(mu);
            let rn = *r.add(mu) - alpha * *ap.add(mu);
            *r.add(mu) = rn;
            *z.add(mu) = rn * *dinv.add(mu);
        }
    }

    /// p = z + beta p.
    #[kernel]
    pub unsafe fn eo_direction(p: *mut f64, z: *const f64, beta: f64, n: u64) {
        let m = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if m >= n {
            return;
        }
        unsafe {
            let mu = m as usize;
            *p.add(mu) = *z.add(mu) + beta * *p.add(mu);
        }
    }
}

// The crate is only built for its PTX module; the kernel list is the PTX's
// entry points (`grep .entry`), not a hand-kept inventory.
fn main() {}
