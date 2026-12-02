//! Device kernels of conformal metal (`lightsim_core::plan::ConformalPlan`):
//! the Dey-Mittra correction of the H samples whose faces a metal surface
//! cuts, the surface impedance of lossy conformal metal on those faces
//! (`lightsim_core::plan::ConformalImpedance`) and the matching E
//! corrections of a fused step. Launched only for plans with conformal
//! metal (`crates/lightsim-cuda/src/conformal.rs`); the step kernels are
//! not changed by them.
//!
//! Faces are numbered component by component (`n0` H_x faces, `n1` H_y faces,
//! then H_z). Face `f` of component `a` has its four edges at `fe[4f..4f+4]`
//! (E_c, E_c, E_b, E_b with b = a + 1, c = a + 2 mod 3) and the weights
//! `fw[4f..4f+4]`; `dH = ((w0 E0 + w1 E1) + w2 E2) + w3 E3`, the order of the
//! CPU engine (`conformal_h`).

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
pub mod rf_conformal_kernels {
    use super::*;

    /// dH of face `f` (component `a`) from the E arrays (inside `unsafe`).
    macro_rules! face_dh {
        ($ex:expr, $ey:expr, $ez:expr, $fe:expr, $fw:expr, $f:expr, $a:expr) => {{
            let (ec, eb) = if $a == 0 { ($ez, $ey) } else if $a == 1 { ($ex, $ez) } else { ($ey, $ex) };
            let e = $fe.add(4 * $f);
            let w = $fw.add(4 * $f);
            let s = *w * *ec.add(*e as usize) + *w.add(1) * *ec.add(*e.add(1) as usize);
            let s = s + *w.add(2) * *eb.add(*e.add(2) as usize);
            s + *w.add(3) * *eb.add(*e.add(3) as usize)
        }};
    }

    /// H_a[fh[f]] += dH(f), one thread per cut face (E read from `ex..ez`).
    #[kernel]
    pub unsafe fn conf_h(ex: *const f32, ey: *const f32, ez: *const f32, hx: *mut f32, hy: *mut f32, hz: *mut f32, fh: *const u64, fe: *const u64, fw: *const f32, n0: u32, n1: u32, n: u32) {
        let t = (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize) + thread::threadIdx_x() as usize;
        if t >= n as usize {
            return;
        }
        let a = if t < n0 as usize { 0 } else if t < (n0 + n1) as usize { 1 } else { 2 };
        unsafe {
            let d = face_dh!(ex, ey, ez, fe, fw, t, a);
            let h = if a == 0 { hx } else if a == 1 { hy } else { hz };
            *h.add(*fh.add(t) as usize) += d;
        }
    }

    /// Fused step: E^{n+1}[tidx[t]] += sum_q tk[q] dH(tface[q]) over
    /// q in tstart[t]..tstart[t + 1] (dH from E^n in `ex..ez`, the new E in
    /// `bx..bz`); one thread per target sample, targets numbered component
    /// by component (`m0`, `m1`, then the rest). Targets below storage index
    /// `skip_below` are left alone (a plane the step kernel defers).
    #[kernel]
    pub unsafe fn conf_e(
        ex: *const f32,
        ey: *const f32,
        ez: *const f32,
        bx: *mut f32,
        by: *mut f32,
        bz: *mut f32,
        fe: *const u64,
        fw: *const f32,
        n0: u32,
        n1: u32,
        tidx: *const u64,
        tstart: *const u32,
        tface: *const u32,
        tk: *const f32,
        m0: u32,
        m1: u32,
        m: u32,
        skip_below: u64,
    ) {
        let t = (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize) + thread::threadIdx_x() as usize;
        if t >= m as usize {
            return;
        }
        unsafe {
            let s = *tidx.add(t);
            if s < skip_below {
                return;
            }
            let d = if t < m0 as usize { 0 } else if t < (m0 + m1) as usize { 1 } else { 2 };
            let mut acc = 0.0f32;
            let mut q = *tstart.add(t) as usize;
            let q1 = *tstart.add(t + 1) as usize;
            while q < q1 {
                let f = *tface.add(q) as usize;
                let a = if f < n0 as usize { 0 } else if f < (n0 + n1) as usize { 1 } else { 2 };
                acc += *tk.add(q) * face_dh!(ex, ey, ez, fe, fw, f, a);
                q += 1;
            }
            let b = if d == 0 { bx } else if d == 1 { by } else { bz };
            *b.add(s as usize) += acc;
        }
    }

    /// Conformal metal with a surface impedance (`ConformalImpedance`): as
    /// `conf_h`, then on faces with an impedance row (`zslot[f]` != u32::MAX)
    /// `H_new = H_o + D (H* - H_o) - E0 H_o + sum_q B_q (phi_q - H_o)`,
    /// `phi_q += x_q ((H_new + H_o) / 2 - phi_q)`, `H_o = H_new` (row `r`:
    /// coefficients `zc[r (2k + 2)..]` = [D, E0, B.., x..], state
    /// `zs[r (k + 1)..]` = [H_o, phi..]; the order of the CPU engine's
    /// `conformal_z`). `delta[f]` gets the face's total change of H (the
    /// fused step's E correction, `conf_ed`): `dH` without a row, `H_new -
    /// H` with one (`H` the value before this kernel).
    #[kernel]
    pub unsafe fn conf_hz(
        ex: *const f32,
        ey: *const f32,
        ez: *const f32,
        hx: *mut f32,
        hy: *mut f32,
        hz: *mut f32,
        fh: *const u64,
        fe: *const u64,
        fw: *const f32,
        n0: u32,
        n1: u32,
        n: u32,
        zslot: *const u32,
        zc: *const f32,
        zs: *mut f32,
        k: u32,
        delta: *mut f32,
    ) {
        let t = (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize) + thread::threadIdx_x() as usize;
        if t >= n as usize {
            return;
        }
        let a = if t < n0 as usize { 0 } else if t < (n0 + n1) as usize { 1 } else { 2 };
        unsafe {
            let d = face_dh!(ex, ey, ez, fe, fw, t, a);
            let h = if a == 0 { hx } else if a == 1 { hy } else { hz };
            let p = h.add(*fh.add(t) as usize);
            let hreg = *p;
            let hs = hreg + d;
            let r = *zslot.add(t);
            if r == u32::MAX {
                *p = hs;
                *delta.add(t) = d;
                return;
            }
            let k = k as usize;
            let c = zc.add(r as usize * (2 * k + 2));
            let s = zs.add(r as usize * (k + 1));
            let ho = *s;
            let mut acc = *c * (hs - ho) - *c.add(1) * ho;
            let mut q = 0usize;
            while q < k {
                acc += *c.add(2 + q) * (*s.add(1 + q) - ho);
                q += 1;
            }
            let hn = ho + acc;
            let hm = 0.5f32 * (hn + ho);
            q = 0;
            while q < k {
                let ph = s.add(1 + q);
                *ph += *c.add(2 + k + q) * (hm - *ph);
                q += 1;
            }
            *s = hn;
            *p = hn;
            *delta.add(t) = hn - hreg;
        }
    }

    /// Fused step with a surface impedance: as `conf_e`, the face's change
    /// read from `delta` (written by `conf_hz`) instead of recomputed.
    #[kernel]
    pub unsafe fn conf_ed(bx: *mut f32, by: *mut f32, bz: *mut f32, delta: *const f32, tidx: *const u64, tstart: *const u32, tface: *const u32, tk: *const f32, m0: u32, m1: u32, m: u32, skip_below: u64) {
        let t = (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize) + thread::threadIdx_x() as usize;
        if t >= m as usize {
            return;
        }
        unsafe {
            let s = *tidx.add(t);
            if s < skip_below {
                return;
            }
            let d = if t < m0 as usize { 0 } else if t < (m0 + m1) as usize { 1 } else { 2 };
            let mut acc = 0.0f32;
            let mut q = *tstart.add(t) as usize;
            let q1 = *tstart.add(t + 1) as usize;
            while q < q1 {
                acc += *tk.add(q) * *delta.add(*tface.add(q) as usize);
                q += 1;
            }
            let b = if d == 0 { bx } else if d == 1 { by } else { bz };
            *b.add(s as usize) += acc;
        }
    }
}

// The crate is only built for its PTX module; the kernel list is the PTX's
// entry points (`grep .entry`), not a hand-kept inventory.
fn main() {}
