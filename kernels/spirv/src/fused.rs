//! Fused single-kernel step: one dispatch computes H^{n+1/2} and E^{n+1} of
//! a whole step, the structure of `step_fused` in `kernels/cuda/src/main.rs`
//! (real fields; see there for the derivation of each term).
//!
//! Workgroups of (bk, bj) threads, the (z, y) tile, march along x over a
//! chunk of `chunk` planes. At each plane they compute the new H of their
//! tile and of a one-cell halo on the low y and z sides (recomputed instead
//! of a grid-wide barrier: thread row 0 computes the low-y halo row, the
//! first bj threads the low-z halo column), stage it in workgroup memory and
//! compute the new E from it; the new H of the plane before (the x
//! derivative) stays in registers. A chunk starts one plane early to obtain
//! it. Fields are read from one set of buffers (A) and written to another
//! (B), and so is the H-side CPML state, so no workgroup sees another's
//! half-updated data; the E-side CPML state is updated in place (each E
//! cell belongs to one thread). The host swaps the sets after the step.
//!
//! The update coefficients come from a per-cell material index (u8, u16 or
//! u32 packed into 32-bit words, or none for one material) into a table
//! [cbx, cby, cbz, cax, cay, caz] (`PFused::mat_mode`), which moves about
//! half the bytes per cell of the split kernels' coefficient arrays. The
//! table, the inverse spacings and the CPML profiles share one buffer
//! (offsets in [`PFused`]). Each tile shape is an entry point of its own
//! (`step_fused_<bk>x<bj>`): the workgroup size and the size of the staging
//! memory are fixed at compile time.

use super::*;

/// Row of the material table of storage cell `s` (see `mat_index!` in the
/// CUDA kernels): the index is packed in 32-bit words.
#[inline(always)]
fn mat_row(mat: &[u32], mode: u32, s: u32) -> u32 {
    if mode == 0 {
        0
    } else if mode == 1 {
        (ld!(mat, s >> 2) >> ((s & 3) * 8)) & 255
    } else if mode == 2 {
        (ld!(mat, s >> 1) >> ((s & 1) * 16)) & 0xffff
    } else {
        ld!(mat, s)
    }
}

/// E^{n+1} of the cell (i, j, k) (storage index s) from E^n and the new H
/// at the cell and its -x, -y, -z neighbours, with the CPML terms (E-side
/// state updated in place). Returns (Ex, Ey, Ez).
macro_rules! e_cell {
    ($p:expr, $cst:expr, $mat:expr, $pse:expr, $i:expr, $j:expr, $k:expr, $s:expr,
     $hx0:expr, $hy0:expr, $hz0:expr, $hy_xm:expr, $hz_xm:expr, $hx_ym:expr, $hz_ym:expr, $hx_zm:expr, $hy_zm:expr,
     $ex0:expr, $ey0:expr, $ez0:expr) => {{
        let i: u32 = $i;
        let j: u32 = $j;
        let k: u32 = $k;
        let s: u32 = $s;
        let nx = $p.nx;
        let ny = $p.ny;
        let nz = $p.nz;
        let dxi = ld!($cst, $p.o_idx + i);
        let dyi = ld!($cst, $p.o_idy + j);
        let dzi = ld!($cst, $p.o_idz + k);
        let dhz_x = ($hz0 - $hz_xm) * dxi;
        let dhy_x = ($hy0 - $hy_xm) * dxi;
        let dhx_y = ($hx0 - $hx_ym) * dyi;
        let dhz_y = ($hz0 - $hz_ym) * dyi;
        let dhy_z = ($hy0 - $hy_zm) * dzi;
        let dhx_z = ($hx0 - $hx_zm) * dzi;
        let m = 6 * mat_row($mat, $p.mat_mode, s);
        let cbx = ld!($cst, m);
        let cby = ld!($cst, m + 1);
        let cbz = ld!($cst, m + 2);
        let mut exn;
        let mut eyn;
        let mut ezn;
        if $p.lossy != 0 {
            exn = ld!($cst, m + 3) * $ex0 + cbx * (dhz_y - dhy_z);
            eyn = ld!($cst, m + 4) * $ey0 + cby * (dhx_z - dhz_x);
            ezn = ld!($cst, m + 5) * $ez0 + cbz * (dhy_x - dhx_y);
        } else {
            exn = $ex0 + cbx * (dhz_y - dhy_z);
            eyn = $ey0 + cby * (dhx_z - dhz_x);
            ezn = $ez0 + cbz * (dhy_x - dhx_y);
        }
        let nlx = $p.pml_x & 0xffff;
        let nhx = $p.pml_x >> 16;
        let nly = $p.pml_y & 0xffff;
        let nhy = $p.pml_y >> 16;
        let nlz = $p.pml_z & 0xffff;
        let nhz = $p.pml_z >> 16;
        if i < nlx || i + nhx >= nx {
            let cnt = (nlx + nhx) * ny * nz;
            let ip = if i < nlx { i } else { nlx + i + nhx - nx };
            let o = (ip * ny + j) * nz + k;
            let pr = $p.o_prx + 6 * i;
            let b = ld!($cst, pr);
            let a = ld!($cst, pr + 1);
            let km1 = ld!($cst, pr + 2) - 1.0;
            let pb = b * ld!($pse, o) + a * dhz_x;
            let pc = b * ld!($pse, o + cnt) + a * dhy_x;
            st!($pse, o, pb);
            st!($pse, o + cnt, pc);
            eyn -= cby * (km1 * dhz_x + pb);
            ezn += cbz * (km1 * dhy_x + pc);
        }
        if j < nly || j + nhy >= ny {
            let npy = nly + nhy;
            let cnt = nx * npy * nz;
            let jp = if j < nly { j } else { nly + j + nhy - ny };
            let o = $p.o_psy + (i * npy + jp) * nz + k;
            let pr = $p.o_pry + 6 * j;
            let b = ld!($cst, pr);
            let a = ld!($cst, pr + 1);
            let km1 = ld!($cst, pr + 2) - 1.0;
            let pb = b * ld!($pse, o) + a * dhx_y;
            let pc = b * ld!($pse, o + cnt) + a * dhz_y;
            st!($pse, o, pb);
            st!($pse, o + cnt, pc);
            ezn -= cbz * (km1 * dhx_y + pb);
            exn += cbx * (km1 * dhz_y + pc);
        }
        if k < nlz || k + nhz >= nz {
            let npz = nlz + nhz;
            let cnt = nx * ny * npz;
            let kp = if k < nlz { k } else { nlz + k + nhz - nz };
            let o = $p.o_psz + (i * ny + j) * npz + kp;
            let pr = $p.o_prz + 6 * k;
            let b = ld!($cst, pr);
            let a = ld!($cst, pr + 1);
            let km1 = ld!($cst, pr + 2) - 1.0;
            let pb = b * ld!($pse, o) + a * dhy_z;
            let pc = b * ld!($pse, o + cnt) + a * dhx_z;
            st!($pse, o, pb);
            st!($pse, o + cnt, pc);
            exn -= cbx * (km1 * dhy_z + pb);
            eyn += cby * (km1 * dhx_z + pc);
        }
        (exn, eyn, ezn)
    }};
}

/// H^{n+1/2} of the cell (i, jj, kk) from the A buffers, with the CPML terms
/// (the new H-side state written when `wr`). With `carry`, Ey/Ez of the cell
/// are `cy`/`cz` (loaded by the plane before as its +x neighbours). With
/// `bloch`, a high y/z boundary of code 3 wraps with the phase of `p`:
/// E(n) = bc E(0) + sg bs E_w(0), `exw`.. the other part's fields (`sg` = -1
/// when the cell's part is the imaginary one of the pair, see
/// `step_fused_bloch_*`). Returns (Hx, Hy, Hz, Ex, Ey, Ez, s, Ey(+x), Ez(+x)).
macro_rules! h_cell {
    ($p:expr, $cst:expr, $ex:expr, $ey:expr, $ez:expr, $hx:expr, $hy:expr, $hz:expr, $psr:expr, $psw:expr,
     $i:expr, $jj:expr, $kk:expr, $wr:expr, $carry:expr, $cy:expr, $cz:expr,
     $bloch:expr, $exw:expr, $eyw:expr, $ezw:expr, $sg:expr) => {{
        let ii: u32 = $i;
        let jj: u32 = $jj;
        let kk: u32 = $kk;
        let nx = $p.nx;
        let ny = $p.ny;
        let nz = $p.nz;
        let plane = ny * nz;
        let bc_yhi = ($p.bc >> 4) & 15;
        let bc_zhi = ($p.bc >> 12) & 15;
        let s = ((ii + 1) * ny + jj) * nz + kk;
        let ex0 = ld!($ex, s);
        let mut ey0 = $cy;
        let mut ez0 = $cz;
        if !$carry {
            ey0 = ld!($ey, s);
            ez0 = ld!($ez, s);
        }
        let ey_xp = ld!($ey, s + plane);
        let ez_xp = ld!($ez, s + plane);
        let mut ex_yp = 0.0f32;
        let mut ez_yp = 0.0f32;
        if jj + 1 < ny {
            ex_yp = ld!($ex, s + nz);
            ez_yp = ld!($ez, s + nz);
        } else if bc_yhi == 1 {
            ex_yp = ld!($ex, s - (ny - 1) * nz);
            ez_yp = ld!($ez, s - (ny - 1) * nz);
        } else if bc_yhi == 2 {
            ex_yp = ex0;
            ez_yp = ez0;
        } else if $bloch && bc_yhi == 3 {
            let w = s - (ny - 1) * nz;
            ex_yp = $p.bcy * ld!($ex, w) + $sg * $p.bsy * ld!($exw, w);
            ez_yp = $p.bcy * ld!($ez, w) + $sg * $p.bsy * ld!($ezw, w);
        }
        let mut ex_zp = 0.0f32;
        let mut ey_zp = 0.0f32;
        if kk + 1 < nz {
            ex_zp = ld!($ex, s + 1);
            ey_zp = ld!($ey, s + 1);
        } else if bc_zhi == 1 {
            ex_zp = ld!($ex, s - (nz - 1));
            ey_zp = ld!($ey, s - (nz - 1));
        } else if bc_zhi == 2 {
            ex_zp = ex0;
            ey_zp = ey0;
        } else if $bloch && bc_zhi == 3 {
            let w = s - (nz - 1);
            ex_zp = $p.bcz * ld!($ex, w) + $sg * $p.bsz * ld!($exw, w);
            ey_zp = $p.bcz * ld!($ey, w) + $sg * $p.bsz * ld!($eyw, w);
        }
        let dxi = ld!($cst, $p.o_ipx + ii);
        let dyi = ld!($cst, $p.o_ipy + jj);
        let dzi = ld!($cst, $p.o_ipz + kk);
        let dey_x = (ey_xp - ey0) * dxi;
        let dez_x = (ez_xp - ez0) * dxi;
        let dex_y = (ex_yp - ex0) * dyi;
        let dez_y = (ez_yp - ez0) * dyi;
        let dex_z = (ex_zp - ex0) * dzi;
        let dey_z = (ey_zp - ey0) * dzi;
        let ch = $p.ch;
        let mut hx = ld!($hx, s) - ch * (dez_y - dey_z);
        let mut hy = ld!($hy, s) - ch * (dex_z - dez_x);
        let mut hz = ld!($hz, s) - ch * (dey_x - dex_y);
        let nlx = $p.pml_x & 0xffff;
        let nhx = $p.pml_x >> 16;
        let nly = $p.pml_y & 0xffff;
        let nhy = $p.pml_y >> 16;
        let nlz = $p.pml_z & 0xffff;
        let nhz = $p.pml_z >> 16;
        if ii < nlx || ii + nhx >= nx {
            let cnt = (nlx + nhx) * plane;
            let ip = if ii < nlx { ii } else { nlx + ii + nhx - nx };
            let o = (ip * ny + jj) * nz + kk;
            let pr = $p.o_prx + 6 * ii;
            let b = ld!($cst, pr + 3);
            let a = ld!($cst, pr + 4);
            let km1 = ld!($cst, pr + 5) - 1.0;
            let pb = b * ld!($psr, o) + a * dez_x;
            let pc = b * ld!($psr, o + cnt) + a * dey_x;
            if $wr {
                st!($psw, o, pb);
                st!($psw, o + cnt, pc);
            }
            hy += ch * (km1 * dez_x + pb);
            hz -= ch * (km1 * dey_x + pc);
        }
        if jj < nly || jj + nhy >= ny {
            let npy = nly + nhy;
            let cnt = nx * npy * nz;
            let jp = if jj < nly { jj } else { nly + jj + nhy - ny };
            let o = $p.o_psy + (ii * npy + jp) * nz + kk;
            let pr = $p.o_pry + 6 * jj;
            let b = ld!($cst, pr + 3);
            let a = ld!($cst, pr + 4);
            let km1 = ld!($cst, pr + 5) - 1.0;
            let pb = b * ld!($psr, o) + a * dex_y;
            let pc = b * ld!($psr, o + cnt) + a * dez_y;
            if $wr {
                st!($psw, o, pb);
                st!($psw, o + cnt, pc);
            }
            hz += ch * (km1 * dex_y + pb);
            hx -= ch * (km1 * dez_y + pc);
        }
        if kk < nlz || kk + nhz >= nz {
            let npz = nlz + nhz;
            let cnt = nx * ny * npz;
            let kp = if kk < nlz { kk } else { nlz + kk + nhz - nz };
            let o = $p.o_psz + (ii * ny + jj) * npz + kp;
            let pr = $p.o_prz + 6 * kk;
            let b = ld!($cst, pr + 3);
            let a = ld!($cst, pr + 4);
            let km1 = ld!($cst, pr + 5) - 1.0;
            let pb = b * ld!($psr, o) + a * dey_z;
            let pc = b * ld!($psr, o + cnt) + a * dex_z;
            if $wr {
                st!($psw, o, pb);
                st!($psw, o + cnt, pc);
            }
            hx += ch * (km1 * dey_z + pb);
            hy -= ch * (km1 * dex_z + pc);
        }
        (hx, hy, hz, ex0, ey0, ez0, s, ey_xp, ez_xp)
    }};
}

/// `$plain` for the plain fused kernels, `$bloch` for the Bloch ones: the
/// first argument is the optional `other` buffer type of `fused_kernel!`.
macro_rules! plain_or_bloch {
    ([], {$($plain:tt)*}, {$($bloch:tt)*}) => {
        $($plain)*
    };
    ([$($other:tt)+], {$($plain:tt)*}, {$($bloch:tt)*}) => {
        $($bloch)*
    };
}

/// One entry point per tile shape (bk along z, bj along y). Launch: grid
/// (ceil(nz / bk), ceil(ny / bj), ceil(nx / chunk)).
///
/// With `other: [f32]`, the fused step of one part (real or imaginary) of
/// complex fields with Bloch boundaries along y and/or z (code 3; Bloch
/// along x goes through the host's ghost planes and the deferred plane 0),
/// the structure of `step_fused_bloch` in `kernels/cuda/src/main.rs`.
/// Bindings 0-16 as in `step_fused_*`, for the part being updated; 17-22
/// the other part's current fields and 23 its H-side CPML state (read). A
/// high y/z wrap reads E(n) = bc E(0) + bs E_other(0) (`h_cell!`); the low
/// halo row/column of a wrapping tile takes H(-1) = bc H(n-1) - bs
/// H_other(n-1), the other part's H at the far row/column recomputed from
/// its current fields (sg = -1: seen from the other part the sine term
/// changes sign). `(bcy, bsy)`, `(bcz, bsz)` = (cos, -/+ sin) of k L for the
/// part being updated. Both parts read only current buffers, so the two
/// dispatches are independent.
macro_rules! fused_kernel {
    ($name:ident, $bk:literal, $bj:literal $(, other: $other:ty)?) => {
        #[spirv(compute(threads($bk, $bj)))]
        pub fn $name(
            #[spirv(workgroup_id)] wid: UVec3,
            #[spirv(local_invocation_id)] lid: UVec3,
            #[spirv(push_constant)] p: &PFused,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] exa: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eya: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eza: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hxa: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hya: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hza: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] exb: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] eyb: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ezb: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] hxb: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] hyb: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] hzb: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] mat: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] cst: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] pse: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] psr: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] psw: &mut [f32],
            $(
            #[spirv(storage_buffer, descriptor_set = 0, binding = 17)] exo: &$other,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 18)] eyo: &$other,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 19)] ezo: &$other,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 20)] hxo: &$other,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 21)] hyo: &$other,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 22)] hzo: &$other,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 23)] pso: &$other,
            )?
            #[spirv(workgroup)] sh: &mut [f32; 6 * ($bk + 1) * ($bj + 1)],
        ) {
            let bk: u32 = $bk;
            let bj: u32 = $bj;
            let sw = bk + 1;
            let sn = sw * (bj + 1);
            let tk = lid.x;
            let tj = lid.y;
            let k0 = wid.x * bk;
            let j0 = wid.y * bj;
            let k = k0 + tk;
            let j = j0 + tj;
            let lin = tj * bk + tk;
            let nx = p.nx;
            let ny = p.ny;
            let nz = p.nz;
            let i0 = wid.z * p.chunk;
            let i1 = if i0 + p.chunk > nx { nx } else { i0 + p.chunk };
            let active = k < nz && j < ny;
            let bc_ylo = p.bc & 15;
            let bc_zlo = (p.bc >> 8) & 15;
            let r = tj + 1;
            let c = tk + 1;
            let wrap_y = plain_or_bloch!([$($other)?], {bc_ylo == 1}, {bc_ylo == 1 || bc_ylo == 3});
            let wrap_z = plain_or_bloch!([$($other)?], {bc_zlo == 1}, {bc_zlo == 1 || bc_zlo == 3});
            // halo source row / column (u32::MAX: the boundary rule applies)
            let jh = if j0 > 0 { j0 - 1 } else if wrap_y { ny - 1 } else { u32::MAX };
            let kh = if k0 > 0 { k0 - 1 } else if wrap_z { nz - 1 } else { u32::MAX };
            let halo_j = tj == 0 && k < nz && jh != u32::MAX;
            let halo_k = lin < bj && j0 + lin < ny && kh != u32::MAX;
            plain_or_bloch!([$($other)?], {}, {
                // Bloch low wraps: the halo mixes in the other part's H
                let by = bc_ylo == 3 && j0 == 0;
                let bz = bc_zlo == 3 && k0 == 0;
                let wy = if by { p.bcy } else { 1.0f32 };
                let wz = if bz { p.bcz } else { 1.0f32 };
            });
            let mut hy_prev = 0.0f32;
            let mut hz_prev = 0.0f32;
            // Ey/Ez of the own cell at the next plane (valid when `have`)
            let mut cy = 0.0f32;
            let mut cz = 0.0f32;
            let mut have = false;
            // one plane early: the new H of plane i0 - 1 for the x derivative
            let mut i = if i0 > 0 { i0 - 1 } else { i0 };
            while i < i1 {
                let warm = i + 1 == i0;
                // two staging buffers on alternating planes: one barrier per plane
                let base = if (i & 1) != 0 { 3 * sn } else { 0 };
                let mut hx0 = 0.0f32;
                let mut hy0 = 0.0f32;
                let mut hz0 = 0.0f32;
                let mut ex0 = 0.0f32;
                let mut ey0 = 0.0f32;
                let mut ez0 = 0.0f32;
                let mut s = 0u32;
                if active {
                    let h = h_cell!(p, cst, exa, eya, eza, hxa, hya, hza, psr, psw, i, j, k, !warm, have, cy, cz, plain_or_bloch!([$($other)?], {false}, {true}), plain_or_bloch!([$($other)?], {exa}, {exo}), plain_or_bloch!([$($other)?], {eya}, {eyo}), plain_or_bloch!([$($other)?], {eza}, {ezo}), 1.0f32);
                    hx0 = h.0;
                    hy0 = h.1;
                    hz0 = h.2;
                    ex0 = h.3;
                    ey0 = h.4;
                    ez0 = h.5;
                    s = h.6;
                    cy = h.7;
                    cz = h.8;
                    have = true;
                    if !warm {
                        let q = (base + r * sw + c) as usize;
                        sh[q] = hx0;
                        sh[q + sn as usize] = hy0;
                        sh[q + 2 * sn as usize] = hz0;
                    }
                }
                if !warm && halo_j {
                    let h = h_cell!(p, cst, exa, eya, eza, hxa, hya, hza, psr, psw, i, jh, k, false, false, 0.0f32, 0.0f32, plain_or_bloch!([$($other)?], {false}, {true}), plain_or_bloch!([$($other)?], {exa}, {exo}), plain_or_bloch!([$($other)?], {eya}, {eyo}), plain_or_bloch!([$($other)?], {eza}, {ezo}), 1.0f32);
                    plain_or_bloch!([$($other)?], {}, {
                        let mut v = (wy * h.0, wy * h.1, wy * h.2);
                        if by {
                            let g = h_cell!(p, cst, exo, eyo, ezo, hxo, hyo, hzo, pso, psw, i, jh, k, false, false, 0.0f32, 0.0f32, true, exa, eya, eza, -1.0f32);
                            v = (v.0 - p.bsy * g.0, v.1 - p.bsy * g.1, v.2 - p.bsy * g.2);
                        }
                    });
                    let q = (base + c) as usize;
                    sh[q] = plain_or_bloch!([$($other)?], {h.0}, {v.0});
                    sh[q + sn as usize] = plain_or_bloch!([$($other)?], {h.1}, {v.1});
                    sh[q + 2 * sn as usize] = plain_or_bloch!([$($other)?], {h.2}, {v.2});
                }
                if !warm && halo_k {
                    let h = h_cell!(p, cst, exa, eya, eza, hxa, hya, hza, psr, psw, i, j0 + lin, kh, false, false, 0.0f32, 0.0f32, plain_or_bloch!([$($other)?], {false}, {true}), plain_or_bloch!([$($other)?], {exa}, {exo}), plain_or_bloch!([$($other)?], {eya}, {eyo}), plain_or_bloch!([$($other)?], {eza}, {ezo}), 1.0f32);
                    plain_or_bloch!([$($other)?], {}, {
                        let mut v = (wz * h.0, wz * h.1, wz * h.2);
                        if bz {
                            let g = h_cell!(p, cst, exo, eyo, ezo, hxo, hyo, hzo, pso, psw, i, j0 + lin, kh, false, false, 0.0f32, 0.0f32, true, exa, eya, eza, -1.0f32);
                            v = (v.0 - p.bsz * g.0, v.1 - p.bsz * g.1, v.2 - p.bsz * g.2);
                        }
                    });
                    let q = (base + (lin + 1) * sw) as usize;
                    sh[q] = plain_or_bloch!([$($other)?], {h.0}, {v.0});
                    sh[q + sn as usize] = plain_or_bloch!([$($other)?], {h.1}, {v.1});
                    sh[q + 2 * sn as usize] = plain_or_bloch!([$($other)?], {h.2}, {v.2});
                }
                if !warm {
                    if active {
                        st!(hxb, s, hx0);
                        st!(hyb, s, hy0);
                        st!(hzb, s, hz0);
                    }
                    unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync() };
                    if active && !(i == 0 && p.ghost_lo == 1) {
                        let mut hy_xm = 0.0f32;
                        let mut hz_xm = 0.0f32;
                        if i > 0 {
                            hy_xm = hy_prev;
                            hz_xm = hz_prev;
                        } else if p.ghost_lo == 2 {
                            hy_xm = -hy0;
                            hz_xm = -hz0;
                        }
                        let mut hx_ym = 0.0f32;
                        let mut hz_ym = 0.0f32;
                        if j > 0 || wrap_y {
                            let q = (base + (r - 1) * sw + c) as usize;
                            hx_ym = sh[q];
                            hz_ym = sh[q + 2 * sn as usize];
                        } else if bc_ylo == 2 {
                            hx_ym = -hx0;
                            hz_ym = -hz0;
                        }
                        let mut hx_zm = 0.0f32;
                        let mut hy_zm = 0.0f32;
                        if k > 0 || wrap_z {
                            let q = (base + r * sw + c - 1) as usize;
                            hx_zm = sh[q];
                            hy_zm = sh[q + sn as usize];
                        } else if bc_zlo == 2 {
                            hx_zm = -hx0;
                            hy_zm = -hy0;
                        }
                        let e = e_cell!(p, cst, mat, pse, i, j, k, s, hx0, hy0, hz0, hy_xm, hz_xm, hx_ym, hz_ym, hx_zm, hy_zm, ex0, ey0, ez0);
                        st!(exb, s, e.0);
                        st!(eyb, s, e.1);
                        st!(ezb, s, e.2);
                    }
                }
                hy_prev = hy0;
                hz_prev = hz0;
                i += 1;
            }
        }
    };
}


// One entry point per tile. The committed module has the tiles the host's
// default launch shape picks (`launch_shape` in
// crates/lightsim-wgpu/src/fused.rs: 64 x 8 on Metal, 128 x 4 on Vulkan);
// the others serve launch-shape sweeps (`LIGHTSIM_TILE`) and are built only
// with the `tile-sweep` feature (`SPIRV_FEATURES=tile-sweep
// scripts/build_spirv.sh DIR`, then `LIGHTSIM_SPV=DIR/lightsim_kernels.spv`).
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_32x8, 32, 8);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_64x4, 64, 4);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_128x2, 128, 2);
fused_kernel!(step_fused_64x8, 64, 8);
fused_kernel!(step_fused_128x4, 128, 4);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_128x8, 128, 8);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_32x32, 32, 32);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_bloch_32x8, 32, 8, other: [f32]);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_bloch_64x4, 64, 4, other: [f32]);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_bloch_128x2, 128, 2, other: [f32]);
fused_kernel!(step_fused_bloch_64x8, 64, 8, other: [f32]);
fused_kernel!(step_fused_bloch_128x4, 128, 4, other: [f32]);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_bloch_128x8, 128, 8, other: [f32]);
#[cfg(feature = "tile-sweep")]
fused_kernel!(step_fused_bloch_32x32, 32, 32, other: [f32]);

/// Deferred E update of local x plane 0 (periodic or neighbour low-x
/// ghost): E_b(0) from E_a(0) and the new H, whose low ghost plane the host
/// filled after the fused step. One thread per (j, k). Bindings 12-14: the
/// other part's new H (complex fields with Bloch boundaries along y or z,
/// code 3: H(-1) = bc H(n-1) - bs H_other(n-1)); otherwise unused.
#[spirv(compute(threads(256)))]
pub fn e_plane_fused(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PFused,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] exa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eya: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] eza: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hxb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hyb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hzb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] exb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] eyb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ezb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] mat: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] cst: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] pse: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] hxo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] hyo: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] hzo: &[f32],
) {
    let t = lin(gid, nwg);
    let ny = p.ny;
    let nz = p.nz;
    let plane = ny * nz;
    if t >= plane {
        return;
    }
    let j = t / nz;
    let k = t - j * nz;
    let s = plane + t;
    let bc_ylo = p.bc & 15;
    let bc_zlo = (p.bc >> 8) & 15;
    let hx0 = ld!(hxb, s);
    let hy0 = ld!(hyb, s);
    let hz0 = ld!(hzb, s);
    let hy_xm = ld!(hyb, s - plane);
    let hz_xm = ld!(hzb, s - plane);
    let mut hx_ym = 0.0f32;
    let mut hz_ym = 0.0f32;
    if j > 0 {
        hx_ym = ld!(hxb, s - nz);
        hz_ym = ld!(hzb, s - nz);
    } else if bc_ylo == 1 {
        hx_ym = ld!(hxb, s + (ny - 1) * nz);
        hz_ym = ld!(hzb, s + (ny - 1) * nz);
    } else if bc_ylo == 2 {
        hx_ym = -hx0;
        hz_ym = -hz0;
    } else if bc_ylo == 3 {
        let w = s + (ny - 1) * nz;
        hx_ym = p.bcy * ld!(hxb, w) - p.bsy * ld!(hxo, w);
        hz_ym = p.bcy * ld!(hzb, w) - p.bsy * ld!(hzo, w);
    }
    let mut hx_zm = 0.0f32;
    let mut hy_zm = 0.0f32;
    if k > 0 {
        hx_zm = ld!(hxb, s - 1);
        hy_zm = ld!(hyb, s - 1);
    } else if bc_zlo == 1 {
        hx_zm = ld!(hxb, s + nz - 1);
        hy_zm = ld!(hyb, s + nz - 1);
    } else if bc_zlo == 2 {
        hx_zm = -hx0;
        hy_zm = -hy0;
    } else if bc_zlo == 3 {
        let w = s + nz - 1;
        hx_zm = p.bcz * ld!(hxb, w) - p.bsz * ld!(hxo, w);
        hy_zm = p.bcz * ld!(hyb, w) - p.bsz * ld!(hyo, w);
    }
    let ex0 = ld!(exa, s);
    let ey0 = ld!(eya, s);
    let ez0 = ld!(eza, s);
    let e = e_cell!(p, cst, mat, pse, 0u32, j, k, s, hx0, hy0, hz0, hy_xm, hz_xm, hx_ym, hz_ym, hx_zm, hy_zm, ex0, ey0, ez0);
    st!(exb, s, e.0);
    st!(eyb, s, e.1);
    st!(ezb, s, e.2);
}

/// H^{n+1/2} of the 2-D cell (uu, vv) for the sets in use, as (H_u, H_v,
/// H_w), from the A buffers (the H-side CPML state written when `wr`).
macro_rules! h2_cell {
    ($p:expr, $cst:expr, $eu:expr, $ev:expr, $ew:expr, $hu:expr, $hv:expr, $hw:expr, $psr:expr, $psw:expr,
     $uu:expr, $vv:expr, $wr:expr, $slots:expr) => {{
        let (_e_te_u, _e_tm_u, h_te_u, h_tm_u, _e_te_v, _e_tm_v, h_te_v, h_tm_v) = $slots;
        let uu: u32 = $uu;
        let vv: u32 = $vv;
        let nu = $p.nu;
        let nv = $p.nv;
        let bc_uhi = ($p.bc >> 4) & 15;
        let bc_vhi = ($p.bc >> 12) & 15;
        let nlu = $p.pml_u & 0xffff;
        let nhu = $p.pml_u >> 16;
        let nlv = $p.pml_v & 0xffff;
        let nhv = $p.pml_v >> 16;
        let npv = nlv + nhv;
        let sg = $p.sg;
        let ch = $p.ch;
        let c = $p.base + uu * nv + vv;
        // +u and +v neighbours of E: (how, where), how = 0 zero, 1 the value
        // there, 2 the cell's own value
        let mut mu_ = 0u32;
        let mut ou_ = c;
        if uu + 1 < nu || bc_uhi == 4 {
            mu_ = 1;
            ou_ = c + nv;
        } else if bc_uhi == 1 {
            mu_ = 1;
            ou_ = c - (nu - 1) * nv;
        } else if bc_uhi == 2 {
            mu_ = 2;
        }
        let mut mv_ = 0u32;
        let mut ov_ = c;
        if vv + 1 < nv {
            mv_ = 1;
            ov_ = c + 1;
        } else if bc_vhi == 1 {
            mv_ = 1;
            ov_ = c - (nv - 1);
        } else if bc_vhi == 2 {
            mv_ = 2;
        }
        let dui = ld!($cst, $p.o_ipu + uu);
        let dvi = ld!($cst, $p.o_ipv + vv);
        let in_u = uu < nlu || uu + nhu >= nu;
        let in_v = vv < nlv || vv + nhv >= nv;
        let mut pu_ = 0u32;
        if in_u {
            pu_ = $p.o_psu + (if uu < nlu { uu } else { nlu + uu + nhu - nu }) * nv + vv;
        }
        let mut pv_ = 0u32;
        if in_v {
            pv_ = $p.o_psv + uu * npv + (if vv < nlv { vv } else { nlv + vv + nhv - nv });
        }
        let mut hu_n = 0.0f32;
        let mut hv_n = 0.0f32;
        let mut hw_n = 0.0f32;
        if ($p.pol & 1) != 0 {
            let eu0 = ld!($eu, c);
            let ev0 = ld!($ev, c);
            let mut ev_up = 0.0f32;
            if mu_ == 1 {
                ev_up = ld!($ev, ou_);
            } else if mu_ == 2 {
                ev_up = ev0;
            }
            let mut eu_vp = 0.0f32;
            if mv_ == 1 {
                eu_vp = ld!($eu, ov_);
            } else if mv_ == 2 {
                eu_vp = eu0;
            }
            let d_u = (ev_up - ev0) * dui;
            let d_v = (eu_vp - eu0) * dvi;
            let mut hw = ld!($hw, c) - ch * (sg * (d_u - d_v));
            if in_u {
                let pr = $p.o_pru + 6 * uu;
                let o = pu_ + h_te_u;
                let psi = ld!($cst, pr + 3) * ld!($psr, o) + ld!($cst, pr + 4) * d_u;
                if $wr {
                    st!($psw, o, psi);
                }
                hw -= sg * ch * ((ld!($cst, pr + 5) - 1.0) * d_u + psi);
            }
            if in_v {
                let pr = $p.o_prv + 6 * vv;
                let o = pv_ + h_te_v;
                let psi = ld!($cst, pr + 3) * ld!($psr, o) + ld!($cst, pr + 4) * d_v;
                if $wr {
                    st!($psw, o, psi);
                }
                hw += sg * ch * ((ld!($cst, pr + 5) - 1.0) * d_v + psi);
            }
            hw_n = hw;
        }
        if ($p.pol & 2) != 0 {
            let ew0 = ld!($ew, c);
            let mut ew_up = 0.0f32;
            if mu_ == 1 {
                ew_up = ld!($ew, ou_);
            } else if mu_ == 2 {
                ew_up = ew0;
            }
            let mut ew_vp = 0.0f32;
            if mv_ == 1 {
                ew_vp = ld!($ew, ov_);
            } else if mv_ == 2 {
                ew_vp = ew0;
            }
            let d_u = (ew_up - ew0) * dui;
            let d_v = (ew_vp - ew0) * dvi;
            let mut hu = ld!($hu, c) - ch * (sg * d_v);
            let mut hv = ld!($hv, c) + ch * (sg * d_u);
            if in_u {
                let pr = $p.o_pru + 6 * uu;
                let o = pu_ + h_tm_u;
                let psi = ld!($cst, pr + 3) * ld!($psr, o) + ld!($cst, pr + 4) * d_u;
                if $wr {
                    st!($psw, o, psi);
                }
                hv += sg * ch * ((ld!($cst, pr + 5) - 1.0) * d_u + psi);
            }
            if in_v {
                let pr = $p.o_prv + 6 * vv;
                let o = pv_ + h_tm_v;
                let psi = ld!($cst, pr + 3) * ld!($psr, o) + ld!($cst, pr + 4) * d_v;
                if $wr {
                    st!($psw, o, psi);
                }
                hu -= sg * ch * ((ld!($cst, pr + 5) - 1.0) * d_v + psi);
            }
            hu_n = hu;
            hv_n = hv;
        }
        (hu_n, hv_n, hw_n)
    }};
}

/// The fused step of a 2-D grid (`step2d` in `kernels/cuda/src/twod_step.rs`,
/// real fields, sources added by the host): thread t owns cell (u, v) = (t /
/// nv, t % nv), computes its H^{n+1/2} from the A buffers, recomputes that
/// of its -u and -v neighbours (cheaper than staging them through
/// workgroup memory) and writes H^{n+1/2} and E^{n+1} of its cell to the B
/// buffers. Buffers bound in (u, v, w) order. With u = x and a periodic or
/// neighbour low ghost (bc u_lo = 4) row 0 gets only its H: `e_plane_fused`
/// computes its E after the host has filled the ghost row of the new H.
#[spirv(compute(threads(256)))]
pub fn step2d(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(num_workgroups)] nwg: UVec3,
    #[spirv(push_constant)] p: &PStep2d,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] eua: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] eva: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ewa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] hua: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hva: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] hwa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] eub: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] evb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] ewb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] hub: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] hvb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] hwb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] mat: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] cst: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] pse: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 15)] psr: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 16)] psw: &mut [f32],
) {
    let t = lin(gid, nwg);
    let nu = p.nu;
    let nv = p.nv;
    if t >= nu * nv {
        return;
    }
    let u = t / nv;
    let v = t - u * nv;
    let s = p.base + t;
    let bc_ulo = p.bc & 15;
    let bc_vlo = (p.bc >> 8) & 15;
    let nlu = p.pml_u & 0xffff;
    let nhu = p.pml_u >> 16;
    let nlv = p.pml_v & 0xffff;
    let nhv = p.pml_v >> 16;
    let npv = nlv + nhv;
    let cnt_u = (nlu + nhu) * nv;
    let cnt_v = nu * npv;
    let te = (p.pol & 1) != 0;
    let tm = (p.pol & 2) != 0;
    let sg = p.sg;
    // Slot of each set in the CPML state (see `step2d` of the CUDA kernels):
    // for layers normal to a with cyclic partners (b, c), (E_b, H_c) use slot
    // 0 of the E side and slot 1 of the H side; along u the TE pair is (E_v,
    // H_w), slot 0 / 1 when v follows u cyclically; along v the other way.
    let cyc = sg > 0.0;
    let (e_te_u, e_tm_u, h_te_u, h_tm_u) = if cyc { (0u32, cnt_u, cnt_u, 0u32) } else { (cnt_u, 0u32, 0u32, cnt_u) };
    let (e_te_v, e_tm_v, h_te_v, h_tm_v) = if cyc { (cnt_v, 0u32, 0u32, cnt_v) } else { (0u32, cnt_v, cnt_v, 0u32) };
    let slots = (e_te_u, e_tm_u, h_te_u, h_tm_u, e_te_v, e_tm_v, h_te_v, h_tm_v);
    let own = h2_cell!(p, cst, eua, eva, ewa, hua, hva, hwa, psr, psw, u, v, true, slots);
    if te {
        st!(hwb, s, own.2);
    }
    if tm {
        st!(hub, s, own.0);
        st!(hvb, s, own.1);
    }
    // row 0 with host-managed ghost rows: its E comes later (`e_plane_fused`)
    if u == 0 && bc_ulo == 4 {
        return;
    }
    // new H of the -u neighbour: 0 zero, 1 the cell lu, 2 minus the own value
    let mut mlu = 0u32;
    let mut lu = 0u32;
    if u > 0 {
        mlu = 1;
        lu = u - 1;
    } else if bc_ulo == 1 {
        mlu = 1;
        lu = nu - 1;
    } else if bc_ulo == 2 {
        mlu = 2;
    }
    let mut hlu = (0.0f32, 0.0f32, 0.0f32);
    if mlu == 1 {
        hlu = h2_cell!(p, cst, eua, eva, ewa, hua, hva, hwa, psr, psw, lu, v, false, slots);
    } else if mlu == 2 {
        hlu = (-own.0, -own.1, -own.2);
    }
    let mut mlv = 0u32;
    let mut lv = 0u32;
    if v > 0 {
        mlv = 1;
        lv = v - 1;
    } else if bc_vlo == 1 {
        mlv = 1;
        lv = nv - 1;
    } else if bc_vlo == 2 {
        mlv = 2;
    }
    let mut hlv = (0.0f32, 0.0f32, 0.0f32);
    if mlv == 1 {
        hlv = h2_cell!(p, cst, eua, eva, ewa, hua, hva, hwa, psr, psw, u, lv, false, slots);
    } else if mlv == 2 {
        hlv = (-own.0, -own.1, -own.2);
    }
    let m = 6 * mat_row(mat, p.mat_mode, s);
    let du = ld!(cst, p.o_idu + u);
    let dv = ld!(cst, p.o_idv + v);
    let in_u = u < nlu || u + nhu >= nu;
    let in_v = v < nlv || v + nhv >= nv;
    let mut pu_ = 0u32;
    if in_u {
        pu_ = p.o_psu + (if u < nlu { u } else { nlu + u + nhu - nu }) * nv + v;
    }
    let mut pv_ = 0u32;
    if in_v {
        pv_ = p.o_psv + u * npv + (if v < nlv { v } else { nlv + v + nhv - nv });
    }
    if te {
        let cu = p.cols & 15;
        let cv = (p.cols >> 4) & 15;
        let cbu = ld!(cst, m + cu);
        let cbv = ld!(cst, m + cv);
        let d_u = (own.2 - hlu.2) * du;
        let d_v = (own.2 - hlv.2) * dv;
        let eu0 = ld!(eua, s);
        let ev0 = ld!(eva, s);
        let mut eun;
        let mut evn;
        if p.lossy != 0 {
            eun = ld!(cst, m + cu + 3) * eu0 + cbu * (sg * d_v);
            evn = ld!(cst, m + cv + 3) * ev0 - cbv * (sg * d_u);
        } else {
            eun = eu0 + cbu * (sg * d_v);
            evn = ev0 - cbv * (sg * d_u);
        }
        if in_u {
            let pr = p.o_pru + 6 * u;
            let o = pu_ + e_te_u;
            let psi = ld!(cst, pr) * ld!(pse, o) + ld!(cst, pr + 1) * d_u;
            st!(pse, o, psi);
            evn -= sg * cbv * ((ld!(cst, pr + 2) - 1.0) * d_u + psi);
        }
        if in_v {
            let pr = p.o_prv + 6 * v;
            let o = pv_ + e_te_v;
            let psi = ld!(cst, pr) * ld!(pse, o) + ld!(cst, pr + 1) * d_v;
            st!(pse, o, psi);
            eun += sg * cbu * ((ld!(cst, pr + 2) - 1.0) * d_v + psi);
        }
        st!(eub, s, eun);
        st!(evb, s, evn);
    }
    if tm {
        let cw = (p.cols >> 8) & 15;
        let cbw = ld!(cst, m + cw);
        let d_u = (own.1 - hlu.1) * du;
        let d_v = (own.0 - hlv.0) * dv;
        let ew0 = ld!(ewa, s);
        let mut ewn;
        if p.lossy != 0 {
            ewn = ld!(cst, m + cw + 3) * ew0 + cbw * (sg * (d_u - d_v));
        } else {
            ewn = ew0 + cbw * (sg * (d_u - d_v));
        }
        if in_u {
            let pr = p.o_pru + 6 * u;
            let o = pu_ + e_tm_u;
            let psi = ld!(cst, pr) * ld!(pse, o) + ld!(cst, pr + 1) * d_u;
            st!(pse, o, psi);
            ewn += sg * cbw * ((ld!(cst, pr + 2) - 1.0) * d_u + psi);
        }
        if in_v {
            let pr = p.o_prv + 6 * v;
            let o = pv_ + e_tm_v;
            let psi = ld!(cst, pr) * ld!(pse, o) + ld!(cst, pr + 1) * d_v;
            st!(pse, o, psi);
            ewn -= sg * cbw * ((ld!(cst, pr + 2) - 1.0) * d_v + psi);
        }
        st!(ewb, s, ewn);
    }
}
