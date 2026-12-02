// Push-constant blocks of the Vulkan kernels. This file is compiled twice:
// by the host crate (`lightsim-vulkan`, `mod params`) and by the kernel crate
// (`kernels/spirv`, through `include!`), so both sides agree on the layout.
// Every field is a 32-bit scalar (std430 needs no padding then).

/// `update_h`: H~ -= ch curl E.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PUpdateH {
    pub ch_scalar: f32,
    /// 0: scalar `ch_scalar`; 1: per-cell arrays
    pub ch_mode: u32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub bc_yhi: u32,
    pub bc_zhi: u32,
    pub bcy: f32,
    pub bsy: f32,
    pub bcz: f32,
    pub bsz: f32,
}

/// `update_e`: E = ca E + cb curl H~.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PUpdateE {
    pub lossy: u32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub bc_ylo: u32,
    pub bc_zlo: u32,
    pub bcy: f32,
    pub bsy: f32,
    pub bcz: f32,
    pub bsz: f32,
}

/// `pml_e` / `pml_h`: CPML corrections in one slab.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PPml {
    pub ch_scalar: f32,
    pub ch_mode: u32,
    pub axis: u32,
    pub a0: u32,
    pub n_along: u32,
    pub x0: u32,
    pub y0: u32,
    pub z0: u32,
    pub lx: u32,
    pub ly: u32,
    pub lz: u32,
    pub ny: u32,
    pub nz: u32,
}

/// `inject`: field[idx] += coef * amp (mode 0 real; complex sources: mode 1
/// real part c_re a_re + c_im a_im, mode 2 imaginary part c_re a_im - c_im a_re),
/// times `scale` when it is not 1 (modes 0 and 1; -1 removes the sources of
/// a step during the time reversal).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PInject {
    pub n: u32,
    pub amp_off: u32,
    pub grouped: u32,
    pub mode: u32,
    pub scale: f32,
}

/// Box kernels (`dft_accumulate`: `off` = phasor row offset; `gather_box`:
/// `off` = output offset).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PBox {
    pub off: u32,
    pub nfreq: u32,
    pub x0: u32,
    pub y0: u32,
    pub z0: u32,
    pub lx: u32,
    pub ly: u32,
    pub lz: u32,
    pub ny: u32,
    pub nz: u32,
}

/// `scale_copy` (dst = a src) and `bloch_copy` (dst = a src + b other).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PCopy {
    pub n: u32,
    pub dst_off: u32,
    pub src_off: u32,
    pub a: f32,
    pub b: f32,
}

/// `energy_partial`: per workgroup the largest |v| and the sum of (v / max)^2
/// of `ENERGY_CHUNK` elements from `off`, written at `out_off + 2 group`.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PEnergy {
    pub n: u32,
    pub off: u32,
    pub out_off: u32,
}

/// Elements one `energy_partial` workgroup sums.
pub const ENERGY_CHUNK: u32 = 256 * 16;

/// Cell-list kernels (`hloss_scale`, `disp_update`, `disp_apply`, `nl_save`,
/// `nl_apply`).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PList {
    pub n: u32,
    pub npole: u32,
}

/// `tensor_dd`: over `n` storage cells from `s0`, dd[off + t] =
/// (E_lin - ca E^n[off + t]) cdt / cb (0 where cb = 0).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PTensorDd {
    pub n: u32,
    pub s0: u32,
    pub off: u32,
    pub has_ca: u32,
    pub cdt: f32,
}

/// Neighbour-average kernels (`tensor_apply`, `gyro_apply`, `herm_apply`)
/// over the storage planes [p0, p1) of their buffers.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PTensor {
    pub n: u32,
    pub axis: u32,
    pub ny: u32,
    pub nz: u32,
    pub p0: u32,
    pub p1: u32,
    pub wrap: u32,
    pub lossy: u32,
    /// poles per row (oriented or gyrotropic)
    pub np: u32,
}

/// `sheet_pre` / `sheet_post`: one sheet list.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PSheet {
    pub n: u32,
    pub np: u32,
    /// offset of the list's row in the pole table
    pub coff: u32,
    pub h: f32,
    pub chi0: f32,
}

/// Conformal faces [f0, f0 + n) of one H component (`conformal_h`,
/// `conformal_z`, `hold_h`); `k` = poles of the surface impedance.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PConf {
    pub n: u32,
    pub f0: u32,
    pub k: u32,
}

/// Fixed-angle engine: `fa_pass_f` (`axis` = q) and `fa_pass_k` (`axis` = p)
/// over all interior cells.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PFaPass {
    pub ncell: u32,
    pub ny: u32,
    pub nz: u32,
    pub axis: u32,
    pub na: u32,
    pub sa: u32,
    pub periodic: u32,
    pub edge_mode: u32,
    pub edge_f: f32,
    pub sigma: f32,
    pub has_ca: u32,
}

/// Fixed-angle engine: CPML parts of the coupling terms in one slab.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PFaPml {
    pub x0: u32,
    pub y0: u32,
    pub z0: u32,
    pub lx: u32,
    pub ly: u32,
    pub lz: u32,
    pub w: u32,
    pub ny: u32,
    pub nz: u32,
    pub nw: u32,
    pub edge_mode: u32,
    pub edge_f: f32,
}

/// Fixed-angle engine: source-plane corrections, x[idx] += fac a.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PFaCorr {
    pub n: u32,
    pub a: f32,
}

/// Fixed-angle engine: trapezoidal pole currents.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PFaPole {
    pub n: u32,
    pub npole: u32,
    pub sigma: f32,
    pub is_u: u32,
}

/// Fixed-angle engine: the cyclic tridiagonal solves along the tilt axis,
/// one thread per line.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PFaLine {
    pub has_ca: u32,
    pub has_ch: u32,
    pub chs: f32,
    pub sv: f32,
    pub tv: f32,
    pub n: u32,
    pub su: u32,
    pub nlines: u32,
    pub st1: u32,
    pub st2: u32,
    pub n2: u32,
    pub off: u32,
}

/// `step_fused_*` and `e_plane_fused`: the fused single-kernel step (see
/// `kernels/spirv/src/fused.rs`). `bc` packs the y/z boundary codes (ylo |
/// yhi << 4 | zlo << 8 | zhi << 12); `pml_*` pack (n_lo | n_hi << 16) per
/// axis; `o_*` are offsets into the constants buffer (material table at 0,
/// then the inverse primal / dual spacings and the CPML profiles), `o_psy`
/// and `o_psz` the offsets of the y and z parts of the CPML state buffers.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PFused {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub bc: u32,
    /// low-x ghost rule: 0 zero, 1 deferred (plane 0 by `e_plane_fused`), 2 PMC mirror
    pub ghost_lo: u32,
    /// x planes per workgroup
    pub chunk: u32,
    pub pml_x: u32,
    pub pml_y: u32,
    pub pml_z: u32,
    /// width of the per-cell material index: 0 none (one material), 1 u8, 2 u16, 4 u32
    pub mat_mode: u32,
    pub lossy: u32,
    pub ch: f32,
    pub o_ipx: u32,
    pub o_ipy: u32,
    pub o_ipz: u32,
    pub o_idx: u32,
    pub o_idy: u32,
    pub o_idz: u32,
    pub o_prx: u32,
    pub o_pry: u32,
    pub o_prz: u32,
    pub o_psy: u32,
    pub o_psz: u32,
    /// Bloch phases along y and z of the part being updated (complex fields,
    /// `step_fused_bloch_*`, `e_plane_fused`): (cos, -/+ sin) of k L
    pub bcy: f32,
    pub bsy: f32,
    pub bcz: f32,
    pub bsz: f32,
}

/// `fused::step2d`: the fused step of a 2-D grid (one periodic cell along
/// the invariant axis w; see `Step2d` in lightsim-core). `bc` packs u_lo |
/// u_hi << 4 | v_lo << 8 | v_hi << 12 (4: x ghost rows kept by the host);
/// `cols` = u | v << 4 | w << 8 (columns of the material table); `pol` bit 0
/// TE, bit 1 TM; `sg` = +1 for a cyclic (u, v, w). Offsets as in [`PFused`].
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PStep2d {
    pub nu: u32,
    pub nv: u32,
    pub base: u32,
    pub bc: u32,
    pub pml_u: u32,
    pub pml_v: u32,
    pub mat_mode: u32,
    pub lossy: u32,
    pub cols: u32,
    pub ch: f32,
    pub pol: u32,
    pub sg: f32,
    pub o_ipu: u32,
    pub o_ipv: u32,
    pub o_idu: u32,
    pub o_idv: u32,
    pub o_pru: u32,
    pub o_prv: u32,
    pub o_psu: u32,
    pub o_psv: u32,
}

// ---------------------------------------------------------------------------
// Gradient engine (`autodiff::*` kernels, `kernels/spirv/src/autodiff.rs`).
// ---------------------------------------------------------------------------

/// Kernels over all the boxes of a monitor at once (`autodiff::dft_multi`,
/// `gather_multi`, `scatter_multi`): `total` cells; `off` = phasor row
/// (DFT), output offset (gather) or input offset (scatter); `which` (scatter)
/// bit 0 = E boxes, bit 1 = H boxes; `zero` (scatter) writes zeros.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PAdMulti {
    pub total: u32,
    pub off: u32,
    pub nfreq: u32,
    pub which: u32,
    pub zero: u32,
}

/// `autodiff::product`: acc[t] += Re((cr + i ci) A[a_off + t] B[b_off + t]).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PAdProduct {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub cr: f32,
    pub ci: f32,
}

/// `autodiff::accumulate`: per-step coefficient sums over a box.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PAdAcc {
    pub x0: u32,
    pub y0: u32,
    pub z0: u32,
    pub lx: u32,
    pub ly: u32,
    pub lz: u32,
    pub ny: u32,
    pub nz: u32,
    pub has_ca: u32,
}

/// Cell-list kernels of the reverse pass (`autodiff::disp_post`, `nl_post`).
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PAdList {
    pub n: u32,
    pub npole: u32,
    pub has_ca: u32,
}

/// `autodiff::pml_phi`: the transposed CPML recursion over a slab.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PAdPhi {
    pub axis: u32,
    pub a0: u32,
    pub x0: u32,
    pub y0: u32,
    pub z0: u32,
    pub lx: u32,
    pub ly: u32,
    pub lz: u32,
    pub ny: u32,
    pub nz: u32,
}

/// `autodiff::pml_h` / `pml_e`: the transposed CPML corrections over the box
/// `b*` (the slab plus the layer whose difference reaches into it); the slab
/// is `[a0, a0 + la)` along `axis`, `s*` locate a cell in its local arrays.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PAdPml {
    pub ch_scalar: f32,
    pub ch_mode: u32,
    pub axis: u32,
    pub a0: u32,
    pub la: u32,
    pub n_along: u32,
    pub bx0: u32,
    pub by0: u32,
    pub bz0: u32,
    pub blx: u32,
    pub bly: u32,
    pub blz: u32,
    pub sx0: u32,
    pub sy0: u32,
    pub sz0: u32,
    pub sly: u32,
    pub slz: u32,
    pub ny: u32,
    pub nz: u32,
}
