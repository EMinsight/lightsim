//! Fused single-kernel step of the portable backend (`step_fused_*` in
//! `kernels/spirv/src/fused.rs`), the structure of the CUDA backend's fused
//! step: one dispatch computes H^{n+1/2} and E^{n+1} of the whole slab,
//! reading the current field set and writing a second one; the backend swaps
//! the two right after the dispatch, so everything later in the step (H
//! sources, the deferred plane 0, dispersive and nonlinear corrections, E
//! sources, monitors) works on the new fields as in the split path. The
//! media with their own per-cell state (dispersive, nonlinear, Raman and
//! gain media, sheets, plug-ins) run their kernels before the step (on E^n)
//! and after it, in the order of the split path.
//! Magnetic-current sources go into H after the kernel; their effect on
//! E^{n+1}, which the kernel computed from the uncorrected H, is added by an
//! equivalent list of E sources (the discrete curl of the H correction), so
//! the result is the split update's.
//!
//! The material table and the derived E sources come from
//! `lightsim_core::plan::device`, as in the CUDA backend; the checks mirror
//! `crates/lightsim-cuda/src/fused.rs`; the launch shape (tile, x chunk) is
//! this backend's own, measured on the GPUs named in [`launch_shape`].

use crate::gpu::{Api, Buf, Ctx, Pipe, Recorder};
use crate::params::{PFused, PStep2d};
use anyhow::Result;
use lightsim_core::plan::{BC_BLOCH, GhostRule, Injection, Plan, device};
use std::sync::Arc;

/// Tile shapes (z, y) of the fused step, with their entry points (plain and
/// for complex fields with Bloch boundaries). The committed kernel module
/// has the two [`launch_shape`] picks (64 x 8, 128 x 4); the others exist
/// in a module built with the kernel crate's `tile-sweep` feature
/// (`LIGHTSIM_TILE` sweeps).
pub(crate) const TILES: [(u32, u32, &str, &str); 7] = [
    (32, 8, "fused::step_fused_32x8", "fused::step_fused_bloch_32x8"),
    (64, 4, "fused::step_fused_64x4", "fused::step_fused_bloch_64x4"),
    (128, 2, "fused::step_fused_128x2", "fused::step_fused_bloch_128x2"),
    (64, 8, "fused::step_fused_64x8", "fused::step_fused_bloch_64x8"),
    (128, 4, "fused::step_fused_128x4", "fused::step_fused_bloch_128x4"),
    (128, 8, "fused::step_fused_128x8", "fused::step_fused_bloch_128x8"),
    (32, 32, "fused::step_fused_32x32", "fused::step_fused_bloch_32x32"),
];

/// The second buffer set and CPML state of the imaginary part (complex
/// fields: Bloch boundaries). The `FusedDev` buffers then belong to the
/// real part.
pub(crate) struct FusedImag {
    pub eb: [Buf; 3],
    pub hb: [Buf; 3],
    pub psi_e: Buf,
    pub psi_h: [Buf; 2],
}

pub(crate) struct FusedDev {
    /// the second field set (swapped with the backend's after each step)
    pub eb: [Buf; 3],
    pub hb: [Buf; 3],
    pub mat: Buf,
    pub cst: Buf,
    pub psi_e: Buf,
    /// H-side CPML state, double-buffered: read `psi_h[cur]`, write the other
    pub psi_h: [Buf; 2],
    pub cur: usize,
    pub p: PFused,
    pub tile: (u32, u32),
    pub step: Arc<Pipe>,
    pub e_plane: Arc<Pipe>,
    /// 2-D grids: the arguments of `fused::step2d` (which `step` is then)
    /// and the axes (u, v, w) the buffers are bound in
    pub p2d: Option<(PStep2d, [usize; 3])>,
    /// the E update of local x plane 0 waits for the low ghost of the new H
    pub deferred: bool,
    /// E sources equivalent to the H sources (see the module docs)
    pub inj_hd: Vec<Injection>,
    pub n_materials: usize,
    /// host copy of the constants after the material table (inverse
    /// spacings, CPML profiles), for [`FusedDev::replace_table`]
    pub tail: Vec<f32>,
    /// complex fields (Bloch boundaries): the imaginary part's buffers; the
    /// step is then `step_fused_bloch_*`, dispatched once per part
    pub im: Option<FusedImag>,
}

impl FusedDev {
    /// The arguments of a dispatch for the real (`imag` false) or the
    /// imaginary part: the Bloch phases of that part along y and z.
    pub(crate) fn part(&self, plan: &Plan, imag: bool) -> PFused {
        let sg = if imag { 1.0 } else { -1.0 };
        let (cy, sy) = plan.bloch_phase[1];
        let (cz, sz) = plan.bloch_phase[2];
        PFused { bcy: cy as f32, bsy: (sg * sy) as f32, bcz: cz as f32, bsz: (sg * sz) as f32, ..self.p }
    }
}

/// Why the fused step does not run a plan (None: it does). The rest runs
/// the split kernels.
pub(crate) fn unsupported(plan: &Plan) -> Option<String> {
    if std::env::var("LIGHTSIM_FUSED").map(|v| v == "0").unwrap_or(false) {
        return Some("disabled by LIGHTSIM_FUSED=0".into());
    }
    // complex fields (Bloch boundaries): the 3-D step runs both parts; the
    // media with state of their own run once per part in the split path only
    let bloch = plan.bloch || plan.bc_y.contains(&BC_BLOCH) || plan.bc_z.contains(&BC_BLOCH);
    let bloch_media = plan.disp.is_some() || plan.nonlin.is_some() || plan.gain2.is_some() || plan.sheet.is_some() || plan.plugin.is_some();
    let checks: [(bool, &str); 8] = [
        (plan.ch.is_some() || plan.hloss.is_some(), "magnetic materials"),
        (bloch && plan.twod.is_some(), "Bloch boundaries in 2-D"),
        (bloch && bloch_media, "Bloch boundaries with dispersive, nonlinear or gain media, sheets or plug-ins"),
        (plan.tensor.is_some(), "off-diagonal permittivity"),
        (plan.herm.is_some(), "complex permittivity tensors"),
        (plan.conformal.is_some() || plan.sibc_hold.is_some(), "conformal metal"),
        (bloch && !plan.bloch, "Bloch boundary codes without complex fields"),
        (plan.storage_len() as u64 >= 1u64 << 32, "more than 2^32 cells in one slab"),
    ];
    if let Some((_, why)) = checks.iter().find(|c| c.0) {
        return Some(why.to_string());
    }
    let n = [plan.nxl, plan.ny(), plan.nz()];
    // (a 2-D grid run on the 3-D kernels, or any grid thinner along z than
    // a tile: most of each tile would idle)
    if plan.twod.is_none() && n[2] < 32 {
        return Some("fewer than 32 cells along z".into());
    }
    for p in &plan.pml {
        let a = p.axis;
        if !(p.start[a] == 0 || p.start[a] + p.size[a] == n[a]) {
            return Some(if a == 0 { "x-PML split across slabs".into() } else { "PML slab not at a boundary".into() });
        }
        // each slab spans the slab's whole extent across its axis
        if (0..3).any(|b| b != a && (p.start[b] != 0 || p.size[b] != n[b])) {
            return Some("PML slab not spanning the domain".into());
        }
    }
    None
}

/// The index packed into 32-bit words at the narrowest width that holds the
/// table, and the kernels' `mat_mode` (0 one material, 1 u8, 2 u16, 4 u32).
pub(crate) fn pack_index(mat: &[u32], n_materials: usize) -> (Vec<u32>, u32) {
    let mode = device::mat_mode(n_materials);
    let words = match mode {
        0 => vec![0u32],
        1 => mat.chunks(4).map(|c| c.iter().enumerate().fold(0u32, |w, (q, &v)| w | (v << (8 * q)))).collect(),
        2 => mat.chunks(2).map(|c| c.iter().enumerate().fold(0u32, |w, (q, &v)| w | (v << (16 * q)))).collect(),
        _ => mat.to_vec(),
    };
    (words, mode)
}

/// Default (z, y) tile and x chunk of the portable fused step for a slab of
/// `n` cells on `ctx`'s GPU. Results do not depend on it, only the speed.
/// Measured with `lightsim bench` (LIGHTSIM_TILE=KxJ, LIGHTSIM_CHUNK=C):
/// see docs/guide/portable-gpu.md.
pub(crate) fn launch_shape(ctx: &Ctx, n: [usize; 3]) -> ((u32, u32), u32) {
    let _ = n;
    let discrete = ctx.info.kind == "discrete GPU";
    match ctx.info.api {
        // (the fused step runs on Metal only when forced; without the
        // zero-initialization of workgroup memory, 64 x 8 tiles of 16 planes
        // were the fastest of the 7 tiles x 4, 8, 16 planes on an M1 Pro)
        Api::Metal => ((64, 8), 16),
        // RTX PRO 6000 Blackwell (NVIDIA Vulkan driver): 2-plane chunks were
        // the fastest with every tile (all within 0.5 % on 256^3 and 384^3)
        Api::Vulkan if discrete => ((128, 4), 2),
        // Radeon 8065S (integrated, RDNA 3.5): 128 x 4 tiles of 4 planes,
        // within 3 % of the best of the 7 tiles x 1-16 planes on 256^3 and 384^3
        Api::Vulkan => ((128, 4), 4),
    }
}

impl FusedDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<FusedDev>> {
        let verbose = std::env::var("LIGHTSIM_VERBOSE").is_ok();
        let off = |why: String| -> Result<Option<FusedDev>> {
            if verbose {
                eprintln!("lightsim: fused step off: {why}");
            }
            Ok(None)
        };
        if let Some(why) = unsupported(plan) {
            return off(why);
        }
        // On Apple GPUs (Metal, through naga's MSL) the fused 3-D kernel
        // measured slower than the split kernels (M1 Pro, 256^3 box: 1.28 vs
        // 1.1-1.6 billion cell updates per second on a loaded machine, after
        // the zero-initialization of workgroup memory was turned off; 0.65 vs
        // 1.61 before): split there unless asked. (The 2-D step is 2.3 times
        // faster than split there: kept.)
        if ctx.info.api == Api::Metal && plan.twod.is_none() && std::env::var("LIGHTSIM_FUSED").as_deref() != Ok("1") {
            return off("slower than the split kernels on Metal (LIGHTSIM_FUSED=1 forces it)".into());
        }
        let inj_hd = match device::derived_e_injections(plan, false) {
            Ok(d) => d,
            Err(why) => return off(why),
        };
        let n = [plan.nxl, plan.ny(), plan.nz()];
        let len = plan.storage_len();
        let (mat, tab) = device::material_table(plan);
        let n_materials = tab.len() / 6;
        let (mat_words, mat_mode) = pack_index(&mat, n_materials);
        drop(mat);
        // CPML profiles [pos][6] = (be, ae, kinv_e, bh, ah, kinv_h)
        let mut prof: Vec<Vec<f32>> = (0..3).map(|a| [1.0, 0.0, 1.0, 1.0, 0.0, 1.0].repeat(n[a])).collect();
        let mut nlo = [0usize; 3];
        let mut nhi = [0usize; 3];
        for p in &plan.pml {
            let a = p.axis;
            for q in 0..p.size[a] {
                let pos = p.start[a] + q;
                prof[a][6 * pos..6 * pos + 6].copy_from_slice(&[p.e_b[q], p.e_a[q], p.e_kinv[q], p.h_b[q], p.h_a[q], p.h_kinv[q]]);
            }
            if p.start[a] == 0 {
                nlo[a] = p.size[a];
            } else {
                nhi[a] = p.size[a];
            }
        }
        let cnt = [(nlo[0] + nhi[0]) * n[1] * n[2], n[0] * (nlo[1] + nhi[1]) * n[2], n[0] * n[1] * (nlo[2] + nhi[2])];
        let psi_len = 2 * (cnt[0] + cnt[1] + cnt[2]);
        let mut cst: Vec<f32> = tab;
        let mut put = |v: &[f32]| -> u32 {
            let o = cst.len() as u32;
            cst.extend_from_slice(v);
            o
        };
        let o_ipx = put(&plan.inv_p[0]);
        let o_ipy = put(&plan.inv_p[1]);
        let o_ipz = put(&plan.inv_p[2]);
        let o_idx = put(&plan.inv_d[0]);
        let o_idy = put(&plan.inv_d[1]);
        let o_idz = put(&plan.inv_d[2]);
        let o_prx = put(&prof[0]);
        let o_pry = put(&prof[1]);
        let o_prz = put(&prof[2]);
        let (o_ip, o_id, o_pr) = ([o_ipx, o_ipy, o_ipz], [o_idx, o_idy, o_idz], [o_prx, o_pry, o_prz]);
        let o_ps = [0u32, (2 * cnt[0]) as u32, (2 * (cnt[0] + cnt[1])) as u32];
        let ghost_lo = match plan.ghost_h_lo {
            GhostRule::Zero => 0,
            GhostRule::Mirror { .. } => 2,
            _ => 1,
        };
        let env_u = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok());
        let (dtile, dchunk) = launch_shape(ctx, n);
        let tile = std::env::var("LIGHTSIM_TILE")
            .ok()
            .and_then(|v| v.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
            .unwrap_or(dtile);
        let built: Vec<_> = TILES.iter().filter(|t| ctx.has_entry(t.2) && ctx.has_entry(t.3)).collect();
        let Some(&&(_, _, plain_name, bloch_name)) = built.iter().find(|t| (t.0, t.1) == tile) else {
            let names = |has: bool| TILES.iter().filter(|t| built.iter().any(|b| (b.0, b.1) == (t.0, t.1)) == has).map(|t| format!("{}x{}", t.0, t.1)).collect::<Vec<_>>().join(", ");
            anyhow::bail!(
                "LIGHTSIM_TILE={}x{}: this kernel module has the fused-step tiles {}; the tiles {} are built with the kernel crate's `tile-sweep` feature (SPIRV_FEATURES=tile-sweep scripts/build_spirv.sh DIR, then LIGHTSIM_SPV=DIR/lightsim_kernels.spv)",
                tile.0,
                tile.1,
                names(true),
                names(false)
            );
        };
        let chunk = env_u("LIGHTSIM_CHUNK").unwrap_or(dchunk).clamp(1, 4096);
        let p = PFused {
            nx: n[0] as u32,
            ny: n[1] as u32,
            nz: n[2] as u32,
            bc: plan.bc_y[0] | (plan.bc_y[1] << 4) | (plan.bc_z[0] << 8) | (plan.bc_z[1] << 12),
            ghost_lo,
            chunk,
            pml_x: (nlo[0] | (nhi[0] << 16)) as u32,
            pml_y: (nlo[1] | (nhi[1] << 16)) as u32,
            pml_z: (nlo[2] | (nhi[2] << 16)) as u32,
            mat_mode,
            lossy: plan.ca.is_some() as u32,
            ch: plan.ch_scalar,
            o_ipx,
            o_ipy,
            o_ipz,
            o_idx,
            o_idy,
            o_idz,
            o_prx,
            o_pry,
            o_prz,
            o_psy: (2 * cnt[0]) as u32,
            o_psz: (2 * (cnt[0] + cnt[1])) as u32,
            bcy: 1.0,
            bsy: 0.0,
            bcz: 1.0,
            bsz: 0.0,
        };
        let w = (std::mem::size_of::<PFused>() / 4) as u32;
        let e_plane = ctx.pipe("fused::e_plane_fused", 15, w)?;
        let pml_n = [p.pml_x, p.pml_y, p.pml_z];
        let (step, p2d, deferred) = match (plan.twod, plan.step2d()) {
            (Some(td), Some(k)) => {
                let q = PStep2d {
                    nu: k.nu,
                    nv: k.nv,
                    base: k.base,
                    bc: k.bc,
                    pml_u: pml_n[k.u],
                    pml_v: pml_n[k.v],
                    mat_mode,
                    lossy: p.lossy,
                    cols: k.cols,
                    ch: p.ch,
                    pol: lightsim_core::plan::Step2d::pol(&td),
                    sg: k.sg,
                    o_ipu: o_ip[k.u],
                    o_ipv: o_ip[k.v],
                    o_idu: o_id[k.u],
                    o_idv: o_id[k.v],
                    o_pru: o_pr[k.u],
                    o_prv: o_pr[k.v],
                    o_psu: o_ps[k.u],
                    o_psv: o_ps[k.v],
                };
                if verbose {
                    eprintln!("lightsim: fused 2-D step ({} x {} cells, {}, {} material(s))", k.nu, k.nv, td.label(), n_materials);
                }
                (ctx.pipe("fused::step2d", 17, (std::mem::size_of::<PStep2d>() / 4) as u32)?, Some((q, [k.u, k.v, k.w])), k.deferred)
            }
            _ => {
                if verbose {
                    eprintln!("lightsim: fused step {}x{}:{chunk} ({}x{}x{} cells, {} material(s){})", tile.0, tile.1, n[0], n[1], n[2], n_materials, if plan.bloch { ", Bloch" } else { "" });
                }
                let step = if plan.bloch { ctx.pipe(bloch_name, 24, w)? } else { ctx.pipe(plain_name, 17, w)? };
                (step, None, ghost_lo == 1)
            }
        };
        let zbuf = |rec: &mut Recorder, n: usize| -> Result<Buf> {
            let b = Buf::device(ctx, (n.max(1) * 4) as u64)?;
            rec.fill(b.buf, 0, b.bytes, 0)?;
            Ok(b)
        };
        let up = |rec: &mut Recorder, v: &[u32]| -> Result<Buf> {
            let b = Buf::device(ctx, (v.len().max(1) * 4) as u64)?;
            rec.upload(&b, 0, v)?;
            Ok(b)
        };
        let cst_buf = Buf::device(ctx, (cst.len().max(1) * 4) as u64)?;
        rec.upload(&cst_buf, 0, &cst)?;
        let tail = cst[6 * n_materials..].to_vec();
        let im = if plan.bloch {
            Some(FusedImag {
                eb: [zbuf(rec, len)?, zbuf(rec, len)?, zbuf(rec, len)?],
                hb: [zbuf(rec, len)?, zbuf(rec, len)?, zbuf(rec, len)?],
                psi_e: zbuf(rec, psi_len)?,
                psi_h: [zbuf(rec, psi_len)?, zbuf(rec, psi_len)?],
            })
        } else {
            None
        };
        Ok(Some(FusedDev {
            eb: [zbuf(rec, len)?, zbuf(rec, len)?, zbuf(rec, len)?],
            hb: [zbuf(rec, len)?, zbuf(rec, len)?, zbuf(rec, len)?],
            mat: up(rec, &mat_words)?,
            cst: cst_buf,
            psi_e: zbuf(rec, psi_len)?,
            psi_h: [zbuf(rec, psi_len)?, zbuf(rec, psi_len)?],
            cur: 0,
            p,
            tile,
            step,
            e_plane,
            p2d,
            deferred,
            inj_hd,
            n_materials,
            tail,
            im,
        }))
    }

    /// Replace the material table and the per-cell index (design updates of
    /// the gradient engine, whose design cells get rows of their own): the
    /// constants buffer is rebuilt with the new table at its start and the
    /// offsets of what follows it are shifted.
    pub(crate) fn replace_table(&mut self, ctx: &Arc<Ctx>, rec: &mut Recorder, mat: &[u32], tab: &[f32]) -> Result<()> {
        let n_materials = tab.len() / 6;
        let (words, mode) = pack_index(mat, n_materials);
        let mat_buf = Buf::device(ctx, (words.len().max(1) * 4) as u64)?;
        rec.upload(&mat_buf, 0, &words)?;
        let mut cst = tab.to_vec();
        cst.extend_from_slice(&self.tail);
        let cst_buf = Buf::device(ctx, (cst.len().max(1) * 4) as u64)?;
        rec.upload(&cst_buf, 0, &cst)?;
        let shift = |o: &mut u32| *o = (*o as i64 + 6 * (n_materials as i64 - self.n_materials as i64)) as u32;
        let p = &mut self.p;
        for o in [&mut p.o_ipx, &mut p.o_ipy, &mut p.o_ipz, &mut p.o_idx, &mut p.o_idy, &mut p.o_idz, &mut p.o_prx, &mut p.o_pry, &mut p.o_prz] {
            shift(o);
        }
        p.mat_mode = mode;
        if let Some((q, _)) = self.p2d.as_mut() {
            for o in [&mut q.o_ipu, &mut q.o_ipv, &mut q.o_idu, &mut q.o_idv, &mut q.o_pru, &mut q.o_prv] {
                shift(o);
            }
            q.mat_mode = mode;
        }
        self.mat = mat_buf;
        self.cst = cst_buf;
        self.n_materials = n_materials;
        Ok(())
    }
}
