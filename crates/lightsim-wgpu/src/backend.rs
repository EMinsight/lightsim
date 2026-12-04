//! [`WgpuBackend`]: one x-slab on one GPU (Vulkan or Metal), as a [`Backend`].
//!
//! Device state mirrors the CPU engine's: storage-layout field arrays, the
//! per-cell coefficient arrays of the plan, CPML auxiliaries per slab, source
//! tables, dispersive and nonlinear cell lists, DFT accumulators and
//! time-monitor recordings. Complex (Bloch) runs keep a second field set and
//! swap the two to run the same kernels on the imaginary part, as the CPU
//! engine does. Every operation of a step is queued on the backend's
//! [`Recorder`]; the host waits only for the energy checks, downloads and
//! halo exchanges.

use crate::params::*;
use crate::fused::FusedDev;
use crate::gpu::{Api, Buf, Buffer, Ctx, Pipe, Recorder};
use crate::media::{ConfDev, GainDev, HermDev, PluginDev, RamanDev, SheetDev, TensorDev, herm_state, sheet_state};
use anyhow::{Result, anyhow, bail};
use lightsim_core::Component;
use lightsim_core::engine::{Backend, RawDft, RawResults, RawTime, Side};
use lightsim_core::plan::{GhostRule, Injection, Plan};
use std::sync::Arc;

/// Threads per workgroup (the kernels' `LOCAL`).
const LOCAL: u32 = 256;

/// Largest pole count the kernels' unrolled loops cover (`unroll!`).
pub const MAX_UNROLL: usize = 16;

pub(crate) fn words<T: Copy>(p: &T) -> &[u32] {
    assert_eq!(std::mem::size_of::<T>() % 4, 0);
    unsafe { std::slice::from_raw_parts(p as *const T as *const u32, std::mem::size_of::<T>() / 4) }
}

/// Workgroups for a 1-D kernel over `n` items (split over two dimensions
/// beyond 65535 groups).
pub(crate) fn groups_1d(n: usize) -> [u32; 3] {
    let g = n.div_ceil(LOCAL as usize);
    if g <= 65535 { [g as u32, 1, 1] } else { [65535, g.div_ceil(65535) as u32, 1] }
}

pub(crate) struct Kernels {
    pub(crate) tensor_dd: Arc<Pipe>,
    pub(crate) tensor_apply: Arc<Pipe>,
    pub(crate) gyro_apply: Arc<Pipe>,
    pub(crate) herm_apply: Arc<Pipe>,
    pub(crate) sheet_pre: Arc<Pipe>,
    pub(crate) sheet_post: Arc<Pipe>,
    pub(crate) conformal_h: Arc<Pipe>,
    pub(crate) conformal_z: Arc<Pipe>,
    pub(crate) hold_h: Arc<Pipe>,
    pub(crate) raman_save: Arc<Pipe>,
    pub(crate) raman_apply: Arc<Pipe>,
    pub(crate) list_gather: Arc<Pipe>,
    pub(crate) list_scatter: Arc<Pipe>,
    update_h: Arc<Pipe>,
    update_e: Arc<Pipe>,
    pml_e: Arc<Pipe>,
    pml_h: Arc<Pipe>,
    pub(crate) inject: Arc<Pipe>,
    dft: Arc<Pipe>,
    pub(crate) gather: Arc<Pipe>,
    plane_copy: Arc<Pipe>,
    bloch_plane: Arc<Pipe>,
    energy: Arc<Pipe>,
    pub(crate) hloss: Arc<Pipe>,
    disp_update: Arc<Pipe>,
    disp_apply: Arc<Pipe>,
    nl_save: Arc<Pipe>,
    nl_apply: Arc<Pipe>,
}

impl Kernels {
    fn new(ctx: &Ctx) -> Result<Kernels> {
        let w = |n: usize| (n / 4) as u32;
        use std::mem::size_of as sz;
        Ok(Kernels {
            tensor_dd: ctx.pipe("tensor_dd", 5, w(sz::<PTensorDd>()))?,
            tensor_apply: ctx.pipe("tensor_apply", 16, w(sz::<PTensor>()))?,
            gyro_apply: ctx.pipe("gyro_apply", 10, w(sz::<PTensor>()))?,
            herm_apply: ctx.pipe("herm_apply", 11, w(sz::<PTensor>()))?,
            sheet_pre: ctx.pipe("sheet_pre", 7, w(sz::<PSheet>()))?,
            sheet_post: ctx.pipe("sheet_post", 5, w(sz::<PSheet>()))?,
            conformal_h: ctx.pipe("conformal_h", 6, w(sz::<PConf>()))?,
            conformal_z: ctx.pipe("conformal_z", 5, w(sz::<PConf>()))?,
            hold_h: ctx.pipe("hold_h", 2, w(sz::<PConf>()))?,
            raman_save: ctx.pipe("raman_save", 7, w(sz::<PList>()))?,
            raman_apply: ctx.pipe("raman_apply", 8, w(sz::<PList>()))?,
            list_gather: ctx.pipe("list_gather", 3, w(sz::<PList>()))?,
            list_scatter: ctx.pipe("list_scatter", 3, w(sz::<PList>()))?,
            update_h: ctx.pipe("update_h", 15, w(sz::<PUpdateH>()))?,
            update_e: ctx.pipe("update_e", 18, w(sz::<PUpdateE>()))?,
            pml_e: ctx.pipe("pml_e", 12, w(sz::<PPml>()))?,
            pml_h: ctx.pipe("pml_h", 12, w(sz::<PPml>()))?,
            inject: ctx.pipe("inject", 6, w(sz::<PInject>()))?,
            dft: ctx.pipe("dft_accumulate", 4, w(sz::<PBox>()))?,
            gather: ctx.pipe("gather_box", 2, w(sz::<PBox>()))?,
            plane_copy: ctx.pipe("plane_copy", 1, w(sz::<PCopy>()))?,
            bloch_plane: ctx.pipe("bloch_plane", 2, w(sz::<PCopy>()))?,
            energy: ctx.pipe("energy_partial", 2, w(sz::<PEnergy>()))?,
            hloss: ctx.pipe("hloss_scale", 3, w(sz::<PList>()))?,
            disp_update: ctx.pipe("disp_update", 7, w(sz::<PList>()))?,
            disp_apply: ctx.pipe("disp_apply", 4, w(sz::<PList>()))?,
            nl_save: ctx.pipe("nl_save", 3, w(sz::<PList>()))?,
            nl_apply: ctx.pipe("nl_apply", 5, w(sz::<PList>()))?,
        })
    }
}

pub(crate) struct PmlDev {
    pub(crate) axis: usize,
    pub(crate) start: [usize; 3],
    pub(crate) size: [usize; 3],
    pub(crate) e_b: Buf,
    pub(crate) e_a: Buf,
    pub(crate) e_k: Buf,
    pub(crate) h_b: Buf,
    pub(crate) h_a: Buf,
    pub(crate) h_k: Buf,
}

pub(crate) struct InjDev {
    pub(crate) comp: Component,
    pub(crate) n: usize,
    pub(crate) idx: Buf,
    pub(crate) coef: Buf,
    pub(crate) coef_im: Option<Buf>,
    pub(crate) group: Buf,
    pub(crate) amps: Buf,
    pub(crate) ngroups: usize,
}

pub(crate) struct ListDev {
    pub(crate) n: usize,
    pub(crate) idx: Buf,
    pub(crate) v: Buf,
}

pub(crate) struct DispCompDev {
    pub(crate) comp: Component,
    pub(crate) n: usize,
    pub(crate) idx: Buf,
    pub(crate) matid: Buf,
    pub(crate) scale: Buf,
}

pub(crate) struct NlDev {
    pub(crate) comp: Component,
    pub(crate) n: usize,
    pub(crate) idx: Buf,
    pub(crate) c2: Buf,
    pub(crate) c3: Buf,
    pub(crate) prev: Buf,
}

struct DftDev {
    nf: usize,
    stride: usize,
    phasor_e: Buf,
    phasor_h: Buf,
}

/// The state that differs between the real and the imaginary field set.
pub(crate) struct FieldSet {
    pub(crate) e: [Buf; 3],
    pub(crate) h: [Buf; 3],
    /// per sheet list: (P, P_prev, E^n, dP)
    pub(crate) sheet: Vec<[Buf; 4]>,
    /// complex tensors: E^n and dD of x, y, z
    pub(crate) herm: Option<[Buf; 6]>,
    /// per CPML slab: psi of (E_b, E_c, H_b, H_c)
    pub(crate) psi: Vec<[Buf; 4]>,
    /// per dispersive component: (P, P_prev, dP)
    pub(crate) disp: Vec<[Buf; 3]>,
    /// per DFT monitor, per box: (re, im) (None: box not local)
    pub(crate) dft: Vec<Vec<Option<(Buf, Buf)>>>,
}

/// Time-monitor recording of one box: `[sample][cell]` in chunks.
pub(crate) struct Recording {
    pub(crate) cells: usize,
    pub(crate) chunks: Vec<(usize, usize, Buf)>,
}

const CHUNK_MIN_BYTES: usize = 1 << 20;
const CHUNK_MAX_BYTES: usize = 256 << 20;

impl Recording {
    fn end(&self) -> usize {
        self.chunks.last().map(|c| c.0 + c.1).unwrap_or(0)
    }
    /// The chunk buffer and element offset of sample `s` (allocated on demand).
    pub(crate) fn slot(&mut self, ctx: &Arc<Ctx>, s: usize, count: usize) -> Result<(Buffer, usize)> {
        let row = 4 * self.cells.max(1);
        let (lo, hi) = ((CHUNK_MIN_BYTES / row).max(1), (CHUNK_MAX_BYTES / row).max(1));
        while self.end() <= s {
            let first = self.end();
            let k = self.chunks.len().min(40) as u32;
            let n = lo.saturating_mul(1usize << k).min(hi).min(count.saturating_sub(first)).max(1);
            let b = Buf::device(ctx, (n * self.cells * 4) as u64).map_err(|e| anyhow!("time monitor recording ({} samples of {} cells): {e}", s + 1, self.cells))?;
            self.chunks.push((first, n, b));
        }
        let c = self.chunks.iter().rev().find(|c| c.0 <= s).unwrap();
        Ok((c.2.buf, (s - c.0) * self.cells))
    }
}

struct TimeDev {
    steps: Vec<usize>,
    /// per box (None: not local)
    boxes: Vec<Option<Recording>>,
}

/// A zeroed field set (fields and the per-run state that goes with them) for `plan`.
pub(crate) fn field_set(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<FieldSet> {
    let len = plan.storage_len();
    let zbuf = |rec: &mut Recorder, n: usize| -> Result<Buf> {
        let b = Buf::device(ctx, (n.max(1) * 4) as u64)?;
        rec.fill(b.buf, 0, b.bytes, 0)?;
        Ok(b)
    };
    let e = [zbuf(rec, len)?, zbuf(rec, len)?, zbuf(rec, len)?];
    let h = [zbuf(rec, len)?, zbuf(rec, len)?, zbuf(rec, len)?];
    let psi = plan
        .pml
        .iter()
        .map(|p| Ok([zbuf(rec, p.cells())?, zbuf(rec, p.cells())?, zbuf(rec, p.cells())?, zbuf(rec, p.cells())?]))
        .collect::<Result<Vec<_>>>()?;
    let disp = match &plan.disp {
        Some(d) => d.comps.iter().map(|c| Ok([zbuf(rec, c.idx.len() * d.npole)?, zbuf(rec, c.idx.len() * d.npole)?, zbuf(rec, c.idx.len())?])).collect::<Result<Vec<_>>>()?,
        None => vec![],
    };
    let dft = plan
        .dft
        .iter()
        .map(|d| {
            d.boxes
                .iter()
                .map(|b| if b.is_local() { Ok(Some((zbuf(rec, b.lcells() * d.freqs.len())?, zbuf(rec, b.lcells() * d.freqs.len())?))) } else { Ok(None) })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(FieldSet { e, h, sheet: sheet_state(ctx, plan)?, herm: herm_state(ctx, plan)?, psi, disp, dft })
}

/// Single-GPU backend for one slab (Vulkan or Metal through wgpu).
pub struct WgpuBackend {
    pub(crate) plan: Plan,
    pub(crate) ctx: Arc<Ctx>,
    pub(crate) rec: Recorder,
    pub(crate) k: Kernels,
    pub(crate) set: FieldSet,
    /// the other set of complex (Bloch) runs
    pub(crate) cplx: Option<Box<FieldSet>>,
    imag_active: bool,
    /// Sign of the partner term for the set in `set`, per axis.
    bsign: [f32; 3],
    pub(crate) cb: [Buf; 3],
    pub(crate) ca: Option<[Buf; 3]>,
    pub(crate) ch: Option<[Buf; 3]>,
    pub(crate) inv_p: [Buf; 3],
    pub(crate) inv_d: [Buf; 3],
    pub(crate) hloss: Vec<(usize, ListDev)>,
    pub(crate) pml: Vec<PmlDev>,
    pub(crate) inj_h: Vec<InjDev>,
    pub(crate) inj_e: Vec<InjDev>,
    pub(crate) disp: Option<(usize, Buf, Vec<DispCompDev>)>,
    pub(crate) nl: Vec<NlDev>,
    dft: Vec<DftDev>,
    time: Vec<TimeDev>,
    /// samples each time monitor can record in a run
    time_count: Vec<usize>,
    energy_parts: Buf,
    pub(crate) dummy: Buf,
    pub(crate) tensor: Option<TensorDev>,
    pub(crate) herm: Option<HermDev>,
    pub(crate) sheet: Option<SheetDev>,
    pub(crate) raman: Option<RamanDev>,
    pub(crate) conf: Option<ConfDev>,
    pub(crate) hold: Option<ConfDev>,
    pub(crate) plugins: Option<PluginDev>,
    pub(crate) gain: Option<GainDev>,
    /// the fused single-kernel step (None: the split kernels run)
    pub(crate) fused: Option<FusedDev>,
    /// E sources equivalent to the H sources (fused step)
    pub(crate) inj_hd: Vec<InjDev>,
    /// asynchronous halo exchange allowed (`LIGHTSIM_ASYNC_HALO=0`: not),
    /// read once here rather than on every exchange
    async_halo_env: bool,
}

pub(crate) fn idx32(v: &[u64], what: &str) -> Result<Vec<u32>> {
    v.iter().map(|&x| u32::try_from(x).map_err(|_| anyhow!("{what}: index {x} beyond 32 bits"))).collect()
}

impl WgpuBackend {
    pub fn new(plan: Plan, api: Api, device: usize) -> Result<WgpuBackend> {
        Self::new_with(plan, api, device, true)
    }

    /// As [`new`](Self::new); `allow_fused = false` keeps the split kernels
    /// (engines that drive the H and E updates separately, such as the
    /// fixed-angle engine).
    pub fn new_with(plan: Plan, api: Api, device: usize, allow_fused: bool) -> Result<WgpuBackend> {
        // the kernels unroll their pole loops (see `unroll!` in kernels/spirv)
        let poles = [
            ("dispersive poles per medium", plan.disp.as_ref().map(|d| d.npole).unwrap_or(0)),
            ("sheet poles", plan.sheet.as_ref().map(|s| s.np).unwrap_or(0)),
            ("oriented poles per medium", plan.tensor.as_ref().map(|t| t.op_np).unwrap_or(0)),
            ("gyrotropic poles per medium", plan.tensor.as_ref().map(|t| t.gyro_np).unwrap_or(0)),
            ("surface-impedance poles", plan.conformal.as_ref().and_then(|c| c.z.as_ref()).map(|z| z.k).unwrap_or(0)),
        ];
        for (what, n) in poles {
            if n > MAX_UNROLL {
                bail!("the {} backend runs at most {MAX_UNROLL} {what}; this plan has {n} (use --device cpu or cuda)", api.name());
            }
        }
        let ctx = crate::gpu::context(api, device)?;
        let len = plan.storage_len();
        let most = ctx.info.max_buffer.min(ctx.info.max_binding);
        if len as u64 * 4 > most {
            // a slab one cell wide holds three y-z sections: if that fits, slabs along x are the way
            let advice = if 3 * plan.plane() as u64 * 4 <= most {
                "cut the domain into slabs along x on this device (lightsim_wgpu::build_slabs and run do it by themselves)"
            } else {
                "slabs along x do not help, a y-z section of the grid is itself too large for this device: run it on the CPU or on a CUDA device"
            };
            bail!("a field component of {} cells ({:.2} GB) exceeds the largest storage buffer of {} ({:.2} GB): {advice}", len, len as f64 * 4e-9, ctx.info.name, most as f64 / 1e9);
        }
        let k = Kernels::new(&ctx)?;
        let mut rec = Recorder::new(&ctx)?;
        let zbuf = |rec: &mut Recorder, n: usize| -> Result<Buf> {
            let b = Buf::device(&ctx, (n.max(1) * 4) as u64)?;
            rec.fill(b.buf, 0, b.bytes, 0)?;
            Ok(b)
        };
        let up_f = |rec: &mut Recorder, v: &[f32]| -> Result<Buf> {
            let b = Buf::device(&ctx, (v.len().max(1) * 4) as u64)?;
            rec.upload(&b, 0, v)?;
            Ok(b)
        };
        let up_u = |rec: &mut Recorder, v: &[u32]| -> Result<Buf> {
            let b = Buf::device(&ctx, (v.len().max(1) * 4) as u64)?;
            rec.upload(&b, 0, v)?;
            Ok(b)
        };
        let make_set = |rec: &mut Recorder| field_set(&ctx, rec, &plan);
        let set = make_set(&mut rec)?;
        let cplx = if plan.bloch { Some(Box::new(make_set(&mut rec)?)) } else { None };
        let cb = [up_f(&mut rec, &plan.cb[0])?, up_f(&mut rec, &plan.cb[1])?, up_f(&mut rec, &plan.cb[2])?];
        let ca = match &plan.ca {
            Some(c) => Some([up_f(&mut rec, &c[0])?, up_f(&mut rec, &c[1])?, up_f(&mut rec, &c[2])?]),
            None => None,
        };
        let ch = match &plan.ch {
            Some(c) => Some([up_f(&mut rec, &c[0])?, up_f(&mut rec, &c[1])?, up_f(&mut rec, &c[2])?]),
            None => None,
        };
        let inv_p = [up_f(&mut rec, &plan.inv_p[0])?, up_f(&mut rec, &plan.inv_p[1])?, up_f(&mut rec, &plan.inv_p[2])?];
        let inv_d = [up_f(&mut rec, &plan.inv_d[0])?, up_f(&mut rec, &plan.inv_d[1])?, up_f(&mut rec, &plan.inv_d[2])?];
        let mut hloss = vec![];
        if let Some(hl) = &plan.hloss {
            for (a, l) in hl.iter().enumerate() {
                if !l.idx.is_empty() {
                    hloss.push((a, ListDev { n: l.idx.len(), idx: up_u(&mut rec, &idx32(&l.idx, "magnetic loss")?)?, v: up_f(&mut rec, &l.da)? }));
                }
            }
        }
        let pml = plan
            .pml
            .iter()
            .map(|p| {
                Ok(PmlDev {
                    axis: p.axis,
                    start: p.start,
                    size: p.size,
                    e_b: up_f(&mut rec, &p.e_b)?,
                    e_a: up_f(&mut rec, &p.e_a)?,
                    e_k: up_f(&mut rec, &p.e_kinv)?,
                    h_b: up_f(&mut rec, &p.h_b)?,
                    h_a: up_f(&mut rec, &p.h_a)?,
                    h_k: up_f(&mut rec, &p.h_kinv)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let disp = match &plan.disp {
            Some(d) => {
                let comps = d
                    .comps
                    .iter()
                    .map(|c| {
                        Ok(DispCompDev {
                            comp: c.comp,
                            n: c.idx.len(),
                            idx: up_u(&mut rec, &idx32(&c.idx, "dispersive cells")?)?,
                            matid: up_u(&mut rec, &c.matid)?,
                            scale: up_f(&mut rec, &c.scale)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some((d.npole, up_f(&mut rec, &d.coefs)?, comps))
            }
            None => None,
        };
        let nl = match &plan.nonlin {
            Some(n) => n
                .comps
                .iter()
                .map(|c| {
                    Ok(NlDev {
                        comp: c.comp,
                        n: c.idx.len(),
                        idx: up_u(&mut rec, &idx32(&c.idx, "nonlinear cells")?)?,
                        c2: up_f(&mut rec, &c.c2)?,
                        c3: up_f(&mut rec, &c.c3)?,
                        prev: zbuf(&mut rec, c.idx.len())?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            None => vec![],
        };
        let dft = plan
            .dft
            .iter()
            .map(|d| Ok(DftDev { nf: d.freqs.len(), stride: d.stride.max(1), phasor_e: up_f(&mut rec, &d.phasor_e)?, phasor_h: up_f(&mut rec, &d.phasor_h)? }))
            .collect::<Result<Vec<_>>>()?;
        let time = plan
            .time
            .iter()
            .map(|t| TimeDev { steps: vec![], boxes: t.boxes.iter().map(|b| if b.is_local() { Some(Recording { cells: b.lcells(), chunks: vec![] }) } else { None }).collect() })
            .collect();
        let time_count = plan.time.iter().map(|t| if plan.nsteps > t.start_step { (plan.nsteps - t.start_step).div_ceil(t.interval.max(1)) } else { 0 }).collect();
        let nparts = 2 * 6 * (plan.local_cells().div_ceil(ENERGY_CHUNK as usize)) * if plan.bloch { 2 } else { 1 };
        let energy_parts = zbuf(&mut rec, nparts)?;
        let dummy = zbuf(&mut rec, 4)?;
        let bsign = [-(plan.bloch_phase[0].1 as f32), -(plan.bloch_phase[1].1 as f32), -(plan.bloch_phase[2].1 as f32)];
        let tensor = TensorDev::new(&ctx, &mut rec, &plan)?;
        let herm = HermDev::new(&ctx, &mut rec, &plan)?;
        let sheet = SheetDev::new(&ctx, &mut rec, &plan)?;
        let raman = RamanDev::new(&ctx, &mut rec, &plan)?;
        let conf = match &plan.conformal {
            Some(cp) => Some(ConfDev::new(&ctx, &mut rec, cp, true)?),
            None => None,
        };
        let hold = match &plan.sibc_hold {
            Some(cp) => Some(ConfDev::new(&ctx, &mut rec, cp, false)?),
            None => None,
        };
        let plugins = PluginDev::new(&ctx, &mut rec, &plan)?;
        let gain = GainDev::new(&ctx, &mut rec, &plan)?;
        let fused = if allow_fused { FusedDev::new(&ctx, &mut rec, &plan)? } else { None };
        let mut be = WgpuBackend {
            plan,
            ctx,
            rec,
            k,
            set,
            cplx,
            imag_active: false,
            bsign,
            cb,
            ca,
            ch,
            inv_p,
            inv_d,
            hloss,
            pml,
            inj_h: vec![],
            inj_e: vec![],
            disp,
            nl,
            dft,
            time,
            time_count,
            energy_parts,
            dummy,
            tensor,
            herm,
            sheet,
            raman,
            conf,
            hold,
            plugins,
            gain,
            fused,
            inj_hd: vec![],
            async_halo_env: std::env::var("LIGHTSIM_ASYNC_HALO").as_deref() != Ok("0"),
        };
        be.upload_injections()?;
        be.rec.wait()?;
        Ok(be)
    }

    /// The device tables of one source list.
    pub(crate) fn inj_dev(&mut self, j: &Injection) -> Result<InjDev> {
        let ctx = self.ctx.clone();
        let rec = &mut self.rec;
        let up_f = |rec: &mut Recorder, v: &[f32]| -> Result<Buf> {
            let b = Buf::device(&ctx, (v.len().max(1) * 4) as u64)?;
            rec.upload(&b, 0, v)?;
            Ok(b)
        };
        let up_u = |rec: &mut Recorder, v: &[u32]| -> Result<Buf> {
            let b = Buf::device(&ctx, (v.len().max(1) * 4) as u64)?;
            rec.upload(&b, 0, v)?;
            Ok(b)
        };
        Ok(InjDev {
            comp: j.comp,
            n: j.idx.len(),
            idx: up_u(rec, &idx32(&j.idx, "source cells")?)?,
            coef: up_f(rec, &j.coef)?,
            coef_im: match &j.coef_im {
                Some(c) => Some(up_f(rec, c)?),
                None => None,
            },
            group: up_u(rec, &j.group)?,
            amps: up_f(rec, &j.amps)?,
            ngroups: j.ngroups.max(1),
        })
    }

    /// The device tables of the non-empty lists of `v`.
    pub(crate) fn inj_devs(&mut self, v: &[Injection]) -> Result<Vec<InjDev>> {
        v.iter().filter(|j| !j.idx.is_empty()).map(|j| self.inj_dev(j)).collect()
    }

    /// (Re)build the device source tables from the plan's injection lists.
    fn upload_injections(&mut self) -> Result<()> {
        let h = std::mem::take(&mut self.plan.inj_h);
        let e = std::mem::take(&mut self.plan.inj_e);
        let r = (|| -> Result<()> {
            self.inj_h = self.inj_devs(&h)?;
            self.inj_e = self.inj_devs(&e)?;
            let hd = self.fused.as_mut().map(|f| std::mem::take(&mut f.inj_hd)).unwrap_or_default();
            let res = self.inj_devs(&hd);
            if let Some(f) = self.fused.as_mut() {
                f.inj_hd = hd;
            }
            self.inj_hd = res?;
            Ok(())
        })();
        self.plan.inj_h = h;
        self.plan.inj_e = e;
        r
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    /// True if this backend runs the fused single-kernel step.
    pub fn is_fused(&self) -> bool {
        self.fused.is_some()
    }

    /// Number of distinct material coefficient sets (fused step; 0 otherwise).
    pub fn material_count(&self) -> usize {
        self.fused.as_ref().map(|f| f.n_materials).unwrap_or(0)
    }

    /// Dispatches recorded so far (statistics).
    pub fn dispatches(&self) -> u64 {
        self.rec.dispatches
    }

    fn swap_sets(&mut self) {
        if let Some(c) = self.cplx.as_mut() {
            std::mem::swap(&mut self.set, &mut **c);
            for b in self.bsign.iter_mut() {
                *b = -*b;
            }
            self.imag_active = !self.imag_active;
        }
    }

    fn fbuf(&self, c: Component) -> Buffer {
        if c.is_e() { self.set.e[c.axis()].buf } else { self.set.h[c.axis()].buf }
    }

    /// Partner (other part) field buffers; dummies outside Bloch mode.
    fn partner(&self) -> ([Buffer; 3], [Buffer; 3]) {
        match &self.cplx {
            Some(c) => ([c.e[0].buf, c.e[1].buf, c.e[2].buf], [c.h[0].buf, c.h[1].buf, c.h[2].buf]),
            None => {
                let d = self.dummy.buf;
                ([d; 3], [d; 3])
            }
        }
    }

    fn groups_3d(&self) -> [u32; 3] {
        let g = groups_1d(self.plan.plane());
        [g[0], g[1], self.plan.nxl as u32]
    }

    pub(crate) fn update_h_core(&mut self) -> Result<()> {
        for (a, l) in &self.hloss {
            let p = PList { n: l.n as u32, npole: 0 };
            self.rec.dispatch(&self.k.hloss, &[self.set.h[*a].buf, l.idx.buf, l.v.buf], words(&p), groups_1d(l.n))?;
        }
        let plan = &self.plan;
        let (eo, _) = self.partner();
        let d = self.dummy.buf;
        let ch = self.ch.as_ref().map(|c| [c[0].buf, c[1].buf, c[2].buf]).unwrap_or([d; 3]);
        let p = PUpdateH {
            ch_scalar: plan.ch_scalar,
            ch_mode: self.ch.is_some() as u32,
            nx: plan.nxl as u32,
            ny: plan.ny() as u32,
            nz: plan.nz() as u32,
            bc_yhi: plan.bc_y[1],
            bc_zhi: plan.bc_z[1],
            bcy: plan.bloch_phase[1].0 as f32,
            bsy: self.bsign[1],
            bcz: plan.bloch_phase[2].0 as f32,
            bsz: self.bsign[2],
        };
        let s = &self.set;
        let bufs = [
            s.h[0].buf, s.h[1].buf, s.h[2].buf, s.e[0].buf, s.e[1].buf, s.e[2].buf, ch[0], ch[1], ch[2], self.inv_p[0].buf, self.inv_p[1].buf, self.inv_p[2].buf, eo[0], eo[1], eo[2],
        ];
        let g = self.groups_3d();
        self.rec.dispatch(&self.k.update_h, &bufs, words(&p), g)?;
        for (si, slab) in self.pml.iter().enumerate() {
            let a = slab.axis;
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let pp = PPml {
                ch_scalar: plan.ch_scalar,
                ch_mode: self.ch.is_some() as u32,
                axis: a as u32,
                a0: slab.start[a] as u32,
                n_along: plan.n[a] as u32,
                x0: slab.start[0] as u32,
                y0: slab.start[1] as u32,
                z0: slab.start[2] as u32,
                lx: slab.size[0] as u32,
                ly: slab.size[1] as u32,
                lz: slab.size[2] as u32,
                ny: plan.ny() as u32,
                nz: plan.nz() as u32,
            };
            let psi = &s.psi[si];
            let bufs = [s.h[b].buf, s.h[c].buf, s.e[b].buf, s.e[c].buf, ch[b], ch[c], psi[2].buf, psi[3].buf, slab.h_b.buf, slab.h_a.buf, slab.h_k.buf, self.inv_p[a].buf];
            let n = slab.size[0] * slab.size[1] * slab.size[2];
            self.rec.dispatch(&self.k.pml_h, &bufs, words(&pp), groups_1d(n))?;
        }
        self.conformal_pass()
    }

    /// Dispersive poles, step 1 (reads E^n): P^{n+1} and dP.
    pub(crate) fn disp_update(&mut self) -> Result<()> {
        if let Some((np, coefs, comps)) = &self.disp {
            for (ci, dc) in comps.iter().enumerate() {
                if self.idle_2d(dc.comp) {
                    continue;
                }
                let st = &self.set.disp[ci];
                let p = PList { n: dc.n as u32, npole: *np as u32 };
                let bufs = [self.set.e[dc.comp.axis()].buf, dc.idx.buf, dc.matid.buf, st[0].buf, st[1].buf, coefs.buf, st[2].buf];
                self.rec.dispatch(&self.k.disp_update, &bufs, words(&p), groups_1d(dc.n))?;
            }
        }
        Ok(())
    }

    /// Dispersive poles, step 2 (after the linear E update): E -= scale dP.
    pub(crate) fn disp_apply(&mut self) -> Result<()> {
        if let Some((_, _, comps)) = &self.disp {
            for (ci, dc) in comps.iter().enumerate() {
                if self.idle_2d(dc.comp) {
                    continue;
                }
                let st = &self.set.disp[ci];
                let p = PList { n: dc.n as u32, npole: 0 };
                let bufs = [self.set.e[dc.comp.axis()].buf, dc.idx.buf, st[2].buf, dc.scale.buf];
                self.rec.dispatch(&self.k.disp_apply, &bufs, words(&p), groups_1d(dc.n))?;
            }
        }
        Ok(())
    }

    /// The fused step: the work that reads E^n, the step kernel (current set
    /// -> second set), then the swap of the two sets.
    fn fused_step(&mut self) -> Result<()> {
        // (the order of the split update_e's work before its E update)
        self.nl_save()?;
        self.raman_save()?;
        self.gain_pre()?;
        self.sheet_pre()?;
        self.plugin_before()?;
        self.disp_update()?;
        if self.fused.as_ref().is_some_and(|f| f.im.is_some()) {
            return self.fused_step_bloch();
        }
        let f = self.fused.as_mut().unwrap();
        let s = &mut self.set;
        // (2-D grids: the buffers in (u, v, w) order)
        let ax = f.p2d.map(|q| q.1).unwrap_or([0, 1, 2]);
        let bufs = [
            s.e[ax[0]].buf, s.e[ax[1]].buf, s.e[ax[2]].buf, s.h[ax[0]].buf, s.h[ax[1]].buf, s.h[ax[2]].buf, f.eb[ax[0]].buf, f.eb[ax[1]].buf, f.eb[ax[2]].buf, f.hb[ax[0]].buf, f.hb[ax[1]].buf,
            f.hb[ax[2]].buf, f.mat.buf, f.cst.buf, f.psi_e.buf, f.psi_h[f.cur].buf, f.psi_h[1 - f.cur].buf,
        ];
        match &f.p2d {
            Some((q, _)) => {
                // the field sets the attached sources drive (the gradient
                // engine changes them between runs)
                let mut q = *q;
                if let Some(td) = &self.plan.twod {
                    q.pol = lightsim_core::plan::Step2d::pol(td);
                }
                // (an invocation computes the new H of up to three cells)
                self.rec.dispatch_n(&f.step, &bufs, words(&q), groups_1d((q.nu * q.nv) as usize), 3)?;
            }
            None => {
                let p = f.p;
                let g = [p.nz.div_ceil(f.tile.0), p.ny.div_ceil(f.tile.1), p.nx.div_ceil(p.chunk)];
                // (each invocation updates up to chunk + 1 planes of its column)
                self.rec.dispatch_n(&f.step, &bufs, words(&p), g, p.chunk + 1)?;
            }
        }
        for a in 0..3 {
            std::mem::swap(&mut s.e[a], &mut f.eb[a]);
            std::mem::swap(&mut s.h[a], &mut f.hb[a]);
        }
        f.cur ^= 1;
        Ok(())
    }

    /// The fused step of complex fields (Bloch boundaries): one dispatch per
    /// part, each reading the current fields of both, then the swap of both
    /// parts' field sets.
    fn fused_step_bloch(&mut self) -> Result<()> {
        let f = self.fused.as_ref().unwrap();
        let im = f.im.as_ref().unwrap();
        let c = self.cplx.as_ref().unwrap();
        // (the real and the imaginary set, whichever is selected)
        let (re_set, im_set) = if self.imag_active { (&**c, &self.set) } else { (&self.set, &**c) };
        let p = f.p;
        let g = [p.nz.div_ceil(f.tile.0), p.ny.div_ceil(f.tile.1), p.nx.div_ceil(p.chunk)];
        let cur = f.cur;
        for imag in [false, true] {
            let (own, oth) = if imag { (im_set, re_set) } else { (re_set, im_set) };
            let (eb, hb, pse, psh, psh_o) = if imag { (&im.eb, &im.hb, &im.psi_e, &im.psi_h, &f.psi_h) } else { (&f.eb, &f.hb, &f.psi_e, &f.psi_h, &im.psi_h) };
            let bufs = [
                own.e[0].buf,
                own.e[1].buf,
                own.e[2].buf,
                own.h[0].buf,
                own.h[1].buf,
                own.h[2].buf,
                eb[0].buf,
                eb[1].buf,
                eb[2].buf,
                hb[0].buf,
                hb[1].buf,
                hb[2].buf,
                f.mat.buf,
                f.cst.buf,
                pse.buf,
                psh[cur].buf,
                psh[1 - cur].buf,
                oth.e[0].buf,
                oth.e[1].buf,
                oth.e[2].buf,
                oth.h[0].buf,
                oth.h[1].buf,
                oth.h[2].buf,
                psh_o[cur].buf,
            ];
            let q = f.part(&self.plan, imag);
            // (each invocation updates up to chunk + 1 planes of its column)
            self.rec.dispatch_n(&f.step, &bufs, words(&q), g, p.chunk + 1)?;
        }
        let f = self.fused.as_mut().unwrap();
        let im = f.im.as_mut().unwrap();
        let c = self.cplx.as_mut().unwrap();
        let (re_set, im_set) = if self.imag_active { (&mut **c, &mut self.set) } else { (&mut self.set, &mut **c) };
        for a in 0..3 {
            std::mem::swap(&mut re_set.e[a], &mut f.eb[a]);
            std::mem::swap(&mut re_set.h[a], &mut f.hb[a]);
            std::mem::swap(&mut im_set.e[a], &mut im.eb[a]);
            std::mem::swap(&mut im_set.h[a], &mut im.hb[a]);
        }
        f.cur ^= 1;
        Ok(())
    }

    /// Fused step, after the H sources and the low-x H ghost: the deferred
    /// plane 0 (periodic or neighbour low ghost), then the corrections of
    /// the E update.
    fn fused_finish_e(&mut self) -> Result<()> {
        let f = self.fused.as_ref().unwrap();
        if f.deferred {
            // the old E is in the second set now
            match (&f.im, &self.cplx) {
                (Some(im), Some(c)) => {
                    let (re_set, im_set) = if self.imag_active { (&**c, &self.set) } else { (&self.set, &**c) };
                    for imag in [false, true] {
                        let (old, own, pse, oth) = if imag { (&im.eb, im_set, &im.psi_e, re_set) } else { (&f.eb, re_set, &f.psi_e, im_set) };
                        let bufs = [
                            old[0].buf,
                            old[1].buf,
                            old[2].buf,
                            own.h[0].buf,
                            own.h[1].buf,
                            own.h[2].buf,
                            own.e[0].buf,
                            own.e[1].buf,
                            own.e[2].buf,
                            f.mat.buf,
                            f.cst.buf,
                            pse.buf,
                            oth.h[0].buf,
                            oth.h[1].buf,
                            oth.h[2].buf,
                        ];
                        let q = f.part(&self.plan, imag);
                        self.rec.dispatch(&f.e_plane, &bufs, words(&q), groups_1d(self.plan.plane()))?;
                    }
                }
                _ => {
                    let s = &self.set;
                    let d = self.dummy.buf;
                    let bufs = [f.eb[0].buf, f.eb[1].buf, f.eb[2].buf, s.h[0].buf, s.h[1].buf, s.h[2].buf, s.e[0].buf, s.e[1].buf, s.e[2].buf, f.mat.buf, f.cst.buf, f.psi_e.buf, d, d, d];
                    self.rec.dispatch(&f.e_plane, &bufs, words(&f.p), groups_1d(self.plan.plane()))?;
                }
            }
        }
        self.disp_apply()?;
        self.nl_apply()?;
        self.raman_apply()?;
        self.gain_post()?;
        self.sheet_post()?;
        self.plugin_after()
    }

    pub(crate) fn update_e_core(&mut self) -> Result<()> {
        self.disp_update()?;
        let plan = &self.plan;
        let (_, ho) = self.partner();
        let d = self.dummy.buf;
        let ca = self.ca.as_ref().map(|c| [c[0].buf, c[1].buf, c[2].buf]).unwrap_or([d; 3]);
        let p = PUpdateE {
            lossy: self.ca.is_some() as u32,
            nx: plan.nxl as u32,
            ny: plan.ny() as u32,
            nz: plan.nz() as u32,
            bc_ylo: plan.bc_y[0],
            bc_zlo: plan.bc_z[0],
            bcy: plan.bloch_phase[1].0 as f32,
            bsy: self.bsign[1],
            bcz: plan.bloch_phase[2].0 as f32,
            bsz: self.bsign[2],
        };
        let s = &self.set;
        let bufs = [
            s.e[0].buf,
            s.e[1].buf,
            s.e[2].buf,
            s.h[0].buf,
            s.h[1].buf,
            s.h[2].buf,
            self.cb[0].buf,
            self.cb[1].buf,
            self.cb[2].buf,
            ca[0],
            ca[1],
            ca[2],
            self.inv_d[0].buf,
            self.inv_d[1].buf,
            self.inv_d[2].buf,
            ho[0],
            ho[1],
            ho[2],
        ];
        let g = self.groups_3d();
        self.rec.dispatch(&self.k.update_e, &bufs, words(&p), g)?;
        for (si, slab) in self.pml.iter().enumerate() {
            let a = slab.axis;
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let pp = PPml {
                ch_scalar: 0.0,
                ch_mode: 0,
                axis: a as u32,
                a0: slab.start[a] as u32,
                n_along: plan.n[a] as u32,
                x0: slab.start[0] as u32,
                y0: slab.start[1] as u32,
                z0: slab.start[2] as u32,
                lx: slab.size[0] as u32,
                ly: slab.size[1] as u32,
                lz: slab.size[2] as u32,
                ny: plan.ny() as u32,
                nz: plan.nz() as u32,
            };
            let psi = &s.psi[si];
            let bufs = [s.e[b].buf, s.e[c].buf, s.h[b].buf, s.h[c].buf, self.cb[b].buf, self.cb[c].buf, psi[0].buf, psi[1].buf, slab.e_b.buf, slab.e_a.buf, slab.e_k.buf, self.inv_d[a].buf];
            let n = slab.size[0] * slab.size[1] * slab.size[2];
            self.rec.dispatch(&self.k.pml_e, &bufs, words(&pp), groups_1d(n))?;
        }
        self.disp_apply()
    }

    pub(crate) fn nl_save(&mut self) -> Result<()> {
        for c in &self.nl {
            if self.idle_2d(c.comp) {
                continue;
            }
            let p = PList { n: c.n as u32, npole: 0 };
            self.rec.dispatch(&self.k.nl_save, &[self.set.e[c.comp.axis()].buf, c.idx.buf, c.prev.buf], words(&p), groups_1d(c.n))?;
        }
        Ok(())
    }

    fn nl_apply(&mut self) -> Result<()> {
        for c in &self.nl {
            if self.idle_2d(c.comp) {
                continue;
            }
            let p = PList { n: c.n as u32, npole: 0 };
            self.rec.dispatch(&self.k.nl_apply, &[self.set.e[c.comp.axis()].buf, c.idx.buf, c.prev.buf, c.c2.buf, c.c3.buf], words(&p), groups_1d(c.n))?;
        }
        Ok(())
    }

    /// Plane `dst_plane` of array `f` = `factor` times its plane `src_plane`.
    pub(crate) fn plane_copy(&mut self, f: Buffer, dst_plane: usize, src_plane: usize, factor: f32) -> Result<()> {
        let plane = self.plan.plane();
        let p = PCopy { n: plane as u32, dst_off: (dst_plane * plane) as u32, src_off: (src_plane * plane) as u32, a: factor, b: 0.0 };
        self.rec.dispatch(&self.k.plane_copy, &[f], words(&p), groups_1d(plane))
    }

    /// Bloch ghost plane `dst_plane` of both parts from `src_plane`:
    /// re' = cos re - sin im, im' = cos im + sin re.
    fn bloch_ghost(&mut self, dst_plane: usize, src_plane: usize, comps: [Component; 2], cos: f32, sin: f32) -> Result<()> {
        let plane = self.plan.plane();
        for c in comps {
            let fr = self.fbuf(c);
            let other = self.cplx.as_ref().unwrap();
            let fi = if c.is_e() { other.e[c.axis()].buf } else { other.h[c.axis()].buf };
            // the current set is the real one unless swapped
            let (re, im) = if self.imag_active { (fi, fr) } else { (fr, fi) };
            let pr = PCopy { n: plane as u32, dst_off: (dst_plane * plane) as u32, src_off: (src_plane * plane) as u32, a: cos, b: -sin };
            self.rec.dispatch(&self.k.bloch_plane, &[re, im], words(&pr), groups_1d(plane))?;
            let pi = PCopy { b: sin, ..pr };
            self.rec.dispatch(&self.k.bloch_plane, &[im, re], words(&pi), groups_1d(plane))?;
        }
        Ok(())
    }

    /// Queue the source terms of one list: 0 = H sources, 1 = E sources,
    /// 2 = the E sources equivalent to the H sources (fused step).
    fn run_injections(&mut self, which: usize, step: usize) -> Result<()> {
        let list = match which {
            0 => &self.inj_h,
            1 => &self.inj_e,
            _ => &self.inj_hd,
        };
        let mut jobs: Vec<([Buffer; 6], PInject, usize)> = vec![];
        for j in list {
            let width = if j.coef_im.is_some() { 2 } else { 1 };
            let amp_off = (step * j.ngroups * width) as u32;
            let grouped = (j.ngroups > 1) as u32;
            let field = self.fbuf(j.comp);
            let cim = j.coef_im.as_ref().map(|b| b.buf).unwrap_or(self.dummy.buf);
            let base = PInject { n: j.n as u32, amp_off, grouped, mode: if j.coef_im.is_some() { 1 } else { 0 }, scale: 1.0 };
            jobs.push(([field, j.idx.buf, j.coef.buf, cim, j.group.buf, j.amps.buf], base, j.n));
            if j.coef_im.is_some()
                && let Some(c) = &self.cplx
            {
                let fi = if j.comp.is_e() { c.e[j.comp.axis()].buf } else { c.h[j.comp.axis()].buf };
                jobs.push(([fi, j.idx.buf, j.coef.buf, cim, j.group.buf, j.amps.buf], PInject { mode: 2, ..base }, j.n));
            }
        }
        for (bufs, p, n) in jobs {
            self.rec.dispatch(&self.k.inject, &bufs, words(&p), groups_1d(n))?;
        }
        Ok(())
    }

    fn record_dft(&mut self, step: usize) -> Result<()> {
        let (ny, nz) = (self.plan.ny() as u32, self.plan.nz() as u32);
        for (di, d) in self.plan.dft.iter().enumerate() {
            let dv = &self.dft[di];
            if !step.is_multiple_of(dv.stride) {
                continue;
            }
            for (bi, bx) in d.boxes.iter().enumerate() {
                let Some((re, im)) = &self.set.dft[di][bi] else { continue };
                let field = if bx.comp.is_e() { self.set.e[bx.comp.axis()].buf } else { self.set.h[bx.comp.axis()].buf };
                let ph = if bx.comp.is_e() { &dv.phasor_e } else { &dv.phasor_h };
                let p = PBox {
                    off: (step * dv.nf * 2) as u32,
                    nfreq: dv.nf as u32,
                    x0: bx.lstart[0] as u32,
                    y0: bx.lstart[1] as u32,
                    z0: bx.lstart[2] as u32,
                    lx: bx.lsize[0] as u32,
                    ly: bx.lsize[1] as u32,
                    lz: bx.lsize[2] as u32,
                    ny,
                    nz,
                };
                self.rec.dispatch(&self.k.dft, &[field, re.buf, im.buf, ph.buf], words(&p), groups_1d(bx.lcells()))?;
            }
        }
        Ok(())
    }

}

impl Backend for WgpuBackend {
    fn name(&self) -> String {
        let mode = match (&self.fused, &self.plan.twod) {
            (Some(f), Some(td)) if f.p2d.is_some() => format!(", 2-D {}", td.label()),
            (Some(_), _) => ", fused".to_string(),
            _ => String::new(),
        };
        format!("{} ({}{})", self.ctx.info.id(), self.ctx.info.name, mode)
    }
    fn plan(&self) -> &Plan {
        &self.plan
    }

    fn fill_ghost_e(&mut self) -> Result<()> {
        let nxl = self.plan.nxl;
        match self.plan.ghost_e_hi.clone() {
            GhostRule::Zero | GhostRule::Neighbor => Ok(()),
            GhostRule::Periodic { cos, sin } => {
                if self.cplx.is_some() {
                    return self.bloch_ghost(nxl + 1, 1, [Component::Ey, Component::Ez], cos as f32, sin as f32);
                }
                for c in [Component::Ey, Component::Ez] {
                    let f = self.fbuf(c);
                    self.plane_copy(f, nxl + 1, 1, cos as f32)?;
                }
                Ok(())
            }
            GhostRule::Mirror { factor } => {
                for _ in 0..if self.cplx.is_some() { 2 } else { 1 } {
                    for c in [Component::Ey, Component::Ez] {
                        let f = self.fbuf(c);
                        self.plane_copy(f, nxl + 1, nxl, factor)?;
                    }
                    // (two passes swap twice: back to the starting set)
                    self.swap_sets();
                }
                Ok(())
            }
        }
    }

    fn fill_ghost_h(&mut self) -> Result<()> {
        let nxl = self.plan.nxl;
        if self.fused.is_some() && matches!(self.plan.ghost_h_lo, GhostRule::Mirror { .. }) {
            return Ok(()); // the fused kernel applies it
        }
        match self.plan.ghost_h_lo.clone() {
            GhostRule::Zero | GhostRule::Neighbor => Ok(()),
            GhostRule::Periodic { cos, sin } => {
                if self.cplx.is_some() {
                    return self.bloch_ghost(0, nxl, [Component::Hy, Component::Hz], cos as f32, sin as f32);
                }
                for c in [Component::Hy, Component::Hz] {
                    let f = self.fbuf(c);
                    self.plane_copy(f, 0, nxl, cos as f32)?;
                }
                Ok(())
            }
            GhostRule::Mirror { factor } => {
                for _ in 0..if self.cplx.is_some() { 2 } else { 1 } {
                    for c in [Component::Hy, Component::Hz] {
                        let f = self.fbuf(c);
                        self.plane_copy(f, 0, 1, factor)?;
                    }
                    self.swap_sets();
                }
                Ok(())
            }
        }
    }

    fn update_h(&mut self) -> Result<()> {
        if self.fused.is_some() {
            return self.fused_step();
        }
        self.update_h_core()?;
        if self.cplx.is_some() {
            self.swap_sets();
            self.update_h_core()?;
            self.swap_sets();
        }
        Ok(())
    }

    fn update_e(&mut self) -> Result<()> {
        if self.fused.is_some() {
            return self.fused_finish_e();
        }
        // the order of the CPU engine's update_e
        self.nl_save()?;
        self.raman_save()?;
        self.gain_pre()?;
        self.sheet_pre()?;
        self.plugin_before()?;
        self.tensor_save()?;
        self.herm_save()?;
        self.update_e_core()?;
        self.herm_dd()?;
        self.nl_apply()?;
        self.raman_apply()?;
        self.gain_post()?;
        self.sheet_post()?;
        self.plugin_after()?;
        self.tensor_dd()?;
        if self.cplx.is_some() {
            self.swap_sets();
            self.sheet_pre()?;
            self.herm_save()?;
            self.update_e_core()?;
            self.herm_dd()?;
            self.sheet_post()?;
            self.swap_sets();
        }
        self.herm_apply()
    }

    fn finish_e(&mut self) -> Result<()> {
        self.tensor_apply()
    }

    fn gain_levels(&mut self) -> Result<Option<[f64; 4]>> {
        self.gain_totals()
    }

    fn tensor_read(&mut self, comp: Component, side: Side, which: usize, out: &mut [f32]) -> Result<()> {
        self.tensor_read_plane(comp, side, which, out)
    }

    fn tensor_write_ghost(&mut self, comp: Component, side: Side, which: usize, data: &[f32]) -> Result<()> {
        self.tensor_write_plane(comp, side, which, data)
    }

    fn inject_h(&mut self, step: usize) -> Result<()> {
        self.run_injections(0, step)
    }

    fn inject_e(&mut self, step: usize) -> Result<()> {
        self.run_injections(1, step)?;
        self.run_injections(2, step)
    }

    fn record(&mut self, step: usize) -> Result<()> {
        if self.cplx.is_some() {
            self.swap_sets();
            self.record_dft(step)?;
            self.swap_sets();
        }
        self.record_dft(step)?;
        let (ny, nz) = (self.plan.ny() as u32, self.plan.nz() as u32);
        for ti in 0..self.plan.time.len() {
            let tp = &self.plan.time[ti];
            if step < tp.start_step || !(step - tp.start_step).is_multiple_of(tp.interval.max(1)) {
                continue;
            }
            let sample = self.time[ti].steps.len();
            self.time[ti].steps.push(step);
            let count = self.time_count[ti].max(sample + 1);
            for bi in 0..tp.boxes.len() {
                let bx = &self.plan.time[ti].boxes[bi];
                let field = if bx.comp.is_e() { self.set.e[bx.comp.axis()].buf } else { self.set.h[bx.comp.axis()].buf };
                let Some(r) = self.time[ti].boxes[bi].as_mut() else { continue };
                let (buf, off) = r.slot(&self.ctx, sample, count)?;
                let p = PBox {
                    off: off as u32,
                    nfreq: 0,
                    x0: bx.lstart[0] as u32,
                    y0: bx.lstart[1] as u32,
                    z0: bx.lstart[2] as u32,
                    lx: bx.lsize[0] as u32,
                    ly: bx.lsize[1] as u32,
                    lz: bx.lsize[2] as u32,
                    ny,
                    nz,
                };
                self.rec.dispatch(&self.k.gather, &[field, buf], words(&p), groups_1d(bx.lcells()))?;
            }
        }
        Ok(())
    }

    fn energy(&mut self) -> Result<f64> {
        let plane = self.plan.plane();
        let n = self.plan.local_cells();
        let per = n.div_ceil(ENERGY_CHUNK as usize);
        let mut bufs: Vec<Buffer> = self.set.e.iter().chain(self.set.h.iter()).map(|b| b.buf).collect();
        if let Some(c) = &self.cplx {
            bufs.extend(c.e.iter().chain(c.h.iter()).map(|b| b.buf));
        }
        for (q, &f) in bufs.iter().enumerate() {
            let p = PEnergy { n: n as u32, off: plane as u32, out_off: (2 * q * per) as u32 };
            let g = if per <= 65535 { [per as u32, 1, 1] } else { [65535, per.div_ceil(65535) as u32, 1] };
            self.rec.dispatch(&self.k.energy, &[f, self.energy_parts.buf], words(&p), g)?;
        }
        let mut parts = vec![0f32; 2 * bufs.len() * per];
        self.rec.download(&self.energy_parts, 0, &mut parts)?;
        // (largest |v|, sum of (v / largest)^2) per workgroup
        Ok(parts.as_chunks::<2>().0.iter().map(|c| (c[0] as f64) * (c[0] as f64) * c[1] as f64).sum())
    }

    fn synchronize(&mut self) -> Result<()> {
        self.rec.wait()
    }

    fn download(&mut self) -> Result<RawResults> {
        self.rec.wait()?;
        let mut dft = vec![];
        for di in 0..self.plan.dft.len() {
            let nf = self.dft[di].nf;
            let mut boxes = vec![];
            for bi in 0..self.plan.dft[di].boxes.len() {
                let n = self.plan.dft[di].boxes[bi].lcells() * nf;
                let Some((re, im)) = &self.set.dft[di][bi] else {
                    boxes.push((vec![], vec![]));
                    continue;
                };
                let mut r = vec![0f32; n];
                let mut i = vec![0f32; n];
                self.rec.download(re, 0, &mut r)?;
                self.rec.download(im, 0, &mut i)?;
                if let Some(c) = &self.cplx
                    && let Some((ire, iim)) = &c.dft[di][bi]
                {
                    // complex time-domain field: DFT(re + i im) = DFT(re) + i DFT(im)
                    let mut vr = vec![0f32; n];
                    let mut vi = vec![0f32; n];
                    self.rec.download(ire, 0, &mut vr)?;
                    self.rec.download(iim, 0, &mut vi)?;
                    for t in 0..n {
                        let (a, b) = (r[t], i[t]);
                        r[t] = a - vi[t];
                        i[t] = b + vr[t];
                    }
                }
                boxes.push((r, i));
            }
            dft.push(RawDft { boxes });
        }
        let mut time = vec![];
        for ti in 0..self.time.len() {
            let ns = self.time[ti].steps.len();
            let mut boxes = vec![];
            for bi in 0..self.time[ti].boxes.len() {
                let Some(r) = &self.time[ti].boxes[bi] else {
                    boxes.push(vec![]);
                    continue;
                };
                let mut v = vec![0f32; ns * r.cells];
                for (first, n, b) in &r.chunks {
                    if *first >= ns {
                        break;
                    }
                    let m = (*n).min(ns - first) * r.cells;
                    self.rec.download(b, 0, &mut v[first * r.cells..first * r.cells + m])?;
                }
                boxes.push(v);
            }
            time.push(RawTime { boxes, steps: self.time[ti].steps.clone(), sums: vec![] });
        }
        Ok(RawResults { dft, time })
    }

    fn read_plane(&mut self, comp: Component, side: Side, out: &mut [f32]) -> Result<()> {
        let plane = self.plan.plane();
        let pi = match side {
            Side::Lo => 1,
            Side::Hi => self.plan.nxl,
        };
        let b = if comp.is_e() { &self.set.e[comp.axis()] } else { &self.set.h[comp.axis()] };
        self.rec.download(b, (pi * plane * 4) as u64, &mut out[..plane])
    }

    fn async_halo(&self) -> bool {
        self.cplx.is_none() && self.async_halo_env
    }

    fn halo_read_begin(&mut self, comps: &[Component], side: Side) -> Result<()> {
        if comps.is_empty() {
            return self.rec.submit();
        }
        let plane = self.plan.plane();
        let pi = match side {
            Side::Lo => 1,
            Side::Hi => self.plan.nxl,
        };
        let parts: Vec<(Buffer, u64, u64)> = comps.iter().map(|&c| (self.fbuf(c), (pi * plane * 4) as u64, (plane * 4) as u64)).collect();
        self.rec.read_async(&parts)
    }

    fn halo_read_end(&mut self, out: &mut [f32]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(out)) };
        self.rec.read_async_end(bytes)
    }

    fn write_ghost(&mut self, comp: Component, side: Side, data: &[f32]) -> Result<()> {
        let plane = self.plan.plane();
        let pi = match side {
            Side::Lo => 0,
            Side::Hi => self.plan.nxl + 1,
        };
        let b = if comp.is_e() { &self.set.e[comp.axis()] } else { &self.set.h[comp.axis()] };
        self.rec.upload(b, (pi * plane * 4) as u64, &data[..plane])
    }

    fn field(&mut self, comp: Component) -> Result<Vec<f32>> {
        let n = self.plan.storage_len();
        let b = if comp.is_e() { &self.set.e[comp.axis()] } else { &self.set.h[comp.axis()] };
        let mut v = vec![0f32; n];
        self.rec.download(b, 0, &mut v)?;
        Ok(v)
    }

    fn set_field(&mut self, comp: Component, data: &[f32]) -> Result<()> {
        let b = if comp.is_e() { &self.set.e[comp.axis()] } else { &self.set.h[comp.axis()] };
        self.rec.upload(b, 0, data)
    }

    fn select_set(&mut self, imag: bool) -> Result<()> {
        if self.cplx.is_some() && imag != self.imag_active {
            self.swap_sets();
        }
        Ok(())
    }
}

impl Drop for WgpuBackend {
    fn drop(&mut self) {
        if std::env::var("LIGHTSIM_VERBOSE").is_ok() {
            let _ = self.rec.wait();
            eprintln!("lightsim: {}: {} dispatches, longest submission {:.1} ms", self.ctx.info.id(), self.rec.dispatches, self.rec.longest.as_secs_f64() * 1e3);
        }
    }
}
