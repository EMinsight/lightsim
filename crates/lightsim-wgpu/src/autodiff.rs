//! The gradient engine ([`lightsim_core::autodiff::Engine`]) on the portable
//! backend: the structure of the CUDA engine (`lightsim-cuda/src/autodiff.rs`)
//! over one persistent [`WgpuBackend`].
//!
//! Run configurations (sources and monitors) are uploaded once and attached
//! by exchanging their device lists with the backend's, so a run allocates
//! nothing: [`WgpuBackend::reset_state`] zeroes the fields and the per-run
//! state, and the plain solver's step (fused when the plan allows it) does
//! the rest. On top of that:
//!
//! * a design update writes the coefficient sub-blocks of the design box
//!   (`autodiff::scatter_box`); in fused mode the cells of the box get rows
//!   of their own in the material table, so only those rows are rewritten;
//! * the DFT monitors of a run are accumulated by one dispatch per step
//!   (`autodiff::dft_multi`); the design-region DFT fields of every run stay
//!   on the device, where the adjoint product is formed (`autodiff::product`);
//!   time monitors (objective samples, the PML shell) are recorded and
//!   replayed by one dispatch each (`gather_multi`, `scatter_multi`);
//! * the reverse pass keeps a second field set for the adjoint, exchanged
//!   with the backend's around the transposed step: the forward update
//!   kernels, with the transposed CPML (`autodiff::pml_*`) in place of the
//!   forward one when the plan has absorbing layers (without layers the
//!   adjoint step is the plain forward step, fused included). The forward
//!   fields are reversed in place with the split kernels and the inverted
//!   coefficients, replaying the recorded PML shell, and `dL/d(cb, ca)` is
//!   accumulated over the design box (`autodiff::accumulate`).
//!
//! Every dispatch goes through the backend's recorder, so the submissions
//! stay bounded (see `gpu::SUBMIT_TARGET`) in the reverse pass as well.

use crate::backend::{FieldSet, InjDev, ListDev, PmlDev, Recording, WgpuBackend, field_set, groups_1d, idx32, words};
use crate::gpu::{Api, Buf, Buffer, Ctx, Pipe, Recorder};
use crate::params::*;
use anyhow::{Result, anyhow, bail};
use lightsim_core::Component;
use lightsim_core::autodiff::design::IndexBox;
use lightsim_core::autodiff::engine::{Engine, IoSet, ReverseConfig, ReverseOut};
use lightsim_core::engine::{Backend, RawDft, RawTime};
use lightsim_core::plan::{CompBox, GhostRule, Injection, Plan};
use num_complex::Complex64;
use std::sync::Arc;

struct AdKernels {
    scatter_box: Arc<Pipe>,
    dft_multi: Arc<Pipe>,
    gather_multi: Arc<Pipe>,
    scatter_multi: Arc<Pipe>,
    product: Arc<Pipe>,
    accumulate: Arc<Pipe>,
    disp_pre: Arc<Pipe>,
    disp_post: Arc<Pipe>,
    pole_grad: Arc<Pipe>,
    nl_post: Arc<Pipe>,
    nl_adj_pre: Arc<Pipe>,
    nl_adj_post: Arc<Pipe>,
    pml_phi: Arc<Pipe>,
    pml_h: Arc<Pipe>,
    pml_e: Arc<Pipe>,
}

impl AdKernels {
    fn new(ctx: &Ctx) -> Result<AdKernels> {
        let w = |n: usize| (n / 4) as u32;
        use std::mem::size_of as sz;
        Ok(AdKernels {
            scatter_box: ctx.pipe("autodiff::scatter_box", 2, w(sz::<PBox>()))?,
            dft_multi: ctx.pipe("autodiff::dft_multi", 13, w(sz::<PAdMulti>()))?,
            gather_multi: ctx.pipe("autodiff::gather_multi", 9, w(sz::<PAdMulti>()))?,
            scatter_multi: ctx.pipe("autodiff::scatter_multi", 9, w(sz::<PAdMulti>()))?,
            product: ctx.pipe("autodiff::product", 5, w(sz::<PAdProduct>()))?,
            accumulate: ctx.pipe("autodiff::accumulate", 7, w(sz::<PAdAcc>()))?,
            disp_pre: ctx.pipe("autodiff::disp_pre", 7, w(sz::<PList>()))?,
            disp_post: ctx.pipe("autodiff::disp_post", 8, w(sz::<PAdList>()))?,
            pole_grad: ctx.pipe("autodiff::pole_grad", 12, w(sz::<PList>()))?,
            nl_post: ctx.pipe("autodiff::nl_post", 9, w(sz::<PAdList>()))?,
            nl_adj_pre: ctx.pipe("autodiff::nl_adj_pre", 5, w(sz::<PList>()))?,
            nl_adj_post: ctx.pipe("autodiff::nl_adj_post", 3, w(sz::<PList>()))?,
            pml_phi: ctx.pipe("autodiff::pml_phi", 5, w(sz::<PAdPhi>()))?,
            pml_h: ctx.pipe("autodiff::pml_h", 11, w(sz::<PAdPml>()))?,
            pml_e: ctx.pipe("autodiff::pml_e", 11, w(sz::<PAdPml>()))?,
        })
    }
}

fn upload_f(ctx: &Arc<Ctx>, rec: &mut Recorder, v: &[f32]) -> Result<Buf> {
    let b = Buf::device(ctx, (v.len().max(1) * 4) as u64)?;
    rec.upload(&b, 0, v)?;
    Ok(b)
}

fn upload_u(ctx: &Arc<Ctx>, rec: &mut Recorder, v: &[u32]) -> Result<Buf> {
    let b = Buf::device(ctx, (v.len().max(1) * 4) as u64)?;
    rec.upload(&b, 0, v)?;
    Ok(b)
}

fn zeros(ctx: &Arc<Ctx>, rec: &mut Recorder, n: usize) -> Result<Buf> {
    let b = Buf::device(ctx, (n.max(1) * 4) as u64)?;
    rec.fill(b.buf, 0, b.bytes, 0)?;
    Ok(b)
}

fn zero(rec: &mut Recorder, b: &Buf) -> Result<()> {
    rec.fill(b.buf, 0, b.bytes, 0)
}

fn download(rec: &mut Recorder, b: &Buf, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    rec.download(b, 0, &mut v)?;
    Ok(v)
}

/// The cells of several boxes in one list: per cell its storage index and
/// (box << 3 | component), per box (first cell, cells), so a kernel finds a
/// cell's box without a search.
struct Cells {
    total: usize,
    desc: Buf,
    cell_s: Buf,
    cell_b: Buf,
}

fn cells_dev(ctx: &Arc<Ctx>, rec: &mut Recorder, boxes: &[&CompBox], plan: &Plan) -> Result<(Cells, Vec<(usize, usize)>)> {
    let (ny, nz) = (plan.ny(), plan.nz());
    let mut desc: Vec<u32> = vec![];
    let mut cell_s: Vec<u32> = vec![];
    let mut cell_b: Vec<u32> = vec![];
    let mut per = vec![];
    for b in boxes {
        let n = b.lcells();
        per.push((cell_s.len(), n));
        if n == 0 {
            continue;
        }
        let bi = (desc.len() / 2) as u32;
        desc.extend_from_slice(&[cell_s.len() as u32, n as u32]);
        let bx = IndexBox { lo: b.lstart, size: b.lsize };
        for t in 0..n {
            cell_s.push(u32::try_from(bx.storage(t, ny, nz)).map_err(|_| anyhow!("monitor cell beyond 32-bit indices"))?);
            cell_b.push((bi << 3) | b.comp.index() as u32);
        }
    }
    if cell_s.len() >= (u32::MAX >> 3) as usize {
        bail!("monitors too large for one dispatch");
    }
    let c = Cells { total: cell_s.len(), desc: upload_u(ctx, rec, &desc)?, cell_s: upload_u(ctx, rec, &cell_s)?, cell_b: upload_u(ctx, rec, &cell_b)? };
    Ok((c, per))
}

/// All the DFT monitors of a run configuration: one descriptor table, two
/// accumulator arrays (`[freq][cell]` per box), one dispatch per step.
struct MultiDft {
    nf: usize,
    stride: usize,
    cells: Cells,
    re: Buf,
    im: Buf,
    phasor_e: Buf,
    phasor_h: Buf,
    /// Per monitor, per box: (first cell, cells); cells = 0 if not local.
    boxes: Vec<Vec<(usize, usize)>>,
}

/// One box of a DFT monitor: (re, im, element offset, cells, frequencies).
type DftView = (Buffer, Buffer, usize, usize, usize);

impl MultiDft {
    /// The boxes of monitor `m`.
    fn views(&self, m: usize) -> Result<Vec<DftView>> {
        let b = self.boxes.get(m).ok_or_else(|| anyhow!("no DFT monitor {m}"))?;
        Ok(b.iter().map(|&(first, n)| (self.re.buf, self.im.buf, self.nf * first, n, self.nf)).collect())
    }
}

/// One time monitor: all its boxes sampled by one dispatch into a
/// `[sample][cell]` recording that grows in chunks as the runs reach them.
struct MultiTime {
    interval: usize,
    start: usize,
    /// Samples a run can record (the run-time cap).
    count: usize,
    cells: Cells,
    rec: Recording,
    steps: Vec<usize>,
    /// Per box: (first cell, cells); cells = 0 if not local.
    boxes: Vec<(usize, usize)>,
}

/// Device lists of one run configuration.
struct IoDev {
    inj_h: Vec<InjDev>,
    inj_e: Vec<InjDev>,
    /// E sources equivalent to the H sources (fused mode).
    inj_hd: Vec<InjDev>,
    dft: Option<MultiDft>,
    time: Vec<MultiTime>,
}

struct Io {
    host: IoSet,
    /// E sources equivalent to the H sources (fused mode).
    derived: Vec<Injection>,
    dev: Option<IoDev>,
}

/// The adjoint fields and state, exchanged with the backend's around the
/// transposed step.
struct StateSet {
    set: FieldSet,
    /// Plans without absorbing layers on a fused backend: the second field
    /// set and the CPML state of the fused step.
    fused: Option<FusedState>,
    /// Plans with absorbing layers: the transposed CPML state per slab,
    /// (phi_b, phi_c) on the E cells and (theta_b, theta_c) on the H cells.
    psi: Vec<[Buf; 4]>,
}

struct FusedState {
    eb: [Buf; 3],
    hb: [Buf; 3],
    psi_e: Buf,
    psi_h: [Buf; 2],
    cur: usize,
}

struct SourceDev {
    comp: Component,
    n: usize,
    idx: Buf,
    coef: Buf,
    group: Buf,
    table: Buf,
}

/// Coefficients of the reversed updates: -cb/ca, 1/ca, -ch, 1/da (with ch / da).
struct RevCoefs {
    cb: [Buf; 3],
    ca: Option<[Buf; 3]>,
    ch: Option<[Buf; 3]>,
    hloss: Vec<(usize, ListDev)>,
}

struct Reverse {
    shell: Option<usize>,
    design: [IndexBox; 3],
    design_h: [IndexBox; 3],
    snap_h: [Buf; 3],
    q1: [Buf; 3],
    compq: [Buf; 3],
    /// Per dispersive component: (ascale, gp, gpp, acc), see `autodiff::pole_grad`.
    poles: Vec<(Buf, Buf, Buf, Buf)>,
    sources: Vec<SourceDev>,
    snap: [Buf; 3],
    p1: [Buf; 3],
    comp: [Buf; 3],
    p2: [Buf; 3],
    /// chi2 / chi3 components: interior mask, dE'/dE, dE'/dE_lin and the
    /// direct part of the adjoint.
    nl: Vec<(Buf, Buf, Buf, Buf)>,
}

/// Gradient engine on one Vulkan or Metal device.
pub struct WgpuEngine {
    be: WgpuBackend,
    api: Api,
    device: usize,
    k: AdKernels,
    ios: Vec<Io>,
    cur: Option<usize>,
    /// Upload staging buffer of the design updates.
    stage: Option<Buf>,
    /// Hull of the coefficient boxes written since the last commit.
    pending: IndexBox,
    /// Fused mode: the box whose cells own material-table rows, and the
    /// first of those rows.
    rows: Option<(IndexBox, usize)>,
    prod: Vec<(Buf, usize)>,
    adj: Option<StateSet>,
    rev: Option<Reverse>,
    revc: Option<RevCoefs>,
    /// A writable placeholder (a buffer may not be bound twice in one
    /// dispatch when one of the bindings is writable).
    wdummy: Buf,
}

fn box_params(bx: IndexBox, plan: &Plan, off: u32) -> PBox {
    PBox {
        off,
        nfreq: 0,
        x0: bx.lo[0] as u32,
        y0: bx.lo[1] as u32,
        z0: bx.lo[2] as u32,
        lx: bx.size[0] as u32,
        ly: bx.size[1] as u32,
        lz: bx.size[2] as u32,
        ny: plan.ny() as u32,
        nz: plan.nz() as u32,
    }
}

fn acc_params(bx: IndexBox, plan: &Plan, has_ca: bool) -> PAdAcc {
    PAdAcc {
        x0: bx.lo[0] as u32,
        y0: bx.lo[1] as u32,
        z0: bx.lo[2] as u32,
        lx: bx.size[0] as u32,
        ly: bx.size[1] as u32,
        lz: bx.size[2] as u32,
        ny: plan.ny() as u32,
        nz: plan.nz() as u32,
        has_ca: has_ca as u32,
    }
}

impl WgpuEngine {
    /// Engine for `plan` (without sources and monitors) on device `device` of `api`.
    pub fn new(mut plan: Plan, api: Api, device: usize) -> Result<WgpuEngine> {
        Self::build(&mut plan, api, device, true)
    }

    fn build(plan: &mut Plan, api: Api, device: usize, allow_fused: bool) -> Result<WgpuEngine> {
        if plan.bloch {
            bail!("gradient engines do not support Bloch boundaries");
        }
        if plan.conformal.is_some() {
            bail!("gradient engines do not support conformal metal (use the staircased surface)");
        }
        if plan.sibc_hold.is_some() {
            bail!("gradient engines do not support metal bodies with a surface impedance (a conductor with a conductivity)");
        }
        if matches!(plan.ghost_e_hi, GhostRule::Neighbor) || matches!(plan.ghost_h_lo, GhostRule::Neighbor) {
            bail!("gradient engines run on a single slab (one GPU per engine)");
        }
        let _ = IoSet::take(plan);
        let mut be = WgpuBackend::new_with(plan.clone(), api, device, allow_fused)?;
        let k = AdKernels::new(&be.ctx)?;
        let ctx = be.ctx.clone();
        let wdummy = zeros(&ctx, &mut be.rec, 4)?;
        Ok(WgpuEngine { be, api, device, k, ios: vec![], cur: None, stage: None, pending: IndexBox::default(), rows: None, prod: vec![], adj: None, rev: None, revc: None, wdummy })
    }

    /// The underlying backend.
    pub fn backend(&self) -> &WgpuBackend {
        &self.be
    }

    /// Replace the fused backend by a split one (configurations whose
    /// sources the fused step cannot take). Called while configurations are
    /// registered, before any run.
    fn rebuild_split(&mut self) -> Result<()> {
        if let Some(c) = self.cur.take() {
            self.swap_io(c);
        }
        let mut plan = self.be.plan.clone();
        let fresh = Self::build(&mut plan, self.api, self.device, false)?;
        self.be = fresh.be;
        self.k = fresh.k;
        self.wdummy = fresh.wdummy;
        for io in self.ios.iter_mut() {
            io.dev = None;
            io.derived.clear();
        }
        self.stage = None;
        self.rows = None;
        self.adj = None;
        self.rev = None;
        self.revc = None;
        self.prod.clear();
        Ok(())
    }

    /// Upload the device lists of configuration `io` (once).
    fn ensure_dev(&mut self, io: usize) -> Result<()> {
        if io >= self.ios.len() {
            bail!("unknown run configuration {io}");
        }
        if self.ios[io].dev.is_some() || self.cur == Some(io) {
            return Ok(());
        }
        let host = self.ios[io].host.clone();
        let derived = self.ios[io].derived.clone();
        let inj_h = self.be.inj_devs(&host.inj_h)?;
        let inj_e = self.be.inj_devs(&host.inj_e)?;
        let inj_hd = self.be.inj_devs(&derived)?;
        let ctx = self.be.ctx.clone();
        let nsteps = self.be.plan.nsteps;
        let rec = &mut self.be.rec;
        let plan = &self.be.plan;
        let dft = match host.dft.first() {
            None => None,
            Some(d0) => {
                if host.dft.iter().any(|d| d.stride != d0.stride || d.phasor_e != d0.phasor_e || d.phasor_h != d0.phasor_h) {
                    bail!("the DFT monitors of a gradient run must share their frequencies, apodization and stride");
                }
                let nf = d0.freqs.len();
                let all: Vec<&CompBox> = host.dft.iter().flat_map(|d| d.boxes.iter()).collect();
                let (cells, per) = cells_dev(&ctx, rec, &all, plan)?;
                let mut boxes = vec![];
                let mut q = 0;
                for d in &host.dft {
                    boxes.push(per[q..q + d.boxes.len()].to_vec());
                    q += d.boxes.len();
                }
                let total = cells.total;
                Some(MultiDft {
                    nf,
                    stride: d0.stride.max(1),
                    re: zeros(&ctx, rec, nf * total)?,
                    im: zeros(&ctx, rec, nf * total)?,
                    phasor_e: upload_f(&ctx, rec, &d0.phasor_e)?,
                    phasor_h: upload_f(&ctx, rec, &d0.phasor_h)?,
                    cells,
                    boxes,
                })
            }
        };
        let mut time = vec![];
        for t in &host.time {
            let count = if nsteps > t.start_step { (nsteps - t.start_step).div_ceil(t.interval.max(1)) } else { 0 };
            let all: Vec<&CompBox> = t.boxes.iter().collect();
            let (cells, boxes) = cells_dev(&ctx, rec, &all, plan)?;
            let total = cells.total;
            time.push(MultiTime { interval: t.interval.max(1), start: t.start_step, count, cells, rec: Recording { cells: total, chunks: vec![] }, steps: vec![], boxes });
        }
        self.ios[io].dev = Some(IoDev { inj_h, inj_e, inj_hd, dft, time });
        Ok(())
    }

    /// Exchange the lists of configuration `io` with the backend's.
    fn swap_io(&mut self, io: usize) {
        let Io { host, dev, .. } = &mut self.ios[io];
        let d = dev.as_mut().expect("device lists");
        std::mem::swap(&mut self.be.inj_h, &mut d.inj_h);
        std::mem::swap(&mut self.be.inj_e, &mut d.inj_e);
        std::mem::swap(&mut self.be.inj_hd, &mut d.inj_hd);
        host.swap(&mut self.be.plan);
    }

    fn attach(&mut self, io: usize) -> Result<()> {
        if self.cur == Some(io) {
            return Ok(());
        }
        self.ensure_dev(io)?;
        if let Some(c) = self.cur.take() {
            self.swap_io(c);
        }
        self.swap_io(io);
        self.cur = Some(io);
        Ok(())
    }

    fn dft_dev(&mut self, io: usize) -> Result<&MultiDft> {
        self.ensure_dev(io)?;
        self.ios[io].dev.as_ref().unwrap().dft.as_ref().ok_or_else(|| anyhow!("configuration {io} has no DFT monitor"))
    }

    /// The six field buffers of the backend's current set.
    fn fields(&self) -> [Buffer; 6] {
        let s = &self.be.set;
        [s.e[0].buf, s.e[1].buf, s.e[2].buf, s.h[0].buf, s.h[1].buf, s.h[2].buf]
    }

    /// Accumulate the DFT monitors of the attached configuration at step `n`.
    fn dft_step(&mut self, n: usize) -> Result<()> {
        let Some(io) = self.cur else { return Ok(()) };
        let f = self.fields();
        let Some(m) = self.ios[io].dev.as_ref().and_then(|d| d.dft.as_ref()) else { return Ok(()) };
        if m.cells.total == 0 || !n.is_multiple_of(m.stride) {
            return Ok(());
        }
        let p = PAdMulti { total: m.cells.total as u32, off: (n * m.nf * 2) as u32, nfreq: m.nf as u32, which: 0, zero: 0 };
        let bufs = [f[0], f[1], f[2], f[3], f[4], f[5], m.re.buf, m.im.buf, m.cells.desc.buf, m.cells.cell_s.buf, m.cells.cell_b.buf, m.phasor_e.buf, m.phasor_h.buf];
        // (each invocation adds nf terms)
        self.be.rec.dispatch_n(&self.k.dft_multi, &bufs, words(&p), groups_1d(m.cells.total), m.nf.max(1) as u32)
    }

    /// Sample the time monitors of the attached configuration at step `n`.
    fn time_step(&mut self, n: usize) -> Result<()> {
        let Some(io) = self.cur else { return Ok(()) };
        let f = self.fields();
        let ctx = self.be.ctx.clone();
        let mut jobs = vec![];
        for t in self.ios[io].dev.as_mut().unwrap().time.iter_mut() {
            if n < t.start || !(n - t.start).is_multiple_of(t.interval) || t.steps.len() >= t.count {
                continue;
            }
            let sample = t.steps.len();
            t.steps.push(n);
            if t.cells.total > 0 {
                let (buf, off) = t.rec.slot(&ctx, sample, t.count)?;
                let p = PAdMulti { total: t.cells.total as u32, off: off as u32, nfreq: 0, which: 0, zero: 0 };
                jobs.push(([f[0], f[1], f[2], f[3], f[4], f[5], buf, t.cells.cell_s.buf, t.cells.cell_b.buf], p));
            }
        }
        for (bufs, p) in jobs {
            self.be.rec.dispatch(&self.k.gather_multi, &bufs, words(&p), groups_1d(p.total as usize))?;
        }
        Ok(())
    }

    /// field[box] = data.
    fn scatter(&mut self, dst: Buffer, bx: IndexBox, data: &[f32]) -> Result<()> {
        let n = bx.cells();
        if n == 0 {
            return Ok(());
        }
        if self.stage.as_ref().map(|s| (s.bytes as usize) < 4 * n).unwrap_or(true) {
            // (a buffer is destroyed when dropped: the queued commands that
            // use the old one go to the device first)
            self.be.rec.submit()?;
            self.stage = Some(Buf::device(&self.be.ctx, (4 * n).max(1 << 16) as u64)?);
        }
        let st = self.stage.as_ref().unwrap();
        self.be.rec.upload(st, 0, &data[..n])?;
        let p = box_params(bx, &self.be.plan, 0);
        let bufs = [dst, st.buf];
        self.be.rec.dispatch(&self.k.scatter_box, &bufs, words(&p), groups_1d(n))
    }

    /// Low-x H ghost plane of the current buffers (the backend's own fill
    /// leaves the PMC mirror to the fused kernel).
    fn ghost_h_current(&mut self) -> Result<()> {
        let nxl = self.be.plan.nxl;
        let (hy, hz) = (self.be.set.h[1].buf, self.be.set.h[2].buf);
        match self.be.plan.ghost_h_lo.clone() {
            GhostRule::Zero | GhostRule::Neighbor => Ok(()),
            GhostRule::Periodic { cos, .. } => {
                self.be.plane_copy(hy, 0, nxl, cos as f32)?;
                self.be.plane_copy(hz, 0, nxl, cos as f32)
            }
            GhostRule::Mirror { factor } => {
                self.be.plane_copy(hy, 0, 1, factor)?;
                self.be.plane_copy(hz, 0, 1, factor)
            }
        }
    }

    /// The inverted coefficients of the reversed updates (once).
    fn ensure_rev_coefs(&mut self) -> Result<()> {
        if self.revc.is_some() {
            return Ok(());
        }
        let p = &self.be.plan;
        let ctx = self.be.ctx.clone();
        let rec = &mut self.be.rec;
        let cbv = [0, 1, 2].map(|a| p.cb[a].iter().enumerate().map(|(i, &b)| -b / p.ca.as_ref().map(|c| c[a][i]).unwrap_or(1.0)).collect::<Vec<f32>>());
        let cb = [upload_f(&ctx, rec, &cbv[0])?, upload_f(&ctx, rec, &cbv[1])?, upload_f(&ctx, rec, &cbv[2])?];
        let ca = match &p.ca {
            Some(c) => {
                let inv = |a: usize| c[a].iter().map(|&v| 1.0 / v).collect::<Vec<f32>>();
                Some([upload_f(&ctx, rec, &inv(0))?, upload_f(&ctx, rec, &inv(1))?, upload_f(&ctx, rec, &inv(2))?])
            }
            None => None,
        };
        let mut chn = p.ch.as_ref().map(|c| [0, 1, 2].map(|a| c[a].iter().map(|&v| -v).collect::<Vec<f32>>()));
        let mut hl = p.hloss.clone();
        if let (Some(c), Some(h)) = (chn.as_mut(), hl.as_mut()) {
            lightsim_core::engine::cpu::reverse_hloss(c, h);
        }
        let ch = match &chn {
            Some(c) => Some([upload_f(&ctx, rec, &c[0])?, upload_f(&ctx, rec, &c[1])?, upload_f(&ctx, rec, &c[2])?]),
            None => None,
        };
        let mut hloss = vec![];
        if let Some(h) = &hl {
            for (a, l) in h.iter().enumerate() {
                if !l.idx.is_empty() {
                    hloss.push((a, ListDev { n: l.idx.len(), idx: upload_u(&ctx, rec, &idx32(&l.idx, "magnetic loss")?)?, v: upload_f(&ctx, rec, &l.da)? }));
                }
            }
        }
        self.revc = Some(RevCoefs { cb, ca, ch, hloss });
        Ok(())
    }

    fn swap_reverse_e(be: &mut WgpuBackend, r: &mut RevCoefs) {
        std::mem::swap(&mut be.cb, &mut r.cb);
        std::mem::swap(&mut be.ca, &mut r.ca);
    }

    fn swap_reverse_h(be: &mut WgpuBackend, r: &mut RevCoefs) {
        std::mem::swap(&mut be.ch, &mut r.ch);
        std::mem::swap(&mut be.hloss, &mut r.hloss);
        be.plan.ch_scalar = -be.plan.ch_scalar;
    }

    fn new_state(&mut self) -> Result<StateSet> {
        let ctx = self.be.ctx.clone();
        let be = &mut self.be;
        let set = field_set(&ctx, &mut be.rec, &be.plan)?;
        let len = be.plan.storage_len();
        let fused = match &be.fused {
            Some(f) if be.pml.is_empty() => {
                let (pe, ph0, ph1) = ((f.psi_e.bytes / 4) as usize, (f.psi_h[0].bytes / 4) as usize, (f.psi_h[1].bytes / 4) as usize);
                let rec = &mut be.rec;
                Some(FusedState {
                    eb: [zeros(&ctx, rec, len)?, zeros(&ctx, rec, len)?, zeros(&ctx, rec, len)?],
                    hb: [zeros(&ctx, rec, len)?, zeros(&ctx, rec, len)?, zeros(&ctx, rec, len)?],
                    psi_e: zeros(&ctx, rec, pe)?,
                    psi_h: [zeros(&ctx, rec, ph0)?, zeros(&ctx, rec, ph1)?],
                    cur: 0,
                })
            }
            _ => None,
        };
        let mut psi = vec![];
        for p in &be.plan.pml {
            let n = p.cells();
            let rec = &mut be.rec;
            psi.push([zeros(&ctx, rec, n)?, zeros(&ctx, rec, n)?, zeros(&ctx, rec, n)?, zeros(&ctx, rec, n)?]);
        }
        Ok(StateSet { set, fused, psi })
    }

    fn zero_state(rec: &mut Recorder, st: &mut StateSet) -> Result<()> {
        let s = &st.set;
        for b in s.e.iter().chain(s.h.iter()).chain(s.psi.iter().flatten()).chain(s.disp.iter().flatten()).chain(s.sheet.iter().flatten()).chain(s.herm.iter().flatten()) {
            zero(rec, b)?;
        }
        if let Some(f) = st.fused.as_mut() {
            for b in f.eb.iter().chain(f.hb.iter()).chain(f.psi_h.iter()) {
                zero(rec, b)?;
            }
            zero(rec, &f.psi_e)?;
            f.cur = 0;
        }
        for b in st.psi.iter().flatten() {
            zero(rec, b)?;
        }
        Ok(())
    }

    /// Exchange the backend's fields and per-run state with `st`.
    fn swap_state(be: &mut WgpuBackend, st: &mut StateSet) {
        std::mem::swap(&mut be.set, &mut st.set);
        if let (Some(f), Some(g)) = (be.fused.as_mut(), st.fused.as_mut()) {
            std::mem::swap(&mut f.eb, &mut g.eb);
            std::mem::swap(&mut f.hb, &mut g.hb);
            std::mem::swap(&mut f.psi_e, &mut g.psi_e);
            std::mem::swap(&mut f.psi_h, &mut g.psi_h);
            std::mem::swap(&mut f.cur, &mut g.cur);
        }
    }
}

impl WgpuEngine {
    /// Transposed CPML of the adjoint step on the fields in the backend:
    /// `h_side` applies the transposed E-side CPML to H (after the plain H
    /// update), otherwise the transposed H-side CPML to E.
    fn pml_transposed(&mut self, slabs: &[PmlDev], st: &[[Buf; 4]], h_side: bool) -> Result<()> {
        let be = &mut self.be;
        let p = &be.plan;
        let n = [p.nxl, p.ny(), p.nz()];
        let (ny, nz) = (p.ny() as u32, p.nz() as u32);
        let s = &be.set;
        let d = be.dummy.buf;
        for (slab, phi) in slabs.iter().zip(st) {
            let a = slab.axis;
            let (bax, cax) = ((a + 1) % 3, (a + 2) % 3);
            let cells = slab.size[0] * slab.size[1] * slab.size[2];
            // phi <- bE phi + e on the E cells, or theta <- bH theta + h on the H cells
            let pp = PAdPhi {
                axis: a as u32,
                a0: slab.start[a] as u32,
                x0: slab.start[0] as u32,
                y0: slab.start[1] as u32,
                z0: slab.start[2] as u32,
                lx: slab.size[0] as u32,
                ly: slab.size[1] as u32,
                lz: slab.size[2] as u32,
                ny,
                nz,
            };
            let bufs = if h_side { [s.e[bax].buf, s.e[cax].buf, phi[0].buf, phi[1].buf, slab.e_b.buf] } else { [s.h[bax].buf, s.h[cax].buf, phi[2].buf, phi[3].buf, slab.h_b.buf] };
            be.rec.dispatch(&self.k.pml_phi, &bufs, words(&pp), groups_1d(cells))?;
            // the slab plus the layer whose difference reaches into it
            let mut lo = slab.start;
            let mut size = slab.size;
            if h_side {
                if lo[a] > 0 {
                    lo[a] -= 1;
                    size[a] += 1;
                }
            } else if lo[a] + size[a] < n[a] {
                size[a] += 1;
            }
            let total = size[0] * size[1] * size[2];
            let pm = PAdPml {
                ch_scalar: p.ch_scalar,
                ch_mode: be.ch.is_some() as u32,
                axis: a as u32,
                a0: slab.start[a] as u32,
                la: slab.size[a] as u32,
                n_along: n[a] as u32,
                bx0: lo[0] as u32,
                by0: lo[1] as u32,
                bz0: lo[2] as u32,
                blx: size[0] as u32,
                bly: size[1] as u32,
                blz: size[2] as u32,
                sx0: slab.start[0] as u32,
                sy0: slab.start[1] as u32,
                sz0: slab.start[2] as u32,
                sly: slab.size[1] as u32,
                slz: slab.size[2] as u32,
                ny,
                nz,
            };
            if h_side {
                let (chb, chc) = match &be.ch {
                    Some(c) => (c[bax].buf, c[cax].buf),
                    None => (d, d),
                };
                let bufs = [s.h[bax].buf, s.h[cax].buf, s.e[bax].buf, s.e[cax].buf, phi[0].buf, phi[1].buf, chb, chc, slab.e_a.buf, slab.e_k.buf, be.inv_p[a].buf];
                be.rec.dispatch(&self.k.pml_h, &bufs, words(&pm), groups_1d(total))?;
            } else {
                let bufs = [s.e[bax].buf, s.e[cax].buf, s.h[bax].buf, s.h[cax].buf, phi[2].buf, phi[3].buf, be.cb[bax].buf, be.cb[cax].buf, slab.h_a.buf, slab.h_k.buf, be.inv_d[a].buf];
                be.rec.dispatch(&self.k.pml_e, &bufs, words(&pm), groups_1d(total))?;
            }
        }
        Ok(())
    }

    /// One transposed step on the adjoint fields `adj` (exchanged with the
    /// backend's for its duration). Without absorbing layers it is the
    /// forward step (fused if the backend is); with layers, the split update
    /// kernels with the transposed CPML in place of the forward one.
    fn adjoint_step(&mut self, adj: &mut StateSet) -> Result<()> {
        Self::swap_state(&mut self.be, adj);
        // magnetic loss: the transposed step scales H after the E update
        // (the forward step scales it before its curl update)
        let hloss = std::mem::take(&mut self.be.hloss);
        let res = if self.be.pml.is_empty() {
            (|| -> Result<()> {
                let be = &mut self.be;
                be.fill_ghost_e()?;
                be.update_h()?;
                be.fill_ghost_h()?;
                be.update_e()?;
                be.finish_e()
            })()
        } else {
            let pml = std::mem::take(&mut self.be.pml);
            let res = (|| -> Result<()> {
                self.be.fill_ghost_e()?;
                self.be.update_h_core()?;
                self.pml_transposed(&pml, &adj.psi, true)?;
                self.ghost_h_current()?;
                // (the dispersive update and correction around the E update)
                self.be.update_e_core()?;
                self.pml_transposed(&pml, &adj.psi, false)
            })();
            self.be.pml = pml;
            res
        };
        let res = res.and_then(|_| {
            for (a, l) in &hloss {
                let p = PList { n: l.n as u32, npole: 0 };
                let bufs = [self.be.set.h[*a].buf, l.idx.buf, l.v.buf];
                self.be.rec.dispatch(&self.be.k.hloss, &bufs, words(&p), groups_1d(l.n))?;
            }
            Ok(())
        });
        self.be.hloss = hloss;
        Self::swap_state(&mut self.be, adj);
        res
    }

    /// Remove the source injections of step `n` from the current fields.
    fn uninject(&mut self, h_side: bool, n: usize) -> Result<()> {
        let list = if h_side { &self.be.inj_h } else { &self.be.inj_e };
        let mut jobs = vec![];
        for j in list {
            let field = if j.comp.is_e() { self.be.set.e[j.comp.axis()].buf } else { self.be.set.h[j.comp.axis()].buf };
            let width = if j.coef_im.is_some() { 2 } else { 1 };
            let cim = j.coef_im.as_ref().map(|b| b.buf).unwrap_or(self.be.dummy.buf);
            let p = PInject { n: j.n as u32, amp_off: (n * j.ngroups * width) as u32, grouped: (j.ngroups > 1) as u32, mode: j.coef_im.is_some() as u32, scale: -1.0 };
            jobs.push(([field, j.idx.buf, j.coef.buf, cim, j.group.buf, j.amps.buf], p));
        }
        for (bufs, p) in jobs {
            self.be.rec.dispatch(&self.be.k.inject, &bufs, words(&p), groups_1d(p.n as usize))?;
        }
        Ok(())
    }

    /// Overwrite the shell boxes of E (`e`) or H with sample `sample` of the
    /// shell recording (`None`: zeros), on the current fields.
    fn restore_shell(&mut self, e: bool, sample: Option<usize>) -> Result<()> {
        let Some(r) = self.rev.as_ref() else { return Ok(()) };
        let (Some(ti), Some(io)) = (r.shell, self.cur) else { return Ok(()) };
        let f = self.fields();
        let ctx = self.be.ctx.clone();
        let d = self.be.dummy.buf;
        let t = &mut self.ios[io].dev.as_mut().unwrap().time[ti];
        if t.cells.total == 0 {
            return Ok(());
        }
        let (src, off, zero) = match sample {
            Some(s) => {
                let (b, o) = t.rec.slot(&ctx, s, t.count.max(s + 1))?;
                (b, o, 0)
            }
            None => (d, 0, 1),
        };
        let p = PAdMulti { total: t.cells.total as u32, off: off as u32, nfreq: 0, which: if e { 1 } else { 2 }, zero };
        let bufs = [f[0], f[1], f[2], f[3], f[4], f[5], src, t.cells.cell_s.buf, t.cells.cell_b.buf];
        self.be.rec.dispatch(&self.k.scatter_multi, &bufs, words(&p), groups_1d(t.cells.total))
    }

    /// Cotangent sources of step `n` into the adjoint fields.
    fn add_sources(&mut self, e: bool, n: usize) -> Result<()> {
        let r = self.rev.as_ref().unwrap();
        let adj = self.adj.as_ref().unwrap();
        let mut jobs = vec![];
        for s in r.sources.iter().filter(|s| s.comp.is_e() == e) {
            let field = if e { adj.set.e[s.comp.axis()].buf } else { adj.set.h[s.comp.axis()].buf };
            let p = PInject { n: s.n as u32, amp_off: (n * s.n) as u32, grouped: (s.n > 1) as u32, mode: 0, scale: 1.0 };
            jobs.push(([field, s.idx.buf, s.coef.buf, self.be.dummy.buf, s.group.buf, s.table.buf], p));
        }
        for (bufs, p) in jobs {
            self.be.rec.dispatch(&self.be.k.inject, &bufs, words(&p), groups_1d(p.n as usize))?;
        }
        Ok(())
    }

    /// Time reversal of the dispersive cells around the linear E reversal.
    fn disp_reverse(&mut self, post: bool) -> Result<()> {
        let be = &mut self.be;
        let Some((npole, coefs, comps)) = &be.disp else { return Ok(()) };
        for (ci, c) in comps.iter().enumerate() {
            let a = c.comp.axis();
            let st = &be.set.disp[ci];
            let field = be.set.e[a].buf;
            if post {
                let ca = be.ca.as_ref().map(|v| v[a].buf).unwrap_or(be.dummy.buf);
                let p = PAdList { n: c.n as u32, npole: *npole as u32, has_ca: be.ca.is_some() as u32 };
                let bufs = [field, c.idx.buf, c.matid.buf, st[0].buf, st[1].buf, coefs.buf, c.scale.buf, ca];
                be.rec.dispatch(&self.k.disp_post, &bufs, words(&p), groups_1d(c.n))?;
            } else {
                let p = PList { n: c.n as u32, npole: *npole as u32 };
                let bufs = [field, c.idx.buf, c.matid.buf, st[0].buf, st[1].buf, coefs.buf, c.scale.buf];
                be.rec.dispatch(&self.k.disp_pre, &bufs, words(&p), groups_1d(c.n))?;
            }
        }
        Ok(())
    }
}

impl Engine for WgpuEngine {
    fn name(&self) -> String {
        self.be.name()
    }
    fn plan(&self) -> &Plan {
        &self.be.plan
    }
    /// Threads the device keeps in flight, estimated from its kind (wgpu
    /// reports no core count): runs of a gradient session much smaller than
    /// this are stepped side by side on the device.
    fn resident_cells(&self) -> usize {
        match self.be.ctx.info.kind.as_str() {
            "discrete GPU" => 256 * 1024,
            "integrated GPU" => 32 * 1024,
            _ => 0,
        }
    }
    fn add_io(&mut self, mut io: IoSet) -> Result<usize> {
        // fused mode applies the H sources through equivalent E sources;
        // sources it cannot take (next to a PML or on the last plane) put
        // the engine on the split kernels, now, before any run
        let mut derived = vec![];
        if self.be.fused.is_some() {
            if self.cur.is_some() {
                bail!("run configurations must be registered before the first run");
            }
            std::mem::swap(&mut self.be.plan.inj_h, &mut io.inj_h);
            let d = lightsim_core::plan::device::derived_e_injections(&self.be.plan, false);
            std::mem::swap(&mut self.be.plan.inj_h, &mut io.inj_h);
            match d {
                Ok(v) => derived = v,
                Err(why) => {
                    if std::env::var("LIGHTSIM_VERBOSE").is_ok() {
                        eprintln!("lightsim: gradient engine uses the split kernels: {why}");
                    }
                    self.rebuild_split()?;
                }
            }
        }
        self.ios.push(Io { host: io, derived, dev: None });
        Ok(self.ios.len() - 1)
    }

    fn write_h_coefficients(&mut self, a: usize, bx: IndexBox, ch: &[f32]) -> Result<()> {
        let (ny, nz) = (self.be.plan.ny(), self.be.plan.nz());
        let Some(pch) = self.be.plan.ch.as_mut() else { bail!("the plan has no per-cell H coefficients") };
        for t in 0..bx.cells() {
            pch[a][bx.storage(t, ny, nz)] = ch[t];
        }
        let dst = self.be.ch.as_ref().ok_or_else(|| anyhow!("no H coefficient arrays on the device"))?[a].buf;
        self.scatter(dst, bx, ch)?;
        // reversed coefficients (-ch; the design cells have no magnetic loss)
        if let Some(dst) = self.revc.as_ref().and_then(|r| r.ch.as_ref()).map(|c| c[a].buf) {
            let neg: Vec<f32> = ch.iter().map(|v| -v).collect();
            self.scatter(dst, bx, &neg)?;
        }
        Ok(())
    }

    fn write_coefficients(&mut self, a: usize, bx: IndexBox, cb: &[f32], ca: Option<&[f32]>) -> Result<()> {
        let (ny, nz) = (self.be.plan.ny(), self.be.plan.nz());
        for t in 0..bx.cells() {
            let s = bx.storage(t, ny, nz);
            self.be.plan.cb[a][s] = cb[t];
            if let (Some(c), Some(v)) = (self.be.plan.ca.as_mut(), ca) {
                c[a][s] = v[t];
            }
        }
        self.scatter(self.be.cb[a].buf, bx, cb)?;
        if let (Some(dst), Some(v)) = (self.be.ca.as_ref().map(|c| c[a].buf), ca) {
            self.scatter(dst, bx, v)?;
        }
        if let Some(dst) = self.revc.as_ref().map(|r| r.cb[a].buf) {
            let rcb: Vec<f32> = (0..bx.cells()).map(|t| -cb[t] / ca.map(|v| v[t]).unwrap_or(1.0)).collect();
            self.scatter(dst, bx, &rcb)?;
            if let (Some(dst), Some(v)) = (self.revc.as_ref().and_then(|r| r.ca.as_ref()).map(|c| c[a].buf), ca) {
                let rca: Vec<f32> = v.iter().map(|x| 1.0 / x).collect();
                self.scatter(dst, bx, &rca)?;
            }
        }
        self.pending = self.pending.union(&bx);
        Ok(())
    }

    fn commit_coefficients(&mut self) -> Result<()> {
        let hull = std::mem::take(&mut self.pending);
        if hull.is_empty() || self.be.fused.is_none() {
            return Ok(());
        }
        let (ny, nz) = (self.be.plan.ny(), self.be.plan.nz());
        // the cells of the design hull get rows of their own in the material
        // table (after the rows of the rest of the scene); the per-cell
        // index is rebuilt and packed once, here
        if self.rows.map(|(bx, _)| bx.union(&hull) != bx).unwrap_or(true) {
            let bx = self.rows.map(|(b, _)| b.union(&hull)).unwrap_or(hull);
            let (mut mat, mut tab) = lightsim_core::plan::device::material_table(&self.be.plan);
            let n_old = tab.len() / 6;
            for t in 0..bx.cells() {
                mat[bx.storage(t, ny, nz)] = (n_old + t) as u32;
            }
            tab.resize(6 * (n_old + bx.cells()), 0.0);
            let ctx = self.be.ctx.clone();
            let be = &mut self.be;
            // (the old table and index are dropped: submit what uses them)
            be.rec.submit()?;
            be.fused.as_mut().unwrap().replace_table(&ctx, &mut be.rec, &mat, &tab)?;
            self.rows = Some((bx, n_old));
        }
        let (bx, row0) = self.rows.unwrap();
        let plan = &self.be.plan;
        let ca = |a: usize, s: usize| plan.ca.as_ref().map(|c| c[a][s]).unwrap_or(1.0);
        let mut rows = Vec::with_capacity(6 * bx.cells());
        for t in 0..bx.cells() {
            let s = bx.storage(t, ny, nz);
            rows.extend_from_slice(&[plan.cb[0][s], plan.cb[1][s], plan.cb[2][s], ca(0, s), ca(1, s), ca(2, s)]);
        }
        let be = &mut self.be;
        let f = be.fused.as_ref().unwrap();
        be.rec.upload(&f.cst, (6 * row0 * 4) as u64, &rows)
    }

    fn begin(&mut self, io: usize) -> Result<()> {
        if self.rev.is_some() {
            // (an unfinished reverse pass: its buffers are dropped)
            self.be.rec.submit()?;
            self.rev = None;
        }
        self.attach(io)?;
        // 2-D plans: the field sets this configuration's sources drive
        if let Some(td) = self.be.plan.twod.as_mut() {
            td.active = [false, false];
        }
        self.be.plan.drive_2d();
        self.be.reset_state()?;
        let rec = &mut self.be.rec;
        let dev = self.ios[io].dev.as_mut().unwrap();
        if let Some(m) = &dev.dft {
            zero(rec, &m.re)?;
            zero(rec, &m.im)?;
        }
        for t in dev.time.iter_mut() {
            t.steps.clear();
        }
        Ok(())
    }

    fn step(&mut self, n: usize) -> Result<()> {
        // the order of `forward_step`, with the monitors of the attached
        // configuration recorded by the engine
        let be = &mut self.be;
        be.fill_ghost_e()?;
        be.update_h_inject(n)?;
        be.fill_ghost_h()?;
        be.update_e()?;
        be.finish_e()?;
        be.inject_e(n)?;
        self.dft_step(n)?;
        self.time_step(n)
    }
    fn energy(&mut self) -> Result<f64> {
        self.be.energy()
    }
    fn synchronize(&mut self) -> Result<()> {
        self.be.rec.wait()
    }

    fn read_dft(&mut self, io: usize, monitor: usize) -> Result<RawDft> {
        let views = self.dft_dev(io)?.views(monitor)?;
        let m = self.ios[io].dev.as_ref().unwrap().dft.as_ref().unwrap();
        let rec = &mut self.be.rec;
        let mut boxes = vec![];
        for (_, _, off, n, nf) in views {
            let (mut r, mut i) = (vec![0f32; n * nf], vec![0f32; n * nf]);
            if n > 0 {
                rec.download(&m.re, (off * 4) as u64, &mut r)?;
                rec.download(&m.im, (off * 4) as u64, &mut i)?;
            }
            boxes.push((r, i));
        }
        Ok(RawDft { boxes })
    }

    fn write_dft(&mut self, io: usize, monitor: usize, data: &RawDft) -> Result<()> {
        let views = self.dft_dev(io)?.views(monitor)?;
        if views.len() != data.boxes.len() {
            bail!("DFT data with {} boxes for a monitor with {}", data.boxes.len(), views.len());
        }
        let m = self.ios[io].dev.as_ref().unwrap().dft.as_ref().unwrap();
        let rec = &mut self.be.rec;
        for ((_, _, off, n, nf), (dr, di)) in views.into_iter().zip(&data.boxes) {
            if dr.is_empty() {
                continue;
            }
            if dr.len() != n * nf || di.len() != n * nf {
                bail!("DFT data does not fit the monitor box");
            }
            rec.upload(&m.re, (off * 4) as u64, dr)?;
            rec.upload(&m.im, (off * 4) as u64, di)?;
        }
        Ok(())
    }

    fn read_time(&mut self, io: usize, monitor: usize) -> Result<RawTime> {
        self.ensure_dev(io)?;
        let t = self.ios[io].dev.as_ref().unwrap().time.get(monitor).ok_or_else(|| anyhow!("configuration {io} has no time monitor {monitor}"))?;
        let ns = t.steps.len();
        let total = t.cells.total;
        let mut all = vec![0f32; ns * total];
        let rec = &mut self.be.rec;
        for (first, n, b) in &t.rec.chunks {
            if *first >= ns {
                break;
            }
            let m = (*n).min(ns - first) * total;
            rec.download(b, 0, &mut all[first * total..first * total + m])?;
        }
        // per box: [sample][cell]
        let boxes = t
            .boxes
            .iter()
            .map(|&(first, n)| {
                let mut v = Vec::with_capacity(ns * n);
                for s in 0..ns {
                    v.extend_from_slice(&all[s * total + first..s * total + first + n]);
                }
                v
            })
            .collect();
        Ok(RawTime { boxes, steps: t.steps.clone(), sums: vec![] })
    }

    fn product_begin(&mut self, like: (usize, usize)) -> Result<()> {
        let sizes: Vec<usize> = self.dft_dev(like.0)?.views(like.1)?.iter().map(|v| v.3).collect();
        let ctx = self.be.ctx.clone();
        let rec = &mut self.be.rec;
        if self.prod.len() != sizes.len() || self.prod.iter().zip(&sizes).any(|(p, n)| p.1 != *n) {
            rec.submit()?;
            self.prod = sizes.iter().map(|&n| Ok((zeros(&ctx, rec, n)?, n))).collect::<Result<Vec<_>>>()?;
        } else {
            for p in &self.prod {
                zero(rec, &p.0)?;
            }
        }
        Ok(())
    }

    fn product_add(&mut self, a: (usize, usize), b: (usize, usize), coef: &[Complex64]) -> Result<()> {
        let pa = self.dft_dev(a.0)?.views(a.1)?;
        let pb = self.dft_dev(b.0)?.views(b.1)?;
        if pa.len() != self.prod.len() || pb.len() != self.prod.len() {
            bail!("product of DFT monitors with different shapes");
        }
        for (bi, (acc, n)) in self.prod.iter().enumerate() {
            let ((are, aim, aoff, na, nfa), (bre, bim, boff, nb, nfb)) = (pa[bi], pb[bi]);
            if na != *n || nb != *n || nfa != coef.len() || nfb != coef.len() {
                bail!("product of DFT monitors with different shapes");
            }
            for (k, c) in coef.iter().enumerate() {
                if c.re == 0.0 && c.im == 0.0 {
                    continue;
                }
                let p = PAdProduct { n: *n as u32, a_off: (aoff + k * n) as u32, b_off: (boff + k * n) as u32, cr: c.re as f32, ci: c.im as f32 };
                let bufs = [acc.buf, are, aim, bre, bim];
                self.be.rec.dispatch(&self.k.product, &bufs, words(&p), groups_1d(*n))?;
            }
        }
        Ok(())
    }

    fn product_end(&mut self) -> Result<Vec<Vec<f32>>> {
        let mut out = vec![];
        for (buf, n) in &self.prod {
            out.push(download(&mut self.be.rec, buf, *n)?);
        }
        Ok(out)
    }

    fn reverse_begin(&mut self, cfg: ReverseConfig) -> Result<()> {
        if self.cur.is_none() {
            bail!("no run configuration attached");
        }
        if self.rev.is_some() {
            self.be.rec.submit()?;
            self.rev = None;
        }
        // 2-D plans: the cotangent sources may drive either field set
        self.be.plan.drive_2d_all();
        self.ensure_rev_coefs()?;
        if self.adj.is_none() {
            self.adj = Some(self.new_state()?);
        } else {
            let mut st = self.adj.take().unwrap();
            let r = Self::zero_state(&mut self.be.rec, &mut st);
            self.adj = Some(st);
            r?;
        }
        let ctx = self.be.ctx.clone();
        let lossy = self.be.ca.is_some();
        let plan = &self.be.plan;
        let rec = &mut self.be.rec;
        let sized = |rec: &mut Recorder, f: &dyn Fn(usize) -> usize| -> Result<[Buf; 3]> { Ok([zeros(&ctx, rec, f(0))?, zeros(&ctx, rec, f(1))?, zeros(&ctx, rec, f(2))?]) };
        let cells = |a: usize| cfg.design[a].cells();
        let cells_h = |a: usize| cfg.design_h[a].cells();
        let mut sources = vec![];
        for src in &cfg.sources {
            let n = src.idx.len();
            if n == 0 {
                continue;
            }
            let group: Vec<u32> = (0..n as u32).collect();
            sources.push(SourceDev {
                comp: src.comp,
                n,
                idx: upload_u(&ctx, rec, &idx32(&src.idx, "cotangent source cells")?)?,
                coef: upload_f(&ctx, rec, &src.coef)?,
                group: upload_u(&ctx, rec, &group)?,
                table: upload_f(&ctx, rec, &src.table)?,
            });
        }
        // chi2 / chi3 cells inside a PML are treated as linear in the reverse pass
        let mut nl = vec![];
        if let Some(np) = &plan.nonlin {
            let (plane, nz) = (plan.plane(), plan.nz());
            for c in &np.comps {
                let mask: Vec<u32> = c
                    .idx
                    .iter()
                    .map(|&si| {
                        let si = si as usize;
                        let g = [si / plane - 1, (si % plane) / nz, si % nz];
                        !plan.pml.iter().any(|q| (0..3).all(|a| g[a] >= q.start[a] && g[a] < q.start[a] + q.size[a])) as u32
                    })
                    .collect();
                let n = c.idx.len();
                nl.push((upload_u(&ctx, rec, &mask)?, zeros(&ctx, rec, n)?, zeros(&ctx, rec, n)?, zeros(&ctx, rec, n)?));
            }
        }
        if let Some(ti) = cfg.shell {
            let io = self.cur.unwrap();
            if self.ios[io].dev.as_ref().unwrap().time.get(ti).is_none() {
                bail!("no time monitor {ti} for the shell");
            }
        }
        let mut poles = vec![];
        if let (true, Some(d)) = (cfg.poles, &plan.disp) {
            let (plane, nz) = (plan.plane(), plan.nz());
            for c in &d.comps {
                let a = c.comp.axis();
                let asc: Vec<f32> = c
                    .idx
                    .iter()
                    .map(|&si| {
                        let si = si as usize;
                        let g = [si / plane - 1, (si % plane) / nz, si % nz];
                        (lightsim_core::autodiff::design::update_volume(plan, c.comp, g) / plan.cb[a][si] as f64) as f32
                    })
                    .collect();
                let n = c.idx.len();
                poles.push((upload_f(&ctx, rec, &asc)?, zeros(&ctx, rec, d.npole * n)?, zeros(&ctx, rec, d.npole * n)?, zeros(&ctx, rec, 3 * d.npole * n)?));
            }
        }
        self.rev = Some(Reverse {
            shell: cfg.shell,
            design: cfg.design,
            design_h: cfg.design_h,
            snap_h: sized(rec, &cells_h)?,
            q1: sized(rec, &cells_h)?,
            compq: sized(rec, &cells_h)?,
            poles,
            sources,
            snap: sized(rec, &cells)?,
            p1: sized(rec, &cells)?,
            comp: sized(rec, &cells)?,
            p2: sized(rec, &|a| if lossy { cells(a) } else { 1 })?,
            nl,
        });
        Ok(())
    }

    fn reverse_step(&mut self, n: usize) -> Result<()> {
        if self.rev.is_none() {
            bail!("reverse_begin has not been called");
        }
        // ---- forward fields: E(n+1), H(n+1/2) -> E(n) ----
        self.restore_shell(false, Some(n))?;
        self.uninject(false, n)?;
        {
            let r = self.rev.as_ref().unwrap();
            for a in 0..3 {
                let bx = r.design[a];
                if bx.is_empty() {
                    continue;
                }
                let p = box_params(bx, &self.be.plan, 0);
                let bufs = [self.be.set.e[a].buf, r.snap[a].buf];
                self.be.rec.dispatch(&self.be.k.gather, &bufs, words(&p), groups_1d(bx.cells()))?;
            }
        }
        // chi2 / chi3 cells: keep E(n+1)
        self.be.nl_save()?;
        self.disp_reverse(false)?;
        {
            // the linear E update with -cb/ca, 1/ca, outside the PML
            self.ghost_h_current()?;
            let mut rc = self.revc.take().unwrap();
            let be = &mut self.be;
            let pml = std::mem::take(&mut be.pml);
            let disp = be.disp.take();
            Self::swap_reverse_e(be, &mut rc);
            let res = be.update_e_core();
            Self::swap_reverse_e(be, &mut rc);
            be.pml = pml;
            be.disp = disp;
            self.revc = Some(rc);
            res?;
        }
        {
            let r = self.rev.as_ref().unwrap();
            let be = &mut self.be;
            for (c, (mask, fe, fl, _)) in be.nl.iter().zip(&r.nl) {
                let a = c.comp.axis();
                let ca = be.ca.as_ref().map(|v| v[a].buf).unwrap_or(be.dummy.buf);
                let p = PAdList { n: c.n as u32, npole: 0, has_ca: be.ca.is_some() as u32 };
                let bufs = [be.set.e[a].buf, c.idx.buf, c.prev.buf, c.c2.buf, c.c3.buf, ca, mask.buf, fe.buf, fl.buf];
                be.rec.dispatch(&self.k.nl_post, &bufs, words(&p), groups_1d(c.n))?;
            }
        }
        self.disp_reverse(true)?;
        // ---- cotangent of E(n+1), coefficient sums ----
        self.add_sources(true, n)?;
        {
            let r = self.rev.as_ref().unwrap();
            let adj = self.adj.as_ref().unwrap();
            let be = &mut self.be;
            for a in 0..3 {
                let bx = r.design[a];
                if bx.is_empty() {
                    continue;
                }
                let ca = be.ca.as_ref().map(|v| v[a].buf).unwrap_or(be.dummy.buf);
                let p = acc_params(bx, &be.plan, be.ca.is_some());
                let bufs = [r.p1[a].buf, r.comp[a].buf, r.p2[a].buf, adj.set.e[a].buf, be.set.e[a].buf, r.snap[a].buf, ca];
                be.rec.dispatch(&self.k.accumulate, &bufs, words(&p), groups_1d(bx.cells()))?;
            }
        }
        // pole-coefficient gradients (the adjoint E is the cotangent of E(n+1))
        {
            let r = self.rev.as_ref().unwrap();
            let adj = self.adj.as_ref().unwrap();
            let be = &mut self.be;
            if let Some((npole, coefs, comps)) = &be.disp {
                for (ci, (c, (asc, gp, gpp, acc))) in comps.iter().zip(&r.poles).enumerate() {
                    let a = c.comp.axis();
                    let st = &be.set.disp[ci];
                    let p = PList { n: c.n as u32, npole: *npole as u32 };
                    let bufs = [adj.set.e[a].buf, be.set.e[a].buf, c.idx.buf, c.matid.buf, coefs.buf, c.scale.buf, asc.buf, st[0].buf, st[1].buf, gp.buf, gpp.buf, acc.buf];
                    be.rec.dispatch(&self.k.pole_grad, &bufs, words(&p), groups_1d(c.n))?;
                }
            }
        }
        // ---- H(n+1/2) -> H(n-1/2) ----
        self.restore_shell(true, n.checked_sub(1))?;
        self.uninject(true, n)?;
        {
            // permeability designs: keep H'(n+1/2)
            let r = self.rev.as_ref().unwrap();
            for a in 0..3 {
                let bx = r.design_h[a];
                if bx.is_empty() {
                    continue;
                }
                let p = box_params(bx, &self.be.plan, 0);
                let bufs = [self.be.set.h[a].buf, r.snap_h[a].buf];
                self.be.rec.dispatch(&self.be.k.gather, &bufs, words(&p), groups_1d(bx.cells()))?;
            }
        }
        {
            let mut rc = self.revc.take().unwrap();
            let be = &mut self.be;
            let pml = std::mem::take(&mut be.pml);
            Self::swap_reverse_h(be, &mut rc);
            let res = be.fill_ghost_e().and_then(|_| be.update_h_core());
            Self::swap_reverse_h(be, &mut rc);
            be.pml = pml;
            self.revc = Some(rc);
            res?;
        }
        // ---- adjoint: the forward step on the scaled adjoint fields ----
        self.add_sources(false, n)?;
        let mut adj = self.adj.take().unwrap();
        // chi2 / chi3 cells: the cotangent of E_lin drives the linear step,
        // E(n) receives dE'/dE times the cotangent directly (added after it)
        {
            let r = self.rev.as_ref().unwrap();
            let be = &mut self.be;
            for (c, (_, fe, fl, save)) in be.nl.iter().zip(&r.nl) {
                let p = PList { n: c.n as u32, npole: 0 };
                let bufs = [adj.set.e[c.comp.axis()].buf, c.idx.buf, fe.buf, fl.buf, save.buf];
                be.rec.dispatch(&self.k.nl_adj_pre, &bufs, words(&p), groups_1d(c.n))?;
            }
        }
        let nl = std::mem::take(&mut self.be.nl);
        let res = self.adjoint_step(&mut adj);
        self.be.nl = nl;
        let res = res.and_then(|_| {
            let r = self.rev.as_ref().unwrap();
            let be = &mut self.be;
            for (c, (_, _, _, save)) in be.nl.iter().zip(&r.nl) {
                let p = PList { n: c.n as u32, npole: 0 };
                let bufs = [adj.set.e[c.comp.axis()].buf, c.idx.buf, save.buf];
                be.rec.dispatch(&self.k.nl_adj_post, &bufs, words(&p), groups_1d(c.n))?;
            }
            // dL/d ch: q1 += b^ (H'(n+1/2) - H(n-1/2)), with b^ the adjoint
            // of H'(n+1/2) (the design cells have no magnetic loss)
            for a in 0..3 {
                let bx = r.design_h[a];
                if bx.is_empty() {
                    continue;
                }
                let p = acc_params(bx, &be.plan, false);
                let bufs = [r.q1[a].buf, r.compq[a].buf, self.wdummy.buf, adj.set.h[a].buf, be.set.h[a].buf, r.snap_h[a].buf, be.dummy.buf];
                be.rec.dispatch(&self.k.accumulate, &bufs, words(&p), groups_1d(bx.cells()))?;
            }
            Ok(())
        });
        self.adj = Some(adj);
        res
    }

    fn reverse_end(&mut self) -> Result<ReverseOut> {
        let Some(r) = self.rev.take() else { bail!("reverse_begin has not been called") };
        let lossy = self.be.ca.is_some();
        let rec = &mut self.be.rec;
        let get = |rec: &mut Recorder, b: &Buf, n: usize| -> Result<Vec<f64>> { Ok(download(rec, b, n)?.into_iter().map(|x| x as f64).collect()) };
        let mut out = ReverseOut::default();
        for a in 0..3 {
            let n = r.design[a].cells();
            out.p1[a] = get(rec, &r.p1[a], n)?;
            if lossy {
                out.p2[a] = get(rec, &r.p2[a], n)?;
            }
            out.q1[a] = get(rec, &r.q1[a], r.design_h[a].cells())?;
        }
        for (_, _, _, acc) in &r.poles {
            out.poles.push(get(rec, acc, (acc.bytes / 4) as usize)?);
        }
        if let Some(d) = &self.be.plan.disp {
            // (the device buffers are padded: keep the plan's entries)
            for (v, c) in out.poles.iter_mut().zip(&d.comps) {
                v.truncate(3 * d.npole * c.idx.len());
            }
        }
        Ok(out)
    }

    fn reverse_field(&mut self, c: Component, adjoint: bool) -> Result<Vec<f32>> {
        let set = match (&self.adj, adjoint && self.rev.is_some()) {
            (Some(a), true) => &a.set,
            _ => &self.be.set,
        };
        let b = if c.is_e() { &set.e[c.axis()] } else { &set.h[c.axis()] };
        download(&mut self.be.rec, b, self.be.plan.storage_len())
    }
}

/// Engine factory for device strings `"cpu"`, `"vulkan:N"` and `"metal:N"`.
pub fn factory(device: &str, plan: Plan) -> Result<Box<dyn Engine>> {
    if device == "cpu" {
        return lightsim_core::autodiff::engine::cpu_factory(device, plan);
    }
    let (api, rest) = if let Some(r) = device.strip_prefix("vulkan") {
        (Api::Vulkan, r)
    } else if let Some(r) = device.strip_prefix("metal") {
        (Api::Metal, r)
    } else {
        bail!("unknown device '{device}' (use \"cpu\", \"vulkan:N\" or \"metal:N\")");
    };
    let rest = rest.trim_start_matches(':');
    let index: usize = if rest.is_empty() {
        0
    } else {
        rest.parse().map_err(|_| anyhow!("gradient engines take one GPU per device entry (\"{}:N\"), got '{device}'; to split each run over several GPUs use lightsim.invdes with engine=\"python\"", api.name()))?
    };
    let n = crate::device_count(api);
    if index >= n {
        bail!("{}:{index} was requested, but this machine has {n} {} device(s)", api.name(), api.name());
    }
    Ok(Box::new(WgpuEngine::new(plan, api, index)?))
}
