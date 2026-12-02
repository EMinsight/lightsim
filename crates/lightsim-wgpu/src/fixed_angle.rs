//! The fixed-angle (broadband oblique incidence) engine on one GPU.
//!
//! The curl updates, CPML and sources run in the split kernels of a
//! [`WgpuBackend`]; the coupling of the transformed fields, the line solves
//! along the tilt axis and the trapezoidal pole currents run in the `fa_*`
//! kernels of `kernels/spirv`. The structure is that of the CUDA backend's
//! `fixed_angle.rs`; the method, the tables and the CPU reference are in
//! `lightsim_core::engine::fixed_angle`.

use crate::backend::{MAX_UNROLL, WgpuBackend, groups_1d, words};
use crate::gpu::{Api, Buf, Buffer, Pipe};
use crate::media::{up_f, up_idx, up_u, zbuf};
use crate::params::*;
use anyhow::{Result, bail};
use lightsim_core::Component;
use lightsim_core::engine::fixed_angle::{Edge, FaSlab, Tables, compile_slab, prepare, run_slabs};
use lightsim_core::engine::Backend;
use lightsim_core::plan::{CompileOptions, decompose_x};
use lightsim_core::run::{RunOptions, run_backend};
use lightsim_core::{Results, Simulation};
use std::sync::Arc;

struct FaKernels {
    pass_f: Arc<Pipe>,
    pml_f: Arc<Pipe>,
    corr: Arc<Pipe>,
    pole_j: Arc<Pipe>,
    line_h: Arc<Pipe>,
    line_e: Arc<Pipe>,
    pass_k: Arc<Pipe>,
    pml_k: Arc<Pipe>,
    poles_pre: Arc<Pipe>,
    poles_post: Arc<Pipe>,
}

struct LinesDev {
    lo: Buf,
    cp: Buf,
    idn: Buf,
    zs: Buf,
    r: Buf,
}

struct PoleDev {
    axis: usize,
    n: usize,
    idx: Buf,
    matid: Buf,
    w: Buf,
    jw: Buf,
    ys: Buf,
}

struct CorrDev {
    n: usize,
    idx: Buf,
    fac: Buf,
    amps: Vec<f32>,
}

struct PmlFa {
    start: [usize; 3],
    size: [usize; 3],
    e_b: Buf,
    e_a: Buf,
    e_k: Buf,
    h_b: Buf,
    h_a: Buf,
    h_k: Buf,
    psi_e: Buf,
    psi_h: Buf,
}

/// One GPU running a fixed-angle simulation.
pub struct FixedAngleWgpu {
    inner: WgpuBackend,
    tb: Tables,
    k: FaKernels,
    hu_old: Buf,
    hq_old: [Buf; 3],
    e_old: [Buf; 3],
    fbuf: Buf,
    kbuf: Buf,
    lines: Vec<LinesDev>,
    poles: Vec<PoleDev>,
    pole_tab: Buf,
    gsum: Buf,
    corr_f: Vec<CorrDev>,
    corr_k: Vec<CorrDev>,
    pml: Vec<PmlFa>,
}

fn edge(e: Edge) -> (u32, f32) {
    match e {
        Edge::Mirror(f) => (1, f),
        _ => (0, 0.0),
    }
}

impl FixedAngleWgpu {
    pub fn new(sim: &Simulation, api: Api, device: usize) -> Result<FixedAngleWgpu> {
        Self::new_slab(sim, &CompileOptions::default(), api, device)
    }

    /// One x-slab of a run split over several devices (see [`run`]).
    pub fn new_slab(sim: &Simulation, opts: &CompileOptions, api: Api, device: usize) -> Result<FixedAngleWgpu> {
        let (mut plan, st) = compile_slab(sim, opts)?;
        let tb = Tables::build(&mut plan, &st)?;
        if tb.npole > MAX_UNROLL {
            bail!("the {} backend runs at most {MAX_UNROLL} poles per medium; this fixed-angle run has {} (use --device cpu or cuda)", api.name(), tb.npole);
        }
        let pml_host = plan.pml.clone();
        let len = plan.storage_len();
        // (the stages drive the H and E updates separately: split kernels)
        let mut inner = WgpuBackend::new_with(plan, api, device, false)?;
        let ctx = inner.ctx.clone();
        let w = |n: usize| (n / 4) as u32;
        use std::mem::size_of as sz;
        let k = FaKernels {
            pass_f: ctx.pipe("fa_pass_f", 7, w(sz::<PFaPass>()))?,
            pml_f: ctx.pipe("fa_pml_f", 8, w(sz::<PFaPml>()))?,
            corr: ctx.pipe("fa_corr", 3, w(sz::<PFaCorr>()))?,
            pole_j: ctx.pipe("fa_pole_j", 7, w(sz::<PFaPole>()))?,
            line_h: ctx.pipe("fa_line_h", 12, w(sz::<PFaLine>()))?,
            line_e: ctx.pipe("fa_line_e", 11, w(sz::<PFaLine>()))?,
            pass_k: ctx.pipe("fa_pass_k", 4, w(sz::<PFaPass>()))?,
            pml_k: ctx.pipe("fa_pml_k", 8, w(sz::<PFaPml>()))?,
            poles_pre: ctx.pipe("fa_poles_pre", 8, w(sz::<PFaPole>()))?,
            poles_post: ctx.pipe("fa_poles_post", 6, w(sz::<PFaPole>()))?,
        };
        let rec = &mut inner.rec;
        let mut lines = Vec::new();
        for lf in tb.lines.iter() {
            lines.push(LinesDev { lo: up_f(&ctx, rec, &lf.lo)?, cp: up_f(&ctx, rec, &lf.cp)?, idn: up_f(&ctx, rec, &lf.inv_den)?, zs: up_f(&ctx, rec, &lf.zs)?, r: up_f(&ctx, rec, &lf.r)? });
        }
        let mut poles = Vec::new();
        for p in &tb.poles {
            poles.push(PoleDev {
                axis: p.comp.axis(),
                n: p.idx.len(),
                idx: up_idx(&ctx, rec, &p.idx, "fixed-angle pole cells")?,
                matid: up_u(&ctx, rec, &p.matid)?,
                w: up_f(&ctx, rec, &p.w)?,
                jw: up_f(&ctx, rec, &p.jw)?,
                ys: zbuf(&ctx, p.idx.len() * 2 * tb.npole.max(1))?,
            });
        }
        let pole_tab = up_f(&ctx, rec, &tb.pole_tab)?;
        let gsum = up_f(&ctx, rec, &tb.gsum)?;
        let mut corr = |c: &Vec<lightsim_core::engine::fixed_angle::Corr>| -> Result<Vec<CorrDev>> {
            c.iter()
                .filter(|c| !c.idx.is_empty())
                .map(|c| Ok(CorrDev { n: c.idx.len(), idx: up_idx(&ctx, rec, &c.idx, "source corrections")?, fac: up_f(&ctx, rec, &c.fac)?, amps: c.amps.clone() }))
                .collect()
        };
        let corr_f = corr(&tb.corr_f)?;
        let corr_k = corr(&tb.corr_k)?;
        let mut pml = Vec::new();
        for p in &pml_host {
            pml.push(PmlFa {
                start: p.start,
                size: p.size,
                e_b: up_f(&ctx, rec, &p.e_b)?,
                e_a: up_f(&ctx, rec, &p.e_a)?,
                e_k: up_f(&ctx, rec, &p.e_kinv)?,
                h_b: up_f(&ctx, rec, &p.h_b)?,
                h_a: up_f(&ctx, rec, &p.h_a)?,
                h_k: up_f(&ctx, rec, &p.h_kinv)?,
                psi_e: zbuf(&ctx, p.cells())?,
                psi_h: zbuf(&ctx, p.cells())?,
            });
        }
        inner.rec.wait()?;
        Ok(FixedAngleWgpu {
            hu_old: zbuf(&ctx, len)?,
            hq_old: [zbuf(&ctx, len)?, zbuf(&ctx, len)?, zbuf(&ctx, len)?],
            e_old: [zbuf(&ctx, len)?, zbuf(&ctx, len)?, zbuf(&ctx, len)?],
            fbuf: zbuf(&ctx, len)?,
            kbuf: zbuf(&ctx, len)?,
            inner,
            tb,
            k,
            lines,
            poles,
            pole_tab,
            gsum,
            corr_f,
            corr_k,
            pml,
        })
    }

    fn copy(&mut self, dst: Buffer, src: Buffer) -> Result<()> {
        let n = self.inner.plan.storage_len();
        self.inner.rec.copy(src, 0, dst, 0, (n * 4) as u64)
    }

    fn fptr(&self, c: Component) -> Buffer {
        if c.is_e() { self.inner.set.e[c.axis()].buf } else { self.inner.set.h[c.axis()].buf }
    }

    fn ca(&self, a: usize) -> (Buffer, u32) {
        match &self.inner.ca {
            Some(c) => (c[a].buf, 1),
            None => (self.inner.dummy.buf, 0),
        }
    }

    fn ch(&self, a: usize) -> (Buffer, u32) {
        match &self.inner.ch {
            Some(c) => (c[a].buf, 1),
            None => (self.inner.dummy.buf, 0),
        }
    }

    fn line_params(&self, has_ca: u32, has_ch: u32) -> PFaLine {
        let g = self.tb.geo;
        let u = self.tb.st.u;
        let (a1, a2, nl) = g.lines(u);
        PFaLine {
            has_ca,
            has_ch,
            chs: self.inner.plan.ch_scalar,
            sv: self.tb.s,
            tv: self.tb.t,
            n: g.n[u] as u32,
            su: g.stride[u] as u32,
            nlines: nl as u32,
            st1: g.stride[a1] as u32,
            st2: g.stride[a2] as u32,
            n2: g.n[a2] as u32,
            off: g.off as u32,
        }
    }

    /// The Q_q update of pair 0 (q = w) or 1 (q = v), after the injections.
    fn solve_h(&mut self, pair: usize, step: usize) -> Result<()> {
        let (u, v, w) = (self.tb.st.u, self.tb.st.v, self.tb.st.w);
        let (p, q, sigma, ci) = if pair == 0 { (v, w, self.tb.hand, 3) } else { (w, v, -self.tb.hand, 2) };
        let g = self.tb.geo;
        let ncell = g.cells();
        let fb = self.fbuf.buf;
        let hu = self.fptr(Component::h(u));
        let ho = self.hu_old.buf;
        let ep = self.fptr(Component::e(p));
        let (ca, has_ca) = self.ca(p);
        let (em, ef) = edge(self.tb.h_lo);
        let pp = PFaPass {
            ncell: ncell as u32,
            ny: g.n[1] as u32,
            nz: g.n[2] as u32,
            axis: q as u32,
            na: g.n[q] as u32,
            sa: g.stride[q] as u32,
            periodic: self.inner.plan.periodic[q] as u32,
            edge_mode: em,
            edge_f: ef,
            sigma,
            has_ca,
        };
        let bufs = [fb, hu, ho, ep, self.inner.cb[p].buf, ca, self.inner.inv_d[q].buf];
        self.inner.rec.dispatch(&self.k.pass_f, &bufs, words(&pp), groups_1d(ncell))?;
        if q == w {
            for pm in &self.pml {
                let n = pm.size[0] * pm.size[1] * pm.size[2];
                let pa = PFaPml {
                    x0: pm.start[0] as u32,
                    y0: pm.start[1] as u32,
                    z0: pm.start[2] as u32,
                    lx: pm.size[0] as u32,
                    ly: pm.size[1] as u32,
                    lz: pm.size[2] as u32,
                    w: w as u32,
                    ny: g.n[1] as u32,
                    nz: g.n[2] as u32,
                    nw: g.n[w] as u32,
                    edge_mode: em,
                    edge_f: ef,
                };
                let bufs = [fb, hu, ho, pm.psi_e.buf, pm.e_b.buf, pm.e_a.buf, pm.e_k.buf, self.inner.inv_d[w].buf];
                self.inner.rec.dispatch(&self.k.pml_f, &bufs, words(&pa), groups_1d(n))?;
            }
            for c in &self.corr_f {
                let a = 0.5 * (c.amps[step] + if step > 0 { c.amps[step - 1] } else { 0.0 });
                let pc = PFaCorr { n: c.n as u32, a };
                self.inner.rec.dispatch(&self.k.corr, &[fb, c.idx.buf, c.fac.buf], words(&pc), groups_1d(c.n))?;
            }
        }
        for pd in self.poles.iter().filter(|pd| pd.axis == p) {
            let pp = PFaPole { n: pd.n as u32, npole: self.tb.npole as u32, sigma, is_u: 0 };
            let bufs = [fb, ep, pd.idx.buf, pd.matid.buf, pd.jw.buf, pd.ys.buf, self.pole_tab.buf];
            self.inner.rec.dispatch(&self.k.pole_j, &bufs, words(&pp), groups_1d(pd.n))?;
        }
        let (ch, has_ch) = self.ch(q);
        let pl = self.line_params(has_ca, has_ch);
        let lf = &self.lines[ci];
        let bufs = [
            self.fptr(Component::h(q)),
            self.hq_old[q].buf,
            fb,
            self.inner.cb[p].buf,
            ca,
            ch,
            self.inner.inv_d[u].buf,
            lf.lo.buf,
            lf.cp.buf,
            lf.idn.buf,
            lf.zs.buf,
            lf.r.buf,
        ];
        self.inner.rec.dispatch(&self.k.line_h, &bufs, words(&pl), groups_1d(pl.nlines as usize))
    }

    /// The P_p update of pair 0 (p = v) or 1 (p = w).
    fn solve_e(&mut self, pair: usize, step: usize) -> Result<()> {
        let (u, v, w) = (self.tb.st.u, self.tb.st.v, self.tb.st.w);
        let (p, q, ci) = if pair == 0 { (v, w, 0) } else { (w, v, 1) };
        let g = self.tb.geo;
        let ncell = g.cells();
        let kb = self.kbuf.buf;
        let eu = self.fptr(Component::e(u));
        let eo = self.e_old[u].buf;
        let (em, ef) = edge(self.tb.e_hi);
        let pp = PFaPass {
            ncell: ncell as u32,
            ny: g.n[1] as u32,
            nz: g.n[2] as u32,
            axis: p as u32,
            na: g.n[p] as u32,
            sa: g.stride[p] as u32,
            periodic: self.inner.plan.periodic[p] as u32,
            edge_mode: em,
            edge_f: ef,
            sigma: 0.0,
            has_ca: 0,
        };
        self.inner.rec.dispatch(&self.k.pass_k, &[kb, eu, eo, self.inner.inv_p[p].buf], words(&pp), groups_1d(ncell))?;
        if p == w {
            for pm in &self.pml {
                let n = pm.size[0] * pm.size[1] * pm.size[2];
                let pa = PFaPml {
                    x0: pm.start[0] as u32,
                    y0: pm.start[1] as u32,
                    z0: pm.start[2] as u32,
                    lx: pm.size[0] as u32,
                    ly: pm.size[1] as u32,
                    lz: pm.size[2] as u32,
                    w: w as u32,
                    ny: g.n[1] as u32,
                    nz: g.n[2] as u32,
                    nw: g.n[w] as u32,
                    edge_mode: em,
                    edge_f: ef,
                };
                let bufs = [kb, eu, eo, pm.psi_h.buf, pm.h_b.buf, pm.h_a.buf, pm.h_k.buf, self.inner.inv_p[w].buf];
                self.inner.rec.dispatch(&self.k.pml_k, &bufs, words(&pa), groups_1d(n))?;
            }
            for c in &self.corr_k {
                let last = c.amps.len() - 1;
                let a = c.amps[step] + c.amps[(step + 1).min(last)];
                let pc = PFaCorr { n: c.n as u32, a };
                self.inner.rec.dispatch(&self.k.corr, &[kb, c.idx.buf, c.fac.buf], words(&pc), groups_1d(c.n))?;
            }
        }
        let (ch, has_ch) = self.ch(q);
        let pl = self.line_params(0, has_ch);
        let lf = &self.lines[ci];
        let bufs = [
            self.fptr(Component::e(p)),
            self.e_old[p].buf,
            kb,
            self.inner.cb[p].buf,
            ch,
            self.inner.inv_p[u].buf,
            lf.lo.buf,
            lf.cp.buf,
            lf.idn.buf,
            lf.zs.buf,
            lf.r.buf,
        ];
        self.inner.rec.dispatch(&self.k.line_e, &bufs, words(&pl), groups_1d(pl.nlines as usize))
    }

    fn poles_pre(&mut self) -> Result<()> {
        let u = self.tb.st.u;
        for pd in &self.poles {
            let pp = PFaPole { n: pd.n as u32, npole: self.tb.npole as u32, sigma: 0.0, is_u: (pd.axis == u) as u32 };
            let bufs = [self.inner.set.e[pd.axis].buf, self.e_old[pd.axis].buf, pd.idx.buf, pd.matid.buf, pd.w.buf, pd.ys.buf, self.pole_tab.buf, self.gsum.buf];
            self.inner.rec.dispatch(&self.k.poles_pre, &bufs, words(&pp), groups_1d(pd.n))?;
        }
        Ok(())
    }

    fn poles_post(&mut self) -> Result<()> {
        for pd in &self.poles {
            let pp = PFaPole { n: pd.n as u32, npole: self.tb.npole as u32, sigma: 0.0, is_u: 0 };
            let bufs = [self.inner.set.e[pd.axis].buf, self.e_old[pd.axis].buf, pd.idx.buf, pd.matid.buf, pd.ys.buf, self.pole_tab.buf];
            self.inner.rec.dispatch(&self.k.poles_post, &bufs, words(&pp), groups_1d(pd.n))?;
        }
        Ok(())
    }
}

impl FaSlab for FixedAngleWgpu {
    fn tilt(&self) -> usize {
        self.tb.st.u
    }
    fn h_explicit(&mut self, step: usize) -> Result<()> {
        let (u, v, w) = (self.tb.st.u, self.tb.st.v, self.tb.st.w);
        let (a, b, c) = (self.hu_old.buf, self.hq_old[v].buf, self.hq_old[w].buf);
        self.copy(a, self.fptr(Component::h(u)))?;
        self.copy(b, self.fptr(Component::h(v)))?;
        self.copy(c, self.fptr(Component::h(w)))?;
        self.inner.update_h()?;
        self.inner.inject_h(step)
    }
    fn h_coupled(&mut self, step: usize) -> Result<()> {
        if self.tb.s != 0.0 || !self.tb.poles.is_empty() {
            for pair in 0..2 {
                self.solve_h(pair, step)?;
            }
        }
        Ok(())
    }
    fn e_explicit(&mut self, step: usize) -> Result<()> {
        for a in 0..3 {
            let d = self.e_old[a].buf;
            self.copy(d, self.fptr(Component::e(a)))?;
        }
        self.inner.update_e()?;
        self.inner.inject_e(step)?;
        self.poles_pre()
    }
    fn e_coupled(&mut self, step: usize) -> Result<()> {
        for pair in 0..2 {
            self.solve_e(pair, step)?;
        }
        self.poles_post()
    }
}

lightsim_core::fixed_angle_backend!(FixedAngleWgpu);

/// The single-device backend of a fixed-angle simulation (the generic time
/// loop runs it); given several devices it uses the first.
pub fn backend(sim: &Simulation, api: Api, devs: &[usize]) -> Result<Box<dyn Backend>> {
    let Some(&d) = devs.first() else { bail!("no device given") };
    if devs.len() > 1 {
        eprintln!("lightsim: this fixed-angle run uses one device; running on {}:{d} of the {} requested", api.name(), devs.len());
    }
    Ok(Box::new(FixedAngleWgpu::new(sim, api, d)?))
}

/// Run a fixed-angle simulation on devices `devs` of `api`: split into
/// x-slabs when x is the propagation axis, otherwise on the first device.
pub fn run(sim: &Simulation, api: Api, devs: &[usize], opts: &RunOptions) -> Result<Results> {
    let (c, st) = prepare(sim)?;
    let nx = c.build_grid()?.n()[0];
    if devs.len() <= 1 || st.w != 0 || nx < 2 * devs.len() {
        let one = if devs.is_empty() { &[0usize][..] } else { &devs[..1] };
        return run_backend(backend(sim, api, one)?, opts);
    }
    let parts = decompose_x(nx, &vec![1.0; devs.len()]);
    let mut slabs: Vec<Box<dyn FaSlab>> = Vec::new();
    for (r, (&d, &(x0, nxl))) in devs.iter().zip(parts.iter()).enumerate() {
        let o = CompileOptions { slab: Some((x0, nxl)), nslabs: devs.len(), slab_index: r, ..Default::default() };
        slabs.push(Box::new(FixedAngleWgpu::new_slab(sim, &o, api, d)?));
    }
    run_slabs(&mut slabs, opts)
}
