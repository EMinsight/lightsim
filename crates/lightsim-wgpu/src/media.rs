//! The per-medium state and dispatches of [`WgpuBackend`] beyond the plain
//! update: off-diagonal tensors with oriented and gyrotropic poles, complex
//! (Hermitian) tensors, zero-thickness sheets, Raman media, conformal metal
//! with its surface impedance, held faces, and material plug-ins (run on the
//! host, as on the CUDA backend). Each mirrors the CPU engine's routine of
//! the same name.

use crate::backend::{WgpuBackend, groups_1d, words};
use crate::gpu::{Buf, Buffer, Ctx, Module, Pipe, Recorder};
use crate::params::*;
use anyhow::{Result, anyhow};
use lightsim_core::Component;
use lightsim_core::engine::Side;
use lightsim_core::plan::Plan;
use std::sync::Arc;

pub(crate) fn up_f(ctx: &Arc<Ctx>, rec: &mut Recorder, v: &[f32]) -> Result<Buf> {
    let b = Buf::device(ctx, (v.len().max(1) * 4) as u64)?;
    rec.upload(&b, 0, v)?;
    Ok(b)
}

pub(crate) fn up_u(ctx: &Arc<Ctx>, rec: &mut Recorder, v: &[u32]) -> Result<Buf> {
    let b = Buf::device(ctx, (v.len().max(1) * 4) as u64)?;
    rec.upload(&b, 0, v)?;
    Ok(b)
}

pub(crate) fn up_idx(ctx: &Arc<Ctx>, rec: &mut Recorder, v: &[u64], what: &str) -> Result<Buf> {
    let w: Vec<u32> = v.iter().map(|&x| u32::try_from(x).map_err(|_| anyhow!("{what}: index {x} beyond 32 bits"))).collect::<Result<_>>()?;
    up_u(ctx, rec, &w)
}

/// A zeroed buffer of `n` floats (wgpu zeroes new buffers).
pub(crate) fn zbuf(ctx: &Arc<Ctx>, n: usize) -> Result<Buf> {
    Buf::device(ctx, (n.max(1) * 4) as u64)
}

pub(crate) struct TensorComp {
    comp: Component,
    n: usize,
    idx: Buf,
    c1: Buf,
    c2: Buf,
    m1: Buf,
    m2: Buf,
    opm: Buf,
    oscale: Buf,
    ost: Buf,
    osp: Buf,
}

pub(crate) struct GyroComp {
    comp: Component,
    n: usize,
    idx: Buf,
    row: Buf,
    scale: Buf,
    p: Buf,
    pp: Buf,
}

/// Off-diagonal tensors: dD and E^n over the storage planes [p0, p1).
pub(crate) struct TensorDev {
    prev: [Buf; 3],
    en: [Buf; 3],
    comps: Vec<TensorComp>,
    optab: Buf,
    gyro: Vec<GyroComp>,
    gyro_tab: Buf,
}

impl TensorDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<TensorDev>> {
        let Some(t) = &plan.tensor else { return Ok(None) };
        let n = (t.p1 - t.p0) * plan.plane();
        let prev = [zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?];
        let en = [zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?];
        let comps = t
            .comps
            .iter()
            .map(|c| {
                let k = c.idx.len();
                Ok(TensorComp {
                    comp: c.comp,
                    n: k,
                    idx: up_idx(ctx, rec, &c.idx, "tensor cells")?,
                    c1: up_f(ctx, rec, &c.c1)?,
                    c2: up_f(ctx, rec, &c.c2)?,
                    m1: up_f(ctx, rec, &c.m1)?,
                    m2: up_f(ctx, rec, &c.m2)?,
                    opm: up_u(ctx, rec, &c.opm)?,
                    oscale: up_f(ctx, rec, &c.oscale)?,
                    ost: zbuf(ctx, k * t.op_np)?,
                    osp: zbuf(ctx, k * t.op_np)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let gyro = t
            .gyro
            .iter()
            .map(|c| {
                let k = c.idx.len();
                Ok(GyroComp {
                    comp: c.comp,
                    n: k,
                    idx: up_idx(ctx, rec, &c.idx, "gyrotropic cells")?,
                    row: up_u(ctx, rec, &c.row)?,
                    scale: up_f(ctx, rec, &c.scale)?,
                    p: zbuf(ctx, k * 3 * t.gyro_np)?,
                    pp: zbuf(ctx, k * 3 * t.gyro_np)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(TensorDev { prev, en, comps, optab: up_f(ctx, rec, &t.op_tab)?, gyro, gyro_tab: up_f(ctx, rec, &t.gyro_tab)? }))
    }
}

pub(crate) struct HermComp {
    comp: Component,
    n: usize,
    idx: Buf,
    k: [Buf; 4],
}

/// Complex tensors: the per-component lists (the E^n / dD buffers of each
/// part live in its field set).
pub(crate) struct HermDev {
    comps: Vec<HermComp>,
}

impl HermDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<HermDev>> {
        let Some(h) = &plan.herm else { return Ok(None) };
        let comps = h
            .comps
            .iter()
            .map(|c| {
                Ok(HermComp {
                    comp: c.comp,
                    n: c.idx.len(),
                    idx: up_idx(ctx, rec, &c.idx, "complex tensor cells")?,
                    k: [up_f(ctx, rec, &c.kr1)?, up_f(ctx, rec, &c.kr2)?, up_f(ctx, rec, &c.ki1)?, up_f(ctx, rec, &c.ki2)?],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(HermDev { comps }))
    }
}

/// Per field set: E^n and dD of x, y, z over the complex tensors' planes.
pub(crate) fn herm_state(ctx: &Arc<Ctx>, plan: &Plan) -> Result<Option<[Buf; 6]>> {
    let Some(h) = &plan.herm else { return Ok(None) };
    let n = (h.p1 - h.p0) * plan.plane();
    Ok(Some([zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?]))
}

pub(crate) struct SheetList {
    comp: Component,
    n: usize,
    idx: Buf,
    k: Buf,
    coff: u32,
    h: f32,
    chi0: f32,
}

pub(crate) struct SheetDev {
    np: usize,
    coefs: Buf,
    lists: Vec<SheetList>,
}

impl SheetDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<SheetDev>> {
        let Some(sp) = &plan.sheet else { return Ok(None) };
        let lists = sp
            .lists
            .iter()
            .map(|l| {
                let r = l.row as usize;
                Ok(SheetList {
                    comp: l.comp,
                    n: l.idx.len(),
                    idx: up_idx(ctx, rec, &l.idx, "sheet cells")?,
                    k: up_f(ctx, rec, &l.k)?,
                    coff: (r * sp.np * 3) as u32,
                    h: sp.cond[r * lightsim_core::sheet::SHEET_COND],
                    chi0: sp.cond[r * lightsim_core::sheet::SHEET_COND + 1],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SheetDev { np: sp.np, coefs: up_f(ctx, rec, &sp.coefs)?, lists }))
    }
}

/// Per field set: (P, P_prev, E^n, dP) of every sheet list.
pub(crate) fn sheet_state(ctx: &Arc<Ctx>, plan: &Plan) -> Result<Vec<[Buf; 4]>> {
    let Some(sp) = &plan.sheet else { return Ok(vec![]) };
    sp.lists.iter().map(|l| {
        let n = l.idx.len();
        Ok([zbuf(ctx, n * sp.np)?, zbuf(ctx, n * sp.np)?, zbuf(ctx, n)?, zbuf(ctx, n)?])
    }).collect()
}

pub(crate) struct RamanComp {
    comp: Component,
    n: usize,
    idx: Buf,
    matid: Buf,
    c: [Buf; 3],
    /// E^n, Q^{n+1}, Q^n
    st: [Buf; 3],
}

pub(crate) struct RamanDev {
    coefs: Buf,
    comps: Vec<RamanComp>,
}

impl RamanDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<RamanDev>> {
        let Some(rp) = plan.nonlin.as_ref().and_then(|n| n.raman.as_ref()) else { return Ok(None) };
        let comps = rp
            .comps
            .iter()
            .map(|c| {
                let n = c.idx.len();
                Ok(RamanComp {
                    comp: c.comp,
                    n,
                    idx: up_idx(ctx, rec, &c.idx, "Raman cells")?,
                    matid: up_u(ctx, rec, &c.matid)?,
                    c: [up_f(ctx, rec, &c.c2)?, up_f(ctx, rec, &c.c3)?, up_f(ctx, rec, &c.cr)?],
                    st: [zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(RamanDev { coefs: up_f(ctx, rec, &rp.coefs)?, comps }))
    }
}

/// Faces of a conformal plan: per component (first face, count), the H
/// indices, and (conformal pass) the edge indices and weights.
pub(crate) struct ConfDev {
    nf: [usize; 3],
    h: Buf,
    e: Option<Buf>,
    w: Option<Buf>,
    /// surface impedance: slot, coefficients, state, poles
    z: Option<(Buf, Buf, Buf, usize)>,
}

impl ConfDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, cp: &lightsim_core::plan::ConformalPlan, pass: bool) -> Result<ConfDev> {
        let z = match (&cp.z, pass) {
            (Some(z), true) => {
                let rows = z.coef.len() / (2 * z.k + 2);
                Some((up_u(ctx, rec, &z.slot)?, up_f(ctx, rec, &z.coef)?, zbuf(ctx, rows * (z.k + 1))?, z.k))
            }
            _ => None,
        };
        Ok(ConfDev {
            nf: cp.nf,
            h: up_idx(ctx, rec, &cp.h, "conformal faces")?,
            e: if pass { Some(up_idx(ctx, rec, &cp.e, "conformal edges")?) } else { None },
            w: if pass { Some(up_f(ctx, rec, &cp.w)?) } else { None },
            z,
        })
    }
}

pub(crate) struct GainComp {
    comp: Component,
    n: usize,
    idx: Buf,
    row: Buf,
    scale: Buf,
    vol: Vec<f64>,
    /// four-level: E^n, P, P_prev, dP; two-electron: one `[7][cell]` buffer
    st: Vec<Buf>,
    /// populations `[level][cell]` (f64)
    pop: Buf,
}

/// Gain media (four-level or two-electron): populations in double precision
/// (the second kernel module).
pub(crate) struct GainDev {
    two: bool,
    tab: Buf,
    pre: Arc<Pipe>,
    post: Arc<Pipe>,
    comps: Vec<GainComp>,
}

impl GainDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<GainDev>> {
        let w = (std::mem::size_of::<PList>() / 4) as u32;
        let up_d = |rec: &mut Recorder, v: &[f64]| -> Result<Buf> {
            let b = Buf::device(ctx, (v.len().max(1) * 8) as u64)?;
            rec.upload(&b, 0, v)?;
            Ok(b)
        };
        let pops = |init: &[f64], rows: &[u32], n: usize| -> Vec<f64> {
            let mut pop = vec![0f64; 4 * n];
            for (t, &r) in rows.iter().enumerate() {
                for l in 0..4 {
                    pop[l * n + t] = init[4 * r as usize + l];
                }
            }
            pop
        };
        if let Some(g) = plan.nonlin.as_ref().and_then(|n| n.gain.as_ref()) {
            let pre = ctx.pipe_in(Module::F64, "gain_pre", 9, w)?;
            let post = ctx.pipe_in(Module::F64, "gain_post", 8, w)?;
            let comps = g
                .comps
                .iter()
                .map(|c| {
                    let n = c.idx.len();
                    Ok(GainComp {
                        comp: c.comp,
                        n,
                        idx: up_idx(ctx, rec, &c.idx, "gain cells")?,
                        row: up_u(ctx, rec, &c.row)?,
                        scale: up_f(ctx, rec, &c.scale)?,
                        vol: c.vol.clone(),
                        st: vec![zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?, zbuf(ctx, n)?],
                        pop: up_d(rec, &pops(&g.init, &c.row, n))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some(GainDev { two: false, tab: up_d(rec, &g.tab)?, pre, post, comps }));
        }
        if let Some(g) = plan.gain2.as_ref() {
            let pre = ctx.pipe_in(Module::F64, "gain2_pre", 6, w)?;
            let post = ctx.pipe_in(Module::F64, "gain2_post", 7, w)?;
            let comps = g
                .comps
                .iter()
                .map(|c| {
                    let n = c.idx.len();
                    Ok(GainComp {
                        comp: c.comp,
                        n,
                        idx: up_idx(ctx, rec, &c.idx, "gain cells")?,
                        row: up_u(ctx, rec, &c.row)?,
                        scale: up_f(ctx, rec, &c.scale)?,
                        vol: c.vol.clone(),
                        st: vec![zbuf(ctx, 7 * n)?],
                        pop: up_d(rec, &pops(&g.init, &c.row, n))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some(GainDev { two: true, tab: up_d(rec, &g.tab)?, pre, post, comps }));
        }
        Ok(None)
    }
}

pub(crate) struct PluginList {
    comp: Component,
    n: usize,
    idx: Buf,
    buf: Buf,
    run: lightsim_core::plugin::PluginRun,
    name: String,
    medium: String,
    inv_eps: Vec<f32>,
}

pub(crate) struct PluginDev {
    lists: Vec<PluginList>,
    step: usize,
}

impl PluginDev {
    pub(crate) fn new(ctx: &Arc<Ctx>, rec: &mut Recorder, plan: &Plan) -> Result<Option<PluginDev>> {
        let Some(pp) = &plan.plugin else { return Ok(None) };
        let mut lists = vec![];
        for l in &pp.lists {
            lists.push(PluginList {
                comp: l.comp,
                n: l.idx.len(),
                idx: up_idx(ctx, rec, &l.idx, "plug-in cells")?,
                buf: zbuf(ctx, l.idx.len())?,
                run: lightsim_core::plugin::PluginRun::new(l)?,
                name: l.plugin.name.clone(),
                medium: l.medium.clone(),
                inv_eps: l.inv_eps.clone(),
            });
        }
        Ok(Some(PluginDev { lists, step: 0 }))
    }
}

impl WgpuBackend {
    pub(crate) fn gain_pre(&mut self) -> Result<()> {
        let Some(gd) = &self.gain else { return Ok(()) };
        for c in &gd.comps {
            if self.idle_2d(c.comp) {
                continue;
            }
            let p = PList { n: c.n as u32, npole: 0 };
            let f = self.set.e[c.comp.axis()].buf;
            if gd.two {
                self.rec.dispatch(&gd.pre, &[f, c.idx.buf, c.row.buf, gd.tab.buf, c.pop.buf, c.st[0].buf], words(&p), groups_1d(c.n))?;
            } else {
                let bufs = [f, c.idx.buf, c.row.buf, gd.tab.buf, c.pop.buf, c.st[0].buf, c.st[1].buf, c.st[2].buf, c.st[3].buf];
                self.rec.dispatch(&gd.pre, &bufs, words(&p), groups_1d(c.n))?;
            }
        }
        Ok(())
    }

    pub(crate) fn gain_post(&mut self) -> Result<()> {
        let Some(gd) = &self.gain else { return Ok(()) };
        for c in &gd.comps {
            if self.idle_2d(c.comp) {
                continue;
            }
            let p = PList { n: c.n as u32, npole: 0 };
            let f = self.set.e[c.comp.axis()].buf;
            if gd.two {
                self.rec.dispatch(&gd.post, &[f, c.idx.buf, c.row.buf, gd.tab.buf, c.scale.buf, c.st[0].buf, c.pop.buf], words(&p), groups_1d(c.n))?;
            } else {
                let bufs = [f, c.idx.buf, c.row.buf, gd.tab.buf, c.scale.buf, c.st[0].buf, c.st[3].buf, c.pop.buf];
                self.rec.dispatch(&gd.post, &bufs, words(&p), groups_1d(c.n))?;
            }
        }
        Ok(())
    }

    /// Atoms in levels 0..3 summed over the gain cells (the CPU's order of sums).
    pub(crate) fn gain_totals(&mut self) -> Result<Option<[f64; 4]>> {
        let Some(n) = self.gain.as_ref().map(|g| g.comps.len()) else { return Ok(None) };
        let mut out = [0f64; 4];
        for i in 0..n {
            let c = &self.gain.as_ref().unwrap().comps[i];
            let k = c.n;
            let mut pop = vec![0f64; 4 * k];
            self.rec.download(&self.gain.as_ref().unwrap().comps[i].pop, 0, &mut pop)?;
            let c = &self.gain.as_ref().unwrap().comps[i];
            for (l, o) in out.iter_mut().enumerate() {
                *o += (0..k).map(|t| pop[l * k + t] * c.vol[t]).sum::<f64>();
            }
        }
        Ok(Some(out))
    }

    /// 2-D plans run on the 3-D kernels; a field set the 2-D update would
    /// leave alone (not driven) is skipped by the media, as on the CPU.
    pub(crate) fn idle_2d(&self, c: Component) -> bool {
        self.plan.twod.map(|t| !t.is_active(c)).unwrap_or(false)
    }

    pub(crate) fn tensor_save(&mut self) -> Result<()> {
        let (Some(td), Some(t)) = (&self.tensor, &self.plan.tensor) else { return Ok(()) };
        let plane = self.plan.plane();
        let (s0, s1, o) = (t.i0 * plane, t.i1 * plane, (t.i0 - t.p0) * plane);
        for a in 0..3 {
            self.rec.copy(self.set.e[a].buf, (s0 * 4) as u64, td.en[a].buf, (o * 4) as u64, ((s1 - s0) * 4) as u64)?;
        }
        Ok(())
    }

    pub(crate) fn tensor_dd(&mut self) -> Result<()> {
        let (Some(td), Some(t)) = (&self.tensor, &self.plan.tensor) else { return Ok(()) };
        let plane = self.plan.plane();
        let (s0, s1, o) = (t.i0 * plane, t.i1 * plane, (t.i0 - t.p0) * plane);
        for a in 0..3 {
            let ca = self.ca.as_ref().map(|c| c[a].buf).unwrap_or(self.dummy.buf);
            let p = PTensorDd { n: (s1 - s0) as u32, s0: s0 as u32, off: o as u32, has_ca: self.ca.is_some() as u32, cdt: t.cdt };
            self.rec.dispatch(&self.k.tensor_dd, &[self.set.e[a].buf, td.prev[a].buf, td.en[a].buf, self.cb[a].buf, ca], words(&p), groups_1d(s1 - s0))?;
        }
        Ok(())
    }

    pub(crate) fn tensor_apply(&mut self) -> Result<()> {
        let (Some(td), Some(t)) = (&self.tensor, &self.plan.tensor) else { return Ok(()) };
        let (ny, nz) = (self.plan.ny() as u32, self.plan.nz() as u32);
        for c in &td.comps {
            let a = c.comp.axis();
            let (b1, b2) = ((a + 1) % 3, (a + 2) % 3);
            let p = PTensor { n: c.n as u32, axis: a as u32, ny, nz, p0: t.p0 as u32, p1: t.p1 as u32, wrap: t.wrap, lossy: t.lossy as u32, np: t.op_np as u32 };
            let bufs = [
                self.set.e[a].buf,
                c.idx.buf,
                c.c1.buf,
                c.c2.buf,
                td.prev[b1].buf,
                td.prev[b2].buf,
                c.m1.buf,
                c.m2.buf,
                td.en[b1].buf,
                td.en[b2].buf,
                td.en[a].buf,
                c.opm.buf,
                c.oscale.buf,
                td.optab.buf,
                c.ost.buf,
                c.osp.buf,
            ];
            self.rec.dispatch(&self.k.tensor_apply, &bufs, words(&p), groups_1d(c.n))?;
        }
        for c in &td.gyro {
            let a = c.comp.axis();
            let (b1, b2) = ((a + 1) % 3, (a + 2) % 3);
            let p = PTensor { n: c.n as u32, axis: a as u32, ny, nz, p0: t.p0 as u32, p1: t.p1 as u32, wrap: t.wrap, lossy: 0, np: t.gyro_np as u32 };
            let bufs = [self.set.e[a].buf, c.idx.buf, td.en[a].buf, td.en[b1].buf, td.en[b2].buf, c.row.buf, c.scale.buf, td.gyro_tab.buf, c.p.buf, c.pp.buf];
            self.rec.dispatch(&self.k.gyro_apply, &bufs, words(&p), groups_1d(c.n))?;
        }
        Ok(())
    }

    /// Offset (floats) of storage plane `pi` in the tensor plane buffers.
    fn tensor_plane(&self, pi: usize) -> Option<usize> {
        self.plan.tensor.as_ref().map(|t| (pi - t.p0) * self.plan.plane())
    }

    pub(crate) fn tensor_read_plane(&mut self, comp: Component, side: Side, which: usize, out: &mut [f32]) -> Result<()> {
        let pi = if side == Side::Lo { 1 } else { self.plan.nxl };
        let (Some(o), Some(td)) = (self.tensor_plane(pi), &self.tensor) else { return Ok(()) };
        let plane = self.plan.plane();
        let b = if which == 0 { &td.prev[comp.axis()] } else { &td.en[comp.axis()] };
        self.rec.download(b, (o * 4) as u64, &mut out[..plane])
    }

    pub(crate) fn tensor_write_plane(&mut self, comp: Component, side: Side, which: usize, data: &[f32]) -> Result<()> {
        let pi = if side == Side::Lo { 0 } else { self.plan.nxl + 1 };
        let (Some(o), Some(td)) = (self.tensor_plane(pi), &self.tensor) else { return Ok(()) };
        let plane = self.plan.plane();
        let b = if which == 0 { &td.prev[comp.axis()] } else { &td.en[comp.axis()] };
        self.rec.upload(b, (o * 4) as u64, &data[..plane])
    }

    pub(crate) fn herm_save(&mut self) -> Result<()> {
        let (Some(h), Some(st)) = (&self.plan.herm, &self.set.herm) else { return Ok(()) };
        let plane = self.plan.plane();
        for (e, en) in self.set.e.iter().zip(&st[..3]) {
            self.rec.copy(e.buf, (h.p0 * plane * 4) as u64, en.buf, 0, ((h.p1 - h.p0) * plane * 4) as u64)?;
        }
        Ok(())
    }

    pub(crate) fn herm_dd(&mut self) -> Result<()> {
        let (Some(h), Some(st)) = (&self.plan.herm, &self.set.herm) else { return Ok(()) };
        let plane = self.plan.plane();
        let n = (h.p1 - h.p0) * plane;
        for a in 0..3 {
            let p = PTensorDd { n: n as u32, s0: (h.p0 * plane) as u32, off: 0, has_ca: 0, cdt: h.cdt };
            self.rec.dispatch(&self.k.tensor_dd, &[self.set.e[a].buf, st[3 + a].buf, st[a].buf, self.cb[a].buf, self.dummy.buf], words(&p), groups_1d(n))?;
        }
        Ok(())
    }

    /// The coupling of both parts; the real set must be selected.
    pub(crate) fn herm_apply(&mut self) -> Result<()> {
        let (Some(hd), Some(h)) = (&self.herm, &self.plan.herm) else { return Ok(()) };
        let Some(cx) = &self.cplx else { return Ok(()) };
        let (Some(sr), Some(si)) = (&self.set.herm, &cx.herm) else { return Ok(()) };
        let (ny, nz) = (self.plan.ny() as u32, self.plan.nz() as u32);
        for c in &hd.comps {
            let a = c.comp.axis();
            let (b1, b2) = ((a + 1) % 3, (a + 2) % 3);
            let p = PTensor { n: c.n as u32, axis: a as u32, ny, nz, p0: h.p0 as u32, p1: h.p1 as u32, wrap: h.wrap, lossy: 0, np: 0 };
            let bufs = [
                self.set.e[a].buf,
                cx.e[a].buf,
                c.idx.buf,
                c.k[0].buf,
                c.k[1].buf,
                c.k[2].buf,
                c.k[3].buf,
                sr[3 + b1].buf,
                sr[3 + b2].buf,
                si[3 + b1].buf,
                si[3 + b2].buf,
            ];
            self.rec.dispatch(&self.k.herm_apply, &bufs, words(&p), groups_1d(c.n))?;
        }
        Ok(())
    }

    pub(crate) fn sheet_pre(&mut self) -> Result<()> {
        let Some(sd) = &self.sheet else { return Ok(()) };
        for (li, l) in sd.lists.iter().enumerate() {
            if self.idle_2d(l.comp) {
                continue;
            }
            let st = &self.set.sheet[li];
            let p = PSheet { n: l.n as u32, np: sd.np as u32, coff: l.coff, h: l.h, chi0: l.chi0 };
            let bufs = [self.set.e[l.comp.axis()].buf, l.idx.buf, sd.coefs.buf, st[0].buf, st[1].buf, st[2].buf, st[3].buf];
            self.rec.dispatch(&self.k.sheet_pre, &bufs, words(&p), groups_1d(l.n))?;
        }
        Ok(())
    }

    pub(crate) fn sheet_post(&mut self) -> Result<()> {
        let Some(sd) = &self.sheet else { return Ok(()) };
        for (li, l) in sd.lists.iter().enumerate() {
            if self.idle_2d(l.comp) {
                continue;
            }
            let st = &self.set.sheet[li];
            let p = PSheet { n: l.n as u32, np: sd.np as u32, coff: l.coff, h: l.h, chi0: l.chi0 };
            let bufs = [self.set.e[l.comp.axis()].buf, l.idx.buf, st[2].buf, st[3].buf, l.k.buf];
            self.rec.dispatch(&self.k.sheet_post, &bufs, words(&p), groups_1d(l.n))?;
        }
        Ok(())
    }

    pub(crate) fn raman_save(&mut self) -> Result<()> {
        let Some(rd) = &self.raman else { return Ok(()) };
        for c in &rd.comps {
            if self.idle_2d(c.comp) {
                continue;
            }
            let p = PList { n: c.n as u32, npole: 0 };
            let bufs = [self.set.e[c.comp.axis()].buf, c.idx.buf, c.matid.buf, rd.coefs.buf, c.st[0].buf, c.st[1].buf, c.st[2].buf];
            self.rec.dispatch(&self.k.raman_save, &bufs, words(&p), groups_1d(c.n))?;
        }
        Ok(())
    }

    pub(crate) fn raman_apply(&mut self) -> Result<()> {
        let Some(rd) = &self.raman else { return Ok(()) };
        for c in &rd.comps {
            if self.idle_2d(c.comp) {
                continue;
            }
            let p = PList { n: c.n as u32, npole: 0 };
            let bufs = [self.set.e[c.comp.axis()].buf, c.idx.buf, c.st[0].buf, c.c[0].buf, c.c[1].buf, c.c[2].buf, c.st[1].buf, c.st[2].buf];
            self.rec.dispatch(&self.k.raman_apply, &bufs, words(&p), groups_1d(c.n))?;
        }
        Ok(())
    }

    /// The conformal pass, its surface impedance and the held faces, after
    /// the H update of the set in `set`.
    pub(crate) fn conformal_pass(&mut self) -> Result<()> {
        if let Some(cd) = &self.conf {
            let (e, w) = (cd.e.as_ref().unwrap(), cd.w.as_ref().unwrap());
            let mut f0 = 0;
            for a in 0..3 {
                let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                let n = cd.nf[a];
                if n > 0 {
                    let p = PConf { n: n as u32, f0: f0 as u32, k: 0 };
                    let bufs = [self.set.h[a].buf, self.set.e[c].buf, self.set.e[b].buf, cd.h.buf, e.buf, w.buf];
                    self.rec.dispatch(&self.k.conformal_h, &bufs, words(&p), groups_1d(n))?;
                }
                f0 += n;
            }
            if let Some((slot, coef, state, k)) = &cd.z {
                let mut f0 = 0;
                for a in 0..3 {
                    let n = cd.nf[a];
                    if n > 0 {
                        let p = PConf { n: n as u32, f0: f0 as u32, k: *k as u32 };
                        let bufs = [self.set.h[a].buf, cd.h.buf, slot.buf, coef.buf, state.buf];
                        self.rec.dispatch(&self.k.conformal_z, &bufs, words(&p), groups_1d(n))?;
                    }
                    f0 += n;
                }
            }
        }
        if let Some(hd) = &self.hold {
            let mut f0 = 0;
            for a in 0..3 {
                let n = hd.nf[a];
                if n > 0 {
                    let p = PConf { n: n as u32, f0: f0 as u32, k: 0 };
                    let bufs: [Buffer; 2] = [self.set.h[a].buf, hd.h.buf];
                    self.rec.dispatch(&self.k.hold_h, &bufs, words(&p), groups_1d(n))?;
                }
                f0 += n;
            }
        }
        Ok(())
    }

    fn plugin_gather(&mut self, field: Buffer, i: usize, which_prev: bool) -> Result<()> {
        let pd = self.plugins.as_ref().unwrap();
        let l = &pd.lists[i];
        let p = PList { n: l.n as u32, npole: 0 };
        self.rec.dispatch(&self.k.list_gather, &[field, l.idx.buf, l.buf.buf], words(&p), groups_1d(l.n))?;
        let mut v = vec![0f32; l.n];
        self.rec.download(&self.plugins.as_ref().unwrap().lists[i].buf, 0, &mut v)?;
        let l = &mut self.plugins.as_mut().unwrap().lists[i];
        if which_prev {
            l.run.e_prev = v;
        } else {
            l.run.e = v;
        }
        Ok(())
    }

    pub(crate) fn plugin_before(&mut self) -> Result<()> {
        let Some(n) = self.plugins.as_ref().map(|p| p.lists.len()) else { return Ok(()) };
        for i in 0..n {
            let comp = self.plugins.as_ref().unwrap().lists[i].comp;
            if self.idle_2d(comp) {
                continue;
            }
            let field = self.set.e[comp.axis()].buf;
            self.plugin_gather(field, i, true)?;
            let dt = self.plan.dt;
            let pd = self.plugins.as_mut().unwrap();
            let step = pd.step;
            let l = &mut pd.lists[i];
            let call = lightsim_core::plugin::PluginCall { axis: l.comp.axis(), dt, step };
            l.run.plugin.before(&call, &l.run.e_prev, &mut l.run.state);
            if let Some(e) = l.run.plugin.error() {
                anyhow::bail!("material plug-in '{}' (medium '{}'): {e}", l.name, l.medium);
            }
        }
        Ok(())
    }

    pub(crate) fn plugin_after(&mut self) -> Result<()> {
        let Some(n) = self.plugins.as_ref().map(|p| p.lists.len()) else { return Ok(()) };
        for i in 0..n {
            let comp = self.plugins.as_ref().unwrap().lists[i].comp;
            if self.idle_2d(comp) {
                continue;
            }
            let field = self.set.e[comp.axis()].buf;
            self.plugin_gather(field, i, false)?;
            let dt = self.plan.dt;
            let pd = self.plugins.as_mut().unwrap();
            let step = pd.step;
            let l = &mut pd.lists[i];
            let call = lightsim_core::plugin::PluginCall { axis: l.comp.axis(), dt, step };
            l.run.plugin.after(&call, &mut l.run.e, &l.run.e_prev, &l.inv_eps, &mut l.run.state);
            if let Some(e) = l.run.plugin.error() {
                anyhow::bail!("material plug-in '{}' (medium '{}'): {e}", l.name, l.medium);
            }
            let vals = l.run.e.clone();
            let (nl, idx, b) = (l.n, l.idx.buf, l.buf.buf);
            self.rec.upload(&self.plugins.as_ref().unwrap().lists[i].buf, 0, &vals)?;
            let p = PList { n: nl as u32, npole: 0 };
            self.rec.dispatch(&self.k.list_scatter, &[field, idx, b], words(&p), groups_1d(nl))?;
        }
        if let Some(pd) = self.plugins.as_mut() {
            pd.step += 1;
        }
        Ok(())
    }
}

impl WgpuBackend {
    /// Zero the fields and every per-run state the gradient engine's runs
    /// use (the state before step 0): both field sets of the fused step, the
    /// CPML auxiliaries, dispersive, nonlinear, tensor, sheet and Raman
    /// state. (Gain media and plug-ins, whose initial state is not zero, are
    /// refused by the gradient sessions.)
    pub(crate) fn reset_state(&mut self) -> Result<()> {
        let mut bufs: Vec<(Buffer, u64)> = vec![];
        let s = &self.set;
        bufs.extend(s.e.iter().chain(s.h.iter()).map(|b| (b.buf, b.bytes)));
        bufs.extend(s.psi.iter().flatten().map(|b| (b.buf, b.bytes)));
        bufs.extend(s.disp.iter().flatten().map(|b| (b.buf, b.bytes)));
        bufs.extend(s.sheet.iter().flatten().map(|b| (b.buf, b.bytes)));
        bufs.extend(s.herm.iter().flatten().map(|b| (b.buf, b.bytes)));
        if let Some(f) = &self.fused {
            bufs.extend(f.eb.iter().chain(f.hb.iter()).chain(f.psi_h.iter()).map(|b| (b.buf, b.bytes)));
            bufs.push((f.psi_e.buf, f.psi_e.bytes));
        }
        bufs.extend(self.nl.iter().map(|c| (c.prev.buf, c.prev.bytes)));
        if let Some(t) = &self.tensor {
            bufs.extend(t.prev.iter().chain(t.en.iter()).map(|b| (b.buf, b.bytes)));
            for c in &t.comps {
                bufs.extend([(c.ost.buf, c.ost.bytes), (c.osp.buf, c.osp.bytes)]);
            }
            for g in &t.gyro {
                bufs.extend([(g.p.buf, g.p.bytes), (g.pp.buf, g.pp.bytes)]);
            }
        }
        if let Some(r) = &self.raman {
            for c in &r.comps {
                bufs.extend(c.st.iter().map(|b| (b.buf, b.bytes)));
            }
        }
        for (b, bytes) in bufs {
            self.rec.fill(b, 0, bytes, 0)?;
        }
        if let Some(f) = self.fused.as_mut() {
            f.cur = 0;
        }
        Ok(())
    }
}
