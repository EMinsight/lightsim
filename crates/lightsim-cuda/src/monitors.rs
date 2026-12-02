//! Monitors on the device: DFT accumulation, the field energy and the
//! download of the recorded results.

use super::*;

impl CudaBackend {
    pub(crate) fn record_dft(&self, step: usize) -> Result<()> {
        if !self.dft_groups.is_empty() {
            return self.record_dft_groups(step);
        }
        let (ny, nz) = (self.plan.ny() as u32, self.plan.nz() as u32);
        for d in &self.dft {
            if step % d.stride != 0 {
                continue;
            }
            let row_off = (step * d.nf * 2 * 4) as u64;
            for b in &d.boxes {
                if !b.local || self.idle_2d(b.comp) {
                    continue;
                }
                let n = b.lsize[0] * b.lsize[1] * b.lsize[2];
                let ph = if b.comp.is_e() { d.phasor_e.cu_deviceptr() } else { d.phasor_h.cu_deviceptr() };
                let args = Args::new()
                    .p(self.new_ptr(b.comp))
                    .p(b.re.cu_deviceptr())
                    .p(b.im.cu_deviceptr())
                    .p(ph + row_off)
                    .u(d.nf as u32)
                    .u(b.lstart[0] as u32)
                    .u(b.lstart[1] as u32)
                    .u(b.lstart[2] as u32)
                    .u(b.lsize[0] as u32)
                    .u(b.lsize[1] as u32)
                    .u(b.lsize[2] as u32)
                    .u(ny)
                    .u(nz);
                self.launch_1d(&self.k.dft, n, args)?;
            }
        }
        Ok(())
    }

    pub(crate) fn energy_set(&self) -> Result<f64> {
        let p = &self.plan;
        let args = Args::new()
            .p(self.e[0].cu_deviceptr())
            .p(self.e[1].cu_deviceptr())
            .p(self.e[2].cu_deviceptr())
            .p(self.h[0].cu_deviceptr())
            .p(self.h[1].cu_deviceptr())
            .p(self.h[2].cu_deviceptr())
            .p(self.energy.cu_deviceptr())
            .u(p.nxl as u32)
            .u(p.ny() as u32)
            .u(p.nz() as u32);
        self.launch_1d(&self.k.column_energy, p.plane(), args)?;
        let v = self.energy.to_host_vec(&self.stream)?;
        let tot: f64 = v.iter().map(|x| *x as f64).sum();
        if tot.is_finite() {
            return Ok(tot);
        }
        // The kernel squares and sums in single precision, which overflows
        // for fields above about 1e19 (a dipole of unit moment in nanometre
        // cells) although the fields themselves are finite. Decide on the
        // host, in double precision: the result is then finite for finite
        // fields, and infinite or NaN only if the fields are.
        self.stream.synchronize()?;
        let plane = p.plane();
        let mut sum = 0.0f64;
        for buf in self.e.iter().chain(self.h.iter()) {
            let host = buf.to_host_vec(&self.stream)?;
            sum += host[plane..(p.nxl + 1) * plane].iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>();
        }
        Ok(sum)
    }

    pub(crate) fn download_set(&self) -> Result<RawResults> {
        self.stream.synchronize()?;
        let mut raw = RawResults::default();
        for d in &self.dft {
            let mut boxes = vec![];
            for b in &d.boxes {
                if b.local {
                    let n = b.lsize[0] * b.lsize[1] * b.lsize[2] * d.nf;
                    let mut re = b.re.to_host_vec(&self.stream)?;
                    let mut im = b.im.to_host_vec(&self.stream)?;
                    re.truncate(n);
                    im.truncate(n);
                    boxes.push((re, im));
                } else {
                    boxes.push((vec![], vec![]));
                }
            }
            raw.dft.push(RawDft { boxes });
        }
        for t in &self.time {
            if let Some(er) = &t.energy {
                let sums = er.download(t.steps.len(), &self.stream)?;
                raw.time.push(RawTime { boxes: vec![vec![]; t.boxes.len()], steps: t.steps.clone(), sums });
                continue;
            }
            let mut boxes = vec![];
            for b in &t.boxes {
                if b.local {
                    boxes.push(b.rec.download(t.steps.len(), &self.stream)?);
                } else {
                    boxes.push(vec![]);
                }
            }
            raw.time.push(RawTime { boxes, steps: t.steps.clone(), sums: vec![] });
        }
        Ok(raw)
    }
}

/// Bytes of samples an energy monitor buffers before reducing them.
const ENERGY_RING_BYTES: usize = 2048 << 20;

/// An energy monitor on the device: its samples (the six components in its
/// box, as a time monitor gathers them) go into a ring of `k` samples, and
/// each full ring is reduced by `energy_sum` to one
/// double-precision sum per box and sample, `sum_cells (v v) w` in cell
/// order: the operations of the host's reduction of a recording
/// (`lightsim_core::results::assemble`), so the energies are the same to
/// the bit, without keeping the samples (a recording holds the six
/// components of the box at every sample).
pub(crate) struct EnergyRing {
    k_sum: Function,
    k: usize,
    pending: usize,
    base: usize,
    /// Per box: (cells, weights, ring, sums); empty buffers for boxes
    /// outside this slab.
    boxes: Vec<(usize, DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f64>)>,
}

impl EnergyRing {
    pub(crate) fn new(t: &lightsim_core::plan::TimePlan, ep: &lightsim_core::plan::EnergyPlan, count: usize, k_sum: &Function, s: &Arc<CudaStream>) -> Result<EnergyRing> {
        let k_sum = k_sum.clone();
        let total: usize = t.boxes.iter().filter(|b| b.is_local()).map(|b| b.lcells()).sum();
        let k = (ENERGY_RING_BYTES / (4 * total.max(1))).clamp(1, 1024).min(count.max(1));
        let mut boxes = vec![];
        for (b, w) in t.boxes.iter().zip(ep.weights.iter()) {
            let cells = if b.is_local() { b.lcells() } else { 0 };
            if cells == 0 {
                boxes.push((0, zbuf(s, 1)?, zbuf(s, 1)?, DeviceBuffer::<f64>::zeroed(s, 1)?));
                continue;
            }
            boxes.push((cells, dbuf(s, w)?, zbuf(s, k * cells)?, DeviceBuffer::<f64>::zeroed(s, count.max(1))?));
        }
        Ok(EnergyRing { k_sum, k, pending: 0, base: 0, boxes })
    }

    /// Where box `bi` of the next sample goes.
    pub(crate) fn slot_ptr(&self, bi: usize) -> u64 {
        let (cells, _, ring, _) = &self.boxes[bi];
        ring.cu_deviceptr() + (self.pending * cells * 4) as u64
    }

    /// A sample was gathered: reduce the ring when it is full.
    pub(crate) fn taken(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        self.pending += 1;
        if self.pending == self.k {
            self.reduce(s)?;
            self.base += self.pending;
            self.pending = 0;
        }
        Ok(())
    }

    /// `energy_sum` over the samples in the ring (one warp per sample).
    fn reduce(&self, s: &Arc<CudaStream>) -> Result<()> {
        if self.pending == 0 {
            return Ok(());
        }
        for (cells, w, ring, sums) in &self.boxes {
            if *cells == 0 {
                continue;
            }
            let args = Args::new().p(ring.cu_deviceptr()).p(w.cu_deviceptr()).u64(*cells as u64).u(self.pending as u32).p(sums.cu_deviceptr()).u(self.base as u32);
            let mut slots = args.0;
            let mut ptrs: Vec<*mut c_void> = slots.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
            unsafe { launch_kernel_on_stream(&self.k_sum, (self.pending as u32, 1, 1), (32, 1, 1), 0, s, &mut ptrs) }.map_err(|e| anyhow!("kernel launch failed: {e:?}"))?;
        }
        Ok(())
    }

    /// The sums of the first `ns` samples, per box (the samples still in
    /// the ring are reduced first; a later step reduces them again, to the
    /// same values).
    pub(crate) fn download(&self, ns: usize, s: &Arc<CudaStream>) -> Result<Vec<Vec<f64>>> {
        self.reduce(s)?;
        let mut out = vec![];
        for (cells, _, _, sums) in &self.boxes {
            if *cells == 0 || ns == 0 {
                out.push(vec![]);
                continue;
            }
            let mut v = sums.to_host_vec(s)?;
            v.truncate(ns);
            out.push(v);
        }
        Ok(out)
    }
}
