//! # lightsim-quantum-wgpu
//!
//! Portable GPU backend of lightsim-quantum: the kernels of the CUDA backend
//! (permanents, SLOS distributions, hafnians, the Bargmann recurrence and
//! its gradient) written in Rust in `kernels/spirv/`, compiled to SPIR-V
//! with rust-gpu, and run through wgpu on Vulkan (AMD through RADV, NVIDIA,
//! Intel; device strings `vulkan:N`) and Metal (Apple GPUs, `metal:N`; naga
//! translates the SPIR-V to MSL). The Vulkan loader is opened at run time,
//! so building needs no SDK.
//!
//! Precision is never lowered silently. Devices with double precision
//! (Vulkan `shaderFloat64`: AMD, NVIDIA) run the kernels in f64, as the CUDA
//! backend does. Devices without it (every Metal GPU) run them in
//! double-single arithmetic ([`Precision::Ds`]: a value is an unevaluated
//! sum of two f32, about 48 significant bits, with error-free
//! transformations built on fused multiply-adds); a device self-test checks
//! at start-up that the transformations are exact on that device and the
//! backend refuses to run otherwise. Double-single has the exponent range
//! of f32: inputs are scaled by powers of two (exact) so that no
//! intermediate overflows, and results that leave the range are refused.
//! `docs/guide/gpu.md` and `docs/validation.md` give the measured agreement
//! with the CPU per kernel and precision.
//!
//! [`Gpu`] has the methods of `lightsim_quantum_cuda::Gpu`.

#![allow(clippy::needless_range_loop)]

pub mod gpu;
mod msl_fix;
mod params;
mod validate;

pub use gpu::{Api, DeviceInfo, Precision, all_devices, devices};
pub use validate::{bench, validate_cases};

use anyhow::{Result, anyhow, bail};
use gpu::{Ctx, Recorder, groups_1d, words};
use lightsim_quantum::fock::Config;
use lightsim_quantum::{C64, Mat};
use params::*;

/// Items per submission of the memory-bound SLOS and recurrence kernels
/// (a few hundred bytes of traffic each: well under a second per submission
/// even at 50 GB/s); larger launches are split ([`Recorder::launch_split`]).
const SPLIT_FIRST: usize = 1 << 24;

/// Largest number of complex entries of one device array (32-bit indices
/// of the kernels, two f32 words per real in double-single storage).
const MAX_COMPLEX: u64 = 1 << 30;

/// A device array too large for one storage binding: up to [`NCH`] chunk
/// buffers of `2^sh` entries each (16-byte complex or 8-byte real entries),
/// read and written by the `_big` kernels.
struct Big {
    chunks: Vec<wgpu::Buffer>,
    sh: u32,
}

/// A device array in one buffer, or in chunks.
enum Arr {
    One(wgpu::Buffer),
    Big(Big),
}

/// A device of the portable backend: `vulkan[:N][:f64|ds]` or
/// `metal[:N][:ds]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSpec {
    pub api: Api,
    pub index: usize,
    /// `None`: the device's default (f64 where it has f64, else ds).
    pub precision: Option<Precision>,
}

impl DeviceSpec {
    /// Parse `vulkan`, `vulkan:1`, `vulkan:0:ds`, `metal`, `metal:0`, ...
    /// (`None` when the string names no API of this backend).
    pub fn parse(s: &str) -> Option<Result<DeviceSpec>> {
        let mut it = s.split(':');
        let api = match it.next()? {
            "vulkan" => Api::Vulkan,
            "metal" => Api::Metal,
            _ => return None,
        };
        Some((|| {
            let mut index = 0;
            let mut precision = None;
            for part in it {
                if let Ok(i) = part.parse::<usize>() {
                    index = i;
                } else {
                    precision = Some(Precision::parse(part)?);
                }
            }
            Ok(DeviceSpec {
                api,
                index,
                precision,
            })
        })())
    }

    /// The first GPU of the portable backend (Metal before Vulkan on macOS;
    /// software devices are skipped).
    pub fn default_device() -> Option<DeviceSpec> {
        all_devices()
            .into_iter()
            .find(|d| d.kind != "CPU")
            .map(|d| DeviceSpec {
                api: d.api,
                index: d.index,
                precision: None,
            })
    }

    pub fn id(&self) -> String {
        match self.precision {
            Some(p) => format!("{}:{}:{}", self.api.name(), self.index, p.name()),
            None => format!("{}:{}", self.api.name(), self.index),
        }
    }
}

/// Flat indices of a box sorted by level, on the device.
pub struct LevelOrder {
    order: wgpu::Buffer,
    offsets: Vec<u64>,
    total: usize,
}

/// A recurrence evaluated on the GPU: the whole box stays on the device for
/// the backward pass; `values` are the entries that were asked for.
pub struct RecurrenceRun {
    psi: Arr,
    cut: wgpu::Buffer,
    stride: wgpu::Buffer,
    sq: wgpu::Buffer,
    d: usize,
    c: C64,
    /// factor of the device amplitudes (double-single runs start from 1
    /// instead of `c`, so the box is `F / c`)
    dev_scale: C64,
    idx: Vec<u32>,
    /// The requested amplitudes, in the order of the requested indices.
    pub values: Vec<C64>,
}

/// One GPU of the portable backend with its kernels loaded.
pub struct Gpu {
    /// "<device name> (<device string>, <precision>)"
    pub name: String,
    ctx: Ctx,
    orders: std::cell::RefCell<std::collections::HashMap<Vec<usize>, std::rc::Rc<LevelOrder>>>,
}

/// Number of devices of `api` here (0 without a driver for it).
pub fn device_count(api: Api) -> usize {
    devices(api).len()
}

/// Name of a device.
pub fn device_name(spec: &DeviceSpec) -> Result<String> {
    devices(spec.api)
        .into_iter()
        .nth(spec.index)
        .map(|d| d.name)
        .ok_or_else(|| anyhow!("no {} device {}", spec.api.name(), spec.index))
}

/// The result of the double-single self-test.
#[derive(Clone, Debug)]
pub struct SelfTest {
    /// pairs checked
    pub cases: usize,
    /// TwoSum and TwoProd results that were not exact
    pub inexact: usize,
    /// of which TwoSum
    pub inexact_sum: usize,
    /// largest relative error of the double-single sums and products
    pub ds_error: f64,
}

/// 32-bit words of an immediate block.
fn pw<T>() -> u32 {
    (std::mem::size_of::<T>() / 4) as u32
}

fn interleave(a: &Mat) -> Vec<f64> {
    let mut v = Vec::with_capacity(2 * a.nrows() * a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            v.push(a[(i, j)].re);
            v.push(a[(i, j)].im);
        }
    }
    v
}

/// `2^e` exactly (`e` within the f64 exponent range).
fn pow2(e: i32) -> f64 {
    2f64.powi(e)
}

/// Exponent `e` with `x <= 2^e` (smallest such power of two; 0 for x = 0).
fn ceil_log2(x: f64) -> i32 {
    if x <= 0.0 || !x.is_finite() {
        0
    } else {
        x.log2().ceil() as i32
    }
}

impl Gpu {
    /// Open a device of the portable backend.
    pub fn new(spec: &DeviceSpec) -> Result<Gpu> {
        Gpu::new_checked(spec, true)
    }

    /// Open a device without refusing a failed double-single self-test
    /// (kernel diagnosis only: results may carry less than 48 bits).
    #[doc(hidden)]
    pub fn new_unchecked(spec: &DeviceSpec) -> Result<Gpu> {
        Gpu::new_checked(spec, false)
    }

    fn new_checked(spec: &DeviceSpec, check: bool) -> Result<Gpu> {
        let ctx = Ctx::new(spec.api, spec.index, spec.precision)?;
        let name = format!(
            "{} ({}, {})",
            ctx.info.name,
            ctx.info.id(),
            ctx.precision.name()
        );
        let g = Gpu {
            name,
            ctx,
            orders: Default::default(),
        };
        if check && g.precision() == Precision::Ds {
            let t = g.selftest()?;
            if t.inexact > 0 || t.ds_error > 8.0 * Precision::Ds.unit_roundoff() {
                bail!(
                    "{}: the double-single self-test failed ({} of {} error-free transformations inexact (TwoSum {}, TwoProd {}), largest double-single error {:.1e}): this device's f32 arithmetic (fused multiply-add, rounding, or compiler rewriting) does not give the ~48 bits the kernels need, so the backend refuses to run rather than return less accurate results",
                    g.name,
                    t.inexact,
                    2 * t.cases,
                    t.inexact_sum,
                    t.inexact - t.inexact_sum,
                    t.ds_error
                );
            }
        }
        Ok(g)
    }

    /// Open a device from its string (`vulkan:0`, `metal:0:ds`, ...).
    pub fn open(device: &str) -> Result<Gpu> {
        match DeviceSpec::parse(device) {
            Some(spec) => Gpu::new(&spec?),
            None => bail!(
                "unknown device '{device}' for the portable backend (use vulkan[:N][:f64|ds] or metal[:N])"
            ),
        }
    }

    /// The arithmetic of the kernels.
    pub fn precision(&self) -> Precision {
        self.ctx.precision
    }

    /// What the device offers.
    pub fn info(&self) -> &DeviceInfo {
        &self.ctx.info
    }

    // -------------------------------------------------------- host <-> device

    /// Reals in device storage: two 32-bit words each (the bits of an f64,
    /// or the high and low f32 of a double-single). Errors on values outside
    /// the double-single range.
    fn reals(&self, xs: &[f64]) -> Result<Vec<u32>> {
        let mut w = Vec::with_capacity(2 * xs.len());
        match self.precision() {
            Precision::F64 => {
                for &x in xs {
                    let b = x.to_bits();
                    w.push(b as u32);
                    w.push((b >> 32) as u32);
                }
            }
            Precision::Ds => {
                for &x in xs {
                    let hi = x as f32;
                    if !hi.is_finite() && x.is_finite() {
                        bail!(
                            "the value {x:e} is outside the range of double-single arithmetic (|x| < 3.4e38)"
                        );
                    }
                    let lo = (x - hi as f64) as f32;
                    w.push(hi.to_bits());
                    w.push(lo.to_bits());
                }
            }
        }
        Ok(w)
    }

    /// Reals from device storage.
    fn reals_to_f64(&self, w: &[u32]) -> Vec<f64> {
        match self.precision() {
            Precision::F64 => w
                .chunks(2)
                .map(|c| f64::from_bits(c[0] as u64 | ((c[1] as u64) << 32)))
                .collect(),
            Precision::Ds => w
                .chunks(2)
                .map(|c| f32::from_bits(c[0]) as f64 + f32::from_bits(c[1]) as f64)
                .collect(),
        }
    }

    fn upload_reals(&self, xs: &[f64], what: &str) -> Result<wgpu::Buffer> {
        let w = self.reals(xs)?;
        self.ctx.upload(&w, what)
    }

    fn download_reals(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f64>> {
        let mut w = vec![0u32; 2 * n];
        self.ctx.download(buf, 0, &mut w)?;
        Ok(self.reals_to_f64(&w))
    }

    fn download_complex(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<C64>> {
        let r = self.download_reals(buf, 2 * n)?;
        Ok(r.chunks(2).map(|z| C64::new(z[0], z[1])).collect())
    }

    fn check_complex(&self, n: u64, what: &str) -> Result<()> {
        if n >= MAX_COMPLEX || 16 * n > self.ctx.max_storage() {
            bail!(
                "{what}: {n} complex values ({:.2} GB) exceed one array of {} ({}; at most {:.2} GB and 2^30 entries)",
                16.0 * n as f64 / 1e9,
                self.ctx.info.name,
                self.ctx.info.id(),
                self.ctx.max_storage().min(16 * MAX_COMPLEX) as f64 / 1e9
            );
        }
        Ok(())
    }

    /// log2 of the chunk size of a [`Big`] array, in complex entries: the
    /// largest power of two whose 16-byte entries fit one storage binding.
    fn chunk_sh(&self) -> u32 {
        let per = (self.binding_cap() / 16).max(1);
        (63 - per.leading_zeros()).min(29)
    }

    /// Does an array of `n` complex entries fit one binding?
    fn fits_one(&self, n: u64) -> bool {
        n < MAX_COMPLEX && 16 * n <= self.binding_cap()
    }

    /// Largest binding for the choice between one buffer and chunks: the
    /// device's, or `LIGHTSIM_QUANTUM_CHUNK_TEST` bytes if smaller (to test
    /// the chunked kernels on small problems).
    fn binding_cap(&self) -> u64 {
        let cap = std::env::var("LIGHTSIM_QUANTUM_CHUNK_TEST")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        self.ctx.max_storage().min(cap.unwrap_or(u64::MAX))
    }

    /// A zeroed chunked array of `n` entries of `bytes` bytes (16: complex,
    /// 8: real), chunks of `2^sh` entries.
    fn big_zeros(&self, n: u64, bytes: u64, what: &str) -> Result<Big> {
        let sh = self.chunk_sh();
        let per = 1u64 << sh;
        let count = n.div_ceil(per);
        if count as usize > NCH || n >= MAX_COMPLEX {
            bail!(
                "{what}: {n} entries ({:.2} GB) exceed the {NCH} chunks of {:.2} GB that one kernel binds on {} ({})",
                (bytes * n) as f64 / 1e9,
                (bytes * per) as f64 / 1e9,
                self.ctx.info.name,
                self.ctx.info.id()
            );
        }
        let chunks = (0..count)
            .map(|c| self.ctx.zeros(bytes * per.min(n - c * per), what))
            .collect::<Result<Vec<_>>>()?;
        Ok(Big { chunks, sh })
    }

    /// The [`NCH`] bindings of a chunked array (unused chunks get `pad`).
    fn big_binds<'a>(b: &'a Big, pad: &'a wgpu::Buffer) -> Vec<&'a wgpu::Buffer> {
        (0..NCH).map(|c| b.chunks.get(c).unwrap_or(pad)).collect()
    }

    /// Reals of a chunked array (`n` reals, two words each; chunks of
    /// `words_per_chunk` words).
    fn big_download_words(&self, b: &Big, words_per_entry: u64, n: u64) -> Result<Vec<u32>> {
        let per = 1u64 << b.sh;
        let mut w = vec![0u32; (words_per_entry * n) as usize];
        for (c, buf) in b.chunks.iter().enumerate() {
            let lo = c as u64 * per;
            let cnt = per.min(n - lo);
            self.ctx.download(
                buf,
                0,
                &mut w[(words_per_entry * lo) as usize..(words_per_entry * (lo + cnt)) as usize],
            )?;
        }
        Ok(w)
    }

    /// Run the double-single self-test (double-single modules only).
    pub fn selftest(&self) -> Result<SelfTest> {
        if self.precision() != Precision::Ds {
            bail!("the self-test checks double-single arithmetic");
        }
        let mut rng = lightsim_quantum::linalg::Rng::new(4242);
        let mut inp: Vec<f32> = vec![];
        let mut pairs: Vec<(f64, f64)> = vec![];
        let split = |x: f64| -> (f32, f32) {
            let h = x as f32;
            (h, (x - h as f64) as f32)
        };
        let n = 4096;
        for k in 0..n {
            // magnitudes within 2^±20 of each other, both signs; every
            // fourth pair nearly cancels
            let ex = (rng.uniform() * 40.0 - 20.0).round() as i32;
            let mut x = (rng.uniform() * 2.0 - 1.0) * pow2(ex);
            let mut y =
                (rng.uniform() * 2.0 - 1.0) * pow2((rng.uniform() * 40.0 - 20.0).round() as i32);
            if k % 4 == 0 {
                y = -x * (1.0 + (rng.uniform() - 0.5) * 1e-6);
            }
            if k % 7 == 0 {
                x = 1.0;
                y = pow2(-30 - (k % 13) as i32);
            }
            let (xh, xl) = split(x);
            let (yh, yl) = split(y);
            inp.extend([xh, xl, yh, yl]);
            pairs.push((xh as f64 + xl as f64, yh as f64 + yl as f64));
        }
        let dev_in = self.ctx.upload(&inp, "self-test inputs")?;
        let out = self.ctx.zeros(32 * n as u64, "self-test outputs")?;
        let pipe = self.ctx.pipe("ds_selftest", pw::<PTest>())?;
        let mut rec = Recorder::new(&self.ctx);
        rec.dispatch(
            &pipe,
            &[&dev_in, &out],
            &words(&PTest { count: n as u32 }),
            groups_1d(n, 64),
        )?;
        rec.finish()?;
        let mut o = vec![0f32; 8 * n];
        self.ctx.download(&out, 0, &mut o)?;
        let mut inexact = 0;
        let mut inexact_sum = 0;
        let mut ds_error: f64 = 0.0;
        for k in 0..n {
            let (xh, yh) = (inp[4 * k] as f64, inp[4 * k + 2] as f64);
            let r = &o[8 * k..8 * k + 8];
            if r[0] as f64 + r[1] as f64 != xh + yh {
                inexact += 1;
                inexact_sum += 1;
            }
            if r[2] as f64 + r[3] as f64 != xh * yh {
                inexact += 1;
            }
            let (x, y) = pairs[k];
            let s = r[4] as f64 + r[5] as f64;
            let p = r[6] as f64 + r[7] as f64;
            if (x + y).abs() > 0.0 {
                ds_error = ds_error.max((s - (x + y)).abs() / (x + y).abs());
            }
            if (x * y).abs() > 0.0 {
                ds_error = ds_error.max((p - x * y).abs() / (x * y).abs());
            }
        }
        Ok(SelfTest {
            cases: n,
            inexact,
            inexact_sum,
            ds_error,
        })
    }

    // -------------------------------------------------------------- kernels

    /// Permanent of a square matrix (`n <= 54`): the Gray-code walk of
    /// Glynn's formula split into chunks of `2^s` steps, one per thread, the
    /// partial sums added on the host in f64. Double-single runs scale each
    /// column by a power of two first (so that every column sum and every
    /// product stays within [-1, 1]) and undo it on the host.
    pub fn permanent(&self, a: &Mat) -> Result<C64> {
        let n = a.nrows();
        if n == 0 {
            return Ok(C64::new(1.0, 0.0));
        }
        if n > 54 || n != a.ncols() {
            bail!("GPU permanent needs a square matrix of size <= 54");
        }
        if n < 4 {
            return Ok(lightsim_quantum::permanent::permanent(a));
        }
        let (m, log2) = self.scaled_columns(a, &vec![1; n]);
        let total_log2 = (n - 1) as u32;
        // ~2^17 threads with at least 64 steps each (as CUDA does), but
        // chunks short enough that a first, timed launch of 2^16 threads
        // (a full GPU) stays within ~2^33 complex products; at most 2^22
        // threads in all. (Shorter chunks than needed cost time on RDNA:
        // n = 30 took 2.1 s with 2^10 steps per thread against 0.85 s with
        // 2^12 on a Radeon 8065S.)
        let s_cuda = (total_log2 as i32 - 17).clamp(6, 31);
        let s_fill = (((1u64 << 33) / ((1u64 << 16) * n as u64)).max(1).ilog2() as i32).max(6);
        let s = s_cuda.min(s_fill.max(total_log2 as i32 - 22)) as u32;
        let nthreads: u64 = if total_log2 <= s {
            1
        } else {
            1u64 << (total_log2 - s)
        };
        if nthreads > 1 << 22 {
            bail!("GPU permanent: n = {n} is beyond the portable kernel's thread layout");
        }
        let dev_a = self.upload_reals(&interleave(&m), "the matrix")?;
        let out = self.ctx.zeros(16 * nthreads, "the partial sums")?;
        // NaN in every partial sum until its thread writes it: work that a
        // driver dropped shows up as a non-finite result
        self.ctx
            .write(&out, 0, &vec![u32::MAX; 4 * nthreads as usize]);
        let pipe = self.ctx.pipe("perm_glynn_chunks", pw::<PChunks>())?;
        // first launch: 2^16 threads (at most ~2^33 complex products), then sized by time
        let steps = 1u64 << total_log2.min(s);
        let first = ((1u64 << 33) / (steps * n as u64)).clamp(64, 1 << 16) as usize;
        let mut rec = Recorder::new(&self.ctx);
        rec.launch_split(
            &pipe,
            &[&dev_a, &out],
            64,
            nthreads as usize,
            first,
            true,
            |t0, _| {
                words(&PChunks {
                    n: n as u32,
                    s,
                    nthreads: nthreads as u32,
                    t0: t0 as u32,
                })
            },
        )?;
        rec.finish()?;
        let parts = self.download_complex(&out, nthreads as usize)?;
        let mut sum = C64::new(0.0, 0.0);
        for p in parts {
            sum += p;
        }
        let r = sum * pow2(log2 - total_log2 as i32);
        if !(r.re.is_finite() && r.im.is_finite()) {
            bail!("GPU permanent: the result is not finite");
        }
        Ok(r)
    }

    /// `a` with columns scaled by powers of two `2^-e_j` so that
    /// `sum_i w_i |a_ij| <= 1` (double-single only; f64 runs get `a`), and
    /// `sum_j c_j e_j` for column multiplicities `c` (the log2 factor to
    /// apply to the permanent).
    fn scaled_columns(&self, a: &Mat, c: &[usize]) -> (Mat, i32) {
        self.scaled_columns_w(a, &vec![1usize; a.nrows()], c)
    }

    fn scaled_columns_w(&self, a: &Mat, w: &[usize], c: &[usize]) -> (Mat, i32) {
        if self.precision() == Precision::F64 {
            return (a.clone(), 0);
        }
        let mut m = a.clone();
        let mut log2 = 0i32;
        for j in 0..a.ncols() {
            let s: f64 = (0..a.nrows()).map(|i| w[i] as f64 * a[(i, j)].norm()).sum();
            let e = ceil_log2(s);
            let f = pow2(-e);
            for i in 0..a.nrows() {
                m[(i, j)] *= f;
            }
            log2 += e * c[j] as i32;
        }
        (m, log2)
    }

    /// Permanents of many matrices of the same size (`2 <= n <= 32`), one
    /// per thread.
    pub fn permanent_batch(&self, mats: &[Mat]) -> Result<Vec<C64>> {
        if mats.is_empty() {
            return Ok(vec![]);
        }
        let n = mats[0].nrows();
        if !(2..=32).contains(&n) || mats.iter().any(|m| m.nrows() != n || m.ncols() != n) {
            bail!("GPU batch needs square matrices of one size in [2, 32]");
        }
        self.check_complex((n * n * mats.len()) as u64, "the batch of matrices")?;
        let mut flat = Vec::with_capacity(2 * n * n * mats.len());
        let mut logs = Vec::with_capacity(mats.len());
        for m in mats {
            let (ms, l) = self.scaled_columns(m, &vec![1; n]);
            flat.extend(interleave(&ms));
            logs.push(l);
        }
        let count = mats.len();
        let dev = self.upload_reals(&flat, "the batch of matrices")?;
        let out = self.ctx.zeros(16 * count as u64, "the permanents")?;
        self.ctx.write(&out, 0, &vec![u32::MAX; 4 * count]);
        let pipe = self.ctx.pipe("perm_glynn_batch", pw::<PBatch>())?;
        let per_item = (1u64 << (n - 1)) * n as u64;
        let first = ((1u64 << 30) / per_item).max(64) as usize;
        let mut rec = Recorder::new(&self.ctx);
        rec.launch_split(&pipe, &[&dev, &out], 64, count, first, true, |t0, _| {
            words(&PBatch {
                n: n as u32,
                count: count as u32,
                t0: t0 as u32,
            })
        })?;
        rec.finish()?;
        let host = self.download_complex(&out, count)?;
        if host.iter().any(|z| !(z.re.is_finite() && z.im.is_finite())) {
            bail!("GPU batch: a permanent is not finite (or its work was dropped by the driver)");
        }
        Ok(host
            .into_iter()
            .zip(logs)
            .map(|(z, l)| z * pow2(l - (n as i32 - 1)))
            .collect())
    }

    /// Output distribution of the input occupation `s` through a lossless
    /// interferometer `u` (every N-photon output pattern), batched in groups
    /// of at most `chunk` permanents to bound device memory.
    pub fn distribution(&self, u: &Mat, s: &[usize], chunk: usize) -> Result<Vec<(Config, f64)>> {
        lightsim_quantum::device::distribution(self, u, s, chunk)
    }

    /// Output probabilities of the input occupation `s` through `u` for every
    /// output occupation with all photons detected, in the rank order of
    /// [`lightsim_quantum::fock::rank`], by SLOS (one launch per photon; both
    /// levels stay on the device).
    pub fn slos_probabilities(&self, u: &Mat, s: &[usize]) -> Result<Vec<f64>> {
        let m = u.nrows();
        let n: usize = s.iter().sum();
        if m < 2 || n == 0 {
            return Ok(lightsim_quantum::fock::slos_probabilities(u, s));
        }
        if self.precision() == Precision::Ds && n > 30 {
            bail!(
                "GPU SLOS in double-single arithmetic: at most 30 photons (the factorials leave the f32 exponent range)"
            );
        }
        let bdim = m + n + 1;
        let table = lightsim_quantum::fock::binom_table(bdim - 1);
        let flat_b: Vec<u32> = table
            .iter()
            .flat_map(|row| row.iter().map(|&x| x.min(u32::MAX as u64) as u32))
            .collect();
        let total_n = table[m + n - 1][n];
        if !self.fits_one(total_n) {
            return self.slos_probabilities_big(u, s, &table, total_n);
        }
        let total_n = total_n as usize;
        let dev_b = self.ctx.upload(&flat_b, "the binomial table")?;
        let photons: Vec<usize> = s
            .iter()
            .enumerate()
            .flat_map(|(j, &k)| std::iter::repeat_n(j, k))
            .collect();
        let mut a = self.ctx.zeros(16 * total_n as u64, "the SLOS level")?;
        let mut b = self.ctx.zeros(16 * total_n as u64, "the SLOS level")?;
        self.ctx.write(&a, 0, &self.reals(&[1.0, 0.0])?);
        let level = self.ctx.pipe("slos_level", pw::<PSlos>())?;
        let cols: Vec<wgpu::Buffer> = photons
            .iter()
            .map(|&src| {
                let col: Vec<f64> = (0..m)
                    .flat_map(|r| [u[(r, src)].re, u[(r, src)].im])
                    .collect();
                self.upload_reals(&col, "a column of the unitary")
            })
            .collect::<Result<_>>()?;
        let mut rec = Recorder::new(&self.ctx);
        for k in 0..photons.len() {
            let total = table[m + k][k + 1] as usize;
            rec.launch_split(
                &level,
                &[&a, &b, &cols[k], &dev_b],
                256,
                total,
                SPLIT_FIRST,
                false,
                |t0, _| {
                    words(&PSlos {
                        bdim: bdim as u32,
                        m: m as u32,
                        k: (k + 1) as u32,
                        total: total as u32,
                        t0: t0 as u32,
                    })
                },
            )?;
            std::mem::swap(&mut a, &mut b);
        }
        let fact: Vec<f64> = (0..=n).map(lightsim_quantum::linalg::factorial).collect();
        let dev_f = self.upload_reals(&fact, "the factorials")?;
        let sfac = lightsim_quantum::linalg::occupation_factorial(s);
        let dev_inv = self.upload_reals(&[1.0 / sfac], "1 / prod s!")?;
        let fin = self.ctx.pipe("slos_finalize", pw::<PSlos>())?;
        rec.launch_split(
            &fin,
            &[&a, &b, &dev_b, &dev_f, &dev_inv],
            256,
            total_n,
            SPLIT_FIRST,
            false,
            |t0, _| {
                words(&PSlos {
                    bdim: bdim as u32,
                    m: m as u32,
                    k: n as u32,
                    total: total_n as u32,
                    t0: t0 as u32,
                })
            },
        )?;
        rec.finish()?;
        self.download_reals(&b, total_n)
    }

    /// [`Gpu::slos_probabilities`] with the levels and the probabilities in
    /// chunks (states beyond one storage binding).
    fn slos_probabilities_big(
        &self,
        u: &Mat,
        s: &[usize],
        table: &[Vec<u64>],
        total_n: u64,
    ) -> Result<Vec<f64>> {
        let m = u.nrows();
        let n: usize = s.iter().sum();
        let bdim = m + n + 1;
        let what = format!("SLOS state of {n} photons in {m} modes");
        let flat_b: Vec<u32> = table
            .iter()
            .flat_map(|row| row.iter().map(|&x| x.min(u32::MAX as u64) as u32))
            .collect();
        let dev_b = self.ctx.upload(&flat_b, "the binomial table")?;
        let photons: Vec<usize> = s
            .iter()
            .enumerate()
            .flat_map(|(j, &k)| std::iter::repeat_n(j, k))
            .collect();
        let mut a = self.big_zeros(total_n, 16, &what)?;
        let mut b = self.big_zeros(total_n, 16, &what)?;
        let prob = self.big_zeros(total_n, 8, &what)?;
        let sh = a.sh;
        self.ctx.write(&a.chunks[0], 0, &self.reals(&[1.0, 0.0])?);
        let pad_ro = self.ctx.zeros(16, "a placeholder")?;
        let pad_rw = self.ctx.zeros(16, "a placeholder")?;
        let level = self.ctx.pipe("slos_level_big", pw::<PSlosBig>())?;
        let cols: Vec<wgpu::Buffer> = photons
            .iter()
            .map(|&src| {
                let col: Vec<f64> = (0..m)
                    .flat_map(|r| [u[(r, src)].re, u[(r, src)].im])
                    .collect();
                self.upload_reals(&col, "a column of the unitary")
            })
            .collect::<Result<_>>()?;
        let mut rec = Recorder::new(&self.ctx);
        for k in 0..photons.len() {
            let total = table[m + k][k + 1] as usize;
            let mut binds = Self::big_binds(&a, &pad_ro);
            binds.extend(Self::big_binds(&b, &pad_rw));
            binds.push(&cols[k]);
            binds.push(&dev_b);
            rec.launch_split(&level, &binds, 256, total, SPLIT_FIRST, false, |t0, _| {
                words(&PSlosBig {
                    bdim: bdim as u32,
                    m: m as u32,
                    k: (k + 1) as u32,
                    total: total as u32,
                    sh,
                    t0: t0 as u32,
                })
            })?;
            std::mem::swap(&mut a, &mut b);
        }
        let fact: Vec<f64> = (0..=n).map(lightsim_quantum::linalg::factorial).collect();
        let dev_f = self.upload_reals(&fact, "the factorials")?;
        let sfac = lightsim_quantum::linalg::occupation_factorial(s);
        let dev_inv = self.upload_reals(&[1.0 / sfac], "1 / prod s!")?;
        let fin = self.ctx.pipe("slos_finalize_big", pw::<PSlosBig>())?;
        let mut binds = Self::big_binds(&a, &pad_ro);
        binds.extend(Self::big_binds(&prob, &pad_rw));
        binds.extend([&dev_b, &dev_f, &dev_inv]);
        rec.launch_split(
            &fin,
            &binds,
            256,
            total_n as usize,
            SPLIT_FIRST,
            false,
            |t0, _| {
                words(&PSlosBig {
                    bdim: bdim as u32,
                    m: m as u32,
                    k: n as u32,
                    total: total_n as u32,
                    sh,
                    t0: t0 as u32,
                })
            },
        )?;
        rec.finish()?;
        drop(a);
        drop(b);
        let w = self.big_download_words(&prob, 2, total_n)?;
        Ok(self.reals_to_f64(&w))
    }

    /// Exact hafnians (`loops = false`, diagonals ignored) or loop hafnians of
    /// many matrices of one size by the memoised sum over matchings (one
    /// workgroup per matrix). Double-single runs scale the matrices by a
    /// power of two (off-diagonal `4^-e`, diagonal `2^-e`; the loop hafnian
    /// scales by `2^-e n`).
    pub fn hafnian_batch(&self, mats: &[Mat], loops: bool) -> Result<Vec<C64>> {
        let Some(first) = mats.first() else {
            return Ok(vec![]);
        };
        let dim0 = first.nrows();
        if mats.iter().any(|m| m.nrows() != dim0 || m.ncols() != dim0) {
            bail!("hafnian_batch: matrices must be square and of one size");
        }
        if dim0 == 0 {
            return Ok(vec![C64::new(1.0, 0.0); mats.len()]);
        }
        if dim0 % 2 == 1 && !loops {
            return Ok(vec![C64::new(0.0, 0.0); mats.len()]);
        }
        let dim = dim0 + dim0 % 2;
        if dim > 32 {
            bail!("hafnian_batch: at most 32 vertices on the portable GPU backend");
        }
        let w = dim + 1;
        let mut binom = vec![0u64; w * w];
        for x in 0..w {
            binom[x * w] = 1;
            for y in 1..=x {
                binom[x * w + y] =
                    binom[(x - 1) * w + y - 1] + if y < x { binom[(x - 1) * w + y] } else { 0 };
            }
        }
        let mut level_off = vec![u32::MAX; w * w];
        let mut per_mat = 0u64;
        for st in 0..=dim {
            for k in 0..=(dim - st) {
                let reached = k + 2 * st >= dim && (loops || k + 2 * st == dim);
                if reached {
                    level_off[st * w + k] = per_mat as u32;
                    per_mat += binom[(dim - st) * w + k];
                }
            }
        }
        self.check_complex(
            per_mat,
            &format!("hafnian scratch of a {dim}-vertex matrix"),
        )?;
        let mut flat: Vec<f64> = Vec::with_capacity(2 * dim * dim * mats.len());
        let mut logs = Vec::with_capacity(mats.len());
        for m in mats {
            let mut e = 0i32;
            if self.precision() == Precision::Ds {
                let (mut off, mut diag) = (0f64, 0f64);
                for i in 0..dim0 {
                    for j in 0..dim0 {
                        if i == j {
                            diag = diag.max(m[(i, j)].norm());
                        } else {
                            off = off.max(m[(i, j)].norm());
                        }
                    }
                }
                e = ceil_log2(off).div_euclid(2) + (ceil_log2(off).rem_euclid(2));
                if loops {
                    e = e.max(ceil_log2(diag));
                }
            }
            let (so, sd) = (pow2(-2 * e), pow2(-e));
            for i in 0..dim {
                for j in 0..dim {
                    let z = if i < dim0 && j < dim0 {
                        if i == j {
                            if loops {
                                m[(i, j)] * sd
                            } else {
                                C64::new(0.0, 0.0)
                            }
                        } else {
                            m[(i, j)] * so
                        }
                    } else if i == j {
                        C64::new(sd, 0.0)
                    } else {
                        C64::new(0.0, 0.0)
                    };
                    flat.push(z.re);
                    flat.push(z.im);
                }
            }
            logs.push(e * dim as i32);
        }
        let binom32: Vec<u32> = binom
            .iter()
            .map(|&x| x.min(u32::MAX as u64) as u32)
            .collect();
        let dev_binom = self.ctx.upload(&binom32, "the binomial table")?;
        let dev_off = self.ctx.upload(&level_off, "the level offsets")?;
        // scratch of at most 1 GiB per launch (as CUDA does)
        let chunk = ((1usize << 30) / (16 * per_mat as usize)).clamp(1, mats.len());
        let scratch = self
            .ctx
            .zeros(16 * (chunk as u64) * per_mat, "the hafnian scratch")?;
        let pipe = self.ctx.pipe("haf_matchings_batch", pw::<PHaf>())?;
        let mut res = Vec::with_capacity(mats.len());
        for c0 in (0..mats.len()).step_by(chunk) {
            let cnt = chunk.min(mats.len() - c0);
            let dev_m = self.upload_reals(
                &flat[2 * dim * dim * c0..2 * dim * dim * (c0 + cnt)],
                "the matrices",
            )?;
            let out = self.ctx.zeros(16 * cnt as u64, "the hafnians")?;
            let groups = if cnt <= 65535 {
                [cnt as u32, 1, 1]
            } else {
                [65535, cnt.div_ceil(65535) as u32, 1]
            };
            let mut rec = Recorder::new(&self.ctx);
            rec.dispatch(
                &pipe,
                &[&dev_m, &dev_binom, &dev_off, &scratch, &out],
                &words(&PHaf {
                    n: dim as u32,
                    loops: loops as u32,
                    count: cnt as u32,
                    per_mat: per_mat as u32,
                }),
                groups,
            )?;
            rec.finish()?;
            let v = self.download_complex(&out, cnt)?;
            for (k, z) in v.into_iter().enumerate() {
                let r = z * pow2(logs[c0 + k]);
                if !(r.re.is_finite() && r.im.is_finite()) {
                    bail!("hafnian_batch: a result is not finite");
                }
                res.push(r);
            }
        }
        Ok(res)
    }

    /// Permanents with repeated rows and columns of many same-shape items
    /// (one item per thread, Glynn's formula with multiplicities).
    pub fn permanent_repeated_batch(
        &self,
        items: &[(Mat, Vec<usize>, Vec<usize>)],
    ) -> Result<Vec<C64>> {
        let Some((a0, _, _)) = items.first() else {
            return Ok(vec![]);
        };
        let (m, q) = (a0.nrows(), a0.ncols());
        if m > 32
            || q > 32
            || items
                .iter()
                .any(|(a, r, c)| a.nrows() != m || a.ncols() != q || r.len() != m || c.len() != q)
        {
            bail!("permanent_repeated_batch: items of one shape, at most 32 x 32");
        }
        let mut totals = Vec::with_capacity(items.len());
        for (_, r, c) in items {
            let n: usize = r.iter().sum();
            if n != c.iter().sum::<usize>() {
                bail!("permanent_repeated_batch: row and column totals differ");
            }
            totals.push(n);
        }
        self.check_complex((m * q * items.len()) as u64, "the batch of matrices")?;
        let w = items
            .iter()
            .flat_map(|(_, r, _)| r.iter())
            .copied()
            .max()
            .unwrap_or(0)
            + 1;
        let binom: Vec<f64> = (0..w * w)
            .map(|f| lightsim_quantum::linalg::binomial(f / w, f % w))
            .collect();
        let mut flat: Vec<f64> = Vec::with_capacity(2 * m * q * items.len());
        let mut logs = Vec::with_capacity(items.len());
        for (a, r, c) in items {
            let (ms, l) = self.scaled_columns_w(a, r, c);
            flat.extend(interleave(&ms));
            logs.push(l);
        }
        let rows: Vec<u32> = items
            .iter()
            .flat_map(|(_, r, _)| r.iter().map(|&x| x as u32))
            .collect();
        let cols: Vec<u32> = items
            .iter()
            .flat_map(|(_, _, c)| c.iter().map(|&x| x as u32))
            .collect();
        let dev_m = self.upload_reals(&flat, "the matrices")?;
        let dev_r = self.ctx.upload(&rows, "the row multiplicities")?;
        let dev_c = self.ctx.upload(&cols, "the column multiplicities")?;
        let dev_b = self.upload_reals(&binom, "the binomial table")?;
        let out = self.ctx.zeros(16 * items.len() as u64, "the permanents")?;
        let pipe = self.ctx.pipe("perm_rep_batch", pw::<PRep>())?;
        let mut rec = Recorder::new(&self.ctx);
        rec.dispatch(
            &pipe,
            &[&dev_m, &dev_r, &dev_c, &dev_b, &out],
            &words(&PRep {
                m: m as u32,
                q: q as u32,
                count: items.len() as u32,
                w: w as u32,
            }),
            groups_1d(items.len(), 64),
        )?;
        rec.finish()?;
        let v = self.download_complex(&out, items.len())?;
        Ok(v.into_iter()
            .zip(&totals)
            .zip(logs)
            .map(|((z, &n), l)| {
                if n == 0 {
                    C64::new(1.0, 0.0)
                } else {
                    z * pow2(l - (n as i32 - 1))
                }
            })
            .collect())
    }

    /// Photon-number probabilities of many patterns of one Gaussian state:
    /// the patterns' loop-hafnian matrices grouped by size and evaluated by
    /// [`Gpu::hafnian_batch`].
    pub fn pnr_probabilities(
        &self,
        g: &lightsim_quantum::gaussian::Gaussian,
        patterns: &[Vec<usize>],
    ) -> Result<Vec<f64>> {
        lightsim_quantum::device::pnr_probabilities(self, g, patterns)
    }

    /// The level order of a box (cached).
    pub fn level_order(&self, cutoffs: &[usize]) -> Result<std::rc::Rc<LevelOrder>> {
        if let Some(o) = self.orders.borrow().get(cutoffs) {
            return Ok(o.clone());
        }
        let total = cutoffs
            .iter()
            .try_fold(1usize, |a, &c| a.checked_mul(c))
            .filter(|&t| (t as u64) < MAX_COMPLEX)
            .ok_or_else(|| anyhow!("recurrence box too large for the portable GPU kernels (at most 2^30 amplitudes)"))?;
        let (order, offsets) = lightsim_quantum::device::level_order(cutoffs, total);
        let o = std::rc::Rc::new(LevelOrder {
            order: self.ctx.upload(&order, "the level order")?,
            offsets,
            total,
        });
        self.orders.borrow_mut().insert(cutoffs.to_vec(), o.clone());
        Ok(o)
    }

    /// Fock amplitudes of `c exp(z^T A z / 2 + b^T z)` in the box `cutoffs`
    /// (at most 16 dimensions), by the recurrence level by level on the GPU;
    /// returns the entries at the flat row-major indices `idx` and keeps the
    /// box on the device for [`Gpu::recurrence_grad`]. Double-single runs
    /// start the recurrence from 1 (it is linear in `c`) and multiply by `c`
    /// on the host.
    pub fn recurrence(
        &self,
        a: &Mat,
        b: &[C64],
        c: C64,
        cutoffs: &[usize],
        idx: &[usize],
    ) -> Result<RecurrenceRun> {
        let d = cutoffs.len();
        if d == 0 || d > 16 || a.shape() != (d, d) || b.len() != d || cutoffs.contains(&0) {
            bail!("GPU recurrence: 1 to 16 dimensions, A d x d, b of length d");
        }
        let order = self.level_order(cutoffs)?;
        let total = order.total;
        let one = self.fits_one(total as u64);
        if idx.iter().any(|&f| f >= total) {
            bail!("GPU recurrence: index outside the box");
        }
        let mut stride = vec![1u32; d];
        for k in (0..d.saturating_sub(1)).rev() {
            stride[k] = stride[k + 1] * cutoffs[k + 1] as u32;
        }
        let maxc = *cutoffs.iter().max().unwrap();
        let sq: Vec<f64> = (0..=maxc).map(|k| (k as f64).sqrt()).collect();
        let isq: Vec<f64> = (0..=maxc)
            .map(|k| if k == 0 { 0.0 } else { 1.0 / (k as f64).sqrt() })
            .collect();
        let cut: Vec<u32> = cutoffs.iter().map(|&k| k as u32).collect();
        let dev_scale = if self.precision() == Precision::Ds {
            C64::new(1.0, 0.0)
        } else {
            c
        };
        let psi = if one {
            Arr::One(self.ctx.zeros(16 * total as u64, "the recurrence box")?)
        } else {
            Arr::Big(self.big_zeros(total as u64, 16, "the recurrence box")?)
        };
        let first = match &psi {
            Arr::One(b) => b,
            Arr::Big(b) => &b.chunks[0],
        };
        self.ctx
            .write(first, 0, &self.reals(&[dev_scale.re, dev_scale.im])?);
        // placeholders for the chunks a big box does not use
        let pad_rw = self.ctx.zeros(16, "a placeholder")?;
        let dev_a = self.upload_reals(&interleave(a), "A")?;
        let bflat: Vec<f64> = b.iter().flat_map(|z| [z.re, z.im]).collect();
        let dev_b = self.upload_reals(&bflat, "b")?;
        let dev_cut = self.ctx.upload(&cut, "the cutoffs")?;
        let dev_stride = self.ctx.upload(&stride, "the strides")?;
        let dev_sq = self.upload_reals(&sq, "sqrt table")?;
        let dev_isq = self.upload_reals(&isq, "1 / sqrt table")?;
        let level = if one {
            self.ctx.pipe("rec_level", pw::<PRec>())?
        } else {
            self.ctx.pipe("rec_level_big", pw::<PRecBig>())?
        };
        let mut rec = Recorder::new(&self.ctx);
        for l in 1..order.offsets.len() - 1 {
            let (off, end) = (order.offsets[l], order.offsets[l + 1]);
            if end == off {
                continue;
            }
            let count = (end - off) as usize;
            let rest = [
                &order.order,
                &dev_cut,
                &dev_stride,
                &dev_a,
                &dev_b,
                &dev_sq,
                &dev_isq,
            ];
            match &psi {
                Arr::One(p) => {
                    let mut binds = vec![p];
                    binds.extend(rest);
                    rec.launch_split(&level, &binds, 256, count, SPLIT_FIRST, false, |t0, cnt| {
                        words(&PRec {
                            off: (off as usize + t0) as u32,
                            count: cnt as u32,
                            d: d as u32,
                        })
                    })?;
                }
                Arr::Big(bg) => {
                    let mut binds = Self::big_binds(bg, &pad_rw);
                    binds.extend(rest);
                    rec.launch_split(&level, &binds, 256, count, SPLIT_FIRST, false, |t0, cnt| {
                        words(&PRecBig {
                            off: (off as usize + t0) as u32,
                            count: cnt as u32,
                            d: d as u32,
                            sh: bg.sh,
                        })
                    })?;
                }
            }
        }
        let idx32: Vec<u32> = idx.iter().map(|&f| f as u32).collect();
        let mut values = vec![];
        if !idx32.is_empty() {
            let dev_idx = self.ctx.upload(&idx32, "the indices")?;
            let out = self.ctx.zeros(16 * idx32.len() as u64, "the amplitudes")?;
            let n = idx32.len() as u32;
            match &psi {
                Arr::One(p) => {
                    let take = self.ctx.pipe("rec_take", pw::<PRec>())?;
                    rec.dispatch(
                        &take,
                        &[p, &dev_idx, &out],
                        &words(&PRec {
                            off: 0,
                            count: n,
                            d: d as u32,
                        }),
                        groups_1d(idx32.len(), 256),
                    )?;
                }
                Arr::Big(bg) => {
                    let take = self.ctx.pipe("rec_take_big", pw::<PRecBig>())?;
                    let pad_ro = self.ctx.zeros(16, "a placeholder")?;
                    let mut binds = Self::big_binds(bg, &pad_ro);
                    binds.extend([&dev_idx, &out]);
                    rec.dispatch(
                        &take,
                        &binds,
                        &words(&PRecBig {
                            off: 0,
                            count: n,
                            d: d as u32,
                            sh: bg.sh,
                        }),
                        groups_1d(idx32.len(), 256),
                    )?;
                }
            }
            rec.finish()?;
            let factor = c / dev_scale;
            values = self
                .download_complex(&out, idx32.len())?
                .into_iter()
                .map(|z| z * factor)
                .collect();
            if values
                .iter()
                .any(|z| !(z.re.is_finite() && z.im.is_finite()))
            {
                bail!(
                    "GPU recurrence: amplitudes outside the {} range",
                    self.precision().describe()
                );
            }
        } else {
            rec.finish()?;
        }
        Ok(RecurrenceRun {
            psi,
            cut: dev_cut,
            stride: dev_stride,
            sq: dev_sq,
            d,
            c,
            dev_scale,
            idx: idx32,
            values,
        })
    }

    /// Backward pass of a [`Gpu::recurrence`]: for upstream gradients `g` on
    /// the returned entries, `(g_A, g_b, g_c)` in the convention
    /// `dL/dRe + i dL/dIm` (only entries with a non-zero gradient are visited).
    pub fn recurrence_grad(&self, run: &RecurrenceRun, g: &[C64]) -> Result<(Mat, Vec<C64>, C64)> {
        let d = run.d;
        if g.len() != run.idx.len() {
            bail!("GPU recurrence gradient: one value per returned entry");
        }
        let mut gc = C64::new(0.0, 0.0);
        let mut nz_idx = vec![];
        let mut nz_g = vec![];
        for (k, gk) in g.iter().enumerate() {
            if gk.norm_sqr() > 0.0 {
                gc += (run.values[k] / run.c).conj() * gk;
                nz_idx.push(run.idx[k]);
                nz_g.push(*gk);
            }
        }
        let width = d + d * d;
        let mut acc = vec![C64::new(0.0, 0.0); width];
        let pipe = self.ctx.pipe("rec_grad", pw::<PRec>())?;
        // the device box is F / (c / dev_scale): its terms conj(F') g need conj(c / dev_scale)
        let factor = (run.c / run.dev_scale).conj();
        for (ci, gi) in nz_idx.chunks(1 << 16).zip(nz_g.chunks(1 << 16)) {
            let n = ci.len();
            let dev_i = self.ctx.upload(ci, "the indices")?;
            let gflat: Vec<f64> = gi.iter().flat_map(|z| [z.re, z.im]).collect();
            let dev_g = self.upload_reals(&gflat, "the upstream gradients")?;
            let out = self
                .ctx
                .zeros(16 * (n * width) as u64, "the gradient terms")?;
            let mut rec = Recorder::new(&self.ctx);
            let rest = [&dev_i, &dev_g, &run.cut, &run.stride, &run.sq, &out];
            match &run.psi {
                Arr::One(p) => {
                    let mut binds = vec![p];
                    binds.extend(rest);
                    rec.dispatch(
                        &pipe,
                        &binds,
                        &words(&PRec {
                            off: 0,
                            count: n as u32,
                            d: d as u32,
                        }),
                        groups_1d(n, 128),
                    )?;
                }
                Arr::Big(bg) => {
                    let pipe = self.ctx.pipe("rec_grad_big", pw::<PRecBig>())?;
                    let pad_ro = self.ctx.zeros(16, "a placeholder")?;
                    let mut binds = Self::big_binds(bg, &pad_ro);
                    binds.extend(rest);
                    rec.dispatch(
                        &pipe,
                        &binds,
                        &words(&PRecBig {
                            off: 0,
                            count: n as u32,
                            d: d as u32,
                            sh: bg.sh,
                        }),
                        groups_1d(n, 128),
                    )?;
                }
            }
            rec.finish()?;
            let h = self.download_complex(&out, n * width)?;
            for k in 0..n {
                for w in 0..width {
                    acc[w] += h[k * width + w] * factor;
                }
            }
        }
        let gb = acc[..d].to_vec();
        let ga = Mat::from_fn(d, d, |i, j| acc[d + i * d + j]);
        Ok((ga, gb, gc))
    }

    /// Peak multiply-add rates of the device in flop/s (an FMA counts two):
    /// `(name, rate)` for f32, and f64 or double-single (a double-single
    /// multiply-add counts two operations).
    pub fn fma_rates(&self) -> Result<Vec<(&'static str, f64)>> {
        let threads: usize = 1 << 20;
        let mut out = vec![];
        let mut rate = |name: &'static str, iters: u32, chains: f64| -> Result<()> {
            let pipe = self.ctx.pipe(name, pw::<PRate>())?;
            let buf = self.ctx.zeros(8 * threads as u64, "the rate outputs")?;
            let flops = threads as f64 * iters as f64 * chains * 2.0;
            let mut best = f64::INFINITY;
            for _ in 0..4 {
                let t = std::time::Instant::now();
                let mut rec = Recorder::new(&self.ctx);
                rec.dispatch(
                    &pipe,
                    &[&buf],
                    &words(&PRate {
                        iters,
                        seed: 0.5f32.to_bits(),
                    }),
                    groups_1d(threads, 256),
                )?;
                rec.finish()?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            out.push((name, flops / best));
            Ok(())
        };
        rate("fma_rate_sp", 2048, 8.0)?;
        match self.precision() {
            Precision::F64 => rate("fma_rate_dp", 256, 8.0)?,
            Precision::Ds => rate("fma_rate_ds", 256, 4.0)?,
        }
        Ok(out)
    }
}

impl lightsim_quantum::device::GpuDevice for Gpu {
    type Run = RecurrenceRun;
    fn name(&self) -> &str {
        &self.name
    }
    fn permanent(&self, a: &Mat) -> Result<C64> {
        Gpu::permanent(self, a)
    }
    fn permanent_batch(&self, mats: &[Mat]) -> Result<Vec<C64>> {
        Gpu::permanent_batch(self, mats)
    }
    fn permanent_repeated_batch(
        &self,
        items: &[(Mat, Vec<usize>, Vec<usize>)],
    ) -> Result<Vec<C64>> {
        Gpu::permanent_repeated_batch(self, items)
    }
    fn hafnian_batch(&self, mats: &[Mat], loops: bool) -> Result<Vec<C64>> {
        Gpu::hafnian_batch(self, mats, loops)
    }
    fn slos_probabilities(&self, u: &Mat, s: &[usize]) -> Result<Vec<f64>> {
        Gpu::slos_probabilities(self, u, s)
    }
    fn recurrence(
        &self,
        a: &Mat,
        b: &[C64],
        c: C64,
        cutoffs: &[usize],
        idx: &[usize],
    ) -> Result<RecurrenceRun> {
        Gpu::recurrence(self, a, b, c, cutoffs, idx)
    }
    fn run_values(run: &RecurrenceRun) -> &[C64] {
        &run.values
    }
    fn recurrence_grad(&self, run: &RecurrenceRun, g: &[C64]) -> Result<(Mat, Vec<C64>, C64)> {
        Gpu::recurrence_grad(self, run, g)
    }
}

/// The GPU as the recurrence backend of the differentiable layer
/// ([`lightsim_quantum::diff::fock::set_recurrence_backend`]).
pub type GpuRecurrence = lightsim_quantum::device::GpuRecurrence<Gpu>;

/// Register a device as this thread's recurrence backend for boxes of at
/// least `min_amplitudes` amplitudes.
pub fn use_for_recurrence(spec: &DeviceSpec, min_amplitudes: usize) -> Result<()> {
    let g = std::rc::Rc::new(Gpu::new(spec)?);
    lightsim_quantum::diff::fock::set_recurrence_backend(
        Some(std::rc::Rc::new(lightsim_quantum::device::GpuRecurrence(g))),
        min_amplitudes,
    );
    Ok(())
}
