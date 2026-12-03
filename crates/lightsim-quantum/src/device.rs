//! The host-side logic the GPU backends share (`lightsim-quantum-cuda`,
//! `lightsim-quantum-wgpu`): the operations each backend runs on its device
//! ([`GpuDevice`]), and what is built from them on the host: output
//! distributions, photon-number probabilities, the level order of a
//! recurrence box and the recurrence backend of the differentiable layer
//! ([`GpuRecurrence`]). The GPU validation cases built on the same trait are
//! in [`crate::validate::gpu`].

use crate::fock::{Config, configs};
use crate::{C64, Mat};
use anyhow::Result;
use std::rc::Rc;

/// The device operations of a GPU backend.
pub trait GpuDevice {
    /// A recurrence evaluated on the device, kept there for the backward pass.
    type Run;
    /// The device's name, as the backend reports it.
    fn name(&self) -> &str;
    /// Permanent of a square matrix.
    fn permanent(&self, a: &Mat) -> Result<C64>;
    /// Permanents of many square matrices of one size.
    fn permanent_batch(&self, mats: &[Mat]) -> Result<Vec<C64>>;
    /// Permanents with repeated rows and columns (matrix, row and column
    /// multiplicities).
    fn permanent_repeated_batch(&self, items: &[(Mat, Vec<usize>, Vec<usize>)])
    -> Result<Vec<C64>>;
    /// Hafnians (or loop hafnians) of many symmetric matrices of one size.
    fn hafnian_batch(&self, mats: &[Mat], loops: bool) -> Result<Vec<C64>>;
    /// SLOS output probabilities of the input occupation `s` through `u`.
    fn slos_probabilities(&self, u: &Mat, s: &[usize]) -> Result<Vec<f64>>;
    /// Fock amplitudes of `c exp(z^T A z / 2 + b^T z)` in the box `cutoffs`
    /// at the flat row-major indices `idx`.
    fn recurrence(
        &self,
        a: &Mat,
        b: &[C64],
        c: C64,
        cutoffs: &[usize],
        idx: &[usize],
    ) -> Result<Self::Run>;
    /// The requested amplitudes of a run, in the order of the indices.
    fn run_values(run: &Self::Run) -> &[C64];
    /// Gradient of a real loss with respect to (A, b, c), given its
    /// gradient `g` with respect to the returned amplitudes.
    fn recurrence_grad(&self, run: &Self::Run, g: &[C64]) -> Result<(Mat, Vec<C64>, C64)>;
}

/// Output distribution of the input occupation `s` through a lossless
/// interferometer `u` (every N-photon output pattern), batched in groups of
/// at most `chunk` permanents to bound device memory.
pub fn distribution<G: GpuDevice + ?Sized>(
    gpu: &G,
    u: &Mat,
    s: &[usize],
    chunk: usize,
) -> Result<Vec<(Config, f64)>> {
    let n: usize = s.iter().sum();
    let cols: Vec<usize> = s
        .iter()
        .enumerate()
        .flat_map(|(j, &k)| std::iter::repeat_n(j, k))
        .collect();
    let sfac = crate::linalg::occupation_factorial(s);
    let outs = configs(u.nrows(), n);
    let mut res = Vec::with_capacity(outs.len());
    for block in outs.chunks(chunk.max(1)) {
        let mats: Vec<Mat> = block
            .iter()
            .map(|t| {
                let rows: Vec<usize> = t
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &k)| std::iter::repeat_n(i, k))
                    .collect();
                crate::linalg::submatrix(u, &rows, &cols)
            })
            .collect();
        let perms = if n >= 2 {
            gpu.permanent_batch(&mats)?
        } else {
            mats.iter().map(|m| m[(0, 0)]).collect()
        };
        for (t, p) in block.iter().zip(perms) {
            let tfac = crate::linalg::occupation_factorial(t);
            res.push((t.clone(), p.norm_sqr() / (sfac * tfac)));
        }
    }
    Ok(res)
}

/// Photon-number probabilities of many patterns of one Gaussian state: the
/// patterns' loop-hafnian matrices ([`crate::gaussian::Gaussian::pnr_inputs`])
/// grouped by size and evaluated by [`GpuDevice::hafnian_batch`].
pub fn pnr_probabilities<G: GpuDevice + ?Sized>(
    gpu: &G,
    g: &crate::gaussian::Gaussian,
    patterns: &[Vec<usize>],
) -> Result<Vec<f64>> {
    let inp = g.pnr_inputs(patterns)?;
    let mut by_size: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
    for (i, it) in inp.items.iter().enumerate() {
        for (k, m) in it.mats.iter().enumerate() {
            by_size.entry(m.nrows()).or_default().push((i, k));
        }
    }
    let mut lh = vec![C64::new(1.0, 0.0); inp.items.len()];
    for (_, ids) in by_size {
        let mats: Vec<Mat> = ids
            .iter()
            .map(|&(i, k)| inp.items[i].mats[k].clone())
            .collect();
        let vals = gpu.hafnian_batch(&mats, true)?;
        for (&(i, _), v) in ids.iter().zip(vals) {
            lh[i] *= v;
        }
    }
    Ok(inp
        .items
        .iter()
        .zip(lh)
        .map(|(it, l)| (inp.prefactor * l).re / it.factorial)
        .collect())
}

/// The level order of a recurrence box of `total` amplitudes (the product
/// of `cutoffs`): the flat indices sorted by level (the sum of the
/// multi-index), and the offset of each level in that list (one more entry
/// than levels).
pub fn level_order(cutoffs: &[usize], total: usize) -> (Vec<u32>, Vec<u64>) {
    let levels: usize = cutoffs.iter().map(|c| c - 1).sum::<usize>() + 1;
    // level of every flat index by an odometer, then a counting sort
    let d = cutoffs.len();
    let mut lev = vec![0u16; total];
    let mut idx = vec![0usize; d];
    let mut l = 0usize;
    for f in 1..total {
        let mut k = d;
        while k > 0 {
            k -= 1;
            idx[k] += 1;
            l += 1;
            if idx[k] < cutoffs[k] {
                break;
            }
            l -= cutoffs[k];
            idx[k] = 0;
        }
        lev[f] = l as u16;
    }
    let mut offsets = vec![0u64; levels + 1];
    for &v in &lev {
        offsets[v as usize + 1] += 1;
    }
    for i in 0..levels {
        offsets[i + 1] += offsets[i];
    }
    let mut fill = offsets.clone();
    let mut order = vec![0u32; total];
    for (f, &v) in lev.iter().enumerate() {
        order[fill[v as usize] as usize] = f as u32;
        fill[v as usize] += 1;
    }
    (order, offsets)
}

/// A GPU as the recurrence backend of the differentiable layer
/// ([`crate::diff::fock::set_recurrence_backend`]).
pub struct GpuRecurrence<G>(pub Rc<G>);

impl<G: GpuDevice + 'static> crate::diff::fock::RecurrenceBackend for GpuRecurrence<G> {
    fn slice(
        &self,
        a: &Mat,
        b: &[C64],
        c: C64,
        cutoffs: &[usize],
        idx: &[usize],
    ) -> crate::Result<(Vec<C64>, crate::diff::fock::SliceGrad)> {
        let run = self
            .0
            .recurrence(a, b, c, cutoffs, idx)
            .map_err(|e| crate::Error::Numerical(format!("GPU recurrence: {e}")))?;
        let vals = G::run_values(&run).to_vec();
        let gpu = self.0.clone();
        let run = Rc::new(run);
        Ok((
            vals,
            Box::new(move |g: &[C64]| {
                gpu.recurrence_grad(&run, g)
                    .map_err(|e| crate::Error::Numerical(format!("GPU recurrence gradient: {e}")))
            }),
        ))
    }
    fn name(&self) -> String {
        format!("GPU ({})", self.0.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_order_sorts_by_level() {
        let cut = [3usize, 2, 4];
        let total = 24;
        let (order, offsets) = level_order(&cut, total);
        assert_eq!(offsets.len(), (2 + 1 + 3 + 1) + 1);
        assert_eq!(*offsets.last().unwrap() as usize, total);
        let level = |f: usize| f / 8 + (f / 4) % 2 + f % 4;
        for w in 0..offsets.len() - 1 {
            let lv: Vec<usize> = order[offsets[w] as usize..offsets[w + 1] as usize]
                .iter()
                .map(|&f| level(f as usize))
                .collect();
            assert!(lv.iter().all(|&l| l == w));
            // ascending flat index within a level
            assert!(
                order[offsets[w] as usize..offsets[w + 1] as usize]
                    .windows(2)
                    .all(|p| p[0] < p[1])
            );
        }
    }
}
