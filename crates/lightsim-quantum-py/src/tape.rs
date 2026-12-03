//! `lightsim_quantum._core.Tape`: the reverse-mode tape of
//! `lightsim_quantum::diff` for Python. Nodes and Gaussian states are
//! integer handles; `lightsim_quantum.diff` wraps them in classes.

use crate::{cmat, err, rmat, to_numpy};
use lightsim_quantum::C64;
use lightsim_quantum::diff::fock as df;
use lightsim_quantum::diff::gaussian::{self as dg, GState};
use lightsim_quantum::diff::gkp as dk;
use lightsim_quantum::diff::lcg::{self as dl, GSum};
use lightsim_quantum::diff::{Tape, Var};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(unsendable, name = "Tape", module = "lightsim_quantum._core")]
pub struct PyTape {
    t: Tape,
    states: Vec<GState>,
    sums: Vec<GSum>,
}

impl PyTape {
    fn v(&self, i: usize) -> PyResult<Var> {
        if i < self.t.len() {
            Ok(Var(i))
        } else {
            Err(PyValueError::new_err(format!("no node {i} on this tape")))
        }
    }
    fn s(&self, i: usize) -> PyResult<GState> {
        self.states
            .get(i)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("no state {i} on this tape")))
    }
    fn add_state(&mut self, s: GState) -> usize {
        self.states.push(s);
        self.states.len() - 1
    }
    fn g(&self, i: usize) -> PyResult<GSum> {
        self.sums
            .get(i)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("no sum {i} on this tape")))
    }
    fn add_sum(&mut self, g: GSum) -> usize {
        self.sums.push(g);
        self.sums.len() - 1
    }
    fn same_shape(&self, a: Var, b: Var, what: &str) -> PyResult<()> {
        if self.t.shape(a) != self.t.shape(b) {
            return Err(PyValueError::new_err(format!(
                "{what}: shapes {:?} and {:?} differ",
                self.t.shape(a),
                self.t.shape(b)
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyTape {
    #[new]
    fn new() -> Self {
        PyTape {
            t: Tape::new(),
            states: vec![],
            sums: vec![],
        }
    }

    /// One-argument operation by name: neg, transpose, adjoint, conj, re,
    /// im, abs2, sum, trace, exp, ln, sqrt, recip, sin, cos, sinh, cosh, diag.
    fn op1(&self, name: &str, a: usize) -> PyResult<usize> {
        let a = self.v(a)?;
        let t = &self.t;
        let v = match name {
            "neg" => t.neg(a),
            "transpose" => t.transpose(a),
            "adjoint" => t.adjoint(a),
            "conj" => t.conj(a),
            "re" => t.re(a),
            "im" => t.im(a),
            "abs2" => t.abs2(a),
            "sum" => t.sum(a),
            "trace" => t.trace(a),
            "exp" => t.exp(a),
            "ln" => t.ln(a),
            "sqrt" => t.sqrt(a),
            "recip" => t.recip(a),
            "sin" => t.sin(a),
            "cos" => t.cos(a),
            "sinh" => t.sinh(a),
            "cosh" => t.cosh(a),
            "diag" => {
                if t.shape(a).1 != 1 {
                    return Err(PyValueError::new_err("diag: a column is needed"));
                }
                t.diag(a)
            }
            _ => return Err(PyValueError::new_err(format!("unknown operation {name}"))),
        };
        Ok(v.0)
    }

    /// Number of nodes.
    fn __len__(&self) -> usize {
        self.t.len()
    }

    /// A new input node from a complex 2-D array.
    fn var(&self, a: PyReadonlyArray2<C64>) -> usize {
        self.t.var(cmat(&a)).0
    }

    /// A real scalar input.
    fn real(&self, x: f64) -> usize {
        self.t.real(x).0
    }

    /// A complex scalar input.
    fn complex(&self, z: C64) -> usize {
        self.t.complex(z).0
    }

    /// Value of a node (complex 2-D array).
    fn value<'py>(&self, py: Python<'py>, a: usize) -> PyResult<Bound<'py, PyAny>> {
        to_numpy(py, &self.t.val(self.v(a)?))
    }

    /// Shape of a node.
    fn shape(&self, a: usize) -> PyResult<(usize, usize)> {
        Ok(self.t.shape(self.v(a)?))
    }

    fn add(&self, a: usize, b: usize) -> PyResult<usize> {
        let (a, b) = (self.v(a)?, self.v(b)?);
        self.same_shape(a, b, "add")?;
        Ok(self.t.add(a, b).0)
    }

    fn sub(&self, a: usize, b: usize) -> PyResult<usize> {
        let (a, b) = (self.v(a)?, self.v(b)?);
        self.same_shape(a, b, "sub")?;
        Ok(self.t.sub(a, b).0)
    }

    fn hadamard(&self, a: usize, b: usize) -> PyResult<usize> {
        let (a, b) = (self.v(a)?, self.v(b)?);
        self.same_shape(a, b, "hadamard")?;
        Ok(self.t.hadamard(a, b).0)
    }

    /// Matrix product.
    fn mul(&self, a: usize, b: usize) -> PyResult<usize> {
        let (a, b) = (self.v(a)?, self.v(b)?);
        if self.t.shape(a).1 != self.t.shape(b).0 {
            return Err(PyValueError::new_err(format!(
                "matmul: shapes {:?} and {:?}",
                self.t.shape(a),
                self.t.shape(b)
            )));
        }
        Ok(self.t.mul(a, b).0)
    }

    /// Scalar node times matrix node.
    fn smul(&self, s: usize, a: usize) -> PyResult<usize> {
        let (s, a) = (self.v(s)?, self.v(a)?);
        if self.t.shape(s) != (1, 1) {
            return Err(PyValueError::new_err(
                "smul: first argument must be a scalar",
            ));
        }
        Ok(self.t.smul(s, a).0)
    }

    /// Quotient of two scalars.
    fn div(&self, a: usize, b: usize) -> PyResult<usize> {
        let (a, b) = (self.v(a)?, self.v(b)?);
        if self.t.shape(b) != (1, 1) {
            return Err(PyValueError::new_err("div: the divisor must be a scalar"));
        }
        Ok(self.t.div(a, b).0)
    }

    fn scale(&self, a: usize, c: C64) -> PyResult<usize> {
        Ok(self.t.scale(self.v(a)?, c).0)
    }

    fn powf(&self, a: usize, p: f64) -> PyResult<usize> {
        Ok(self.t.powf(self.v(a)?, p).0)
    }

    fn add_const(&self, a: usize, k: PyReadonlyArray2<C64>) -> PyResult<usize> {
        let a = self.v(a)?;
        let k = cmat(&k);
        if k.shape() != self.t.shape(a) {
            return Err(PyValueError::new_err("add_const: shapes differ"));
        }
        Ok(self.t.add_const(a, &k).0)
    }

    fn lmul_const(&self, k: PyReadonlyArray2<C64>, a: usize) -> PyResult<usize> {
        let a = self.v(a)?;
        let k = cmat(&k);
        if k.ncols() != self.t.shape(a).0 {
            return Err(PyValueError::new_err("lmul_const: shapes"));
        }
        Ok(self.t.lmul_const(&k, a).0)
    }

    fn rmul_const(&self, a: usize, k: PyReadonlyArray2<C64>) -> PyResult<usize> {
        let a = self.v(a)?;
        let k = cmat(&k);
        if k.nrows() != self.t.shape(a).1 {
            return Err(PyValueError::new_err("rmul_const: shapes"));
        }
        Ok(self.t.rmul_const(a, &k).0)
    }

    fn hadamard_const(&self, a: usize, k: PyReadonlyArray2<C64>) -> PyResult<usize> {
        let a = self.v(a)?;
        let k = cmat(&k);
        if k.shape() != self.t.shape(a) {
            return Err(PyValueError::new_err("hadamard_const: shapes differ"));
        }
        Ok(self.t.hadamard_const(a, &k).0)
    }

    fn inverse(&self, a: usize) -> PyResult<usize> {
        Ok(self.t.inverse(self.v(a)?).map_err(err)?.0)
    }

    fn logdet(&self, a: usize) -> PyResult<usize> {
        Ok(self.t.logdet(self.v(a)?).map_err(err)?.0)
    }

    fn sqrtm(&self, a: usize) -> PyResult<usize> {
        Ok(self.t.sqrtm(self.v(a)?).map_err(err)?.0)
    }

    fn gather(&self, a: usize, rows: Vec<usize>, cols: Vec<usize>) -> PyResult<usize> {
        let a = self.v(a)?;
        let (r, c) = self.t.shape(a);
        if rows.iter().any(|&i| i >= r) || cols.iter().any(|&j| j >= c) {
            return Err(PyValueError::new_err("gather: index out of range"));
        }
        Ok(self.t.gather(a, &rows, &cols).0)
    }

    fn take(&self, a: usize, flat: Vec<usize>) -> PyResult<usize> {
        let a = self.v(a)?;
        let (r, c) = self.t.shape(a);
        if flat.iter().any(|&i| i >= r * c) {
            return Err(PyValueError::new_err("take: index out of range"));
        }
        Ok(self.t.take(a, &flat).0)
    }

    fn reshape(&self, a: usize, rows: usize, cols: usize) -> PyResult<usize> {
        let a = self.v(a)?;
        let (r, c) = self.t.shape(a);
        if r * c != rows * cols {
            return Err(PyValueError::new_err("reshape: sizes differ"));
        }
        Ok(self.t.reshape(a, rows, cols).0)
    }

    /// Block matrix from a grid of nodes.
    fn blocks(&self, grid: Vec<Vec<usize>>) -> PyResult<usize> {
        let g: Vec<Vec<Var>> = grid
            .iter()
            .map(|row| row.iter().map(|&i| self.v(i)).collect::<PyResult<Vec<_>>>())
            .collect::<PyResult<_>>()?;
        Ok(self.t.blocks(&g).0)
    }

    /// Vector-Jacobian product: gradients of `sum_k Re <seed_k, output_k>`
    /// with respect to `wrt` (convention `dL/dRe + i dL/dIm`).
    fn backward<'py>(
        &self,
        py: Python<'py>,
        seeds: Vec<(usize, PyReadonlyArray2<C64>)>,
        wrt: Vec<usize>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let mut sd = vec![];
        for (i, a) in &seeds {
            let v = self.v(*i)?;
            let m = cmat(a);
            if m.shape() != self.t.shape(v) {
                return Err(PyValueError::new_err("backward: seed shape differs"));
            }
            sd.push((v, m));
        }
        let g = self.t.backward(&sd);
        wrt.iter()
            .map(|&i| to_numpy(py, &g.wrt(self.v(i)?)))
            .collect()
    }

    /// Gradient of the real part of a scalar node.
    fn grad<'py>(
        &self,
        py: Python<'py>,
        out: usize,
        wrt: Vec<usize>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let o = self.v(out)?;
        if self.t.shape(o) != (1, 1) {
            return Err(PyValueError::new_err("grad: the output must be a scalar"));
        }
        let g = self.t.grad(o);
        wrt.iter()
            .map(|&i| to_numpy(py, &g.wrt(self.v(i)?)))
            .collect()
    }

    // ------------------------------------------------------------- Gaussian

    /// Vacuum on `m` modes; returns a state handle.
    fn vacuum(&mut self, m: usize) -> usize {
        let s = GState::vacuum(&self.t, m);
        self.add_state(s)
    }

    /// State from covariance and means nodes.
    fn state(&mut self, cov: usize, means: usize) -> PyResult<usize> {
        let s = GState::new(&self.t, self.v(cov)?, self.v(means)?).map_err(err)?;
        Ok(self.add_state(s))
    }

    /// `(modes, cov node, means node)` of a state.
    fn state_parts(&self, s: usize) -> PyResult<(usize, usize, usize)> {
        let s = self.s(s)?;
        Ok((s.m, s.cov.0, s.means.0))
    }

    fn squeeze(&mut self, s: usize, mode: usize, r: usize, phi: usize) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[mode])?;
        let o = dg::squeeze(&self.t, &st, mode, self.v(r)?, self.v(phi)?).map_err(err)?;
        Ok(self.add_state(o))
    }

    fn two_mode_squeeze(
        &mut self,
        s: usize,
        i: usize,
        j: usize,
        r: usize,
        phi: usize,
    ) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[i, j])?;
        let o = dg::two_mode_squeeze(&self.t, &st, i, j, self.v(r)?, self.v(phi)?).map_err(err)?;
        Ok(self.add_state(o))
    }

    fn rotate(&mut self, s: usize, mode: usize, theta: usize) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[mode])?;
        let o = dg::rotate(&self.t, &st, mode, self.v(theta)?).map_err(err)?;
        Ok(self.add_state(o))
    }

    fn displace(&mut self, s: usize, mode: usize, alpha: usize) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[mode])?;
        let o = dg::displace(&self.t, &st, mode, self.v(alpha)?);
        Ok(self.add_state(o))
    }

    fn interferometer(&mut self, s: usize, modes: Vec<usize>, u: usize) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &modes)?;
        let o = dg::interferometer(&self.t, &st, &modes, self.v(u)?).map_err(err)?;
        Ok(self.add_state(o))
    }

    fn beamsplitter(
        &mut self,
        s: usize,
        i: usize,
        j: usize,
        theta: usize,
        phi: usize,
    ) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[i, j])?;
        let o = dg::beamsplitter(&self.t, &st, i, j, self.v(theta)?, self.v(phi)?).map_err(err)?;
        Ok(self.add_state(o))
    }

    #[pyo3(signature = (s, modes, tm, n_env = 0.0))]
    fn passive(&mut self, s: usize, modes: Vec<usize>, tm: usize, n_env: f64) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &modes)?;
        let o = dg::passive(&self.t, &st, &modes, self.v(tm)?, n_env).map_err(err)?;
        Ok(self.add_state(o))
    }

    #[pyo3(signature = (s, tm, n_env = 0.0))]
    fn linear(&mut self, s: usize, tm: usize, n_env: f64) -> PyResult<usize> {
        let st = self.s(s)?;
        let o = dg::linear(&self.t, &st, self.v(tm)?, n_env).map_err(err)?;
        Ok(self.add_state(o))
    }

    fn loss(&mut self, s: usize, mode: usize, eta: usize) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[mode])?;
        let o = dg::loss(&self.t, &st, mode, self.v(eta)?).map_err(err)?;
        Ok(self.add_state(o))
    }

    fn add_noise(&mut self, s: usize, y: usize) -> PyResult<usize> {
        let st = self.s(s)?;
        let y = self.v(y)?;
        if self.t.shape(y) != (2 * st.m, 2 * st.m) {
            return Err(PyValueError::new_err("add_noise: Y must be 2m x 2m"));
        }
        let o = dg::add_noise(&self.t, &st, y);
        Ok(self.add_state(o))
    }

    fn reduce(&mut self, s: usize, modes: Vec<usize>) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &modes)?;
        let o = dg::reduce(&self.t, &st, &modes);
        Ok(self.add_state(o))
    }

    /// Homodyne conditioning; returns `(state, density)`.
    fn homodyne(
        &mut self,
        s: usize,
        modes: Vec<usize>,
        angles: Vec<f64>,
        y: usize,
    ) -> PyResult<(usize, usize)> {
        let st = self.s(s)?;
        check_mode(&st, &modes)?;
        let (o, p) = dg::homodyne(&self.t, &st, &modes, &angles, self.v(y)?).map_err(err)?;
        Ok((self.add_state(o), p.0))
    }

    /// Heterodyne conditioning; returns `(state, density)`.
    fn heterodyne(
        &mut self,
        s: usize,
        modes: Vec<usize>,
        alpha: usize,
    ) -> PyResult<(usize, usize)> {
        let st = self.s(s)?;
        check_mode(&st, &modes)?;
        let (o, p) = dg::heterodyne(&self.t, &st, &modes, self.v(alpha)?).map_err(err)?;
        Ok((self.add_state(o), p.0))
    }

    fn purity(&self, s: usize) -> PyResult<usize> {
        Ok(dg::purity(&self.t, &self.s(s)?).map_err(err)?.0)
    }

    fn overlap(&self, a: usize, b: usize) -> PyResult<usize> {
        Ok(dg::overlap(&self.t, &self.s(a)?, &self.s(b)?)
            .map_err(err)?
            .0)
    }

    fn fidelity(&self, a: usize, b: usize) -> PyResult<usize> {
        Ok(dg::fidelity(&self.t, &self.s(a)?, &self.s(b)?)
            .map_err(err)?
            .0)
    }

    fn mean_photons(&self, s: usize) -> PyResult<usize> {
        Ok(dg::mean_photons(&self.t, &self.s(s)?).0)
    }

    fn quadrature_variance(&self, s: usize, mode: usize, theta: f64) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[mode])?;
        Ok(dg::quadrature_variance(&self.t, &st, mode, theta).0)
    }

    fn squeezing_db(&self, s: usize, mode: usize, theta: f64) -> PyResult<usize> {
        let st = self.s(s)?;
        check_mode(&st, &[mode])?;
        Ok(dg::squeezing_db(&self.t, &st, mode, theta).0)
    }

    /// Bargmann triple `(A, b, c)` of the density matrix (`z = (ket, bra)`).
    fn bargmann_dm(&self, s: usize) -> PyResult<(usize, usize, usize)> {
        let (a, b, c) = dg::bargmann_dm(&self.t, &self.s(s)?).map_err(err)?;
        Ok((a.0, b.0, c.0))
    }

    /// Bargmann triple of the state vector of a pure state.
    fn bargmann_ket(&self, s: usize) -> PyResult<(usize, usize, usize)> {
        let (a, b, c) = dg::bargmann_ket(&self.t, &self.s(s)?).map_err(err)?;
        Ok((a.0, b.0, c.0))
    }

    fn pnr_probability(&self, s: usize, pattern: Vec<usize>) -> PyResult<usize> {
        Ok(dg::pnr_probability(&self.t, &self.s(s)?, &pattern)
            .map_err(err)?
            .0)
    }

    // ------------------------------------------------------------- sums of Gaussians

    /// `(modes, cov, means, logw)` node handles of a sum.
    fn sum_parts(&self, g: usize) -> PyResult<(usize, usize, usize, usize)> {
        let g = self.g(g)?;
        Ok((g.n, g.cov.0, g.means.0, g.logw.0))
    }

    fn sum_terms(&self, g: usize) -> PyResult<usize> {
        Ok(self.g(g)?.terms(&self.t))
    }

    fn sum_from_state(&mut self, s: usize) -> PyResult<usize> {
        let g = GSum::from_gaussian(&self.t, &self.s(s)?);
        Ok(self.add_sum(g))
    }

    #[pyo3(signature = (alphas, amps, sym = None))]
    fn sum_from_kets(&mut self, alphas: usize, amps: usize, sym: Option<usize>) -> PyResult<usize> {
        let sym = sym.map(|i| self.v(i)).transpose()?;
        let g = dl::from_kets(&self.t, self.v(alphas)?, self.v(amps)?, sym).map_err(err)?;
        Ok(self.add_sum(g))
    }

    fn sum_coherent(&mut self, alphas: Vec<C64>) -> usize {
        let g = dl::coherent(&self.t, &alphas);
        self.add_sum(g)
    }

    fn sum_cat(&mut self, alpha: usize, phi: usize) -> PyResult<usize> {
        let g = dl::cat(&self.t, self.v(alpha)?, self.v(phi)?).map_err(err)?;
        Ok(self.add_sum(g))
    }

    fn sum_gkp(&mut self, theta: f64, phi: f64, delta: f64) -> PyResult<usize> {
        let g = dl::gkp(&self.t, theta, phi, delta).map_err(err)?;
        Ok(self.add_sum(g))
    }

    fn sum_tensor(&mut self, a: usize, b: usize) -> PyResult<usize> {
        let g = dl::tensor(&self.t, &self.g(a)?, &self.g(b)?);
        Ok(self.add_sum(g))
    }

    /// Channel on a sum by name: squeeze(i, r, phi), two_mode_squeeze(i, j, r,
    /// phi), rotate(i, theta), beamsplitter(i, j, theta, phi), loss(i, eta),
    /// displace(i, alpha) with node arguments `args`; `modes` for
    /// interferometer(u) and passive(t); linear(t).
    #[pyo3(signature = (g, name, ints, args, modes = None, n_env = 0.0))]
    fn sum_op(
        &mut self,
        g: usize,
        name: &str,
        ints: Vec<usize>,
        args: Vec<usize>,
        modes: Option<Vec<usize>>,
        n_env: f64,
    ) -> PyResult<usize> {
        let gs = self.g(g)?;
        let a: Vec<Var> = args.iter().map(|&i| self.v(i)).collect::<PyResult<_>>()?;
        let t = &self.t;
        let need = |k: usize, m: usize| -> PyResult<()> {
            if ints.len() < k || a.len() < m || ints.iter().any(|&i| i >= gs.n) {
                Err(PyValueError::new_err(format!("{name}: wrong arguments")))
            } else {
                Ok(())
            }
        };
        let out = match name {
            "squeeze" => {
                need(1, 2)?;
                dl::squeeze(t, &gs, ints[0], a[0], a[1])
            }
            "two_mode_squeeze" => {
                need(2, 2)?;
                dl::two_mode_squeeze(t, &gs, ints[0], ints[1], a[0], a[1])
            }
            "rotate" => {
                need(1, 1)?;
                dl::rotate(t, &gs, ints[0], a[0])
            }
            "beamsplitter" => {
                need(2, 2)?;
                dl::beamsplitter(t, &gs, ints[0], ints[1], a[0], a[1])
            }
            "loss" => {
                need(1, 1)?;
                dl::loss(t, &gs, ints[0], a[0])
            }
            "displace" => {
                need(1, 1)?;
                Ok(dl::displace(t, &gs, ints[0], a[0]))
            }
            "interferometer" => {
                need(0, 1)?;
                dl::interferometer(t, &gs, &modes.unwrap_or_default(), a[0])
            }
            "passive" => {
                need(0, 1)?;
                dl::passive(t, &gs, &modes.unwrap_or_default(), a[0], n_env)
            }
            "linear" => {
                need(0, 1)?;
                dl::linear(t, &gs, a[0], n_env)
            }
            "add_noise" => {
                need(0, 1)?;
                Ok(dl::add_noise(t, &gs, a[0]))
            }
            "channel" => {
                need(0, 1)?;
                Ok(dl::gaussian_channel(t, &gs, a[0], a.get(1).copied()))
            }
            _ => return Err(PyValueError::new_err(format!("unknown operation {name}"))),
        }
        .map_err(err)?;
        Ok(self.add_sum(out))
    }

    fn sum_reduce(&mut self, g: usize, modes: Vec<usize>) -> PyResult<usize> {
        let gs = self.g(g)?;
        if modes.iter().any(|&i| i >= gs.n) {
            return Err(PyValueError::new_err("reduce: mode out of range"));
        }
        let out = dl::reduce(&self.t, &gs, &modes);
        Ok(self.add_sum(out))
    }

    fn sum_homodyne(
        &mut self,
        g: usize,
        modes: Vec<usize>,
        angles: Vec<f64>,
        y: usize,
    ) -> PyResult<(usize, usize)> {
        let (o, p) =
            dl::homodyne(&self.t, &self.g(g)?, &modes, &angles, self.v(y)?).map_err(err)?;
        Ok((self.add_sum(o), p.0))
    }

    fn sum_norm(&self, g: usize) -> PyResult<usize> {
        Ok(dl::norm(&self.t, &self.g(g)?).0)
    }

    fn sum_overlap(&self, a: usize, b: usize) -> PyResult<usize> {
        Ok(dl::overlap(&self.t, &self.g(a)?, &self.g(b)?)
            .map_err(err)?
            .0)
    }

    fn sum_wigner(&self, g: usize, points: PyReadonlyArray2<f64>) -> PyResult<usize> {
        let p = rmat(&points).map(|x| C64::new(x, 0.0));
        Ok(dl::wigner(&self.t, &self.g(g)?, &p).map_err(err)?.0)
    }

    fn sum_expect_exp(&self, g: usize, ks: PyReadonlyArray2<f64>) -> PyResult<usize> {
        let k = rmat(&ks).map(|x| C64::new(x, 0.0));
        Ok(dl::expect_exp(&self.t, &self.g(g)?, &k).map_err(err)?.0)
    }

    fn sum_gkp_stabilizers(&self, g: usize, mode: usize) -> PyResult<(usize, usize)> {
        let (a, b) = dl::gkp_stabilizers(&self.t, &self.g(g)?, mode).map_err(err)?;
        Ok((a.0, b.0))
    }

    fn sum_effective_squeezing_db(&self, g: usize, mode: usize) -> PyResult<(usize, usize)> {
        let (a, b) = dl::effective_squeezing_db(&self.t, &self.g(g)?, mode).map_err(err)?;
        Ok((a.0, b.0))
    }

    fn sum_fock_dm(&self, g: usize, cutoffs: Vec<usize>) -> PyResult<usize> {
        Ok(dl::fock_dm(&self.t, &self.g(g)?, &cutoffs).map_err(err)?.0)
    }

    /// Exact `E[prod_j g(u_j / l_j)]` for forms `u = C xi` (`C`: `d x 2n`).
    #[pyo3(signature = (g, forms, spacings, mmax = None))]
    fn sum_parity(
        &self,
        g: usize,
        forms: PyReadonlyArray2<f64>,
        spacings: Vec<f64>,
        mmax: Option<Vec<i64>>,
    ) -> PyResult<usize> {
        let c = rmat(&forms).map(|x| C64::new(x, 0.0));
        Ok(
            dk::parity_lcg(&self.t, &self.g(g)?, &c, &spacings, mmax.as_deref())
                .map_err(err)?
                .0,
        )
    }

    /// Model: `E[prod_j g(e_j / l_j)]` for Gaussian noise of covariance `sigma` (node).
    #[pyo3(signature = (sigma, spacings, mmax = None))]
    fn parity_gaussian(
        &self,
        sigma: usize,
        spacings: Vec<f64>,
        mmax: Option<Vec<i64>>,
    ) -> PyResult<usize> {
        Ok(
            dk::parity_gaussian(&self.t, self.v(sigma)?, &spacings, mmax.as_deref())
                .map_err(err)?
                .0,
        )
    }

    /// Model noise covariance on the forms (see `diff::gkp::model_noise`).
    fn model_noise(
        &self,
        forms: PyReadonlyArray2<f64>,
        x: usize,
        y: usize,
        x0: PyReadonlyArray2<f64>,
        sigma_in: usize,
        sigma_env: usize,
    ) -> PyResult<usize> {
        let c = rmat(&forms).map(|v| C64::new(v, 0.0));
        let x0 = rmat(&x0).map(|v| C64::new(v, 0.0));
        Ok(dk::model_noise(
            &self.t,
            &c,
            self.v(x)?,
            self.v(y)?,
            &x0,
            self.v(sigma_in)?,
            self.v(sigma_env)?,
        )
        .0)
    }

    /// Real quadrature matrix `[[Re T, -Im T], [Im T, Re T]]` of a complex matrix node.
    fn realify(&self, tm: usize) -> PyResult<usize> {
        Ok(dg::realify(&self.t, self.v(tm)?).0)
    }

    /// 15-to-1 distillation as a node: flat rates (R x 1) -> (acceptance, output error).
    #[pyo3(signature = (rates, protocol = "15-to-1"))]
    fn distill(&self, rates: usize, protocol: &str) -> PyResult<(usize, usize)> {
        let c = match protocol {
            "15-to-1" | "fifteen_to_one" => lightsim_quantum::distill::fifteen_to_one(),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown protocol {protocol}"
                )));
            }
        };
        let (a, e) =
            lightsim_quantum::distill::tape_node(&self.t, &c, self.v(rates)?).map_err(err)?;
        Ok((a.0, e.0))
    }

    // ------------------------------------------------------------- Fock

    fn recurrence(&self, a: usize, b: usize, c: usize, cutoffs: Vec<usize>) -> PyResult<usize> {
        Ok(
            df::recurrence(&self.t, self.v(a)?, self.v(b)?, self.v(c)?, &cutoffs)
                .map_err(err)?
                .0,
        )
    }

    fn fock_ket(&self, s: usize, cutoffs: Vec<usize>) -> PyResult<usize> {
        Ok(df::fock_ket(&self.t, &self.s(s)?, &cutoffs).map_err(err)?.0)
    }

    fn fock_dm(&self, s: usize, cutoffs: Vec<usize>) -> PyResult<usize> {
        Ok(df::fock_dm(&self.t, &self.s(s)?, &cutoffs).map_err(err)?.0)
    }

    fn herald_ket(
        &self,
        psi: usize,
        cutoffs: Vec<usize>,
        herald: Vec<(usize, usize)>,
    ) -> PyResult<(usize, Vec<usize>)> {
        let (v, sc) = df::herald_ket(&self.t, self.v(psi)?, &cutoffs, &herald).map_err(err)?;
        Ok((v.0, sc))
    }

    fn herald_dm(
        &self,
        rho: usize,
        cutoffs: Vec<usize>,
        herald: Vec<(usize, usize)>,
    ) -> PyResult<(usize, Vec<usize>)> {
        let (v, sc) = df::herald_dm(&self.t, self.v(rho)?, &cutoffs, &herald).map_err(err)?;
        Ok((v.0, sc))
    }

    /// Heralding with the exact probability and the fidelity with `target`;
    /// returns a dict of node handles `probability`, `fidelity`, `state` and
    /// the flag `pure`.
    #[pyo3(signature = (s, herald, target, signal_cutoffs, pure = false))]
    fn heralded<'py>(
        &self,
        py: Python<'py>,
        s: usize,
        herald: Vec<(usize, usize)>,
        target: PyReadonlyArray2<C64>,
        signal_cutoffs: Vec<usize>,
        pure: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let h = df::heralded(
            &self.t,
            &self.s(s)?,
            &herald,
            &cmat(&target),
            &signal_cutoffs,
            pure,
        )
        .map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("probability", h.probability.0)?;
        d.set_item("fidelity", h.fidelity.0)?;
        d.set_item("state", h.state.0)?;
        d.set_item("pure", h.pure)?;
        Ok(d)
    }

    fn ket_fidelity(&self, psi: usize, target: PyReadonlyArray2<C64>) -> PyResult<usize> {
        let p = self.v(psi)?;
        let tg = cmat(&target);
        if tg.shape() != self.t.shape(p) {
            return Err(PyValueError::new_err("ket_fidelity: shapes differ"));
        }
        Ok(df::ket_fidelity(&self.t, p, &tg).0)
    }

    fn dm_fidelity(&self, rho: usize, target: PyReadonlyArray2<C64>) -> PyResult<usize> {
        let r = self.v(rho)?;
        let tg = cmat(&target);
        if tg.nrows() != self.t.shape(r).0 || tg.ncols() != 1 {
            return Err(PyValueError::new_err("dm_fidelity: shapes"));
        }
        Ok(df::dm_fidelity(&self.t, r, &tg).0)
    }

    fn loop_hafnian(&self, a: usize) -> PyResult<usize> {
        Ok(df::loop_hafnian(&self.t, self.v(a)?).0)
    }

    fn permanent(&self, a: usize) -> PyResult<usize> {
        let a = self.v(a)?;
        let (r, c) = self.t.shape(a);
        if r != c {
            return Err(PyValueError::new_err("permanent: square matrix needed"));
        }
        Ok(df::permanent(&self.t, a).0)
    }

    fn transition_amplitudes(
        &self,
        tm: usize,
        inputs: Vec<Vec<usize>>,
        outputs: Vec<Vec<usize>>,
    ) -> PyResult<usize> {
        Ok(
            df::transition_amplitudes(&self.t, self.v(tm)?, &inputs, &outputs)
                .map_err(err)?
                .0,
        )
    }

    /// `(success, process fidelity)` of a post-selected gate.
    fn gate_figures(&self, g: usize, target: PyReadonlyArray2<C64>) -> PyResult<(usize, usize)> {
        let (s, f) = df::gate_figures(&self.t, self.v(g)?, &cmat(&target)).map_err(err)?;
        Ok((s.0, f.0))
    }
}

fn check_mode(s: &GState, modes: &[usize]) -> PyResult<()> {
    if modes.iter().any(|&i| i >= s.m) {
        return Err(PyValueError::new_err(format!(
            "mode out of range for a state of {} modes",
            s.m
        )));
    }
    Ok(())
}
