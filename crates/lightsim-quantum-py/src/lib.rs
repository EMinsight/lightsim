//! Python bindings of lightsim-quantum: [`register`] adds them to lightsim's
//! extension module as the submodule `lightsim._core.quantum`. The Python
//! package `lightsim.quantum` builds on these; see `python/lightsim/quantum`.

use lightsim_quantum::gaussian::{Gaussian, RMat, RVec};
use lightsim_quantum::{C64, Mat};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod tape;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn cmat(a: &PyReadonlyArray2<C64>) -> Mat {
    let v = a.as_array();
    Mat::from_fn(v.nrows(), v.ncols(), |i, j| v[[i, j]])
}

fn rmat(a: &PyReadonlyArray2<f64>) -> RMat {
    let v = a.as_array();
    RMat::from_fn(v.nrows(), v.ncols(), |i, j| v[[i, j]])
}

fn to_numpy<'py>(py: Python<'py>, m: &Mat) -> PyResult<Bound<'py, PyAny>> {
    // numpy is row-major: the transpose's column-major storage
    let v: Vec<C64> = if m.ncols() == 1 || m.nrows() == 1 {
        m.as_slice().to_vec()
    } else {
        m.transpose().as_slice().to_vec()
    };
    Ok(v.into_pyarray(py)
        .reshape([m.nrows(), m.ncols()])?
        .into_any())
}

/// Permanent of a square complex matrix. `method`: "auto" (Glynn, threaded
/// from n = 15), "glynn" (single thread), "ryser", "glynn_parallel".
#[pyfunction]
#[pyo3(signature = (a, method = "auto"))]
fn permanent(py: Python<'_>, a: PyReadonlyArray2<C64>, method: &str) -> PyResult<C64> {
    let m = cmat(&a);
    if !m.is_square() {
        return Err(PyValueError::new_err("permanent needs a square matrix"));
    }
    let method = method.to_string();
    py.detach(move || match method.as_str() {
        "auto" => Ok(lightsim_quantum::permanent::permanent(&m)),
        "glynn" => Ok(lightsim_quantum::permanent::glynn(&m)),
        "ryser" => Ok(lightsim_quantum::permanent::ryser(&m)),
        "glynn_parallel" => Ok(lightsim_quantum::permanent::glynn_parallel(
            &m,
            rayon::current_num_threads() * 8,
        )),
        s => Err(PyValueError::new_err(format!("unknown method {s}"))),
    })
}

/// Permanent with row `i` repeated `rows[i]` times and column `j` repeated
/// `cols[j]` times, without expanding the matrix.
#[pyfunction]
fn permanent_repeated(
    a: PyReadonlyArray2<C64>,
    rows: Vec<usize>,
    cols: Vec<usize>,
) -> PyResult<C64> {
    let m = cmat(&a);
    if rows.len() != m.nrows()
        || cols.len() != m.ncols()
        || rows.iter().sum::<usize>() != cols.iter().sum::<usize>()
    {
        return Err(PyValueError::new_err(
            "multiplicities do not match the matrix",
        ));
    }
    Ok(lightsim_quantum::permanent::permanent_repeated(
        &m, &rows, &cols,
    ))
}

/// Hafnian (or loop hafnian with `loop=True`) of a symmetric complex matrix.
/// `method`: "auto" (by size), "matchings", "traces" or "schur".
#[pyfunction]
#[pyo3(signature = (a, r#loop = false, method = "auto"))]
fn hafnian(py: Python<'_>, a: PyReadonlyArray2<C64>, r#loop: bool, method: &str) -> PyResult<C64> {
    let method = hafnian_method(method)?;
    let m = cmat(&a);
    if !m.is_square() {
        return Err(PyValueError::new_err("hafnian needs a square matrix"));
    }
    Ok(py.detach(move || lightsim_quantum::hafnian::hafnian_with(&m, r#loop, method)))
}

/// Torontonian of a 2m x 2m matrix in the pair ordering (2i, 2i+1).
/// `method`: "auto" (the recursive algorithm) or "direct" (one determinant
/// per subset).
#[pyfunction]
#[pyo3(signature = (o, method = "auto"))]
fn torontonian(py: Python<'_>, o: PyReadonlyArray2<C64>, method: &str) -> PyResult<C64> {
    let m = cmat(&o);
    if !m.is_square() || m.nrows() % 2 == 1 {
        return Err(PyValueError::new_err(
            "torontonian needs a square matrix of even size",
        ));
    }
    match method {
        "auto" | "recursive" => Ok(py.detach(move || lightsim_quantum::hafnian::torontonian(&m))),
        "direct" => Ok(py.detach(move || lightsim_quantum::hafnian::torontonian_direct(&m))),
        other => Err(PyValueError::new_err(format!(
            "unknown torontonian method {other:?}"
        ))),
    }
}

/// The matrices of a `(count, rows, cols)` complex array.
fn cmats(a: &PyReadonlyArray3<C64>) -> Vec<Mat> {
    let v = a.as_array();
    let (k, r, c) = v.dim();
    (0..k)
        .map(|t| Mat::from_fn(r, c, |i, j| v[[t, i, j]]))
        .collect()
}

fn hafnian_method(method: &str) -> PyResult<lightsim_quantum::hafnian::HafnianMethod> {
    use lightsim_quantum::hafnian::HafnianMethod as M;
    Ok(match method {
        "auto" => M::Auto,
        "matchings" => M::Matchings,
        "traces" => M::Traces,
        "schur" => M::Schur,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown hafnian method {other:?}"
            )));
        }
    })
}

/// Hafnians (or loop hafnians) of a stack of symmetric matrices `(count, n,
/// n)`, in parallel over the matrices; returns `count` complex values.
#[pyfunction]
#[pyo3(signature = (mats, r#loop = false, method = "auto"))]
fn hafnian_batch<'py>(
    py: Python<'py>,
    mats: PyReadonlyArray3<C64>,
    r#loop: bool,
    method: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let method = hafnian_method(method)?;
    let ms = cmats(&mats);
    if ms.first().is_some_and(|m| !m.is_square()) {
        return Err(PyValueError::new_err("hafnian_batch needs square matrices"));
    }
    let out = py.detach(move || lightsim_quantum::hafnian::hafnian_batch(&ms, r#loop, method));
    Ok(out.into_pyarray(py).into_any())
}

/// Torontonians of a stack `(count, 2m, 2m)` in the pair ordering, in
/// parallel over the matrices.
#[pyfunction]
fn torontonian_batch<'py>(
    py: Python<'py>,
    mats: PyReadonlyArray3<C64>,
) -> PyResult<Bound<'py, PyAny>> {
    let ms = cmats(&mats);
    if ms
        .first()
        .is_some_and(|m| !m.is_square() || m.nrows() % 2 == 1)
    {
        return Err(PyValueError::new_err(
            "torontonian_batch needs square matrices of even size",
        ));
    }
    let out = py.detach(move || lightsim_quantum::hafnian::torontonian_batch(&ms));
    Ok(out.into_pyarray(py).into_any())
}

/// Permanents with multiplicities of a stack: matrices `(count, m, n)`, row
/// multiplicities `(count, m)`, column multiplicities `(count, n)`.
#[pyfunction]
fn permanent_repeated_batch<'py>(
    py: Python<'py>,
    mats: PyReadonlyArray3<C64>,
    rows: Vec<Vec<usize>>,
    cols: Vec<Vec<usize>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ms = cmats(&mats);
    if rows.len() != ms.len() || cols.len() != ms.len() {
        return Err(PyValueError::new_err(
            "one row and one column multiplicity list per matrix",
        ));
    }
    let mut items = Vec::with_capacity(ms.len());
    for ((m, r), c) in ms.into_iter().zip(rows).zip(cols) {
        if r.len() != m.nrows()
            || c.len() != m.ncols()
            || r.iter().sum::<usize>() != c.iter().sum::<usize>()
        {
            return Err(PyValueError::new_err(
                "multiplicities do not match the matrix",
            ));
        }
        items.push((m, r, c));
    }
    let out = py.detach(move || lightsim_quantum::permanent::permanent_repeated_batch(&items));
    Ok(out.into_pyarray(py).into_any())
}

/// Photon-number probabilities of many patterns of one Gaussian state (the
/// state's matrices computed once, the patterns in parallel).
#[pyfunction]
fn gaussian_pnr_probabilities<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
    means: PyReadonlyArray1<f64>,
    patterns: Vec<Vec<usize>>,
) -> PyResult<Bound<'py, PyAny>> {
    let g = gaussian_of(&cov, &means)?;
    let out = py
        .detach(move || g.pnr_probabilities(&patterns))
        .map_err(err)?;
    Ok(out.into_pyarray(py).into_any())
}

/// Transition amplitude <t|U|s>.
#[pyfunction]
fn fock_amplitude(u: PyReadonlyArray2<C64>, s: Vec<usize>, t: Vec<usize>) -> C64 {
    lightsim_quantum::fock::amplitude(&cmat(&u), &s, &t)
}

/// Output distribution of occupation `s` through transfer matrix `u` (lossy
/// allowed): returns (occupations as a uint8 array of shape (outcomes,
/// modes), probabilities). For a lossless `u` (or with `no_loss=True`) the
/// outcomes are every N-photon occupation in stars-and-bars rank order; for a
/// lossy `u` they include the outcomes with lost photons. Probabilities below
/// `tol` are dropped.
#[pyfunction]
#[pyo3(signature = (u, s, tol = -1.0, no_loss = false))]
fn fock_distribution<'py>(
    py: Python<'py>,
    u: PyReadonlyArray2<C64>,
    s: Vec<usize>,
    tol: f64,
    no_loss: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let m = cmat(&u);
    let n: usize = s.iter().sum();
    let modes = m.nrows();
    let lossless = m.is_square() && lightsim_quantum::linalg::is_unitary(&m, 1e-10);
    let (occ, probs): (Vec<u8>, Vec<f64>) = py
        .detach(move || -> lightsim_quantum::Result<(Vec<u8>, Vec<f64>)> {
            if (lossless || no_loss) && n < 256 {
                let p = lightsim_quantum::fock::slos_probabilities(&m, &s);
                let o = lightsim_quantum::fock::occupations_ranked_u8(m.nrows(), n);
                if tol < 0.0 {
                    return Ok((o, p));
                }
                let mm = m.nrows();
                let keep: Vec<usize> = (0..p.len()).filter(|&i| p[i] > tol).collect();
                Ok((
                    keep.iter()
                        .flat_map(|&i| o[i * mm..(i + 1) * mm].to_vec())
                        .collect(),
                    keep.iter().map(|&i| p[i]).collect(),
                ))
            } else {
                let d = lightsim_quantum::fock::distribution(&m, &s, tol)?;
                Ok((
                    d.iter()
                        .flat_map(|(c, _)| c.iter().map(|&x| x as u8))
                        .collect(),
                    d.iter().map(|x| x.1).collect(),
                ))
            }
        })
        .map_err(err)?;
    let k = probs.len();
    Ok((
        occ.into_pyarray(py).reshape([k, modes])?.into_any(),
        probs.into_pyarray(py).into_any(),
    ))
}

/// Clements decomposition of a unitary: dict with `mzis` [(mode, theta, phi)]
/// and `output_phases`.
#[pyfunction]
fn clements<'py>(py: Python<'py>, u: PyReadonlyArray2<C64>) -> PyResult<Bound<'py, PyDict>> {
    let d = lightsim_quantum::circuit::clements(&cmat(&u)).map_err(err)?;
    let out = PyDict::new(py);
    out.set_item(
        "mzis",
        d.mzis
            .iter()
            .map(|z| (z.mode, z.theta, z.phi))
            .collect::<Vec<_>>(),
    )?;
    out.set_item("output_phases", d.output_phases)?;
    Ok(out)
}

/// Halmos unitary dilation of a contractive matrix (loss modes appended).
#[pyfunction]
fn dilate<'py>(py: Python<'py>, t: PyReadonlyArray2<C64>) -> PyResult<Bound<'py, PyAny>> {
    let d = lightsim_quantum::linalg::dilate(&cmat(&t)).map_err(err)?;
    to_numpy(py, &d)
}

fn gaussian_of(cov: &PyReadonlyArray2<f64>, means: &PyReadonlyArray1<f64>) -> PyResult<Gaussian> {
    let c = rmat(cov);
    let mv = means.as_array();
    if !c.nrows().is_multiple_of(2) || c.nrows() != mv.len() {
        return Err(PyValueError::new_err(
            "covariance must be 2m x 2m and means of length 2m",
        ));
    }
    Ok(Gaussian {
        m: c.nrows() / 2,
        cov: c,
        means: RVec::from_iterator(mv.len(), mv.iter().copied()),
    })
}

/// Photon-number probability of `pattern` for a Gaussian state (xxpp, hbar = 2).
#[pyfunction]
fn gaussian_pnr_probability(
    cov: PyReadonlyArray2<f64>,
    means: PyReadonlyArray1<f64>,
    pattern: Vec<usize>,
) -> PyResult<f64> {
    gaussian_of(&cov, &means)?
        .pnr_probability(&pattern)
        .map_err(err)
}

/// Every threshold click pattern of a Gaussian state: (patterns as 0/1 lists, probabilities).
#[pyfunction]
#[pyo3(signature = (cov, means, dark = None))]
fn gaussian_threshold_distribution<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
    means: PyReadonlyArray1<f64>,
    dark: Option<Vec<f64>>,
) -> PyResult<(Vec<Vec<u8>>, Bound<'py, PyAny>)> {
    let g = gaussian_of(&cov, &means)?;
    let d = py.detach(move || g.threshold_distribution(dark.as_deref()));
    let (c, p): (Vec<Vec<u8>>, Vec<f64>) = d
        .into_iter()
        .map(|(c, p)| (c.iter().map(|&x| x as u8).collect(), p))
        .unzip();
    Ok((c, p.into_pyarray(py).into_any()))
}

/// Mean photon numbers and photon-number covariance of a Gaussian state.
#[pyfunction]
fn gaussian_photon_statistics<'py>(
    py: Python<'py>,
    cov: PyReadonlyArray2<f64>,
    means: PyReadonlyArray1<f64>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let g = gaussian_of(&cov, &means)?;
    let nb = g.mean_photons();
    let cv = g.photon_covariance();
    let m = g.m;
    let flat: Vec<f64> = (0..m)
        .flat_map(|i| (0..m).map(move |j| (i, j)))
        .map(|(i, j)| cv[(i, j)])
        .collect();
    Ok((
        nb.into_pyarray(py).into_any(),
        flat.into_pyarray(py).reshape([m, m])?.into_any(),
    ))
}

/// Run a JSON document (string); returns the result document (string).
/// `progress`, if given, is called with (fraction, message) after every task.
#[pyfunction]
#[pyo3(signature = (doc, base = ".", progress = None))]
fn run(doc: &str, base: &str, progress: Option<Bound<'_, PyAny>>) -> PyResult<String> {
    let v: serde_json::Value = serde_json::from_str(doc).map_err(err)?;
    let mut cb = |p: &lightsim_quantum::spec::Progress| {
        if let Some(f) = &progress {
            let _ = f.call1((p.fraction, p.message.clone()));
        }
    };
    let r = lightsim_quantum::spec::run(&v, std::path::Path::new(base), &mut cb).map_err(err)?;
    serde_json::to_string(&r).map_err(err)
}

/// Run the validation suite; returns the report as a JSON string.
#[pyfunction]
#[pyo3(signature = (filter = None))]
fn validate(py: Python<'_>, filter: Option<String>) -> PyResult<String> {
    let r = py.detach(move || lightsim_quantum::validate::run_cpu(filter));
    serde_json::to_string(&r).map_err(err)
}

/// Built-in component catalog (JSON string).
/// Logical error probability of one GKP quadrature with Gaussian
/// displacement noise of variance `s2` (vacuum units) and its derivative.
#[pyfunction]
fn gkp_pauli_error(s2: f64) -> (f64, f64) {
    lightsim_quantum::diff::gkp::pauli_error_1d(s2)
}

fn distill_circuit_of(name: &str) -> PyResult<lightsim_quantum::distill::Circuit> {
    match name {
        "15-to-1" | "fifteen_to_one" => Ok(lightsim_quantum::distill::fifteen_to_one()),
        _ => Err(PyValueError::new_err(format!("unknown protocol {name}"))),
    }
}

/// (operations as (name, qubits), output qubit, location counts).
type CircuitDescription = (
    Vec<(String, Vec<usize>)>,
    usize,
    (usize, usize, usize, usize),
);

/// Operations of a distillation circuit as (name, qubits) and the output qubit.
#[pyfunction]
#[pyo3(signature = (protocol = "15-to-1"))]
fn distill_circuit(protocol: &str) -> PyResult<CircuitDescription> {
    use lightsim_quantum::distill::Op;
    let c = distill_circuit_of(protocol)?;
    let ops = c
        .ops
        .iter()
        .map(|o| match *o {
            Op::PrepZ(a) => ("prep_z".to_string(), vec![a]),
            Op::PrepX(a) => ("prep_x".to_string(), vec![a]),
            Op::Cnot(a, b) => ("cnot".to_string(), vec![a, b]),
            Op::T(a) => ("t".to_string(), vec![a]),
            Op::MeasZ(a) => ("meas_z".to_string(), vec![a]),
            Op::MeasX(a) => ("meas_x".to_string(), vec![a]),
        })
        .collect();
    Ok((ops, c.output, c.counts()))
}

/// Acceptance, output error and their derivatives for the flat rate vector
/// (t, prep, meas, cnot_x x3, cnot_z x3), as a JSON string.
#[pyfunction]
#[pyo3(signature = (rates, protocol = "15-to-1"))]
fn distill_analyse(rates: Vec<f64>, protocol: &str) -> PyResult<String> {
    use lightsim_quantum::distill::{Rates, analyse};
    let c = distill_circuit_of(protocol)?;
    let r = Rates::from_flat(&c, &rates).map_err(err)?;
    serde_json::to_string(&analyse(&c, &r).map_err(err)?).map_err(err)
}

/// Monte Carlo of the same model (every location sampled independently), JSON.
#[pyfunction]
#[pyo3(signature = (rates, samples, seed = 1, protocol = "15-to-1"))]
fn distill_monte_carlo(
    py: Python<'_>,
    rates: Vec<f64>,
    samples: u64,
    seed: u64,
    protocol: &str,
) -> PyResult<String> {
    use lightsim_quantum::distill::{Rates, monte_carlo};
    let c = distill_circuit_of(protocol)?;
    let r = Rates::from_flat(&c, &rates).map_err(err)?;
    let m = py.detach(move || monte_carlo(&c, &r, samples, seed));
    serde_json::to_string(&m).map_err(err)
}

/// Effect of a Pauli fault (bit masks x, z) inserted before operation `start`:
/// (acceptance probability, output infidelity given acceptance), exact.
#[pyfunction]
#[pyo3(signature = (start, x, z, protocol = "15-to-1"))]
fn distill_fault_effect(start: usize, x: u64, z: u64, protocol: &str) -> PyResult<(f64, f64)> {
    let c = distill_circuit_of(protocol)?;
    Ok(lightsim_quantum::distill::fault_effect(&c, start, x, z))
}

#[pyfunction]
fn component_catalog() -> String {
    lightsim_quantum::spec::component_catalog().to_string()
}

/// Read an S-parameter file (Touchstone .sNp or JSON) into a component
/// description (JSON string).
#[pyfunction]
fn read_sparameters(path: &str) -> PyResult<String> {
    let m = lightsim_quantum::circuit::read_sparameters(path).map_err(err)?;
    serde_json::to_string(&lightsim_quantum::circuit::Component::from(m)).map_err(err)
}

#[cfg(any(feature = "cuda", feature = "wgpu"))]
mod gpu {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    /// A GPU of either backend.
    #[derive(Clone)]
    enum Dev {
        #[cfg(feature = "cuda")]
        Cuda(Rc<lightsim_quantum_cuda::Gpu>),
        #[cfg(feature = "wgpu")]
        Wgpu(Rc<lightsim_quantum_wgpu::Gpu>),
    }

    /// `device`: an integer (a CUDA ordinal in CUDA builds, else the n-th GPU
    /// of the portable backend), `"cuda:N"`, `"vulkan:N[:f64|ds]"`,
    /// `"metal:N"`, or `None` / `"default"` (CUDA device 0 in CUDA builds,
    /// else the first portable GPU).
    #[derive(FromPyObject)]
    pub enum DeviceArg {
        Ordinal(usize),
        Name(String),
    }

    /// A resolved device: what to open, and its cache key.
    enum Which {
        #[cfg(feature = "cuda")]
        Cuda(usize),
        #[cfg(feature = "wgpu")]
        Wgpu(lightsim_quantum_wgpu::DeviceSpec),
    }

    /// The default portable GPU, or its `n`-th one (builds without CUDA,
    /// where integers and "default" name portable GPUs).
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    fn portable(n: Option<usize>) -> anyhow::Result<Which> {
        let mut spec = lightsim_quantum_wgpu::DeviceSpec::default_device()
            .ok_or_else(|| anyhow::anyhow!("no Vulkan or Metal GPU found"))?;
        if let Some(n) = n {
            spec.index = n;
        }
        Ok(Which::Wgpu(spec))
    }

    fn which(d: Option<&DeviceArg>) -> anyhow::Result<Which> {
        let name = match d {
            None => "default".to_string(),
            Some(DeviceArg::Ordinal(n)) => {
                #[cfg(feature = "cuda")]
                return Ok(Which::Cuda(*n));
                #[cfg(not(feature = "cuda"))]
                return portable(Some(*n));
            }
            Some(DeviceArg::Name(s)) => s.clone(),
        };
        if name == "default" {
            #[cfg(feature = "cuda")]
            return Ok(Which::Cuda(0));
            #[cfg(not(feature = "cuda"))]
            return portable(None);
        }
        if let Some(rest) = name.strip_prefix("cuda") {
            let rest = rest.trim_start_matches(':');
            let n: usize = if rest.is_empty() { 0 } else { rest.parse()? };
            #[cfg(feature = "cuda")]
            return Ok(Which::Cuda(n));
            #[cfg(not(feature = "cuda"))]
            {
                let _ = n;
                anyhow::bail!("this build of lightsim-quantum has no CUDA support");
            }
        }
        #[cfg(feature = "wgpu")]
        if let Some(spec) = lightsim_quantum_wgpu::DeviceSpec::parse(&name) {
            return Ok(Which::Wgpu(spec?));
        }
        anyhow::bail!("unknown GPU device '{name}' (use an integer, cuda:N, vulkan:N or metal:N)")
    }

    thread_local! {
        /// One context per device and thread, kept for the life of the
        /// process (creating a context and loading the kernels costs ~0.2 s).
        static GPUS: RefCell<HashMap<String, Dev>> = RefCell::new(HashMap::new());
    }

    fn gpu(device: Option<&DeviceArg>) -> anyhow::Result<Dev> {
        let w = which(device)?;
        let key = match &w {
            #[cfg(feature = "cuda")]
            Which::Cuda(n) => format!("cuda:{n}"),
            #[cfg(feature = "wgpu")]
            Which::Wgpu(s) => s.id(),
        };
        GPUS.with(|g| {
            let mut m = g.borrow_mut();
            if let Some(x) = m.get(&key) {
                return Ok(x.clone());
            }
            let x = match w {
                #[cfg(feature = "cuda")]
                Which::Cuda(n) => Dev::Cuda(Rc::new(lightsim_quantum_cuda::Gpu::new(n)?)),
                #[cfg(feature = "wgpu")]
                Which::Wgpu(s) => Dev::Wgpu(Rc::new(lightsim_quantum_wgpu::Gpu::new(&s)?)),
            };
            m.insert(key, x.clone());
            Ok(x)
        })
    }

    /// Call the same method on either backend.
    macro_rules! on {
        ($dev:expr, $g:ident => $call:expr) => {
            match $dev {
                #[cfg(feature = "cuda")]
                Dev::Cuda($g) => $call,
                #[cfg(feature = "wgpu")]
                Dev::Wgpu($g) => $call,
            }
        };
    }

    /// Permanent on a GPU.
    #[pyfunction]
    #[pyo3(signature = (a, device = None))]
    pub fn gpu_permanent(
        py: Python<'_>,
        a: PyReadonlyArray2<C64>,
        device: Option<DeviceArg>,
    ) -> PyResult<C64> {
        let m = cmat(&a);
        py.detach(move || -> anyhow::Result<C64> {
            on!(&gpu(device.as_ref())?, g => g.permanent(&m))
        })
        .map_err(err)
    }

    /// Exact hafnians (or loop hafnians) of a stack `(count, n, n)` on a GPU
    /// (one block per matrix; double precision, or double-single on devices
    /// without f64).
    #[pyfunction]
    #[pyo3(signature = (mats, r#loop = false, device = None))]
    pub fn gpu_hafnian_batch<'py>(
        py: Python<'py>,
        mats: PyReadonlyArray3<C64>,
        r#loop: bool,
        device: Option<DeviceArg>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ms = cmats(&mats);
        let v = py
            .detach(move || -> anyhow::Result<Vec<C64>> {
                on!(&gpu(device.as_ref())?, g => g.hafnian_batch(&ms, r#loop))
            })
            .map_err(err)?;
        Ok(v.into_pyarray(py).into_any())
    }

    /// Permanents with multiplicities of a stack on a GPU: matrices
    /// `(count, m, q)`, row multiplicities `(count, m)`, column multiplicities
    /// `(count, q)`; one item per thread.
    #[pyfunction]
    #[pyo3(signature = (mats, rows, cols, device = None))]
    pub fn gpu_permanent_repeated_batch<'py>(
        py: Python<'py>,
        mats: PyReadonlyArray3<C64>,
        rows: Vec<Vec<usize>>,
        cols: Vec<Vec<usize>>,
        device: Option<DeviceArg>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let items: Vec<(Mat, Vec<usize>, Vec<usize>)> = cmats(&mats)
            .into_iter()
            .zip(rows)
            .zip(cols)
            .map(|((m, r), c)| (m, r, c))
            .collect();
        let v = py
            .detach(move || -> anyhow::Result<Vec<C64>> {
                on!(&gpu(device.as_ref())?, g => g.permanent_repeated_batch(&items))
            })
            .map_err(err)?;
        Ok(v.into_pyarray(py).into_any())
    }

    /// Photon-number probabilities of many patterns of one Gaussian state on
    /// a GPU (the patterns' loop hafnians in batches).
    #[pyfunction]
    #[pyo3(signature = (cov, means, patterns, device = None))]
    pub fn gpu_gaussian_pnr_probabilities<'py>(
        py: Python<'py>,
        cov: PyReadonlyArray2<f64>,
        means: PyReadonlyArray1<f64>,
        patterns: Vec<Vec<usize>>,
        device: Option<DeviceArg>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let gs = gaussian_of(&cov, &means)?;
        let v = py
            .detach(move || -> anyhow::Result<Vec<f64>> {
                on!(&gpu(device.as_ref())?, g => g.pnr_probabilities(&gs, &patterns))
            })
            .map_err(err)?;
        Ok(v.into_pyarray(py).into_any())
    }

    /// Output distribution of `s` through a lossless `u` on a GPU.
    #[pyfunction]
    #[pyo3(signature = (u, s, device = None))]
    pub fn gpu_fock_distribution<'py>(
        py: Python<'py>,
        u: PyReadonlyArray2<C64>,
        s: Vec<usize>,
        device: Option<DeviceArg>,
    ) -> PyResult<(Vec<Vec<usize>>, Bound<'py, PyAny>)> {
        let m = cmat(&u);
        let d = py
            .detach(move || -> anyhow::Result<_> {
                on!(&gpu(device.as_ref())?, g => g.distribution(&m, &s, 1 << 20))
            })
            .map_err(err)?;
        let (c, p): (Vec<_>, Vec<_>) = d.into_iter().unzip();
        Ok((c, p.into_pyarray(py).into_any()))
    }

    /// SLOS output probabilities on a GPU, every N-photon occupation in
    /// rank order (the order of `fock_distribution`'s occupations).
    #[pyfunction]
    #[pyo3(signature = (u, s, device = None))]
    pub fn gpu_slos_probabilities<'py>(
        py: Python<'py>,
        u: PyReadonlyArray2<C64>,
        s: Vec<usize>,
        device: Option<DeviceArg>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let m = cmat(&u);
        let p = py
            .detach(move || -> anyhow::Result<Vec<f64>> {
                on!(&gpu(device.as_ref())?, g => g.slos_probabilities(&m, &s))
            })
            .map_err(err)?;
        Ok(p.into_pyarray(py).into_any())
    }

    /// Use a GPU for the differentiable layer's Fock recurrences of at least
    /// `min_amplitudes` amplitudes (heralded states through density
    /// matrices); `device=None` goes back to the CPU.
    #[pyfunction]
    #[pyo3(signature = (device = Some(DeviceArg::Ordinal(0)), min_amplitudes = 1_000_000))]
    pub fn diff_use_gpu(device: Option<DeviceArg>, min_amplitudes: usize) -> PyResult<()> {
        let Some(dv) = device else {
            lightsim_quantum::diff::fock::set_recurrence_backend(None, 0);
            return Ok(());
        };
        match which(Some(&dv)).map_err(err)? {
            #[cfg(feature = "cuda")]
            Which::Cuda(n) => {
                lightsim_quantum_cuda::use_for_recurrence(n, min_amplitudes).map_err(err)
            }
            #[cfg(feature = "wgpu")]
            Which::Wgpu(s) => {
                lightsim_quantum_wgpu::use_for_recurrence(&s, min_amplitudes).map_err(err)
            }
        }
    }

    /// Names of the visible GPUs: the CUDA devices (CUDA builds), then the
    /// devices of the portable backend as `"<id>: <name>"`.
    #[pyfunction]
    pub fn gpu_devices() -> PyResult<Vec<String>> {
        #[allow(unused_mut)]
        let mut out: Vec<String> = vec![];
        #[cfg(feature = "cuda")]
        {
            let n = lightsim_quantum_cuda::device_count().map_err(err)?;
            out.extend((0..n).map(|i| lightsim_quantum_cuda::device_name(i).unwrap_or_default()));
        }
        #[cfg(feature = "wgpu")]
        out.extend(
            lightsim_quantum_wgpu::all_devices()
                .into_iter()
                .map(|d| format!("{}: {}", d.id(), d.name)),
        );
        Ok(out)
    }
}

/// Add the submodule `quantum` to `parent` (lightsim's extension module).
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = &PyModule::new(parent.py(), "quantum")?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("has_cuda", cfg!(feature = "cuda"))?;
    m.add("has_wgpu", cfg!(feature = "wgpu"))?;
    m.add_function(wrap_pyfunction!(permanent, m)?)?;
    m.add_function(wrap_pyfunction!(permanent_repeated, m)?)?;
    m.add_function(wrap_pyfunction!(hafnian, m)?)?;
    m.add_function(wrap_pyfunction!(torontonian, m)?)?;
    m.add_function(wrap_pyfunction!(hafnian_batch, m)?)?;
    m.add_function(wrap_pyfunction!(torontonian_batch, m)?)?;
    m.add_function(wrap_pyfunction!(permanent_repeated_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_pnr_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(fock_amplitude, m)?)?;
    m.add_function(wrap_pyfunction!(fock_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(clements, m)?)?;
    m.add_function(wrap_pyfunction!(dilate, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_pnr_probability, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_threshold_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_photon_statistics, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    m.add_function(wrap_pyfunction!(component_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(read_sparameters, m)?)?;
    m.add_class::<tape::PyTape>()?;
    m.add_function(wrap_pyfunction!(gkp_pauli_error, m)?)?;
    m.add_function(wrap_pyfunction!(distill_circuit, m)?)?;
    m.add_function(wrap_pyfunction!(distill_analyse, m)?)?;
    m.add_function(wrap_pyfunction!(distill_monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(distill_fault_effect, m)?)?;
    m.add("GKP_SPACING", lightsim_quantum::diff::lcg::gkp_spacing())?;
    #[cfg(any(feature = "cuda", feature = "wgpu"))]
    {
        m.add_function(wrap_pyfunction!(gpu::gpu_permanent, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::gpu_hafnian_batch, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::gpu_permanent_repeated_batch, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::gpu_gaussian_pnr_probabilities, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::gpu_fock_distribution, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::gpu_devices, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::gpu_slos_probabilities, m)?)?;
        m.add_function(wrap_pyfunction!(gpu::diff_use_gpu, m)?)?;
    }
    parent.add_submodule(m)
}
