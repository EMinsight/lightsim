//! Electro-optic pipeline (`lightsim-eo`): JSON pipeline, Pockels tensors,
//! validation cases. The Python layer is `lightsim.electro_optic`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn err(e: anyhow::Error) -> PyErr {
    PyValueError::new_err(format!("{e:#}"))
}

/// A matrix as nested lists.
type Rows = Vec<Vec<f64>>;
/// A library crystal: (r 6x3 Voigt, eps_static, n_o, n_e, reference).
type CrystalData = (Rows, [f64; 3], f64, f64, String);

fn mat3(v: &[Vec<f64>]) -> PyResult<[[f64; 3]; 3]> {
    if v.len() != 3 || v.iter().any(|r| r.len() != 3) {
        return Err(PyValueError::new_err("expected a 3x3 matrix"));
    }
    Ok([[v[0][0], v[0][1], v[0][2]], [v[1][0], v[1][1], v[1][2]], [v[2][0], v[2][1], v[2][2]]])
}

/// Run the pipeline of a JSON spec; returns the result JSON (a string).
#[pyfunction]
fn eo_run(py: Python<'_>, spec: &str) -> PyResult<String> {
    let v: serde_json::Value = serde_json::from_str(spec).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = py.detach(|| lightsim_eo::pipeline::run(&v)).map_err(err)?;
    Ok(r.to_string())
}

/// Perturbed permittivity (eps^-1 + r.E)^-1 (simulation frame) of a crystal:
/// `r` (6x3 Voigt, crystal frame, m/V), `eps` (3x3, crystal frame), `rot`
/// (crystal -> simulation), `e` (V/m, simulation frame). Returns
/// (exact, linear first-order, diagonal-only first-order) 3x3 matrices.
#[pyfunction]
fn eo_perturbed_eps(r: Rows, eps: Rows, rot: Rows, e: [f64; 3]) -> PyResult<(Rows, Rows, Rows)> {
    use lightsim_eo::pockels::Pockels;
    use lightsim_eo::tensor;
    if r.len() != 6 || r.iter().any(|x| x.len() != 3) {
        return Err(PyValueError::new_err("r must be 6 rows of 3 numbers"));
    }
    let mut p = Pockels::zero();
    for (pi, ri) in p.r.iter_mut().zip(&r) {
        pi.copy_from_slice(&ri[..3]);
    }
    let rot = mat3(&rot)?;
    let p = p.rotated(&rot);
    let eps = tensor::rotate2(&rot, &mat3(&eps)?);
    let v = |m: [[f64; 3]; 3]| m.iter().map(|r| r.to_vec()).collect::<Vec<_>>();
    Ok((v(p.perturbed_eps(&eps, &e)), v(tensor::add(&eps, &p.delta_eps_linear(&eps, &e))), v(tensor::add(&eps, &p.delta_eps_diagonal_only(&eps, &e)))))
}

/// Exact plane-wave indices (ascending) along `k` in a crystal of permittivity `eps` (3x3).
#[pyfunction]
fn eo_plane_wave_indices(eps: Vec<Vec<f64>>, k: [f64; 3]) -> PyResult<(f64, f64)> {
    let n = lightsim_eo::pockels::plane_wave_indices(&mat3(&eps)?, &k).0;
    Ok((n[0], n[1]))
}

/// Library crystal at a wavelength: (r 6x3 Voigt, eps_static, n_o, n_e, reference).
#[pyfunction]
#[pyo3(signature = (name, wavelength, index=None))]
fn eo_crystal(name: &str, wavelength: f64, index: Option<(f64, f64)>) -> PyResult<CrystalData> {
    let c = lightsim_eo::pockels::crystal(name, wavelength, index).map_err(err)?;
    Ok((c.pockels.r.iter().map(|r| r.to_vec()).collect(), c.eps_static, c.n_o, c.n_e, c.reference))
}

/// Rotation matrix of a named cut (crystal -> simulation frame).
#[pyfunction]
fn eo_cut(name: &str) -> PyResult<Vec<Vec<f64>>> {
    Ok(lightsim_eo::tensor::cut(name).map_err(err)?.iter().map(|r| r.to_vec()).collect())
}

/// Run the electro-optic validation cases (names containing `only`):
/// list of (name, passed, summary).
#[pyfunction]
#[pyo3(signature = (only=None))]
fn eo_validate(py: Python<'_>, only: Option<&str>) -> PyResult<Vec<(String, bool, String)>> {
    let only = only.map(String::from);
    py.detach(move || {
        let mut out = vec![];
        for (name, case) in lightsim_eo::validation::all_cases() {
            if let Some(o) = &only
                && !name.contains(o.as_str())
            {
                continue;
            }
            match case(&|sim| lightsim_core::run_cpu(sim)) {
                Ok(r) => out.push((name.to_string(), r.passed(), r.summary())),
                Err(e) => out.push((name.to_string(), false, format!("{name} [ERROR] {e:#}"))),
            }
        }
        Ok(out)
    })
}

/// Adjoint gradient of dn_eff/dV and of the modal (metal) loss of a one-gap
/// thin-film phase shifter (`device`: JSON of the `tfln` fields, two_arms
/// false) with respect to the electrode gap, the rib width and the slab
/// thickness. Returns JSON: dn_dv (1/V), dn_dv_overlap, neff,
/// loss_db_per_m, gradients {name: {d_dn_dv, d_loss, d_neff}} (per metre).
#[pyfunction]
#[pyo3(signature = (device, wavelength=1.55e-6, margin=1.0e-6, mode_size=0.12e-6, rib_size=30e-9, metal_size=40e-9))]
fn eo_tfln_gradient(py: Python<'_>, device: &str, wavelength: f64, margin: f64, mode_size: f64, rib_size: f64, metal_size: f64) -> PyResult<String> {
    use lightsim_eo::gradient::{EoProblem, gradient};
    use lightsim_eo::optics::{ModeOptions, Polarization};
    let mut dev: lightsim_eo::devices::Tfln = serde_json::from_str(device).map_err(|e| PyValueError::new_err(e.to_string()))?;
    dev.two_arms = false;
    py.detach(move || {
        let sec = dev.section();
        let opts = ModeOptions { wavelength, polarization: Polarization::Te, window: dev.window(0, margin, 1.0e-6, 1.0e-6), size: mode_size, refine: vec![(vec!["rib1".into()], rib_size), (vec!["signal".into(), "ground1".into()], metal_size)], bend: None, tol: 1e-12 };
        let prob = EoProblem::new(sec, &[("signal", 1.0), ("ground1", 0.0)], lightsim_eo::statics::Outer::Neumann, opts)?;
        let params = lightsim_eo::validation::tfln_params(&dev);
        let (fom, grads) = gradient(&prob, &params, 1e-10)?;
        let g: serde_json::Map<String, serde_json::Value> = grads.iter().map(|g| (g.name.clone(), serde_json::json!({"d_dn_dv": g.d_dn_dv, "d_loss": g.d_loss, "d_neff": g.d_neff}))).collect();
        Ok::<_, anyhow::Error>(serde_json::json!({"dn_dv": fom.dn_dv, "dn_dv_overlap": fom.dn_dv_overlap, "neff": fom.neff.re, "loss_db_per_m": fom.loss_db_per_m, "gradients": g}).to_string())
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eo_tfln_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(eo_run, m)?)?;
    m.add_function(wrap_pyfunction!(eo_perturbed_eps, m)?)?;
    m.add_function(wrap_pyfunction!(eo_plane_wave_indices, m)?)?;
    m.add_function(wrap_pyfunction!(eo_crystal, m)?)?;
    m.add_function(wrap_pyfunction!(eo_cut, m)?)?;
    m.add_function(wrap_pyfunction!(eo_validate, m)?)
}
