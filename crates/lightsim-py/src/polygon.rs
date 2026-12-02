//! `lightsim._core.poly_*`: polygon booleans and offsets of lightsim-core.

use crate::Compute;
use lightsim_core::polygon::{self, BoolOp, Join, Polygon};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

fn to_rust(polys: Vec<Vec<PyReadonlyArray2<'_, f64>>>) -> PyResult<Vec<Polygon>> {
    polys
        .into_iter()
        .map(|p| {
            p.into_iter()
                .map(|r| {
                    let a = r.as_array();
                    if a.ncols() != 2 {
                        return Err(PyValueError::new_err("rings must be (N, 2) arrays"));
                    }
                    Ok(a.rows().into_iter().map(|q| [q[0], q[1]]).collect())
                })
                .collect()
        })
        .collect()
}

fn to_py<'py>(py: Python<'py>, shapes: &[Polygon]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for s in shapes {
        let rings = PyList::empty(py);
        for r in s {
            let v: Vec<f64> = r.iter().flat_map(|q| [q[0], q[1]]).collect();
            rings.append(v.into_pyarray(py).reshape([r.len(), 2])?)?;
        }
        out.append(rings)?;
    }
    Ok(out)
}

fn join_of(join: &str, tolerance: f64) -> PyResult<Join> {
    Ok(match join {
        "miter" | "mitre" => Join::Miter,
        "round" => Join::Round { tolerance },
        "bevel" => Join::Bevel,
        _ => return Err(PyValueError::new_err("join must be 'miter', 'round' or 'bevel'")),
    })
}

/// Union of a region: `[[outer, hole, ...], ...]` in, the same out (outer
/// rings counterclockwise, holes clockwise, keyholes resolved).
#[pyfunction]
fn poly_normalize<'py>(py: Python<'py>, polys: Vec<Vec<PyReadonlyArray2<'py, f64>>>) -> PyResult<Bound<'py, PyList>> {
    let p = to_rust(polys)?;
    let r = py.compute(|| polygon::normalize(&p));
    to_py(py, &r)
}

/// `a op b`, op one of `or`, `and`, `not`, `xor` (also `+ & - ^`).
#[pyfunction]
fn poly_boolean<'py>(py: Python<'py>, a: Vec<Vec<PyReadonlyArray2<'py, f64>>>, b: Vec<Vec<PyReadonlyArray2<'py, f64>>>, op: &str) -> PyResult<Bound<'py, PyList>> {
    let op = BoolOp::parse(op).ok_or_else(|| PyValueError::new_err(format!("unknown boolean operation {op:?}")))?;
    let (a, b) = (to_rust(a)?, to_rust(b)?);
    let r = py.compute(|| polygon::boolean(&a, &b, op));
    to_py(py, &r)
}

/// The region grown by `distance` (shrunk if negative), corners `join`.
#[pyfunction]
#[pyo3(signature = (polys, distance, join="miter", tolerance=1e-3))]
fn poly_offset<'py>(py: Python<'py>, polys: Vec<Vec<PyReadonlyArray2<'py, f64>>>, distance: f64, join: &str, tolerance: f64) -> PyResult<Bound<'py, PyList>> {
    let j = join_of(join, tolerance)?;
    let p = to_rust(polys)?;
    let r = py.compute(|| polygon::offset(&p, distance, j));
    to_py(py, &r)
}

/// The same region offset by each of `distances`, in parallel.
#[pyfunction]
#[pyo3(signature = (polys, distances, join="miter", tolerance=1e-3))]
fn poly_offset_many<'py>(py: Python<'py>, polys: Vec<Vec<PyReadonlyArray2<'py, f64>>>, distances: Vec<f64>, join: &str, tolerance: f64) -> PyResult<Bound<'py, PyList>> {
    use rayon::prelude::*;
    let j = join_of(join, tolerance)?;
    let p = to_rust(polys)?;
    let r: Vec<Vec<Polygon>> = py.compute(|| {
        let n = polygon::normalize(&p);
        distances.par_iter().map(|&d| polygon::offset(&n, d, j)).collect()
    });
    let out = PyList::empty(py);
    for s in &r {
        out.append(to_py(py, s)?)?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(poly_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(poly_boolean, m)?)?;
    m.add_function(wrap_pyfunction!(poly_offset, m)?)?;
    m.add_function(wrap_pyfunction!(poly_offset_many, m)?)?;
    Ok(())
}
