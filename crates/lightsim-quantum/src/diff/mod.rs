//! Reverse-mode differentiation of quantum-optics computations.
//!
//! A [`Tape`] records every operation on complex matrices (scalars are
//! `1 x 1`) and runs them backwards to give the gradient of a real figure of
//! merit with respect to every input: the entries of a circuit's complex
//! transfer matrices (lossy, rectangular, at one frequency each) and the
//! source, squeezer, displacement and detector parameters.
//!
//! **Gradient convention.** For a real output `L` and a complex node `z`
//! the gradient is `g = dL/dRe(z) + i dL/dIm(z)`, so `dL = Re(conj(g) dz)`.
//! This is the convention of lightsim's inverse design (`lightsim.invdes`)
//! and of `torch.Tensor.grad`. For a real parameter `x` stored as a complex
//! node, `dL/dx = Re(g)`.
//!
//! Every backward rule is written for this convention: for a holomorphic
//! map `y = f(x)`, `g_x = conj(f'(x)) g_y`; for `y = conj(x)`,
//! `g_x = conj(g_y)`; for `y = Re(x)`, `g_x = Re(g_y)`; for the matrix
//! product `C = A B`, `g_A = g_C B^H` and `g_B = A^H g_C`.
//!
//! Modules on top of the tape:
//!
//! * [`gaussian`]: Gaussian states as covariance and means, channels from
//!   arbitrary complex transfer matrices, squeezing, displacement, noise,
//!   partial trace, homodyne and heterodyne conditioning, purity, overlap,
//!   fidelity, and the Bargmann `(A, b, c)` triples of states.
//! * [`fock`]: Fock amplitudes and density matrices of Gaussian objects by
//!   the Bargmann recurrence (gradients from lower-index amplitudes, no
//!   extra cutoff), photon-number heralding, loop hafnians and permanents
//!   with their gradients, and the transition amplitudes of photons through
//!   lossy linear optics (post-selected gates).
//!
//! [`check_gradient`] compares a tape gradient with central finite
//! differences of every real and imaginary part of every input.

pub mod fock;
pub mod gaussian;
pub mod gkp;
pub mod lcg;

use crate::{C64, Error, Mat, Result};
use std::cell::RefCell;

type Backward = Box<dyn Fn(&Mat) -> Vec<Mat>>;

struct Node {
    /// Shared so that operations and backward closures read it without copying.
    value: std::rc::Rc<Mat>,
    parents: Vec<usize>,
    backward: Option<Backward>,
}

/// Handle to a node of a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Var(pub usize);

/// Record of operations for reverse-mode differentiation.
#[derive(Default)]
pub struct Tape {
    nodes: RefCell<Vec<Node>>,
}

/// Gradients after [`Tape::backward`]: one matrix per node reached.
pub struct Grads {
    g: Vec<Option<Mat>>,
    shapes: Vec<(usize, usize)>,
}

impl Grads {
    /// Gradient with respect to `v` (zeros if the output does not depend on it).
    pub fn wrt(&self, v: Var) -> Mat {
        match self.g.get(v.0).and_then(|x| x.as_ref()) {
            Some(m) => m.clone(),
            None => {
                let (r, c) = self.shapes[v.0];
                Mat::zeros(r, c)
            }
        }
    }

    /// Derivative with respect to a real scalar parameter stored in `v`.
    pub fn real(&self, v: Var) -> f64 {
        self.wrt(v)[(0, 0)].re
    }
}

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

fn conj(m: &Mat) -> Mat {
    m.map(|z| z.conj())
}

impl Tape {
    /// An empty tape.
    pub fn new() -> Tape {
        Tape::default()
    }

    /// Number of nodes recorded.
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// True when nothing has been recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A new input (leaf) node.
    pub fn var(&self, value: Mat) -> Var {
        self.push(value, vec![], None)
    }

    /// A real scalar input.
    pub fn real(&self, x: f64) -> Var {
        self.var(Mat::from_element(1, 1, C64::new(x, 0.0)))
    }

    /// A complex scalar input.
    pub fn complex(&self, z: C64) -> Var {
        self.var(Mat::from_element(1, 1, z))
    }

    /// A real matrix input.
    pub fn rmat(&self, m: &nalgebra::DMatrix<f64>) -> Var {
        self.var(m.map(|x| C64::new(x, 0.0)))
    }

    /// A real column-vector input.
    pub fn rvec(&self, v: &[f64]) -> Var {
        self.var(Mat::from_iterator(
            v.len(),
            1,
            v.iter().map(|&x| C64::new(x, 0.0)),
        ))
    }

    /// Value of a node (a copy).
    pub fn value(&self, v: Var) -> Mat {
        (*self.nodes.borrow()[v.0].value).clone()
    }

    /// Value of a node, shared (no copy).
    pub fn val(&self, v: Var) -> std::rc::Rc<Mat> {
        self.nodes.borrow()[v.0].value.clone()
    }

    /// Value of a scalar node.
    pub fn scalar(&self, v: Var) -> C64 {
        self.nodes.borrow()[v.0].value[(0, 0)]
    }

    /// Shape of a node.
    pub fn shape(&self, v: Var) -> (usize, usize) {
        let n = self.nodes.borrow();
        n[v.0].value.shape()
    }

    /// Record a custom operation: its value, its parents and the map from the
    /// output gradient to one gradient per parent (same shapes as the parents).
    pub fn push_op(
        &self,
        value: Mat,
        parents: &[Var],
        backward: impl Fn(&Mat) -> Vec<Mat> + 'static,
    ) -> Var {
        self.push(
            value,
            parents.iter().map(|v| v.0).collect(),
            Some(Box::new(backward)),
        )
    }

    /// [`Tape::push_op`] with a value the caller keeps a share of (typically
    /// captured by `backward`, so that a large value is stored once).
    pub fn push_op_shared(
        &self,
        value: std::rc::Rc<Mat>,
        parents: &[Var],
        backward: impl Fn(&Mat) -> Vec<Mat> + 'static,
    ) -> Var {
        self.push_rc(
            value,
            parents.iter().map(|v| v.0).collect(),
            Some(Box::new(backward)),
        )
    }

    fn push(&self, value: Mat, parents: Vec<usize>, backward: Option<Backward>) -> Var {
        self.push_rc(std::rc::Rc::new(value), parents, backward)
    }

    fn push_rc(
        &self,
        value: std::rc::Rc<Mat>,
        parents: Vec<usize>,
        backward: Option<Backward>,
    ) -> Var {
        let mut n = self.nodes.borrow_mut();
        n.push(Node {
            value,
            parents,
            backward,
        });
        Var(n.len() - 1)
    }

    /// Reverse pass from several outputs with given gradients (vector-Jacobian
    /// product).
    pub fn backward(&self, seeds: &[(Var, Mat)]) -> Grads {
        let nodes = self.nodes.borrow();
        let n = nodes.len();
        let mut g: Vec<Option<Mat>> = (0..n).map(|_| None).collect();
        let mut top = 0;
        for (v, s) in seeds {
            assert_eq!(
                s.shape(),
                nodes[v.0].value.shape(),
                "seed shape differs from the output's"
            );
            g[v.0] = Some(match g[v.0].take() {
                Some(x) => x + s,
                None => s.clone(),
            });
            top = top.max(v.0 + 1);
        }
        for i in (0..top).rev() {
            let Some(gi) = g[i].take() else { continue };
            if let Some(b) = &nodes[i].backward {
                let gp = b(&gi);
                debug_assert_eq!(gp.len(), nodes[i].parents.len());
                for (p, gpj) in nodes[i].parents.iter().zip(gp) {
                    g[*p] = Some(match g[*p].take() {
                        Some(x) => x + gpj,
                        None => gpj,
                    });
                }
            }
            g[i] = Some(gi);
        }
        Grads {
            g,
            shapes: nodes.iter().map(|x| x.value.shape()).collect(),
        }
    }

    /// Gradient of the real part of a scalar output.
    pub fn grad(&self, out: Var) -> Grads {
        self.backward(&[(out, Mat::from_element(1, 1, ONE))])
    }

    // ------------------------------------------------------------------
    // linear operations
    // ------------------------------------------------------------------

    /// `a + b`.
    pub fn add(&self, a: Var, b: Var) -> Var {
        let v = &*self.val(a) + &*self.val(b);
        self.push_op(v, &[a, b], |g| vec![g.clone(), g.clone()])
    }

    /// `a - b`.
    pub fn sub(&self, a: Var, b: Var) -> Var {
        let v = &*self.val(a) - &*self.val(b);
        self.push_op(v, &[a, b], |g| vec![g.clone(), -g])
    }

    /// `-a`.
    pub fn neg(&self, a: Var) -> Var {
        self.scale(a, -ONE)
    }

    /// `c a` for a constant `c`.
    pub fn scale(&self, a: Var, c: C64) -> Var {
        let v = &*self.val(a) * c;
        self.push_op(v, &[a], move |g| vec![g * c.conj()])
    }

    /// `a + K` for a constant matrix `K`.
    pub fn add_const(&self, a: Var, k: &Mat) -> Var {
        let v = &*self.val(a) + k;
        self.push_op(v, &[a], |g| vec![g.clone()])
    }

    /// Sum of several nodes of one shape.
    pub fn sum_of(&self, xs: &[Var]) -> Var {
        assert!(!xs.is_empty());
        let mut v = self.value(xs[0]);
        for x in &xs[1..] {
            v += &*self.val(*x);
        }
        let n = xs.len();
        self.push_op(v, xs, move |g| vec![g.clone(); n])
    }

    /// Matrix product `a b`.
    pub fn mul(&self, a: Var, b: Var) -> Var {
        let (av, bv) = (self.val(a), self.val(b));
        let v = &*av * &*bv;
        self.push_op(v, &[a, b], move |g| {
            vec![g * bv.adjoint(), av.adjoint() * g]
        })
    }

    /// Product `K a` with a constant matrix on the left.
    pub fn lmul_const(&self, k: &Mat, a: Var) -> Var {
        let v = k * &*self.val(a);
        let kh = k.adjoint();
        self.push_op(v, &[a], move |g| vec![&kh * g])
    }

    /// Product `a K` with a constant matrix on the right.
    pub fn rmul_const(&self, a: Var, k: &Mat) -> Var {
        let v = &*self.val(a) * k;
        let kh = k.adjoint();
        self.push_op(v, &[a], move |g| vec![g * &kh])
    }

    /// Scalar node times matrix node: `s a`.
    pub fn smul(&self, s: Var, a: Var) -> Var {
        let (sv, av) = (self.scalar(s), self.val(a));
        let v = &*av * sv;
        self.push_op(v, &[s, a], move |g| {
            let gs: C64 = av.iter().zip(g.iter()).map(|(x, y)| x.conj() * y).sum();
            vec![Mat::from_element(1, 1, gs), g * sv.conj()]
        })
    }

    /// Element-wise product.
    pub fn hadamard(&self, a: Var, b: Var) -> Var {
        let (av, bv) = (self.val(a), self.val(b));
        let v = av.component_mul(&*bv);
        self.push_op(v, &[a, b], move |g| {
            vec![g.component_mul(&conj(&bv)), g.component_mul(&conj(&av))]
        })
    }

    /// Element-wise product with a constant.
    pub fn hadamard_const(&self, a: Var, k: &Mat) -> Var {
        let v = self.val(a).component_mul(k);
        let kc = conj(k);
        self.push_op(v, &[a], move |g| vec![g.component_mul(&kc)])
    }

    /// Transpose.
    pub fn transpose(&self, a: Var) -> Var {
        let v = self.val(a).transpose();
        self.push_op(v, &[a], |g| vec![g.transpose()])
    }

    /// Conjugate transpose.
    pub fn adjoint(&self, a: Var) -> Var {
        let v = self.val(a).adjoint();
        self.push_op(v, &[a], |g| vec![g.adjoint()])
    }

    /// Complex conjugate.
    pub fn conj(&self, a: Var) -> Var {
        let v = conj(&self.val(a));
        self.push_op(v, &[a], |g| vec![conj(g)])
    }

    /// Real part (a complex node with zero imaginary part).
    pub fn re(&self, a: Var) -> Var {
        let v = self.val(a).map(|z| C64::new(z.re, 0.0));
        self.push_op(v, &[a], |g| vec![g.map(|z| C64::new(z.re, 0.0))])
    }

    /// Imaginary part.
    pub fn im(&self, a: Var) -> Var {
        let v = self.val(a).map(|z| C64::new(z.im, 0.0));
        self.push_op(v, &[a], |g| vec![g.map(|z| C64::new(0.0, z.re))])
    }

    /// `|a_ij|^2` element-wise.
    pub fn abs2(&self, a: Var) -> Var {
        let av = self.val(a);
        let v = av.map(|z| C64::new(z.norm_sqr(), 0.0));
        self.push_op(v, &[a], move |g| {
            vec![av.zip_map(g, |z, gz| z * (2.0 * gz.re))]
        })
    }

    /// Sum of all entries (a scalar).
    pub fn sum(&self, a: Var) -> Var {
        let av = self.val(a);
        let (r, c) = av.shape();
        let v = Mat::from_element(1, 1, av.iter().sum());
        self.push_op(v, &[a], move |g| vec![Mat::from_element(r, c, g[(0, 0)])])
    }

    /// Trace (a scalar).
    pub fn trace(&self, a: Var) -> Var {
        let av = self.val(a);
        let n = av.nrows();
        let v = Mat::from_element(1, 1, av.trace());
        self.push_op(v, &[a], move |g| {
            vec![Mat::from_diagonal_element(n, n, g[(0, 0)])]
        })
    }

    /// Sub-matrix `a[rows, cols]` (indices may repeat).
    pub fn gather(&self, a: Var, rows: &[usize], cols: &[usize]) -> Var {
        let av = self.val(a);
        let (r, c) = av.shape();
        let v = Mat::from_fn(rows.len(), cols.len(), |i, j| av[(rows[i], cols[j])]);
        let (rows, cols) = (rows.to_vec(), cols.to_vec());
        self.push_op(v, &[a], move |g| {
            let mut ga = Mat::zeros(r, c);
            for (i, &ri) in rows.iter().enumerate() {
                for (j, &cj) in cols.iter().enumerate() {
                    ga[(ri, cj)] += g[(i, j)];
                }
            }
            vec![ga]
        })
    }

    /// Entries of `a` at flat row-major positions, as a column.
    pub fn take(&self, a: Var, flat: &[usize]) -> Var {
        let av = self.val(a);
        let (r, c) = av.shape();
        let v = Mat::from_fn(flat.len(), 1, |i, _| av[(flat[i] / c, flat[i] % c)]);
        let flat = flat.to_vec();
        self.push_op(v, &[a], move |g| {
            let mut ga = Mat::zeros(r, c);
            for (i, &f) in flat.iter().enumerate() {
                ga[(f / c, f % c)] += g[(i, 0)];
            }
            vec![ga]
        })
    }

    /// Row-major reshape.
    pub fn reshape(&self, a: Var, rows: usize, cols: usize) -> Var {
        let av = self.val(a);
        let (r, c) = av.shape();
        assert_eq!(r * c, rows * cols, "reshape: sizes differ");
        // row-major flattening; a column vector's storage already is one
        let v = if c == 1 {
            Mat::from_row_slice(rows, cols, av.as_slice())
        } else {
            Mat::from_fn(rows, cols, |i, j| {
                let f = i * cols + j;
                av[(f / c, f % c)]
            })
        };
        self.push_op(v, &[a], move |g| {
            vec![Mat::from_fn(r, c, |i, j| {
                let f = i * c + j;
                g[(f / cols, f % cols)]
            })]
        })
    }

    /// `a` placed at `(r0, c0)` in a zero matrix of shape `(rows, cols)`.
    pub fn embed(&self, a: Var, r0: usize, c0: usize, rows: usize, cols: usize) -> Var {
        let av = self.val(a);
        let (r, c) = av.shape();
        let mut v = Mat::zeros(rows, cols);
        v.view_mut((r0, c0), (r, c)).copy_from(&*av);
        self.push_op(v, &[a], move |g| {
            vec![g.view((r0, c0), (r, c)).into_owned()]
        })
    }

    /// Block matrix from a grid of nodes (each row of blocks has one height,
    /// each column one width).
    pub fn blocks(&self, grid: &[Vec<Var>]) -> Var {
        let heights: Vec<usize> = grid.iter().map(|row| self.shape(row[0]).0).collect();
        let widths: Vec<usize> = grid[0].iter().map(|b| self.shape(*b).1).collect();
        let (rows, cols) = (heights.iter().sum(), widths.iter().sum());
        let mut parts = vec![];
        let mut r0 = 0;
        for (i, row) in grid.iter().enumerate() {
            let mut c0 = 0;
            for (j, b) in row.iter().enumerate() {
                assert_eq!(self.shape(*b), (heights[i], widths[j]), "blocks: shapes");
                parts.push(self.embed(*b, r0, c0, rows, cols));
                c0 += widths[j];
            }
            r0 += heights[i];
        }
        self.sum_of(&parts)
    }

    /// Diagonal of a square matrix, as a column.
    pub fn diag_of(&self, a: Var) -> Var {
        let av = self.val(a);
        let n = av.nrows();
        let v = Mat::from_fn(n, 1, |i, _| av[(i, i)]);
        self.push_op(v, &[a], move |g| {
            vec![Mat::from_fn(
                n,
                n,
                |i, j| if i == j { g[(i, 0)] } else { ZERO },
            )]
        })
    }

    /// Diagonal matrix from a column vector.
    pub fn diag(&self, v: Var) -> Var {
        let vv = self.val(v);
        let n = vv.nrows();
        let m = Mat::from_fn(n, n, |i, j| if i == j { vv[(i, 0)] } else { ZERO });
        self.push_op(m, &[v], move |g| vec![Mat::from_fn(n, 1, |i, _| g[(i, i)])])
    }

    // ------------------------------------------------------------------
    // non-linear operations
    // ------------------------------------------------------------------

    /// Element-wise holomorphic function with its derivative.
    pub fn map(&self, a: Var, f: impl Fn(C64) -> C64, df: impl Fn(C64) -> C64) -> Var {
        let av = self.val(a);
        let v = av.map(&f);
        let d = conj(&av.map(&df));
        self.push_op(v, &[a], move |g| vec![g.component_mul(&d)])
    }

    /// `exp` element-wise.
    pub fn exp(&self, a: Var) -> Var {
        self.map(a, |z| z.exp(), |z| z.exp())
    }

    /// Natural logarithm element-wise (principal branch).
    pub fn ln(&self, a: Var) -> Var {
        self.map(a, |z| z.ln(), |z| ONE / z)
    }

    /// Square root element-wise (principal branch).
    pub fn sqrt(&self, a: Var) -> Var {
        self.map(a, |z| z.sqrt(), |z| 0.5 / z.sqrt())
    }

    /// `a^p` element-wise for a real power.
    pub fn powf(&self, a: Var, p: f64) -> Var {
        self.map(a, move |z| z.powf(p), move |z| z.powf(p - 1.0) * p)
    }

    /// `1 / a` element-wise.
    pub fn recip(&self, a: Var) -> Var {
        self.map(a, |z| ONE / z, |z| -ONE / (z * z))
    }

    /// `sin`, `cos`, `sinh`, `cosh` element-wise.
    pub fn sin(&self, a: Var) -> Var {
        self.map(a, |z| z.sin(), |z| z.cos())
    }
    /// See [`Tape::sin`].
    pub fn cos(&self, a: Var) -> Var {
        self.map(a, |z| z.cos(), |z| -z.sin())
    }
    /// See [`Tape::sin`].
    pub fn sinh(&self, a: Var) -> Var {
        self.map(a, |z| z.sinh(), |z| z.cosh())
    }
    /// See [`Tape::sin`].
    pub fn cosh(&self, a: Var) -> Var {
        self.map(a, |z| z.cosh(), |z| z.sinh())
    }

    /// Quotient of two scalars `a / b`.
    pub fn div(&self, a: Var, b: Var) -> Var {
        let r = self.recip(b);
        self.smul(r, a)
    }

    /// Matrix inverse.
    pub fn inverse(&self, a: Var) -> Result<Var> {
        let y = self
            .value(a)
            .try_inverse()
            .ok_or_else(|| Error::Numerical("inverse of a singular matrix".into()))?;
        let yh = y.adjoint();
        Ok(self.push_op(y, &[a], move |g| vec![-(&yh * g * &yh)]))
    }

    /// `log det(a)` (principal branch of the sum of the logs of the LU pivots).
    pub fn logdet(&self, a: Var) -> Result<Var> {
        let av = self.value(a);
        let n = av.nrows();
        let lu = av.clone().lu();
        let u = lu.u();
        let mut s = ZERO;
        for i in 0..n {
            if u[(i, i)].norm() == 0.0 {
                return Err(Error::Numerical("log det of a singular matrix".into()));
            }
            s += u[(i, i)].ln();
        }
        if lu.p().determinant::<f64>() < 0.0 {
            s += C64::new(0.0, std::f64::consts::PI);
        }
        // principal branch: imaginary part in (-pi, pi]
        let s = C64::new(s.re, s.im.sin().atan2(s.im.cos()));
        let inv_h = av
            .try_inverse()
            .ok_or_else(|| Error::Numerical("log det of a singular matrix".into()))?
            .adjoint();
        Ok(self.push_op(Mat::from_element(1, 1, s), &[a], move |g| {
            vec![&inv_h * g[(0, 0)]]
        }))
    }

    /// Principal square root of a matrix (Denman-Beavers iteration; the
    /// matrix must have no eigenvalues on the closed negative real axis).
    /// The gradient solves the Sylvester equation `Y^H Z + Z Y^H = g`.
    pub fn sqrtm(&self, a: Var) -> Result<Var> {
        let av = self.value(a);
        let n = av.nrows();
        let mut y = av.clone();
        let mut z = Mat::identity(n, n);
        for _ in 0..100 {
            let yi = y
                .clone()
                .try_inverse()
                .ok_or_else(|| Error::Numerical("sqrtm: singular iterate".into()))?;
            let zi = z
                .clone()
                .try_inverse()
                .ok_or_else(|| Error::Numerical("sqrtm: singular iterate".into()))?;
            let yn = (&y + zi) * C64::new(0.5, 0.0);
            let zn = (&z + yi) * C64::new(0.5, 0.0);
            let d = (&yn - &y).norm();
            y = yn;
            z = zn;
            if d <= 1e-15 * y.norm() {
                break;
            }
        }
        let yh = y.adjoint();
        // (I kron Y^H + (Y^H)^T kron I) vec(Z) = vec(g), column-major vec
        let id = Mat::identity(n, n);
        let k = id.kronecker(&yh) + yh.transpose().kronecker(&id);
        let lu = k.lu();
        Ok(self.push_op(y, &[a], move |g| {
            let gv = nalgebra::DVector::from_column_slice(g.as_slice());
            let zv = lu.solve(&gv).unwrap_or_else(|| gv.map(|_| ZERO));
            vec![Mat::from_column_slice(n, n, zv.as_slice())]
        }))
    }
}

/// Result of [`check_gradient`].
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradientCheck {
    /// Largest `|tape - finite difference|` over all real directions.
    pub max_abs_error: f64,
    /// `max_abs_error` divided by the largest finite-difference derivative.
    pub max_rel_error: f64,
    /// Number of real directions checked.
    pub directions: usize,
}

/// Compare the tape gradient of a real scalar function of complex matrix
/// inputs with central finite differences of step `h` along the real and
/// (unless the input is marked real) imaginary part of every entry.
pub fn check_gradient(
    f: impl Fn(&Tape, &[Var]) -> Result<Var>,
    inputs: &[Mat],
    real: &[bool],
    h: f64,
) -> Result<GradientCheck> {
    let eval = |xs: &[Mat]| -> Result<f64> {
        let t = Tape::new();
        let vs: Vec<Var> = xs.iter().map(|x| t.var(x.clone())).collect();
        let out = f(&t, &vs)?;
        Ok(t.scalar(out).re)
    };
    let t = Tape::new();
    let vs: Vec<Var> = inputs.iter().map(|x| t.var(x.clone())).collect();
    let out = f(&t, &vs)?;
    let grads = t.grad(out);
    let (mut max_abs, mut max_fd, mut count) = (0.0f64, 0.0f64, 0);
    for (k, x) in inputs.iter().enumerate() {
        let g = grads.wrt(vs[k]);
        for idx in 0..x.len() {
            let parts: &[C64] = if real[k] {
                &[ONE]
            } else {
                &[ONE, C64::new(0.0, 1.0)]
            };
            for &dir in parts {
                let mut xp = inputs.to_vec();
                let mut xm = inputs.to_vec();
                xp[k][idx] += dir * h;
                xm[k][idx] -= dir * h;
                let fd = (eval(&xp)? - eval(&xm)?) / (2.0 * h);
                let ad = if dir == ONE { g[idx].re } else { g[idx].im };
                max_abs = max_abs.max((fd - ad).abs());
                max_fd = max_fd.max(fd.abs());
                count += 1;
            }
        }
    }
    Ok(GradientCheck {
        max_abs_error: max_abs,
        max_rel_error: max_abs / max_fd.max(1e-300),
        directions: count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{Rng, random_complex};

    fn f_mix(t: &Tape, v: &[Var]) -> Result<Var> {
        // Re tr((A B)^-1 A^H) + |sum(A o B)|^2 + log det(B B^H + 1)
        let ab = t.mul(v[0], v[1]);
        let inv = t.inverse(ab)?;
        let ah = t.adjoint(v[0]);
        let x = t.trace(t.mul(inv, ah));
        let y = t.abs2(t.sum(t.hadamard(v[0], v[1])));
        let bbh = t.mul(v[1], t.adjoint(v[1]));
        let ld = t.logdet(t.add_const(bbh, &Mat::identity(3, 3)))?;
        let s = t.add(t.re(x), y);
        Ok(t.add(s, t.re(ld)))
    }

    #[test]
    fn primitive_gradients() {
        let mut rng = Rng::new(3);
        let a = random_complex(3, 3, &mut rng);
        let b = random_complex(3, 3, &mut rng);
        let c = check_gradient(f_mix, &[a, b], &[false, false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
    }

    #[test]
    fn elementwise_and_shapes() {
        let mut rng = Rng::new(5);
        let a = random_complex(2, 3, &mut rng);
        let f = |t: &Tape, v: &[Var]| -> Result<Var> {
            let r = t.reshape(v[0], 3, 2);
            let g = t.gather(r, &[2, 0, 2], &[1, 0]);
            let e = t.exp(t.scale(g, C64::new(0.3, 0.1)));
            let s = t.sqrt(t.add_const(t.cosh(e), &Mat::from_element(3, 2, C64::new(2.0, 0.0))));
            let tk = t.take(s, &[0, 3, 5]);
            let d = t.diag(tk);
            let b = t.blocks(&[vec![d, d], vec![d, t.transpose(d)]]);
            Ok(t.re(t.trace(t.mul(b, t.conj(b)))))
        };
        let c = check_gradient(f, &[a], &[false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
    }

    #[test]
    fn sqrtm_gradient() {
        let mut rng = Rng::new(9);
        let x = random_complex(3, 3, &mut rng) * C64::new(0.3, 0.0);
        let a = Mat::identity(3, 3) * C64::new(2.0, 0.0) + &x * x.adjoint();
        let f = |t: &Tape, v: &[Var]| -> Result<Var> {
            let y = t.sqrtm(v[0])?;
            let w = t.mul(y, y);
            Ok(t.re(t.sum(t.hadamard(w, t.conj(y)))))
        };
        let c = check_gradient(f, std::slice::from_ref(&a), &[false], 1e-6).unwrap();
        assert!(c.max_rel_error < 1e-7, "{c:?}");
        let t = Tape::new();
        let av = t.var(a.clone());
        let y = t.value(t.sqrtm(av).unwrap());
        assert!((&y * &y - &a).norm() < 1e-12);
    }
}
