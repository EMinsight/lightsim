//! Validation suite: every model against an analytic result or an
//! independent computation. Run with `lightsim quantum validate`.
//!
//! Each case reports the computed value, the reference, the tolerance and
//! the time taken. GPU cases are added by the CLI when it is built with the
//! `cuda` feature.

mod devices;
mod diff;
mod encodings;
mod gaussian;
pub mod gpu;
mod kernels;

pub use diff::diff_cases;
pub use encodings::encoding_cases;

use crate::C64;
use crate::linalg::Rng;
use serde::Serialize;

/// One validation case.
#[derive(Clone, Debug, Serialize)]
pub struct Case {
    pub group: String,
    pub name: String,
    pub value: f64,
    pub reference: f64,
    /// Absolute tolerance on `|value - reference|`.
    pub tolerance: f64,
    pub error: f64,
    pub passed: bool,
    pub seconds: f64,
}

/// Summary of a suite run.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub cases: Vec<Case>,
    pub passed: usize,
    pub failed: usize,
    pub seconds: f64,
}

/// Collects cases.
pub struct Suite {
    pub cases: Vec<Case>,
    filter: Option<String>,
}

impl Suite {
    pub fn new(filter: Option<String>) -> Suite {
        Suite {
            cases: vec![],
            filter,
        }
    }
    /// Run `f` (returning value and reference) and record it.
    pub fn case(&mut self, group: &str, name: &str, tol: f64, f: impl FnOnce() -> (f64, f64)) {
        if let Some(flt) = &self.filter
            && !group.contains(flt.as_str())
            && !name.contains(flt.as_str())
        {
            return;
        }
        let t0 = std::time::Instant::now();
        let (value, reference) = f();
        let seconds = t0.elapsed().as_secs_f64();
        let error = (value - reference).abs();
        let passed = error <= tol && value.is_finite();
        self.cases.push(Case {
            group: group.into(),
            name: name.into(),
            value,
            reference,
            tolerance: tol,
            error,
            passed,
            seconds,
        });
    }
    pub fn report(self, seconds: f64) -> Report {
        let passed = self.cases.iter().filter(|c| c.passed).count();
        let failed = self.cases.len() - passed;
        Report {
            cases: self.cases,
            passed,
            failed,
            seconds,
        }
    }
}

fn rel(a: C64, b: C64) -> f64 {
    (a - b).norm() / b.norm().max(1e-300)
}

/// Add the CPU cases to `s` (every group; the random inputs are drawn from
/// one generator in this order).
pub fn cpu_cases(s: &mut Suite) {
    let mut rng = Rng::new(2026);
    kernels::cases(s, &mut rng);
    gaussian::cases(s, &mut rng);
    devices::cases(s, &mut rng);
    diff_cases(s);
    encoding_cases(s);
}

/// Run the CPU suite.
pub fn run_cpu(filter: Option<String>) -> Report {
    let t0 = std::time::Instant::now();
    let mut s = Suite::new(filter);
    cpu_cases(&mut s);
    s.report(t0.elapsed().as_secs_f64())
}

#[cfg(test)]
mod tests {
    #[test]
    fn suite_passes() {
        let r = super::run_cpu(None);
        for c in &r.cases {
            if !c.passed {
                eprintln!(
                    "FAIL [{}] {}: value {} reference {} error {:.3e} tol {:.1e}",
                    c.group, c.name, c.value, c.reference, c.error, c.tolerance
                );
            }
        }
        eprintln!(
            "{} passed, {} failed, {:.2} s",
            r.passed, r.failed, r.seconds
        );
        assert_eq!(r.failed, 0);
    }
}
