//! # lightsim-quantum
//!
//! Quantum light in photonic integrated circuits. Circuits are built from
//! classical scattering matrices (from lightsim, from files, or ideal
//! built-ins); photons ([`fock`], [`spectral`]) and Gaussian states
//! ([`gaussian`]) are propagated through them, sources ([`sources`]) and
//! detectors ([`detectors`]) are modelled from device parameters, and the
//! results are state vectors, density matrices, probabilities, fidelities and
//! process matrices ([`gates`]).

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_strip
)]

pub mod circuit;
pub mod detectors;
pub mod device;
pub mod diff;
pub mod distill;
pub mod fock;
pub mod gates;
pub mod gaussian;
pub mod hafnian;
pub mod linalg;
pub mod permanent;
pub mod sources;
pub mod spec;
pub mod spectral;
pub mod validate;

/// Complex double.
pub type C64 = num_complex::Complex64;
/// Dense complex matrix.
pub type Mat = nalgebra::DMatrix<C64>;
/// Dense complex vector.
pub type CVec = nalgebra::DVector<C64>;

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The input is invalid (bad dimensions, gain, unknown names...).
    #[error("invalid input: {0}")]
    Invalid(String),
    /// A numerical failure (singular matrix, no convergence).
    #[error("numerical error: {0}")]
    Numerical(String),
    /// Reading or writing a file.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Result alias.
pub type Result<T> = std::result::Result<T, Error>;
