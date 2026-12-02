//! Electro-optic multiscale pipeline of lightsim.
//!
//! RF field in the crystal -> Pockels coupling -> optical response ->
//! gradients, natively:
//!
//! * [`tensor`]: 3x3 algebra and crystal orientations;
//! * [`pockels`]: the full Pockels tensor (Voigt, crystal classes, rotation),
//!   the exact perturbed permittivity and the plane-wave index ellipsoid;
//!   crystal data (LiNbO3, LiTaO3).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]

pub mod pockels;
pub mod tensor;
pub mod section;
pub mod statics;
pub mod optics;
pub mod devices;
pub mod validation;
pub mod grid3d;
pub mod tline;
pub mod pipeline;
pub mod gradient;
