// Shared by the two kernel crates (`src/lib.rs` and `f64/src/lib.rs`)
// through `include!`, as the push-constant layouts of params.rs are: the
// launch-index helper and the unchecked buffer access macros.

use spirv_std::glam::UVec3;
use spirv_std::spirv;

include!("../../../crates/lightsim-wgpu/src/params.rs");

/// Threads per workgroup of every kernel.
const LOCAL: u32 = 256;

#[inline(always)]
fn lin(gid: UVec3, nwg: UVec3) -> u32 {
    gid.y * nwg.x * LOCAL + gid.x
}

macro_rules! ld {
    ($b:expr, $i:expr) => {
        unsafe { *$b.get_unchecked(($i) as usize) }
    };
}
macro_rules! st {
    ($b:expr, $i:expr, $v:expr) => {
        unsafe { *$b.get_unchecked_mut(($i) as usize) = $v }
    };
}
