// Immediate (push-constant) blocks of the portable kernels: one struct per
// kernel, shared by the host crate (`crates/lightsim-quantum-wgpu`) and the
// kernel crate (`kernels/spirv/`, which `include!`s this file), so both
// sides agree on the layout. Every field is a 32-bit word. 1-D launches
// beyond 65535 workgroups are split over two dimensions; the kernels
// linearise with the `num_workgroups` built-in.

/// `perm_glynn_chunks`: one permanent of size `n`, thread `t` walking the
/// Gray-code steps `[t 2^s, (t + 1) 2^s)` (all `2^(n-1)` when `n - 1 <= s`);
/// a launch covers threads `t0 + i` (long walks go in several submissions).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PChunks {
    pub n: u32,
    pub s: u32,
    pub nthreads: u32,
    pub t0: u32,
}

/// `perm_glynn_batch`: `count` permanents of size `n`; a launch covers
/// matrices `t0 + i`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PBatch {
    pub n: u32,
    pub count: u32,
    pub t0: u32,
}

/// `perm_rep_batch`: `count` items `m x q`, binomial table `w x w`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PRep {
    pub m: u32,
    pub q: u32,
    pub count: u32,
    pub w: u32,
}

/// `slos_level` (`k` photons) and `slos_finalize` (`k` = `n`, all photons);
/// a launch covers occupations `t0 + i`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PSlos {
    pub bdim: u32,
    pub m: u32,
    pub k: u32,
    pub total: u32,
    pub t0: u32,
}

/// `rec_level` (`count` indices from `off` of the level order), `rec_take`
/// and `rec_grad` (`count` entries); `d` dimensions.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PRec {
    pub off: u32,
    pub count: u32,
    pub d: u32,
}

/// `haf_matchings_batch`: `count` matrices of size `n`, one workgroup each.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PHaf {
    pub n: u32,
    pub loops: u32,
    pub count: u32,
    pub per_mat: u32,
}

/// `fma_rate_*`: `iters` rounds of eight chains per thread; `seed` is the
/// bit pattern of an f32.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PRate {
    pub iters: u32,
    pub seed: u32,
}

/// `selftest`: `count` input pairs.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PTest {
    pub count: u32,
}

/// The `_big` kernels: arrays larger than one storage binding are split
/// into `NCH` chunk bindings of `2^sh` complex entries (`sh` here).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PSlosBig {
    pub bdim: u32,
    pub m: u32,
    pub k: u32,
    pub total: u32,
    pub sh: u32,
    pub t0: u32,
}

/// `rec_level_big`, `rec_take_big`, `rec_grad_big`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PRecBig {
    pub off: u32,
    pub count: u32,
    pub d: u32,
    pub sh: u32,
}

/// Chunk bindings per big array.
pub const NCH: usize = 16;
