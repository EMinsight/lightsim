//! Macros shared by the kernel files of the FDTD module (main.rs and the
//! files it declares after this one). Macros, not functions: an expansion is
//! the same code as the text it replaces, so the PTX does not change (a
//! function call would load its arguments first and reorder the loads).

/// The global index of the calling thread in a 1-D launch.
macro_rules! global_index {
    () => {
        (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize) + thread::threadIdx_x() as usize
    };
}

/// The thread of a 1-D launch over the `n` entries of a cell list with
/// storage indices `idx` and material ids `matid`: `(t, nu, s, m)`, the
/// entry, `n` as `usize`, its storage index and its material. Returns for
/// the threads past the list.
macro_rules! list_entry {
    ($idx:expr, $matid:expr, $n:expr) => {{
        let t = global_index!();
        let nu = $n as usize;
        if t >= nu {
            return;
        }
        unsafe { (t, nu, *$idx.add(t) as usize, *$matid.add(t) as usize) }
    }};
}

/// Storage index of cell `t` of an interior-indexed box with corner
/// (`x0`, `y0`, `z0`) and extents `ly` x `lz` (as `usize`), x-major with
/// the ghost plane: see the storage layout in main.rs.
macro_rules! box_index {
    ($t:expr, $lyu:expr, $lzu:expr, $x0:expr, $y0:expr, $z0:expr, $ny:expr, $nz:expr) => {{
        let kk = $t % $lzu;
        let jj = ($t / $lzu) % $lyu;
        let ii = $t / ($lzu * $lyu);
        (($x0 as usize + ii + 1) * $ny as usize + $y0 as usize + jj) * $nz as usize
            + $z0 as usize
            + kk
    }};
}

/// The thread of a 1-D launch over one box: `(t, ncell, s)` with `t` the
/// thread's cell in the box, `ncell` the box size and `s` the storage index
/// of the cell. Returns from the kernel for the threads past the box.
macro_rules! box_thread {
    ($x0:expr, $y0:expr, $z0:expr, $lx:expr, $ly:expr, $lz:expr, $ny:expr, $nz:expr) => {{
        let t = global_index!();
        let lzu = $lz as usize;
        let lyu = $ly as usize;
        let ncell = ($lx as usize) * lyu * lzu;
        if t >= ncell {
            return;
        }
        (t, ncell, box_index!(t, lyu, lzu, $x0, $y0, $z0, $ny, $nz))
    }};
}

/// Index of the entry holding launch index `t` in a table of 8-word entries
/// (multi-box descriptors, injection lists) whose word 7 is the launch index
/// of the entry's first element, in ascending order.
macro_rules! find_entry {
    ($table:expr, $n:expr, $t:expr) => {{
        let mut b = 0usize;
        while b + 1 < $n as usize && $t >= *$table.add(8 * (b + 1) + 7) as usize {
            b += 1;
        }
        b
    }};
}

/// The field of component code `comp` (0..6 = Ex, Ey, Ez, Hx, Hy, Hz).
macro_rules! pick_field {
    ($comp:expr, $ex:expr, $ey:expr, $ez:expr, $hx:expr, $hy:expr, $hz:expr) => {
        if $comp == 0 {
            $ex
        } else if $comp == 1 {
            $ey
        } else if $comp == 2 {
            $ez
        } else if $comp == 3 {
            $hx
        } else if $comp == 4 {
            $hy
        } else {
            $hz
        }
    };
}

/// `(along, stride)`: the position of cell (`i`, `j`, `k`) along `axis` and
/// the storage stride of one step along it.
macro_rules! axis_step {
    ($axis:expr, $i:expr, $j:expr, $k:expr, $nyu:expr, $nzu:expr) => {
        if $axis == 0 {
            ($i, $nyu * $nzu)
        } else if $axis == 1 {
            ($j, $nzu)
        } else {
            ($k, 1usize)
        }
    };
}

/// The thread of a 1-D launch over a CPML slab (`pml_e`, `pml_h`):
/// `(t, s, along, stride, b, a, km1, inv)` with `t` the slab-local cell,
/// `s` its storage index, `along` / `stride` as `axis_step!`, the slab
/// coefficients `b`, `a`, `1/kappa - 1` at position `along - a0` and the
/// inverse cell spacing at `along`. Returns for the threads past the slab.
macro_rules! pml_slab_thread {
    ($pb:expr, $pa:expr, $pkinv:expr, $id_a:expr, $axis:expr, $a0:expr,
     $x0:expr, $y0:expr, $z0:expr, $lx:expr, $ly:expr, $lz:expr, $ny:expr, $nz:expr) => {{
        let t = global_index!();
        let lzu = $lz as usize;
        let lyu = $ly as usize;
        let total = ($lx as usize) * lyu * lzu;
        if t >= total {
            return;
        }
        let kk = t % lzu;
        let jj = (t / lzu) % lyu;
        let ii = t / (lzu * lyu);
        let i = $x0 as usize + ii;
        let j = $y0 as usize + jj;
        let k = $z0 as usize + kk;
        let nyu = $ny as usize;
        let nzu = $nz as usize;
        let s = ((i + 1) * nyu + j) * nzu + k;
        let (along, stride) = axis_step!($axis, i, j, k, nyu, nzu);
        let q = along - $a0 as usize;
        unsafe {
            let b = *$pb.add(q);
            let a = *$pa.add(q);
            let km1 = *$pkinv.add(q) - 1.0;
            let inv = *$id_a.add(along);
            (t, s, along, stride, b, a, km1, inv)
        }
    }};
}

/// The thread of a 1-D launch over a box of the adjoint CPML kernels:
/// `(t, i, j, k)`, the cell's interior indices. Returns for the threads past
/// the box.
macro_rules! ad_pml_thread {
    ($x0:expr, $y0:expr, $z0:expr, $lx:expr, $ly:expr, $lz:expr) => {{
        let t = global_index!();
        let lzu = $lz as usize;
        let lyu = $ly as usize;
        if t >= ($lx as usize) * lyu * lzu {
            return;
        }
        (t, $x0 as usize + t / (lzu * lyu), $y0 as usize + (t / lzu) % lyu, $z0 as usize + t % lzu)
    }};
}

/// The two convolved terms `(1/kappa - 1) f + a phi` of the adjoint CPML at
/// slab position `q` for the cell (`i`, `j`, `k`), storage index `s` of the
/// fields `fb`, `fc` and slab-local arrays `pb`, `pc` (corner `sx0`, `sy0`,
/// `sz0`, extents `sly` x `slz`).
macro_rules! ad_pml_terms {
    ($i:expr, $j:expr, $k:expr, $q:expr, $s:expr, $fb:expr, $fc:expr, $pb:expr, $pc:expr,
     $pa:expr, $pkinv:expr, $sx0:expr, $sy0:expr, $sz0:expr, $sly:expr, $slz:expr) => {{
        let ts = (($i - $sx0 as usize) * $sly as usize + ($j - $sy0 as usize)) * $slz as usize + ($k - $sz0 as usize);
        let q = $q;
        let km1 = *$pkinv.add(q) - 1.0;
        let a = *$pa.add(q);
        (km1 * *$fb.add($s) + a * *$pb.add(ts), km1 * *$fc.add($s) + a * *$pc.add(ts))
    }};
}

/// The four-point neighbour averages of the off-diagonal tensor media
/// (`tensor_apply`, `gyro_apply`, `herm_apply`): for the cell at storage
/// index `s` of the component along `axis`, walks the 8 neighbours of the
/// other two components (q < 4: component a+1, q >= 4: a+2) inside the
/// storage planes [p0, p1), wrapping per the `wrap` bits (1: x, 2: y, 4: z),
/// and runs `$acc` for each one present with `$second` (component a+2) and
/// `$o` (its index in the plane-range arrays). Declares the accumulators
/// (`f32`, zero) and the names `$pi`, `$j`, `$k` (the cell's storage plane
/// and indices), `$lo` (p0), `$nyi`, `$nzi` and `$a` (the axis) for the
/// caller.
macro_rules! tensor_neighbours {
    ($s:expr, $ny:expr, $nz:expr, $p0:expr, $p1:expr, $axis:expr, $wrap:expr;
     $pi:ident, $j:ident, $k:ident, $lo:ident, $nyi:ident, $nzi:ident, $a:ident;
     [$($acc:ident),*]; |$second:ident, $o:ident| $body:block) => {
        let $nyi = $ny as i64;
        let $nzi = $nz as i64;
        let plane = ($nyi * $nzi) as usize;
        let $pi = ($s / plane) as i64;
        let rem = ($s % plane) as i64;
        let $j = rem / $nzi;
        let $k = rem % $nzi;
        let $lo = $p0 as i64;
        let hi = $p1 as i64;
        let $a = $axis;
        $(let mut $acc = 0.0f32;)*
        let mut q = 0u32;
        while q < 8 {
            let $second = q >= 4;
            let b = if $second { ($a + 2) % 3 } else { ($a + 1) % 3 };
            let up = (q & 1) != 0;
            let dn = (q & 2) != 0;
            let mut x = $pi + (if up && $a == 0 { 1 } else { 0 }) - (if dn && b == 0 { 1 } else { 0 });
            let mut y = $j + (if up && $a == 1 { 1 } else { 0 }) - (if dn && b == 1 { 1 } else { 0 });
            let mut z = $k + (if up && $a == 2 { 1 } else { 0 }) - (if dn && b == 2 { 1 } else { 0 });
            let mut ok = true;
            if x < $lo || x >= hi {
                if ($wrap & 1) != 0 {
                    x = if x < $lo { x + (hi - $lo) } else { x - (hi - $lo) };
                } else {
                    ok = false;
                }
            }
            if y < 0 || y >= $nyi {
                if ($wrap & 2) != 0 {
                    y = if y < 0 { y + $nyi } else { y - $nyi };
                } else {
                    ok = false;
                }
            }
            if z < 0 || z >= $nzi {
                if ($wrap & 4) != 0 {
                    z = if z < 0 { z + $nzi } else { z - $nzi };
                } else {
                    ok = false;
                }
            }
            if ok {
                let $o = ((x - $lo) * $nyi * $nzi + y * $nzi + z) as usize;
                $body
            }
            q += 1;
        }
    };
}
