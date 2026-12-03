//! The `lightsim quantum` commands of the command-line program ([`run`] is
//! called by lightsim-cli with the arguments after `quantum`).
//!
//! ```text
//! lightsim quantum run SPEC.json [-o OUT.json] [--stream]
//! lightsim quantum validate [--filter TEXT] [--json OUT.json] [--gpu [DEVICE]] [--precision f64|ds]
//! lightsim quantum bench [--json OUT.json] [--gpu [DEVICE]] [--precision f64|ds] [--quick] [--only permanent,hafnian,distribution,threshold]
//! lightsim quantum info
//! lightsim quantum catalog
//! ```
//!
//! `run` reads a JSON document (docs/quantum/reference/json-spec.md), writes the result
//! document to OUT (or stdout) and reports progress as JSON lines on stderr:
//! `{"event": "progress", "task": 0, "tasks": 3, "fraction": 0.33, "message": "..."}`.
//! With `--stream` both progress and the final `{"event": "result", "result": {...}}`
//! go to stdout as JSON lines, one object per line (for a GUI reading a pipe).
//!
//! `--gpu DEVICE`: `N` or `cuda:N` (the CUDA backend, feature `cuda`),
//! `vulkan:N` or `metal:N` (the portable backend, feature `wgpu`; `--precision`
//! picks f64 or double-single, by default f64 where the device has it). A bare
//! `--gpu` is CUDA device 0 in a CUDA build, else the first portable device;
//! `--gpu N` in a build without CUDA is the n-th portable device.

#![allow(clippy::needless_range_loop)]

use anyhow::{Context, Result, bail};
use lightsim_quantum::validate::{Report, Suite};
use serde_json::json;
use std::io::Write;
use std::time::Instant;

struct Args {
    cmd: Option<String>,
    pos: Vec<String>,
    flags: std::collections::HashMap<String, Option<String>>,
}

fn parse(args: impl Iterator<Item = String>) -> Args {
    let mut it = args.peekable();
    let cmd = it.next();
    let mut pos = vec![];
    let mut flags = std::collections::HashMap::new();
    while let Some(a) = it.next() {
        if let Some(name) = a.strip_prefix("--").or_else(|| a.strip_prefix('-')) {
            let val = match it.peek() {
                Some(v) if !v.starts_with('-') => it.next(),
                _ => None,
            };
            flags.insert(name.to_string(), val);
        } else {
            pos.push(a);
        }
    }
    Args { cmd, pos, flags }
}

impl Args {
    fn flag(&self, k: &str) -> bool {
        self.flags.contains_key(k)
    }
    fn val(&self, k: &str) -> Option<String> {
        self.flags.get(k).cloned().flatten()
    }
}

fn cmd_run(a: &Args) -> Result<()> {
    let path = a
        .pos
        .first()
        .context("usage: lightsim quantum run SPEC.json [-o OUT.json] [--stream]")?;
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let doc: serde_json::Value =
        serde_json::from_str(&text).context("parsing the JSON document")?;
    let base = std::path::Path::new(path)
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .to_path_buf();
    let stream = a.flag("stream");
    let t0 = Instant::now();
    let mut cb = |p: &lightsim_quantum::spec::Progress| {
        let line = json!({"event": "progress", "task": p.task, "tasks": p.tasks, "fraction": p.fraction, "message": p.message, "elapsed": t0.elapsed().as_secs_f64()});
        if stream {
            println!("{line}");
            let _ = std::io::stdout().flush();
        } else {
            eprintln!("{line}");
        }
    };
    let res = match lightsim_quantum::spec::run(&doc, &base, &mut cb) {
        Ok(r) => r,
        Err(e) => {
            let line = json!({"event": "error", "message": e.to_string()});
            if stream {
                println!("{line}");
            }
            bail!("{e}");
        }
    };
    if stream {
        println!("{}", json!({"event": "result", "result": res}));
    } else if let Some(o) = a.val("o").or(a.val("out")) {
        std::fs::write(&o, serde_json::to_string_pretty(&res)?)?;
        eprintln!("wrote {o}");
    } else {
        println!("{}", serde_json::to_string_pretty(&res)?);
    }
    Ok(())
}

fn print_report(r: &Report, title: &str) {
    println!("{title}");
    let mut group = String::new();
    for c in &r.cases {
        if c.group != group {
            group = c.group.clone();
            println!("  [{group}]");
        }
        println!(
            "    {} {:<92} value {:<14.8e} ref {:<14.8e} err {:.1e} (tol {:.0e}) {:.3} s",
            if c.passed { "PASS" } else { "FAIL" },
            c.name,
            c.value,
            c.reference,
            c.error,
            c.tolerance,
            c.seconds
        );
    }
    println!(
        "{} passed, {} failed, {:.2} s",
        r.passed, r.failed, r.seconds
    );
}

/// A GPU named by `--gpu`.
#[derive(Clone, Debug)]
enum GpuDev {
    /// CUDA device ordinal (the CUDA backend)
    Cuda(usize),
    /// A device of the portable backend (`vulkan:N[:f64|ds]`, `metal:N`)
    #[cfg(feature = "wgpu")]
    Portable(lightsim_quantum_wgpu::DeviceSpec),
}

impl GpuDev {
    /// The title suffix of the validation report (`GPU 0` for CUDA, as before).
    fn title(&self) -> String {
        match self {
            GpuDev::Cuda(o) => format!("GPU {o}"),
            #[cfg(feature = "wgpu")]
            GpuDev::Portable(d) => format!("GPU {}", d.id()),
        }
    }
}

fn gpu_device(a: &Args) -> Result<Option<GpuDev>> {
    if !a.flag("gpu") {
        return Ok(None);
    }
    let prec = a.val("precision");
    let v = a.val("gpu");
    let v = v.as_deref().unwrap_or("");
    if let Ok(o) = v.parse::<usize>() {
        // a CUDA ordinal; in a build with only the portable backend, the
        // n-th portable GPU
        if cfg!(feature = "wgpu") && !cfg!(feature = "cuda") {
            return portable_nth(o, prec.as_deref()).map(Some);
        }
        return Ok(Some(GpuDev::Cuda(o)));
    }
    if let Some(o) = v.strip_prefix("cuda") {
        let o = o.trim_start_matches(':');
        return Ok(Some(GpuDev::Cuda(if o.is_empty() {
            0
        } else {
            o.parse().context("bad CUDA device")?
        })));
    }
    if v.is_empty() && (cfg!(feature = "cuda") || !cfg!(feature = "wgpu")) {
        return Ok(Some(GpuDev::Cuda(0)));
    }
    portable_device(v, prec.as_deref()).map(Some)
}

#[cfg(feature = "wgpu")]
fn portable_device(v: &str, prec: Option<&str>) -> Result<GpuDev> {
    use lightsim_quantum_wgpu::{DeviceSpec, Precision};
    let mut spec = if v.is_empty() {
        DeviceSpec::default_device().context("no Vulkan or Metal GPU found")?
    } else {
        match DeviceSpec::parse(v) {
            Some(r) => r?,
            None => bail!("unknown GPU device '{v}' (use N, cuda:N, vulkan:N or metal:N)"),
        }
    };
    if let Some(p) = prec {
        spec.precision = Some(Precision::parse(p)?);
    }
    Ok(GpuDev::Portable(spec))
}

#[cfg(feature = "wgpu")]
fn portable_nth(n: usize, prec: Option<&str>) -> Result<GpuDev> {
    let mut d = portable_device("", prec)?;
    if let GpuDev::Portable(spec) = &mut d {
        spec.index = n;
    }
    Ok(d)
}

#[cfg(not(feature = "wgpu"))]
fn portable_nth(n: usize, _prec: Option<&str>) -> Result<GpuDev> {
    Ok(GpuDev::Cuda(n))
}

#[cfg(not(feature = "wgpu"))]
fn portable_device(v: &str, _prec: Option<&str>) -> Result<GpuDev> {
    if v.starts_with("vulkan") || v.starts_with("metal") {
        bail!(
            "this binary was built without the portable GPU backend (cargo build --release --features wgpu)"
        )
    }
    bail!("unknown GPU device '{v}' (use N or cuda:N)")
}

fn cmd_validate(a: &Args) -> Result<()> {
    let filter = a.val("filter");
    let t0 = Instant::now();
    let mut s = Suite::new(filter);
    if !a.flag("gpu-only") {
        lightsim_quantum::validate::cpu_cases(&mut s);
    }
    let dev = gpu_device(a)?;
    if let Some(d) = &dev {
        gpu_cases(&mut s, d)?;
    }
    let r = s.report(t0.elapsed().as_secs_f64());
    print_report(
        &r,
        &format!(
            "lightsim quantum {} validation ({} threads{})",
            lightsim_quantum::VERSION,
            rayon::current_num_threads(),
            dev.as_ref()
                .map(|d| format!(", {}", d.title()))
                .unwrap_or_default()
        ),
    );
    if let Some(o) = a.val("json") {
        let mut v = serde_json::to_value(&r)?;
        v["device"] = json!(device_label(dev.as_ref()));
        std::fs::write(&o, serde_json::to_string_pretty(&v)?)?;
        eprintln!("wrote {o}");
    }
    if r.failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

fn device_label(dev: Option<&GpuDev>) -> String {
    match dev {
        None => "cpu".into(),
        Some(GpuDev::Cuda(o)) => cuda_name(*o),
        #[cfg(feature = "wgpu")]
        Some(GpuDev::Portable(d)) => {
            let name = lightsim_quantum_wgpu::device_name(d).unwrap_or_else(|_| d.id());
            format!("{name} ({})", d.id())
        }
    }
}

#[cfg(feature = "cuda")]
fn cuda_name(o: usize) -> String {
    lightsim_quantum_cuda::device_name(o).unwrap_or_else(|_| format!("GPU {o}"))
}

#[cfg(not(feature = "cuda"))]
fn cuda_name(o: usize) -> String {
    format!("GPU {o}")
}

fn gpu_cases(s: &mut Suite, dev: &GpuDev) -> Result<()> {
    match dev {
        GpuDev::Cuda(o) => cuda_cases(s, *o),
        #[cfg(feature = "wgpu")]
        GpuDev::Portable(d) => lightsim_quantum_wgpu::validate_cases(s, d),
    }
}

#[cfg(feature = "cuda")]
fn cuda_cases(s: &mut Suite, ord: usize) -> Result<()> {
    lightsim_quantum_cuda::validate_cases(s, ord)
}

#[cfg(not(feature = "cuda"))]
fn cuda_cases(_s: &mut Suite, _ord: usize) -> Result<()> {
    bail!("this binary was built without the cuda feature (cargo build --release --features cuda)")
}

fn time_best(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn cmd_bench(a: &Args) -> Result<()> {
    use lightsim_quantum::linalg::{Rng, haar_unitary, random_complex, random_symmetric};
    let quick = a.flag("quick");
    let only = a.val("only");
    let want = |k: &str| {
        only.as_deref()
            .map(|o| o.split(',').any(|x| x == k))
            .unwrap_or(true)
    };
    let mut rows = vec![];
    let mut rng = Rng::new(7);
    let threads = rayon::current_num_threads();
    let perm_sizes: Vec<usize> = if !want("permanent") {
        vec![]
    } else if quick {
        vec![10, 16, 20]
    } else {
        vec![10, 16, 20, 24, 26, 28, 30]
    };
    for &n in &perm_sizes {
        let m = random_complex(n, n, &mut rng);
        let reps = if n <= 20 { 5 } else { 2 };
        let t1 = time_best(reps, || {
            std::hint::black_box(lightsim_quantum::permanent::glynn(&m));
        });
        let tn = time_best(reps, || {
            std::hint::black_box(lightsim_quantum::permanent::glynn_parallel(&m, threads * 8));
        });
        println!("permanent n={n:>2}: 1 thread {t1:.4e} s, {threads} threads {tn:.4e} s");
        rows.push(json!({"kernel": "permanent", "n": n, "cpu_1thread_s": t1, "cpu_threads_s": tn, "threads": threads}));
    }
    let haf_sizes: Vec<usize> = if !want("hafnian") {
        vec![]
    } else if quick {
        vec![12, 20]
    } else {
        vec![12, 20, 24, 28, 32]
    };
    for &n in &haf_sizes {
        let m = random_symmetric(n, &mut rng);
        let tn = time_best(2, || {
            std::hint::black_box(lightsim_quantum::hafnian::hafnian(&m));
        });
        println!("hafnian {n}x{n}: {threads} threads {tn:.4e} s");
        rows.push(json!({"kernel": "hafnian", "n": n, "cpu_threads_s": tn, "threads": threads}));
    }
    // boson-sampling distribution: N photons in M modes, every output probability
    let dist_sizes: &[(usize, usize)] = if !want("distribution") {
        &[]
    } else if quick {
        &[(4, 8)]
    } else {
        &[(4, 8), (5, 10), (6, 12), (7, 14), (8, 16), (10, 20)]
    };
    for &(np, nm) in dist_sizes {
        let u = haar_unitary(nm, &mut rng);
        let mut s = vec![0usize; nm];
        for k in 0..np {
            s[k] = 1;
        }
        let t = time_best(2, || {
            std::hint::black_box(lightsim_quantum::fock::slos_probabilities(&u, &s));
        });
        let nout = lightsim_quantum::linalg::binomial(nm + np - 1, np);
        let tp = if np <= 8 {
            Some(time_best(1, || {
                std::hint::black_box(
                    lightsim_quantum::fock::distribution_permanents(&u, &s, 0.0).unwrap(),
                );
            }))
        } else {
            None
        };
        println!(
            "full distribution {np} photons / {nm} modes ({nout} outcomes): SLOS {t:.4e} s, permanents {}",
            tp.map(|x| format!("{x:.4e} s")).unwrap_or("-".into())
        );
        rows.push(json!({"kernel": "distribution", "photons": np, "modes": nm, "outcomes": nout, "cpu_threads_s": t, "cpu_permanents_s": tp, "threads": threads}));
    }
    // GBS threshold distribution
    for &m in if !want("threshold") {
        &[][..]
    } else if quick {
        &[8usize][..]
    } else {
        &[8usize, 12, 16][..]
    } {
        let u = haar_unitary(m, &mut rng);
        let mut g = lightsim_quantum::gaussian::Gaussian::vacuum(m);
        for i in 0..m {
            g.squeeze(i, 0.5, 0.0);
        }
        g.passive(&(0..m).collect::<Vec<_>>(), &u, 0.0)?;
        let t = time_best(2, || {
            std::hint::black_box(g.threshold_distribution(None));
        });
        println!("GBS threshold distribution, {m} modes (2^{m} patterns): {t:.4e} s");
        rows.push(json!({"kernel": "threshold_distribution", "modes": m, "cpu_threads_s": t, "threads": threads}));
    }
    let dev = gpu_device(a)?;
    if let Some(d) = &dev {
        gpu_bench(&mut rows, d, quick)?;
    }
    if let Some(o) = a.val("json") {
        std::fs::write(
            &o,
            serde_json::to_string_pretty(
                &json!({"version": lightsim_quantum::VERSION, "device": device_label(dev.as_ref()), "rows": rows}),
            )?,
        )?;
        eprintln!("wrote {o}");
    }
    Ok(())
}

fn gpu_bench(rows: &mut Vec<serde_json::Value>, dev: &GpuDev, quick: bool) -> Result<()> {
    match dev {
        GpuDev::Cuda(o) => cuda_bench(rows, *o, quick),
        #[cfg(feature = "wgpu")]
        GpuDev::Portable(d) => lightsim_quantum_wgpu::bench(rows, d, quick),
    }
}

#[cfg(feature = "cuda")]
fn cuda_bench(rows: &mut Vec<serde_json::Value>, ord: usize, quick: bool) -> Result<()> {
    lightsim_quantum_cuda::bench(rows, ord, quick)
}

#[cfg(not(feature = "cuda"))]
fn cuda_bench(_rows: &mut Vec<serde_json::Value>, _ord: usize, _quick: bool) -> Result<()> {
    bail!("this binary was built without the cuda feature")
}

fn cmd_info() -> Result<()> {
    println!("lightsim quantum {}", lightsim_quantum::VERSION);
    println!("CPU threads: {}", rayon::current_num_threads());
    gpu_info();
    portable_info();
    Ok(())
}

#[cfg(feature = "wgpu")]
fn portable_info() {
    for api in lightsim_quantum_wgpu::Api::available() {
        let devs = lightsim_quantum_wgpu::devices(api);
        println!("{} devices: {}", api.name(), devs.len());
        for d in devs {
            println!(
                "  {}: {} (default precision {})",
                d.id(),
                d.summary(),
                d.default_precision().name()
            );
        }
    }
}

#[cfg(not(feature = "wgpu"))]
fn portable_info() {
    println!("Vulkan / Metal: not built (enable the wgpu feature)");
}

#[cfg(feature = "cuda")]
fn gpu_info() {
    match lightsim_quantum_cuda::device_count() {
        Ok(n) => {
            println!("CUDA devices: {n}");
            for i in 0..n {
                println!(
                    "  {i}: {}",
                    lightsim_quantum_cuda::device_name(i).unwrap_or_default()
                );
            }
        }
        Err(e) => println!("CUDA unavailable: {e}"),
    }
}

#[cfg(not(feature = "cuda"))]
fn gpu_info() {
    println!("CUDA: not built (enable the cuda feature)");
}

/// Run one `lightsim quantum` command; `args` are the arguments after
/// `quantum` (the command name first).
pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let a = parse(args);
    match a.cmd.as_deref() {
        Some("run") => cmd_run(&a),
        Some("validate") => cmd_validate(&a),
        Some("bench") => cmd_bench(&a),
        Some("info") => cmd_info(),
        Some("catalog") => {
            println!(
                "{}",
                serde_json::to_string_pretty(&lightsim_quantum::spec::component_catalog())?
            );
            Ok(())
        }
        Some("version") | Some("--version") => {
            println!("{}", lightsim_quantum::VERSION);
            Ok(())
        }
        _ => {
            eprintln!("usage: lightsim quantum <run|validate|bench|info|catalog> ...");
            std::process::exit(2);
        }
    }
}
