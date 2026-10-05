//! Cross-cut X1 (paper: K1) — per-distance cost of masked kernels.
//!
//! Compares per-op latency of:
//! - **repack**: copy focus dims into a contiguous scratch buffer, then the contiguous metric
//!   through `Metric::similarity` (AVX/SSE/NEON dispatch), exactly as the engine's repack path
//! - **gather**: score focus dims in place (`vgatherdps` on x86_64 AVX2; scalar elsewhere)
//! - **contiguous**: the same metric over `d_sub` coordinates that are already contiguous,
//!   i.e. the cost of a focus set laid out contiguously; at `d_sub == full_dim` this is the
//!   plain full-vector distance that unmasked HNSW search pays (same `Metric::similarity`).
//!
//! Note: `segment::spaces::simple::{dot,euclid}_similarity` are the *scalar* reference
//! loops; the SIMD kernels are reached only through `Metric::similarity`. An earlier version
//! of this bench passed the scalar `dot_similarity` to repack, which understated repack.
//!
//! Two configurations:
//! - `wide`: Dot over `full_dim = 1536`, focus dims spread across the vector
//! - `sift`: Euclid over `full_dim = 128` (SIFT1M width, the in-engine corpus), so the
//!   gather cost at ratios 0.25 / 0.75 / 1.0 can be compared with one full contiguous distance
//!
//! Each configuration runs `TRIALS` trials with a fresh fixture seed; kernel order rotates
//! per trial. Emits CSV
//! (`config,metric,full_dim,d_sub,kernel,ns_mean,ns_std,trials`) for
//! `DB_systems/research/xcut1_gather_vs_repack/plot_xcut1_kernel_bench.py`.
//!
//! ## Run
//!
//! ```bash
//! cd XQdrant
//! # Fast path: measure + write CSV only (skip Criterion groups)
//! XQDRANT_KERNEL_BENCH_CSV_ONLY=1 cargo bench -p segment --bench masked_kernel_bench
//!
//! # CSV default: target/masked_kernel_bench/kernel_bench.csv
//! # Override:    XQDRANT_KERNEL_BENCH_CSV=/path/to/kernel_bench.csv
//! ```

use std::fs::{self, File};
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::types::ScoreType;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use segment::data_types::vectors::VectorElementType;
use segment::spaces::metric::Metric;
use segment::spaces::simple::{DotProductMetric, EuclidMetric};
use segment::types::Distance;
use segment::vector_storage::query_scorer::masked_kernels::{score_gather_f32, score_repack_f32};

const NUM_VECTORS: usize = 2048;
const WARMUP_ITERS: usize = 2_000;
const MEASURE_ITERS: usize = 200_000;
const TRIALS: u64 = 5;
const KERNELS: [&str; 3] = ["repack", "gather", "contiguous"];

type Similarity = fn(&[VectorElementType], &[VectorElementType]) -> ScoreType;

struct Config {
    name: &'static str,
    metric: &'static str,
    distance: Distance,
    similarity: Similarity,
    full_dim: usize,
    d_subs: &'static [usize],
}

const CONFIGS: &[Config] = &[
    Config {
        name: "wide",
        metric: "dot",
        distance: Distance::Dot,
        similarity: <DotProductMetric as Metric<VectorElementType>>::similarity,
        full_dim: 1536,
        d_subs: &[32, 128, 192, 384, 768],
    },
    Config {
        name: "sift",
        metric: "euclid",
        distance: Distance::Euclid,
        similarity: <EuclidMetric as Metric<VectorElementType>>::similarity,
        full_dim: 128,
        d_subs: &[32, 96, 128],
    },
];

fn csv_path() -> PathBuf {
    if let Ok(p) = std::env::var("XQDRANT_KERNEL_BENCH_CSV") {
        return PathBuf::from(p);
    }
    let target = std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| "target".into());
    PathBuf::from(target)
        .join("masked_kernel_bench")
        .join("kernel_bench.csv")
}

fn csv_only() -> bool {
    matches!(
        std::env::var("XQDRANT_KERNEL_BENCH_CSV_ONLY").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE")
    )
}

fn make_fixture(
    full_dim: usize,
    d_sub: usize,
    rng: &mut StdRng,
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<usize>) {
    let query: Vec<f32> = (0..d_sub).map(|_| rng.random_range(-1.0..1.0)).collect();
    let vectors: Vec<Vec<f32>> = (0..NUM_VECTORS)
        .map(|_| (0..full_dim).map(|_| rng.random_range(-1.0..1.0)).collect())
        .collect();
    // Spread focus dims evenly across the full vector (non-contiguous unless d_sub == full_dim).
    let dims: Vec<usize> = (0..d_sub).map(|i| i * full_dim / d_sub).collect();
    (query, vectors, dims)
}

fn score_once(
    cfg: &Config,
    kernel: &str,
    query: &[f32],
    vector: &[f32],
    dims: &[usize],
    scratch: &mut [f32],
) -> ScoreType {
    match kernel {
        "repack" => score_repack_f32(query, vector, dims, scratch, cfg.similarity),
        "gather" => score_gather_f32(cfg.distance, query, vector, dims),
        "contiguous" => (cfg.similarity)(query, &vector[..dims.len()]),
        _ => unreachable!(),
    }
}

/// Gather and repack must compute the same masked score.
fn check_equivalence(cfg: &Config, query: &[f32], vectors: &[Vec<f32>], dims: &[usize]) {
    let mut scratch = vec![0.0f32; dims.len()];
    for v in vectors.iter().take(16) {
        let a = score_once(cfg, "repack", query, v, dims, &mut scratch);
        let b = score_once(cfg, "gather", query, v, dims, &mut scratch);
        let tol = 1e-3 * a.abs().max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "{} d_sub={}: repack {a} != gather {b}",
            cfg.name,
            dims.len()
        );
    }
}

fn measure_ns_per_op(
    cfg: &Config,
    kernel: &str,
    query: &[f32],
    vectors: &[Vec<f32>],
    dims: &[usize],
) -> f64 {
    let mut scratch = vec![0.0f32; dims.len()];
    let mut vi = 0usize;

    for _ in 0..WARMUP_ITERS {
        black_box(score_once(cfg, kernel, query, &vectors[vi % NUM_VECTORS], dims, &mut scratch));
        vi += 1;
    }

    let start = Instant::now();
    for _ in 0..MEASURE_ITERS {
        black_box(score_once(cfg, kernel, black_box(query), &vectors[vi % NUM_VECTORS], dims, &mut scratch));
        vi += 1;
    }
    start.elapsed().as_nanos() as f64 / MEASURE_ITERS as f64
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

struct Row {
    config: &'static str,
    metric: &'static str,
    full_dim: usize,
    d_sub: usize,
    kernel: &'static str,
    mean: f64,
    std: f64,
}

fn write_kernel_csv(rows: &[Row]) {
    let path = csv_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create CSV parent dir");
    }
    let mut f = File::create(&path).expect("create kernel_bench.csv");
    writeln!(f, "config,metric,full_dim,d_sub,kernel,ns_mean,ns_std,trials").unwrap();
    for r in rows {
        writeln!(
            f,
            "{},{},{},{},{},{:.4},{:.4},{}",
            r.config, r.metric, r.full_dim, r.d_sub, r.kernel, r.mean, r.std, TRIALS
        )
        .unwrap();
    }
    eprintln!("[masked_kernel_bench] wrote {}", path.display());
}

fn collect_csv_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    eprintln!("[masked_kernel_bench] measuring repack / gather / contiguous, T={TRIALS}");
    for cfg in CONFIGS {
        for &d_sub in cfg.d_subs {
            let mut samples: Vec<Vec<f64>> = vec![Vec::new(); KERNELS.len()];
            for trial in 0..TRIALS {
                let mut rng = StdRng::seed_from_u64(42 + trial);
                let (query, vectors, dims) = make_fixture(cfg.full_dim, d_sub, &mut rng);
                check_equivalence(cfg, &query, &vectors, &dims);
                // Rotate kernel order across trials so drift does not favor one kernel.
                for k in 0..KERNELS.len() {
                    let ki = (k + trial as usize) % KERNELS.len();
                    let ns = measure_ns_per_op(cfg, KERNELS[ki], &query, &vectors, &dims);
                    samples[ki].push(ns);
                }
            }
            for (ki, kernel) in KERNELS.iter().enumerate() {
                let (mean, std) = mean_std(&samples[ki]);
                eprintln!(
                    "  {:<4} {:<6} full={:>4} d_sub={:>4} {:<10} {:>8.2} ± {:.2} ns/op",
                    cfg.name, cfg.metric, cfg.full_dim, d_sub, kernel, mean, std
                );
                rows.push(Row {
                    config: cfg.name,
                    metric: cfg.metric,
                    full_dim: cfg.full_dim,
                    d_sub,
                    kernel,
                    mean,
                    std,
                });
            }
        }
    }
    write_kernel_csv(&rows);
    rows
}

fn masked_kernel_bench(c: &mut Criterion) {
    // Always emit CSV first so a long Criterion run can be interrupted safely.
    let _rows = collect_csv_rows();

    if csv_only() {
        eprintln!("[masked_kernel_bench] CSV_ONLY=1 — skipping Criterion groups");
        // Register a no-op so criterion_main still succeeds.
        c.bench_function("csv_only_noop", |b| b.iter(|| black_box(0u64)));
        return;
    }

    for cfg in CONFIGS {
        for &d_sub in cfg.d_subs {
            let mut rng = StdRng::seed_from_u64(42);
            let (query, vectors, dims) = make_fixture(cfg.full_dim, d_sub, &mut rng);
            let mut group = c.benchmark_group(format!("masked_kernel_{}_d{d_sub}", cfg.name));
            group
                .sample_size(20)
                .measurement_time(Duration::from_secs(2));
            for kernel in KERNELS {
                group.bench_function(kernel, |b| {
                    let mut scratch = vec![0.0f32; dims.len()];
                    let mut i = 0usize;
                    b.iter(|| {
                        let v = &vectors[i % NUM_VECTORS];
                        i += 1;
                        black_box(score_once(cfg, kernel, &query, v, &dims, &mut scratch))
                    });
                });
            }
            group.finish();
        }
    }
}

criterion_group!(benches, masked_kernel_bench);
criterion_main!(benches);
