//! End-to-end benchmark against ANN_GIST1M (1M × 960-dim f32 vectors,
//! 1K queries, 100-NN ground truth).
//!
//! Expects the dataset at `data/gist/gist_{base,query,groundtruth}.{fvecs,ivecs}`.
//!
//! Usage:
//!   cargo run --release --example bench_gist1m
//!
//! Configure K / L / gamma by editing the constants below — this is a
//! measurement tool, not a library API.

use std::path::PathBuf;
use std::time::Instant;

use adriann::clustering::random_sample::{CentroidCount, ClusteringParams, RandomSampleClustering};
use adriann::distances::DistanceMetricKind;
use adriann::io::{read_fvecs_as_array, read_groundtruth};
use adriann::spann::posting_lists::PointData;
use adriann::spann::spann_index::SpannIndex;

/// Head-index size. Target posting list size ~N·L/K. For N=1M, L=8,
/// K=10000 gives ~800 points per list — in line with the SPANN paper's
/// 128–256 sweet spot scaled up to 1M vectors.
const NUM_CENTROIDS: usize = 10_000;
/// Each point is replicated into its L nearest centroids.
const REPLICA_COUNT: usize = 8;
/// Sweep centroid-gating parameter. Larger = more posting lists visited
/// per query (higher recall, higher latency).
const GAMMAS: &[f32] = &[0.05, 0.1, 0.2, 0.4, 0.6];
/// How many centroids to probe per query (SPANN's `k_c`). With K=10000
/// and the caller's top-k=10, we need a decent probe count to get good
/// recall — top-10 alone misses most of the true neighbours.
const PROBE_COUNT: usize = 200;
/// Fixed seed for reproducibility.
const RNG_SEED: u64 = 0xAD1ACABEEFu64;
/// k for Recall@k.
const K: usize = 10;
/// Number of queries to run. GIST1M ships 1000 queries; we run them all.
const NUM_QUERIES: usize = 1000;

fn percentile_us(sorted_us: &[f64], pct: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let rank = (pct / 100.0) * (sorted_us.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted_us[lo]
    } else {
        let frac = rank - lo as f64;
        sorted_us[lo] * (1.0 - frac) + sorted_us[hi] * frac
    }
}

fn recall_at_k(result_ids: &[usize], gt: &[usize], k: usize) -> f32 {
    let cutoff = k.min(gt.len());
    let gt_set: std::collections::HashSet<_> = gt[..cutoff].iter().copied().collect();
    let hits = result_ids
        .iter()
        .take(k)
        .filter(|id| gt_set.contains(id))
        .count();
    hits as f32 / cutoff as f32
}

fn main() {
    let base_path = "data/gist/gist_base.fvecs";
    let query_path = "data/gist/gist_query.fvecs";
    let gt_path = "data/gist/gist_groundtruth.ivecs";

    for p in [base_path, query_path, gt_path] {
        if !PathBuf::from(p).exists() {
            eprintln!(
                "missing dataset file: {}\n\
                 download GIST1M from http://corpus-texmex.irisa.fr/ and extract into data/gist/",
                p
            );
            std::process::exit(1);
        }
    }

    println!("adriANN · GIST1M benchmark");
    println!("--------------------------");

    // -- Load --
    let t0 = Instant::now();
    let data = read_fvecs_as_array(base_path).expect("read base");
    let queries = read_fvecs_as_array(query_path).expect("read query");
    let gt = read_groundtruth(gt_path).expect("read gt");
    let load_secs = t0.elapsed().as_secs_f64();
    println!(
        "loaded {} base × {} dim, {} queries, gt k={} in {:.1}s",
        data.nrows(),
        data.ncols(),
        queries.nrows(),
        gt[0].len(),
        load_secs
    );

    let dim = data.ncols();
    assert_eq!(dim, 960, "GIST is 960-dim; got {}", dim);

    // -- Cluster --
    let t0 = Instant::now();
    let params = ClusteringParams {
        distance_metric: DistanceMetricKind::Euclidean.build(),
        num_centroids: CentroidCount::Absolute(NUM_CENTROIDS),
        replica_count: REPLICA_COUNT,
        rng_seed: Some(RNG_SEED),
    };
    let mut clustering = RandomSampleClustering::new(params, data.view());
    clustering.fit().expect("fit");
    let cluster_secs = t0.elapsed().as_secs_f64();
    let total_assignments: usize = clustering.clusters.iter().map(|c| c.points.len()).sum();
    let avg_list = total_assignments as f64 / clustering.clusters.len() as f64;
    println!(
        "clustered K={} L={} in {:.1}s (avg posting list: {:.0} points)",
        NUM_CENTROIDS, REPLICA_COUNT, cluster_secs, avg_list
    );

    let num_queries = NUM_QUERIES.min(queries.nrows());

    // Table header.
    println!(
        "\n {:>5}  {:>6}  {:>8}  {:>8}  {:>8}  {:>6}  {:>9}",
        "gamma", "recall", "mean µs", "p50 µs", "p95 µs", "qps", "variant"
    );
    println!(
        " {:-<5}  {:-<6}  {:-<8}  {:-<8}  {:-<8}  {:-<6}  {:-<9}",
        "", "", "", "", "", "", ""
    );

    for &gamma in GAMMAS {
        // Build index once per gamma (cheap at this stage; clustering stays fixed).
        let t0 = Instant::now();
        let index = SpannIndex::<960>::build(
            &clustering.data,
            &clustering.clusters,
            None,
            DistanceMetricKind::Euclidean,
            gamma,
            PROBE_COUNT,
        )
        .expect("build");
        let _build_secs = t0.elapsed().as_secs_f64();

        // Pass 1: query()
        let mut latencies_us: Vec<f64> = Vec::with_capacity(num_queries);
        let mut recall_sum = 0.0f32;
        for (i, gt_row) in gt.iter().enumerate().take(num_queries) {
            let q = queries.row(i);
            let q_slice = q.as_slice().expect("row not contiguous");
            let t = Instant::now();
            let hits = index.query(q_slice, K).expect("query");
            latencies_us.push(t.elapsed().as_secs_f64() * 1e6);
            let result_ids: Vec<_> = hits.iter().map(|p| p.point_id).collect();
            recall_sum += recall_at_k(&result_ids, gt_row, K);
        }
        latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_us: f64 = latencies_us.iter().sum::<f64>() / latencies_us.len() as f64;
        println!(
            " {:>5.2}  {:>6.3}  {:>8.1}  {:>8.1}  {:>8.1}  {:>6.0}  {:>9}",
            gamma,
            recall_sum / num_queries as f32,
            mean_us,
            percentile_us(&latencies_us, 50.0),
            percentile_us(&latencies_us, 95.0),
            1.0e6 / mean_us,
            "query"
        );

        // Pass 2: query_into() with reused buffer
        let mut buf: Vec<Option<PointData>> = (0..K).map(|_| None).collect();
        let mut latencies_us: Vec<f64> = Vec::with_capacity(num_queries);
        let mut recall_sum = 0.0f32;
        for (i, gt_row) in gt.iter().enumerate().take(num_queries) {
            let q = queries.row(i);
            let q_slice = q.as_slice().expect("row not contiguous");
            let t = Instant::now();
            let n = index.query_into(q_slice, &mut buf).expect("query_into");
            latencies_us.push(t.elapsed().as_secs_f64() * 1e6);
            let result_ids: Vec<_> = buf[..n]
                .iter()
                .map(|p| p.as_ref().unwrap().point_id)
                .collect();
            recall_sum += recall_at_k(&result_ids, gt_row, K);
        }
        latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_us: f64 = latencies_us.iter().sum::<f64>() / latencies_us.len() as f64;
        println!(
            " {:>5.2}  {:>6.3}  {:>8.1}  {:>8.1}  {:>8.1}  {:>6.0}  {:>9}",
            gamma,
            recall_sum / num_queries as f32,
            mean_us,
            percentile_us(&latencies_us, 50.0),
            percentile_us(&latencies_us, 95.0),
            1.0e6 / mean_us,
            "query_into"
        );
    }
}
