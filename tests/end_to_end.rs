//! End-to-end tests for the SPANN index.
//!
//! Each test builds an index into a unique temp directory so the tests can
//! run in parallel without stepping on each other.

use adriann::clustering::random_sample::{CentroidCount, ClusteringParams, RandomSampleClustering};
use adriann::distances::DistanceMetricKind;
use adriann::spann::spann_index::SpannIndex;
use ndarray::{Array1, Array2};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::path::PathBuf;

fn temp_dir(tag: &str) -> String {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "adriann-test-{}-{}-{}",
        tag,
        std::process::id(),
        rand::random::<u64>()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p.to_string_lossy().into_owned()
}

fn random_data(n: usize, seed: u64) -> Array2<f32> {
    let mut rng = SmallRng::seed_from_u64(seed);
    Array2::from_shape_fn((n, 4), |_| rng.gen::<f32>())
}

fn build_index_with_metric(
    data: &Array2<f32>,
    metric: DistanceMetricKind,
    dir: &str,
) -> SpannIndex<4> {
    let params = ClusteringParams {
        distance_metric: metric.build(),
        num_centroids: CentroidCount::Absolute(20),
        replica_count: 4,
        rng_seed: Some(123),
    };
    let mut clustering = RandomSampleClustering::new(params, data.view());
    clustering.fit().expect("fit");
    let index =
        SpannIndex::<4>::build(&clustering.data, &clustering.clusters, dir, metric, 0.5_f32)
            .expect("build");
    index.save().expect("save");
    index
}

#[test]
fn exact_match_returns_query_at_rank_0() {
    let data = random_data(200, 7);
    let dir = temp_dir("exact");
    let idx = build_index_with_metric(&data, DistanceMetricKind::Euclidean, &dir);

    let query: Array1<f32> = data.row(17).to_owned();
    let result = idx
        .find_k_nearest_neighbor_spann(&query.view(), 5)
        .expect("search");
    assert!(!result.is_empty());
    assert_eq!(
        result[0].point_id, 17,
        "expected the query's own index at rank 0, got {}",
        result[0].point_id
    );
    let _ = std::fs::remove_dir_all(PathBuf::from(dir));
}

#[test]
fn metric_choice_changes_results() {
    // Regression guard for the previously-hardcoded SquaredEuclideanDistance
    // in the search path. With Manhattan clustering and Manhattan ranking,
    // at least one query's neighbour set should differ from Euclidean.
    let data = random_data(200, 11);

    let dir_euc = temp_dir("euc");
    let dir_man = temp_dir("man");
    let idx_euc = build_index_with_metric(&data, DistanceMetricKind::Euclidean, &dir_euc);
    let idx_man = build_index_with_metric(&data, DistanceMetricKind::Manhattan, &dir_man);

    let mut any_differs = false;
    for q_idx in 0..20 {
        let query: Array1<f32> = data.row(q_idx).to_owned();
        let e = idx_euc
            .find_k_nearest_neighbor_spann(&query.view(), 5)
            .expect("euc");
        let m = idx_man
            .find_k_nearest_neighbor_spann(&query.view(), 5)
            .expect("man");
        let e_ids: Vec<_> = e.iter().map(|p| p.point_id).collect();
        let m_ids: Vec<_> = m.iter().map(|p| p.point_id).collect();
        if e_ids != m_ids {
            any_differs = true;
            break;
        }
    }
    assert!(
        any_differs,
        "Euclidean and Manhattan produced identical top-5 for every query"
    );
    let _ = std::fs::remove_dir_all(PathBuf::from(dir_euc));
    let _ = std::fs::remove_dir_all(PathBuf::from(dir_man));
}

#[test]
fn save_load_roundtrip() {
    let data = random_data(150, 13);
    let dir = temp_dir("rt");
    let idx = build_index_with_metric(&data, DistanceMetricKind::Euclidean, &dir);

    let query: Array1<f32> = data.row(42).to_owned();
    let before = idx
        .find_k_nearest_neighbor_spann(&query.view(), 5)
        .expect("search before");

    // Drop the built index and reload from disk.
    drop(idx);
    let reloaded = SpannIndex::<4>::load(&dir).expect("load");
    let after = reloaded
        .find_k_nearest_neighbor_spann(&query.view(), 5)
        .expect("search after");

    let before_ids: Vec<_> = before.iter().map(|p| p.point_id).collect();
    let after_ids: Vec<_> = after.iter().map(|p| p.point_id).collect();
    assert_eq!(before_ids, after_ids);
    let _ = std::fs::remove_dir_all(PathBuf::from(dir));
}
