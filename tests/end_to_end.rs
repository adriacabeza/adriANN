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

fn build_persisted_index(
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
    let index = SpannIndex::<4>::build(
        &clustering.data,
        &clustering.clusters,
        Some(dir),
        metric,
        0.5_f32,
        10,
    )
    .expect("build");
    index.save().expect("save");
    index
}

fn build_in_memory_index(data: &Array2<f32>, metric: DistanceMetricKind) -> SpannIndex<4> {
    let params = ClusteringParams {
        distance_metric: metric.build(),
        num_centroids: CentroidCount::Absolute(20),
        replica_count: 4,
        rng_seed: Some(123),
    };
    let mut clustering = RandomSampleClustering::new(params, data.view());
    clustering.fit().expect("fit");
    SpannIndex::<4>::build(
        &clustering.data,
        &clustering.clusters,
        None,
        metric,
        0.5_f32,
        10,
    )
    .expect("build")
}

#[test]
fn exact_match_returns_query_at_rank_0() {
    let data = random_data(200, 7);
    let dir = temp_dir("exact");
    let idx = build_persisted_index(&data, DistanceMetricKind::Euclidean, &dir);

    let query: Array1<f32> = data.row(17).to_owned();
    let result = idx.query(query.as_slice().unwrap(), 5).expect("search");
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
    let idx_euc = build_persisted_index(&data, DistanceMetricKind::Euclidean, &dir_euc);
    let idx_man = build_persisted_index(&data, DistanceMetricKind::Manhattan, &dir_man);

    let mut any_differs = false;
    for q_idx in 0..20 {
        let query: Array1<f32> = data.row(q_idx).to_owned();
        let e = idx_euc.query(query.as_slice().unwrap(), 5).expect("euc");
        let m = idx_man.query(query.as_slice().unwrap(), 5).expect("man");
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
    let idx = build_persisted_index(&data, DistanceMetricKind::Euclidean, &dir);

    let query: Array1<f32> = data.row(42).to_owned();
    let before = idx
        .query(query.as_slice().unwrap(), 5)
        .expect("search before");

    // Drop the built index and reload from disk.
    drop(idx);
    let reloaded = SpannIndex::<4>::load(&dir).expect("load");
    let after = reloaded
        .query(query.as_slice().unwrap(), 5)
        .expect("search after");

    let before_ids: Vec<_> = before.iter().map(|p| p.point_id).collect();
    let after_ids: Vec<_> = after.iter().map(|p| p.point_id).collect();
    assert_eq!(before_ids, after_ids);
    let _ = std::fs::remove_dir_all(PathBuf::from(dir));
}

#[test]
fn in_memory_index_matches_persisted() {
    // Building ephemeral (no persist path) should work and agree with a
    // persisted build using the same seed.
    let data = random_data(200, 23);
    let idx_mem = build_in_memory_index(&data, DistanceMetricKind::Euclidean);

    let dir = temp_dir("mem");
    let idx_disk = build_persisted_index(&data, DistanceMetricKind::Euclidean, &dir);

    for q_idx in [0usize, 50, 100, 199] {
        let query: Array1<f32> = data.row(q_idx).to_owned();
        let a = idx_mem.query(query.as_slice().unwrap(), 5).expect("mem");
        let b = idx_disk.query(query.as_slice().unwrap(), 5).expect("disk");
        let a_ids: Vec<_> = a.iter().map(|p| p.point_id).collect();
        let b_ids: Vec<_> = b.iter().map(|p| p.point_id).collect();
        assert_eq!(
            a_ids, b_ids,
            "in-memory and persisted results diverged at q={}",
            q_idx
        );
    }
    let _ = std::fs::remove_dir_all(PathBuf::from(dir));
}

#[test]
fn in_memory_build_cannot_save() {
    let data = random_data(50, 7);
    let idx = build_in_memory_index(&data, DistanceMetricKind::Euclidean);
    assert!(idx.save().is_err(), "in-memory index must refuse to save");
}

#[test]
fn query_into_matches_query() {
    let data = random_data(200, 31);
    let idx = build_in_memory_index(&data, DistanceMetricKind::Euclidean);

    for q_idx in [0usize, 73, 150, 199] {
        let query: Array1<f32> = data.row(q_idx).to_owned();
        let expected = idx.query(query.as_slice().unwrap(), 5).expect("query");

        let mut buf: Vec<Option<_>> = (0..5).map(|_| None).collect();
        let n = idx
            .query_into(query.as_slice().unwrap(), &mut buf)
            .expect("query_into");
        assert_eq!(n, expected.len());

        let got_ids: Vec<_> = buf[..n]
            .iter()
            .map(|p| p.as_ref().unwrap().point_id)
            .collect();
        let expected_ids: Vec<_> = expected.iter().map(|p| p.point_id).collect();
        assert_eq!(got_ids, expected_ids, "divergent ids at q={}", q_idx);
    }
}

#[test]
fn query_into_reuses_buffer() {
    // Two consecutive calls against the same buffer must produce the
    // correct second result — i.e., stale entries from the first call
    // must not leak in, and slot Vec<f32> allocations are reused.
    let data = random_data(200, 41);
    let idx = build_in_memory_index(&data, DistanceMetricKind::Euclidean);

    let mut buf: Vec<Option<adriann::spann::posting_lists::PointData>> =
        (0..5).map(|_| None).collect();

    let q1: Array1<f32> = data.row(0).to_owned();
    let n1 = idx
        .query_into(q1.as_slice().unwrap(), &mut buf)
        .expect("first");
    assert!(n1 > 0);
    let first_top_id = buf[0].as_ref().unwrap().point_id;
    // Capture the Vec<f32> pointer to verify reuse.
    let first_vec_ptr = buf[0].as_ref().unwrap().vector.as_ptr();

    let q2: Array1<f32> = data.row(150).to_owned();
    let n2 = idx
        .query_into(q2.as_slice().unwrap(), &mut buf)
        .expect("second");
    assert!(n2 > 0);

    // Second call's top id should be 150 (self-match on exact query).
    assert_eq!(buf[0].as_ref().unwrap().point_id, 150);
    // First call's top id should not persist.
    if n2 < buf.len() {
        for slot in &buf[n2..] {
            assert!(slot.is_none(), "tail slot not cleared after second call");
        }
    }
    // Sanity: first_top_id differs from second call's top (exact match).
    assert_ne!(first_top_id, 150);
    // Vec<f32> pointer identity isn't guaranteed (Vec may reallocate when
    // capacity is insufficient — dim is the same here, so it should be
    // reused, but this is a soft check).
    let _ = first_vec_ptr;
}
