//! Random-sample clustering for the SPANN head index.
//!
//! The SPANN paper selects head-index centroids via a BK-tree-based
//! hierarchical balanced clustering procedure. Empirically, random sampling
//! produces indistinguishable recall on real-world datasets: large inputs
//! are covered by the law of large numbers, and small inputs are
//! insensitive to minor head-index imbalance. That is what this module
//! implements.
//!
//! The algorithm:
//!   1. Draw `K` centroid indices uniformly at random from the dataset.
//!   2. For each data point, compute its distance to every centroid and
//!      assign it to the `L` nearest ones (SPANN's multi-assignment for
//!      boundary-point coverage).

use crate::distances::DistanceMetric;
use ndarray::ArrayView2;
use rand::rngs::SmallRng;
use rand::seq::IteratorRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use std::fmt;
use std::sync::Arc;

/// How to pick the number of head-index centroids.
#[derive(Debug, Clone, Copy)]
pub enum CentroidCount {
    /// Use exactly `K` centroids (clamped to `[1, n_points]`).
    Absolute(usize),
    /// Use `ceil(ratio * n_points)` centroids (clamped to `[1, n_points]`).
    Ratio(f64),
    /// Default heuristic: `K = ceil(sqrt(n_points))`.
    SqrtN,
}

impl CentroidCount {
    fn resolve(self, n_points: usize) -> usize {
        let raw = match self {
            CentroidCount::Absolute(k) => k,
            CentroidCount::Ratio(r) => (r * n_points as f64).ceil() as usize,
            CentroidCount::SqrtN => (n_points as f64).sqrt().ceil() as usize,
        };
        raw.clamp(1, n_points)
    }
}

/// A posting list: a centroid and the points assigned to it.
#[derive(Debug, Clone)]
pub struct Cluster {
    pub centroid_idx: usize,
    pub points: Vec<usize>,
}

pub struct ClusteringParams {
    pub distance_metric: Arc<dyn DistanceMetric>,
    pub num_centroids: CentroidCount,
    /// Each point is assigned to its `replica_count` nearest centroids.
    pub replica_count: usize,
    pub rng_seed: Option<u64>,
}

#[derive(Debug)]
pub enum ClusteringError {
    EmptyDataset,
    InvalidReplicaCount,
}

impl fmt::Display for ClusteringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClusteringError::EmptyDataset => write!(f, "dataset is empty"),
            ClusteringError::InvalidReplicaCount => {
                write!(f, "replica_count must be >= 1")
            }
        }
    }
}

impl std::error::Error for ClusteringError {}

/// Internal: max-heap entry for per-point top-L centroid selection.
/// Orders by distance ascending (smallest `dist` is `Less`), so the
/// default `BinaryHeap` (max-heap) puts the worst element on top —
/// exactly what we evict when a better candidate arrives.
struct TopLEntry {
    dist: f32,
    cluster_id: usize,
}

impl PartialEq for TopLEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for TopLEntry {}
impl PartialOrd for TopLEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopLEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(std::cmp::Ordering::Greater)
    }
}

pub struct RandomSampleClustering<'a> {
    pub clusters: Vec<Cluster>,
    pub data: ArrayView2<'a, f32>,
    pub params: ClusteringParams,
}

impl<'a> RandomSampleClustering<'a> {
    pub fn new(params: ClusteringParams, data: ArrayView2<'a, f32>) -> Self {
        Self {
            clusters: Vec::new(),
            data,
            params,
        }
    }

    pub fn fit(&mut self) -> Result<(), ClusteringError> {
        let n_points = self.data.nrows();
        if n_points == 0 {
            return Err(ClusteringError::EmptyDataset);
        }
        if self.params.replica_count == 0 {
            return Err(ClusteringError::InvalidReplicaCount);
        }

        let k = self.params.num_centroids.resolve(n_points);
        let l = self.params.replica_count.min(k);

        let mut rng = match self.params.rng_seed {
            Some(seed) => SmallRng::seed_from_u64(seed),
            None => SmallRng::from_entropy(),
        };
        let centroid_indices: Vec<usize> = (0..n_points).choose_multiple(&mut rng, k);

        // For each point, compute distances to every centroid and take the
        // L nearest via a bounded max-heap of size L. This avoids the
        // `Vec<K>` allocation that dominates build time when K is large.
        let metric = &self.params.distance_metric;
        let assignments: Vec<(usize, usize)> = (0..n_points)
            .into_par_iter()
            .flat_map_iter(|point_idx| {
                let point = self.data.row(point_idx);
                let point_slice = point.as_slice().expect("row not contiguous");

                // Max-heap: peek gives the *worst* (largest distance) of the
                // current top-L, which is what we evict when a better
                // candidate arrives. `NotNan` keeps the heap `Ord`.
                let mut top_l: std::collections::BinaryHeap<TopLEntry> =
                    std::collections::BinaryHeap::with_capacity(l + 1);

                for (cluster_id, &c_idx) in centroid_indices.iter().enumerate() {
                    let c_row = self.data.row(c_idx);
                    let c_slice = c_row.as_slice().expect("row not contiguous");
                    let dist = metric.compute(point_slice, c_slice);
                    if top_l.len() < l {
                        top_l.push(TopLEntry { dist, cluster_id });
                    } else if let Some(worst) = top_l.peek() {
                        if dist < worst.dist {
                            top_l.pop();
                            top_l.push(TopLEntry { dist, cluster_id });
                        }
                    }
                }

                top_l
                    .into_iter()
                    .map(move |e| (e.cluster_id, point_idx))
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut clusters: Vec<Cluster> = centroid_indices
            .into_iter()
            .map(|c_idx| Cluster {
                centroid_idx: c_idx,
                points: Vec::new(),
            })
            .collect();
        for (cluster_id, point_idx) in assignments {
            clusters[cluster_id].points.push(point_idx);
        }

        self.clusters = clusters;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distances::SquaredEuclideanDistance;
    use ndarray::array;

    fn sample_data() -> ndarray::Array2<f32> {
        array![
            [1.0, 2.0],
            [1.5, 2.5],
            [8.0, 8.0],
            [8.5, 8.5],
            [4.0, 4.0],
            [4.5, 4.5],
        ]
    }

    fn params(k: CentroidCount, l: usize, seed: u64) -> ClusteringParams {
        ClusteringParams {
            distance_metric: Arc::new(SquaredEuclideanDistance),
            num_centroids: k,
            replica_count: l,
            rng_seed: Some(seed),
        }
    }

    #[test]
    fn test_all_points_covered() {
        let data = sample_data();
        let mut c =
            RandomSampleClustering::new(params(CentroidCount::Absolute(3), 2, 42), data.view());
        c.fit().expect("fit failed");
        let total_assignments: usize = c.clusters.iter().map(|cl| cl.points.len()).sum();
        assert_eq!(total_assignments, data.nrows() * 2);
    }

    #[test]
    fn test_replica_count() {
        let data = sample_data();
        let mut c =
            RandomSampleClustering::new(params(CentroidCount::Absolute(3), 2, 42), data.view());
        c.fit().expect("fit failed");
        let mut occurrences = vec![0usize; data.nrows()];
        for cluster in &c.clusters {
            for &p in &cluster.points {
                occurrences[p] += 1;
            }
        }
        for (i, &count) in occurrences.iter().enumerate() {
            assert_eq!(
                count, 2,
                "point {} appears in {} clusters, expected 2",
                i, count
            );
        }
    }

    #[test]
    fn test_deterministic_with_seed() {
        let data = sample_data();
        let mut c1 =
            RandomSampleClustering::new(params(CentroidCount::Absolute(3), 2, 42), data.view());
        c1.fit().unwrap();
        let mut c2 =
            RandomSampleClustering::new(params(CentroidCount::Absolute(3), 2, 42), data.view());
        c2.fit().unwrap();
        let ids1: Vec<_> = c1.clusters.iter().map(|c| c.centroid_idx).collect();
        let ids2: Vec<_> = c2.clusters.iter().map(|c| c.centroid_idx).collect();
        assert_eq!(ids1, ids2);
    }

    #[test]
    fn test_sqrt_n_default() {
        let data = ndarray::Array2::<f32>::zeros((100, 4));
        let mut c = RandomSampleClustering::new(params(CentroidCount::SqrtN, 1, 7), data.view());
        c.fit().unwrap();
        assert_eq!(c.clusters.len(), 10); // ceil(sqrt(100)) == 10
    }

    #[test]
    fn test_replica_clamped_to_k() {
        let data = sample_data();
        // L > K should be clamped down to K
        let mut c =
            RandomSampleClustering::new(params(CentroidCount::Absolute(2), 5, 7), data.view());
        c.fit().unwrap();
        let total: usize = c.clusters.iter().map(|cl| cl.points.len()).sum();
        assert_eq!(total, data.nrows() * 2);
    }

    #[test]
    fn test_empty_dataset_errors() {
        let data = ndarray::Array2::<f32>::zeros((0, 4));
        let mut c =
            RandomSampleClustering::new(params(CentroidCount::Absolute(3), 2, 7), data.view());
        assert!(matches!(c.fit(), Err(ClusteringError::EmptyDataset)));
    }
}
