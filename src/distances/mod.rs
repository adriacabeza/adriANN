pub mod distance;

use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub use distance::{DistanceMetric, ManhattanDistance, SquaredEuclideanDistance};

/// Serializable tag naming a distance metric. Used by `Config` at build
/// time and persisted alongside the index so search can re-use the same
/// metric that clustering used.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DistanceMetricKind {
    Euclidean,
    Manhattan,
}

impl DistanceMetricKind {
    /// Builds a trait object for the given metric.
    pub fn build(self) -> Arc<dyn DistanceMetric> {
        match self {
            DistanceMetricKind::Euclidean => Arc::new(SquaredEuclideanDistance),
            DistanceMetricKind::Manhattan => Arc::new(ManhattanDistance),
        }
    }
}
