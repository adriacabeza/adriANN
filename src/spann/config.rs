use crate::clustering::{CentroidCount, ClusteringParams};
use crate::distances::DistanceMetricKind;
use serde::Deserialize;
use std::fmt;

const DEFAULT_REPLICA_COUNT: usize = 8;
const DEFAULT_GAMMA: f64 = 0.2;

fn default_replica_count() -> usize {
    DEFAULT_REPLICA_COUNT
}
fn default_gamma() -> f64 {
    DEFAULT_GAMMA
}

/// How the number of head-index centroids is specified in config.
/// `num_centroids` and `centroid_ratio` are mutually exclusive; omitting
/// both falls back to `sqrt(n_points)` at build time.
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct CentroidCountConfig {
    #[serde(default)]
    pub num_centroids: Option<usize>,
    #[serde(default)]
    pub centroid_ratio: Option<f64>,
}

impl From<&CentroidCountConfig> for CentroidCount {
    fn from(cfg: &CentroidCountConfig) -> Self {
        match (cfg.num_centroids, cfg.centroid_ratio) {
            (Some(k), _) => CentroidCount::Absolute(k),
            (None, Some(r)) => CentroidCount::Ratio(r),
            (None, None) => CentroidCount::SqrtN,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ClusteringParamsConfig {
    pub distance_metric: DistanceMetricKind,
    #[serde(flatten, default)]
    pub centroids: CentroidCountConfig,
    #[serde(default = "default_replica_count")]
    pub replica_count: usize,
    #[serde(default)]
    pub rng_seed: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct SearchParamsConfig {
    #[serde(default = "default_gamma")]
    pub gamma: f64,
}

impl Default for SearchParamsConfig {
    fn default() -> Self {
        Self {
            gamma: DEFAULT_GAMMA,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct Config {
    pub clustering_params: ClusteringParamsConfig,
    #[serde(default)]
    pub search_params: SearchParamsConfig,
    pub output_path: String,
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Configuration:")?;
        writeln!(f, "  Clustering:")?;
        writeln!(
            f,
            "    Distance metric: {:?}",
            self.clustering_params.distance_metric
        )?;
        writeln!(
            f,
            "    Centroids: {:?}",
            CentroidCount::from(&self.clustering_params.centroids)
        )?;
        writeln!(
            f,
            "    Replica count: {}",
            self.clustering_params.replica_count
        )?;
        writeln!(f, "    RNG seed: {:?}", self.clustering_params.rng_seed)?;
        writeln!(f, "  Search:")?;
        writeln!(f, "    gamma: {}", self.search_params.gamma)?;
        writeln!(f, "  Output path: {}", self.output_path)?;
        Ok(())
    }
}

impl Config {
    /// Reads and parses a YAML configuration file.
    pub fn from_file(file_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let file_content = std::fs::read_to_string(file_path)?;
        let config: Config = serde_yaml::from_str(&file_content)?;
        Ok(config)
    }

    /// Builds the typed clustering params.
    pub fn to_clustering_params(&self) -> ClusteringParams {
        ClusteringParams {
            distance_metric: self.clustering_params.distance_metric.build(),
            num_centroids: CentroidCount::from(&self.clustering_params.centroids),
            replica_count: self.clustering_params.replica_count,
            rng_seed: self.clustering_params.rng_seed,
        }
    }
}
