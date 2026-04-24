use log::debug;
use ndarray::ArrayView2;

use crate::clustering::random_sample::RandomSampleClustering;
use crate::spann::config::Config;
use crate::spann::spann_index::{BuildError, LoadError, SpannIndex};

/// Errors the top-level builder can surface before any index-level work
/// happens (missing data, clustering failure, bad YAML wiring).
#[derive(Debug)]
pub enum BuilderError {
    NoData,
    Clustering(crate::clustering::random_sample::ClusteringError),
    Build(BuildError),
}

impl std::fmt::Display for BuilderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuilderError::NoData => write!(f, "no data provided"),
            BuilderError::Clustering(e) => write!(f, "clustering failed: {}", e),
            BuilderError::Build(e) => write!(f, "index build failed: {}", e),
        }
    }
}

impl std::error::Error for BuilderError {}
impl From<crate::clustering::random_sample::ClusteringError> for BuilderError {
    fn from(e: crate::clustering::random_sample::ClusteringError) -> Self {
        BuilderError::Clustering(e)
    }
}
impl From<BuildError> for BuilderError {
    fn from(e: BuildError) -> Self {
        BuilderError::Build(e)
    }
}

pub struct SpannIndexBuilder<'a> {
    config: Config,
    data: Option<ArrayView2<'a, f32>>,
    /// Overrides `config.output_path`. When both are `None` the index
    /// is built in memory.
    persist_override: Option<Option<String>>,
}

impl<'a> SpannIndexBuilder<'a> {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            data: None,
            persist_override: None,
        }
    }

    pub fn with_data(mut self, data: ArrayView2<'a, f32>) -> Self {
        self.data = Some(data);
        self
    }

    /// Persists posting lists (mmap-backed) and the KD-tree at `path`.
    /// Overrides any `output_path` in the config.
    pub fn persist(mut self, path: impl Into<String>) -> Self {
        self.persist_override = Some(Some(path.into()));
        self
    }

    /// Forces an in-memory-only build, overriding any `output_path` in
    /// the config.
    pub fn in_memory(mut self) -> Self {
        self.persist_override = Some(None);
        self
    }

    fn persist_path(&self) -> Option<&str> {
        match &self.persist_override {
            Some(opt) => opt.as_deref(),
            None => self.config.output_path.as_deref(),
        }
    }

    pub fn build<const N: usize>(self) -> Result<SpannIndex<N>, BuilderError> {
        debug!("Building SPANN index with configuration: {}", self.config);

        let data = self.data.ok_or(BuilderError::NoData)?;
        if data.ncols() != N {
            return Err(BuilderError::Build(BuildError::DimensionMismatch {
                expected: N,
                got: data.ncols(),
            }));
        }

        let params = self.config.to_clustering_params();
        let mut clustering = RandomSampleClustering::new(params, data);
        clustering.fit()?;

        let metric_kind = self.config.clustering_params.distance_metric;
        let gamma = self.config.search_params.gamma as f32;
        let probe_count = self.config.search_params.probe_count;
        let persist = self.persist_path();

        let spann_index = SpannIndex::<N>::build(
            &clustering.data,
            &clustering.clusters,
            persist,
            metric_kind,
            gamma,
            probe_count,
        )?;
        if persist.is_some() {
            spann_index.save()?;
        }
        Ok(spann_index)
    }

    pub fn load<const N: usize>(&self) -> Result<SpannIndex<N>, LoadError> {
        let path = self
            .persist_path()
            .ok_or_else(|| LoadError::Io(std::io::Error::other("no load path configured")))?;
        SpannIndex::<N>::load(path)
    }
}
