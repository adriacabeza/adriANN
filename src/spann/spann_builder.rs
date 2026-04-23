use log::debug;
use ndarray::ArrayView2;

use crate::clustering::random_sample::RandomSampleClustering;
use crate::spann::config::Config;
use crate::spann::SpannIndex;

pub struct SpannIndexBuilder<'a> {
    config: Config,
    data: Option<ArrayView2<'a, f32>>,
}

impl<'a> SpannIndexBuilder<'a> {
    pub fn new(config: Config) -> Self {
        Self { config, data: None }
    }

    pub fn with_data(mut self, data: ArrayView2<'a, f32>) -> Self {
        self.data = Some(data);
        self
    }

    pub fn build<const N: usize>(self) -> Result<SpannIndex<N>, Box<dyn std::error::Error>> {
        debug!("Building SPANN index with configuration: {}", self.config);

        let data = self.data.ok_or("no data provided")?;
        if data.ncols() != N {
            return Err(format!(
                "data dimension mismatch: expected {}, got {}",
                N,
                data.ncols()
            )
            .into());
        }

        let params = self.config.to_clustering_params();
        let mut clustering = RandomSampleClustering::new(params, data);
        clustering.fit()?;

        let metric_kind = self.config.clustering_params.distance_metric;
        let gamma = self.config.search_params.gamma as f32;

        let spann_index = SpannIndex::<N>::build(
            &clustering.data,
            &clustering.clusters,
            &self.config.output_path,
            metric_kind,
            gamma,
        )?;
        spann_index.save()?;
        Ok(spann_index)
    }

    pub fn load<const N: usize>(&self) -> Result<SpannIndex<N>, Box<dyn std::error::Error>> {
        SpannIndex::<N>::load(&self.config.output_path)
    }
}
