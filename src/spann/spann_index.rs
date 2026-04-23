use std::cmp::Ordering;
use std::fmt;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use kiddo::KdTree;
use log::error;
use ndarray::{Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::clustering::random_sample::Cluster;
use crate::distances::distance::DistanceMetric;
use crate::distances::DistanceMetricKind;
use crate::spann::posting_lists::{FileBasedPostingListStore, PointData, PostingListStore};

const KDTREE_FILE: &str = "output.kdtree";
const METADATA_FILE: &str = "metadata.bin";

#[derive(Debug, Serialize, Deserialize)]
struct SpannMetadata {
    metric: DistanceMetricKind,
    gamma: f32,
    dim: usize,
}

#[derive(Debug)]
pub enum SearchError {
    QueryDimensionMismatch { expected: usize, got: usize },
    NoCandidates,
    Io(std::io::Error),
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SearchError::QueryDimensionMismatch { expected, got } => write!(
                f,
                "query dimension mismatch: expected {}, got {}",
                expected, got
            ),
            SearchError::NoCandidates => write!(f, "no candidate points found"),
            SearchError::Io(e) => write!(f, "io error: {}", e),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<std::io::Error> for SearchError {
    fn from(e: std::io::Error) -> Self {
        SearchError::Io(e)
    }
}

pub struct SpannIndex<const N: usize> {
    pub kdtree: KdTree<f32, N>,
    pub posting_list_store: FileBasedPostingListStore,
    posting_list_dir: String,
    metric_kind: DistanceMetricKind,
    distance_metric: Arc<dyn DistanceMetric>,
    gamma: f32,
}

impl<const N: usize> SpannIndex<N> {
    /// Builds an index from clustering output.
    pub fn build(
        data: &ArrayView2<f32>,
        clusters: &[Cluster],
        posting_list_dir: &str,
        metric_kind: DistanceMetricKind,
        gamma: f32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if data.ncols() != N {
            return Err(format!(
                "data dimension mismatch: expected {}, got {}",
                N,
                data.ncols()
            )
            .into());
        }

        let mut posting_list_store = FileBasedPostingListStore::new(posting_list_dir)?;
        let mut kdtree: KdTree<f32, N> = KdTree::new();

        for (cluster_id, cluster) in clusters.iter().enumerate() {
            // Posting list: the member points for this cluster.
            let mut points_array = Array2::zeros((cluster.points.len(), N));
            for (i, &point_idx) in cluster.points.iter().enumerate() {
                points_array.row_mut(i).assign(&data.row(point_idx));
            }
            posting_list_store.insert_posting_list(
                cluster_id,
                points_array,
                cluster.points.clone(),
            )?;

            // KD-tree entry: the centroid point, labeled with the cluster id.
            let centroid_row = data.row(cluster.centroid_idx);
            let centroid_slice = centroid_row
                .as_slice()
                .ok_or("centroid row not contiguous")?;
            let centroid_array: [f32; N] = centroid_slice
                .try_into()
                .map_err(|_| "centroid length mismatch")?;
            kdtree.add(&centroid_array, cluster_id as u64);
        }

        let distance_metric = metric_kind.build();
        Ok(Self {
            kdtree,
            posting_list_store,
            posting_list_dir: posting_list_dir.to_string(),
            metric_kind,
            distance_metric,
            gamma,
        })
    }

    /// Loads an index previously written to `directory` via `save`.
    pub fn load(directory: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let dir = Path::new(directory);

        // Metadata first — validates `N` matches the on-disk index.
        let metadata: SpannMetadata =
            bincode::deserialize(&std::fs::read(dir.join(METADATA_FILE))?)?;
        if metadata.dim != N {
            return Err(format!(
                "index dimension mismatch: on disk {}, requested {}",
                metadata.dim, N
            )
            .into());
        }

        // KD-tree.
        let kdtree_file = File::open(dir.join(KDTREE_FILE))?;
        let kdtree: KdTree<f32, N> = bincode::deserialize_from(GzDecoder::new(kdtree_file))?;

        // Posting lists.
        let posting_list_store = FileBasedPostingListStore::load_from_directory(directory)?;

        let distance_metric = metadata.metric.build();
        Ok(Self {
            kdtree,
            posting_list_store,
            posting_list_dir: directory.to_string(),
            metric_kind: metadata.metric,
            distance_metric,
            gamma: metadata.gamma,
        })
    }

    pub fn save(&self) -> Result<(), Box<dyn std::error::Error>> {
        let dir = Path::new(&self.posting_list_dir);

        // KD-tree.
        let kdtree_path = dir.join(KDTREE_FILE);
        let kdtree_file = BufWriter::new(File::create(&kdtree_path)?);
        let encoder = GzEncoder::new(kdtree_file, Compression::fast());
        bincode::serialize_into(encoder, &self.kdtree)?;

        // Posting lists index.
        self.posting_list_store.save_to_directory()?;

        // Metadata.
        let metadata = SpannMetadata {
            metric: self.metric_kind,
            gamma: self.gamma,
            dim: N,
        };
        std::fs::write(dir.join(METADATA_FILE), bincode::serialize(&metadata)?)?;

        Ok(())
    }

    pub fn find_k_nearest_neighbor_spann(
        &self,
        query: &ArrayView1<f32>,
        k: usize,
    ) -> Result<Vec<PointData>, SearchError> {
        let query_slice = query
            .as_slice()
            .ok_or(SearchError::QueryDimensionMismatch {
                expected: N,
                got: query.len(),
            })?;
        if query_slice.len() != N {
            return Err(SearchError::QueryDimensionMismatch {
                expected: N,
                got: query_slice.len(),
            });
        }
        let query_array: [f32; N] =
            query_slice
                .try_into()
                .map_err(|_| SearchError::QueryDimensionMismatch {
                    expected: N,
                    got: query_slice.len(),
                })?;

        let nearest_centroids = match self.metric_kind {
            DistanceMetricKind::Euclidean => self
                .kdtree
                .nearest_n::<kiddo::SquaredEuclidean>(&query_array, k),
            DistanceMetricKind::Manhattan => {
                self.kdtree.nearest_n::<kiddo::Manhattan>(&query_array, k)
            }
        };
        if nearest_centroids.is_empty() {
            return Err(SearchError::NoCandidates);
        }

        // SPANN's centroid-gating: only visit posting lists whose centroid
        // lies within (1 + gamma) * dist(q, c1).
        let nearest_centroid_dist = nearest_centroids[0].distance;
        let threshold = (1.0 + self.gamma) * nearest_centroid_dist;

        let mut all_candidates: Vec<(f32, PointData)> = Vec::new();
        for nn in nearest_centroids {
            if nn.distance > threshold {
                continue;
            }
            if let Ok(Some(points)) = self.posting_list_store.get_posting_list(nn.item as usize) {
                for point_data in points {
                    let point_vector = ArrayView1::from(&point_data.vector);
                    let dist = self.distance_metric.compute(query, &point_vector);
                    all_candidates.push((dist, point_data));
                }
            }
        }

        if all_candidates.is_empty() {
            error!("No candidate points found for nearest centroids.");
            return Err(SearchError::NoCandidates);
        }

        // NaN distances (if any) sort to the end and get truncated away.
        all_candidates.sort_by(|(d1, _), (d2, _)| d1.partial_cmp(d2).unwrap_or(Ordering::Greater));
        all_candidates.truncate(k);
        Ok(all_candidates.into_iter().map(|(_, p)| p).collect())
    }
}
