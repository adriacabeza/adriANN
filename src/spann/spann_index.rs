use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use kiddo::KdTree;
use ndarray::{ArrayView2, Axis};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::clustering::random_sample::Cluster;
use crate::distances::distance::DistanceMetric;
use crate::distances::DistanceMetricKind;
use crate::spann::posting_lists::{
    InMemoryPostingListStore, MmapPostingListStore, PointData, PostingListBackend,
};

const KDTREE_FILE: &str = "output.kdtree";
const METADATA_FILE: &str = "metadata.bin";

#[derive(Debug, Serialize, Deserialize)]
struct SpannMetadata {
    metric: DistanceMetricKind,
    gamma: f32,
    dim: usize,
    /// How many centroids the KD-tree returns per query. Decoupled from
    /// the caller's `k` — with many centroids (K ≫ k), probing only the
    /// top-k drops recall. Default 100.
    #[serde(default = "default_probe_count")]
    probe_count: usize,
}

fn default_probe_count() -> usize {
    100
}

/// Errors produced while building a SPANN index.
#[derive(Debug)]
pub enum BuildError {
    /// The dataset row dimension doesn't match the declared `const N`.
    DimensionMismatch {
        expected: usize,
        got: usize,
    },
    /// A centroid's data row wasn't stored contiguously.
    NonContiguousRow,
    /// Attempted to persist without a target directory.
    MissingPersistPath,
    Io(io::Error),
    Bincode(bincode::Error),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::DimensionMismatch { expected, got } => write!(
                f,
                "data dimension mismatch: expected {}, got {}",
                expected, got
            ),
            BuildError::NonContiguousRow => write!(f, "centroid row is not contiguous"),
            BuildError::MissingPersistPath => {
                write!(f, "persist() was not called and no output path is set")
            }
            BuildError::Io(e) => write!(f, "io error: {}", e),
            BuildError::Bincode(e) => write!(f, "serialization error: {}", e),
        }
    }
}

impl std::error::Error for BuildError {}
impl From<io::Error> for BuildError {
    fn from(e: io::Error) -> Self {
        BuildError::Io(e)
    }
}
impl From<bincode::Error> for BuildError {
    fn from(e: bincode::Error) -> Self {
        BuildError::Bincode(e)
    }
}

/// Errors produced while loading a SPANN index from disk.
#[derive(Debug)]
pub enum LoadError {
    DimensionMismatch { expected: usize, got: usize },
    Io(io::Error),
    Bincode(bincode::Error),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::DimensionMismatch { expected, got } => write!(
                f,
                "index dimension mismatch: on disk {}, requested {}",
                got, expected
            ),
            LoadError::Io(e) => write!(f, "io error: {}", e),
            LoadError::Bincode(e) => write!(f, "deserialization error: {}", e),
        }
    }
}

impl std::error::Error for LoadError {}
impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        LoadError::Io(e)
    }
}
impl From<bincode::Error> for LoadError {
    fn from(e: bincode::Error) -> Self {
        LoadError::Bincode(e)
    }
}

/// Errors produced while querying a SPANN index.
#[derive(Debug)]
pub enum SearchError {
    QueryDimensionMismatch { expected: usize, got: usize },
    NoCandidates,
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
        }
    }
}

impl std::error::Error for SearchError {}

pub struct SpannIndex<const N: usize> {
    kdtree: KdTree<f32, N>,
    posting_list_store: PostingListBackend,
    /// `Some` when the index is persisted (mmap-backed). `None` for
    /// ephemeral in-memory indexes.
    persist_dir: Option<PathBuf>,
    metric_kind: DistanceMetricKind,
    distance_metric: Arc<dyn DistanceMetric>,
    gamma: f32,
    probe_count: usize,
}

impl<const N: usize> SpannIndex<N> {
    /// Builds a SPANN index from clustering output.
    ///
    /// If `persist_dir` is `Some`, posting lists are written as flat files
    /// and memory-mapped; the caller should then call [`Self::save`] to
    /// write the KD-tree and metadata. If `None`, the whole index lives
    /// in memory and `save` will error.
    pub fn build(
        data: &ArrayView2<f32>,
        clusters: &[Cluster],
        persist_dir: Option<&str>,
        metric_kind: DistanceMetricKind,
        gamma: f32,
        probe_count: usize,
    ) -> Result<Self, BuildError> {
        if data.ncols() != N {
            return Err(BuildError::DimensionMismatch {
                expected: N,
                got: data.ncols(),
            });
        }

        let mut posting_list_store = match persist_dir {
            Some(dir) => PostingListBackend::Mmap(MmapPostingListStore::create(dir)?),
            None => PostingListBackend::InMemory(InMemoryPostingListStore::new()),
        };

        let mut kdtree: KdTree<f32, N> = KdTree::new();
        for (cluster_id, cluster) in clusters.iter().enumerate() {
            // Posting list: materialize the member points as a contiguous
            // view and hand it to the backend.
            let points_view = data.select(Axis(0), &cluster.points);
            posting_list_store.insert(cluster_id, &cluster.points, &points_view.view())?;

            // KD-tree entry: the centroid point, labeled with the cluster id.
            let centroid_row = data.row(cluster.centroid_idx);
            let centroid_slice = centroid_row
                .as_slice()
                .ok_or(BuildError::NonContiguousRow)?;
            let centroid_array: [f32; N] =
                centroid_slice
                    .try_into()
                    .map_err(|_| BuildError::DimensionMismatch {
                        expected: N,
                        got: centroid_slice.len(),
                    })?;
            kdtree.add(&centroid_array, cluster_id as u64);
        }
        posting_list_store.finalize()?;

        let distance_metric = metric_kind.build();
        Ok(Self {
            kdtree,
            posting_list_store,
            persist_dir: persist_dir.map(PathBuf::from),
            metric_kind,
            distance_metric,
            gamma,
            probe_count: probe_count.max(1),
        })
    }

    /// Loads an index previously written to `directory` via [`Self::save`].
    pub fn load(directory: &str) -> Result<Self, LoadError> {
        let dir = Path::new(directory);

        let metadata: SpannMetadata =
            bincode::deserialize(&std::fs::read(dir.join(METADATA_FILE))?)?;
        if metadata.dim != N {
            return Err(LoadError::DimensionMismatch {
                expected: N,
                got: metadata.dim,
            });
        }

        let kdtree_file = File::open(dir.join(KDTREE_FILE))?;
        let kdtree: KdTree<f32, N> = bincode::deserialize_from(GzDecoder::new(kdtree_file))?;

        let mmap_store = MmapPostingListStore::load(directory)?;

        let distance_metric = metadata.metric.build();
        Ok(Self {
            kdtree,
            posting_list_store: PostingListBackend::Mmap(mmap_store),
            persist_dir: Some(PathBuf::from(directory)),
            metric_kind: metadata.metric,
            distance_metric,
            gamma: metadata.gamma,
            probe_count: metadata.probe_count.max(1),
        })
    }

    /// Writes the KD-tree and metadata sidecar to the persist directory.
    /// Errors if the index was built without `persist_dir`.
    pub fn save(&self) -> Result<(), BuildError> {
        let dir = self
            .persist_dir
            .as_ref()
            .ok_or(BuildError::MissingPersistPath)?;

        let kdtree_path = dir.join(KDTREE_FILE);
        let kdtree_file = BufWriter::new(File::create(&kdtree_path)?);
        let encoder = GzEncoder::new(kdtree_file, Compression::fast());
        bincode::serialize_into(encoder, &self.kdtree)?;

        let metadata = SpannMetadata {
            metric: self.metric_kind,
            gamma: self.gamma,
            dim: N,
            probe_count: self.probe_count,
        };
        std::fs::write(dir.join(METADATA_FILE), bincode::serialize(&metadata)?)?;
        Ok(())
    }

    /// Returns the `k` approximate nearest neighbors of `query`, sorted
    /// by distance ascending. Convenience wrapper around [`Self::query_into`]
    /// that allocates its own output buffer.
    pub fn query(&self, query: &[f32], k: usize) -> Result<Vec<PointData>, SearchError> {
        let mut out: Vec<Option<PointData>> = (0..k).map(|_| None).collect();
        let n = self.query_into(query, &mut out)?;
        out.truncate(n);
        Ok(out.into_iter().map(|o| o.unwrap()).collect())
    }

    /// Query variant that writes results into a caller-provided buffer.
    ///
    /// `out.len()` is the requested `k`. Writes the top-`n` results into
    /// `out[0..n]` sorted by distance ascending, sets `out[n..]` to
    /// `None`, and returns `n`.
    ///
    /// Posting-list fan-out is parallelised across rayon: each visited
    /// centroid is processed on a worker thread with a thread-local
    /// bounded-k max-heap, and the per-thread heaps are merged at the
    /// end. The only per-query allocations are those thread-local heaps
    /// (each at most `k` entries) plus the result vector clones for the
    /// final top-k points. Slot `Vec<f32>` allocations in `out` are
    /// reused across calls.
    pub fn query_into(
        &self,
        query: &[f32],
        out: &mut [Option<PointData>],
    ) -> Result<usize, SearchError> {
        let k = out.len();
        if k == 0 {
            return Ok(0);
        }
        if query.len() != N {
            return Err(SearchError::QueryDimensionMismatch {
                expected: N,
                got: query.len(),
            });
        }
        let query_array: [f32; N] =
            query
                .try_into()
                .map_err(|_| SearchError::QueryDimensionMismatch {
                    expected: N,
                    got: query.len(),
                })?;

        // Probe more centroids than `k`: with large K (≫ k), top-k
        // centroids alone miss too many true neighbours.
        let probe = self.probe_count.max(k);
        let nearest_centroids = match self.metric_kind {
            DistanceMetricKind::Euclidean => self
                .kdtree
                .nearest_n::<kiddo::SquaredEuclidean>(&query_array, probe),
            DistanceMetricKind::Manhattan => self
                .kdtree
                .nearest_n::<kiddo::Manhattan>(&query_array, probe),
        };
        if nearest_centroids.is_empty() {
            for slot in out.iter_mut() {
                *slot = None;
            }
            return Err(SearchError::NoCandidates);
        }

        // SPANN's centroid-gating: only visit posting lists whose centroid
        // lies within (1 + gamma) * dist(q, c1).
        let threshold = (1.0 + self.gamma) * nearest_centroids[0].distance;
        let visited: Vec<u64> = nearest_centroids
            .iter()
            .filter(|nn| nn.distance <= threshold)
            .map(|nn| nn.item)
            .collect();

        if visited.is_empty() {
            for slot in out.iter_mut() {
                *slot = None;
            }
            return Err(SearchError::NoCandidates);
        }

        // Parallel fan-out: each visited centroid's posting list is
        // processed on a worker thread with its own bounded-k heap.
        // `fold` accumulates per-thread; `reduce` merges pairwise.
        let metric = self.distance_metric.as_ref();
        let store = &self.posting_list_store;
        let final_heap: BinaryHeap<HeapEntry> = visited
            .par_iter()
            .fold(
                || BinaryHeap::<HeapEntry>::with_capacity(k + 1),
                |mut local, &centroid_id| {
                    store.visit(centroid_id as usize, |id, v| {
                        let dist = metric.compute(query, v);
                        push_bounded(&mut local, k, dist, id, v);
                    });
                    local
                },
            )
            .reduce(BinaryHeap::new, |mut a, b| {
                for entry in b {
                    if a.len() < k {
                        a.push(entry);
                    } else if let Some(worst) = a.peek() {
                        if entry.dist < worst.dist {
                            a.pop();
                            a.push(entry);
                        }
                    }
                }
                a
            });

        // `into_sorted_vec` produces ascending order per our `Ord` impl
        // (which orders by distance ascending).
        let sorted: Vec<HeapEntry> = final_heap.into_sorted_vec();
        let n = sorted.len();

        // Write into `out`, reusing each slot's existing `Vec<f32>`
        // allocation where possible.
        for (i, entry) in sorted.into_iter().enumerate() {
            match &mut out[i] {
                Some(existing) => {
                    existing.point_id = entry.point_id;
                    existing.distance = entry.dist;
                    existing.vector.clear();
                    existing.vector.extend_from_slice(&entry.vector);
                }
                slot @ None => {
                    *slot = Some(PointData {
                        point_id: entry.point_id,
                        vector: entry.vector,
                        distance: entry.dist,
                    });
                }
            }
        }
        for slot in &mut out[n..] {
            *slot = None;
        }

        if n == 0 {
            return Err(SearchError::NoCandidates);
        }
        Ok(n)
    }
}

/// Thread-local heap entry. `BinaryHeap` is a max-heap, and our `Ord`
/// impl puts the largest distance at the top — that's what we want:
/// `peek()` gives the worst of the current top-k, which is what we
/// evict when a better candidate arrives.
struct HeapEntry {
    dist: f32,
    point_id: usize,
    vector: Vec<f32>,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // NaN distances sort as "greater" so they get evicted first.
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Greater)
    }
}

/// Inserts `(dist, id, v)` into `heap` if it belongs in the current
/// top-k. Caller guarantees `k >= 1`.
fn push_bounded(heap: &mut BinaryHeap<HeapEntry>, k: usize, dist: f32, id: usize, v: &[f32]) {
    if heap.len() < k {
        heap.push(HeapEntry {
            dist,
            point_id: id,
            vector: v.to_vec(),
        });
    } else if let Some(worst) = heap.peek() {
        if dist < worst.dist {
            heap.pop();
            heap.push(HeapEntry {
                dist,
                point_id: id,
                vector: v.to_vec(),
            });
        }
    }
}
