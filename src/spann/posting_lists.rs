//! Posting list storage backends for the SPANN head index.
//!
//! Each posting list holds the point ids and the raw f32 vectors assigned
//! to one centroid. Two backends are provided:
//!
//! * [`InMemoryPostingListStore`] — a `HashMap` from cluster id to a flat
//!   `Vec<u8>` in the same layout used on disk. Cheap to build and drop.
//!
//! * [`MmapPostingListStore`] — writes each posting list as a flat binary
//!   file and memory-maps them on read. Queries iterate over `&[f32]`
//!   slices directly out of the mmap with no per-query deserialization.
//!
//! # File format (per cluster)
//!
//! ```text
//! offset | size                | field
//! -------+---------------------+----------
//!    0   | 4                   | u32 n_points
//!    4   | 4                   | u32 dim
//!    8   | 4 * n_points        | u32[] point_ids
//!    ... | 4 * n_points * dim  | f32[] vectors (row-major)
//! ```
//!
//! All values are little-endian. The vector section starts at a 4-byte
//! aligned offset, which is what `bytemuck::cast_slice::<u8, f32>` requires.

use bytemuck::cast_slice;
use fxhash::{FxHashMap, FxHashSet};
use memmap2::Mmap;
use ndarray::ArrayView2;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const CLUSTER_IDS_FILE: &str = "cluster_ids.bin";
const HEADER_BYTES: usize = 8;

/// Encodes one posting list into the on-disk binary layout.
fn encode_posting_list(point_ids: &[usize], vectors: &ArrayView2<f32>) -> io::Result<Vec<u8>> {
    let n_points = vectors.nrows();
    let dim = vectors.ncols();
    if point_ids.len() != n_points {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "vector count ({}) does not match id count ({})",
                n_points,
                point_ids.len()
            ),
        ));
    }
    if u32::try_from(n_points).is_err() || u32::try_from(dim).is_err() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "posting list exceeds u32::MAX",
        ));
    }

    let mut buf = Vec::with_capacity(HEADER_BYTES + 4 * n_points + 4 * n_points * dim);
    buf.extend_from_slice(&(n_points as u32).to_le_bytes());
    buf.extend_from_slice(&(dim as u32).to_le_bytes());
    for &id in point_ids {
        let id_u32 = u32::try_from(id).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "point id exceeds u32::MAX")
        })?;
        buf.extend_from_slice(&id_u32.to_le_bytes());
    }
    for row in vectors.rows() {
        let row_slice = row
            .as_slice()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "row not contiguous"))?;
        buf.extend_from_slice(bytemuck::cast_slice::<f32, u8>(row_slice));
    }
    Ok(buf)
}

/// Parses a posting list blob (either from memory or a memory map).
///
/// Returns `(ids_as_u32_slice, flat_vectors_as_f32_slice, dim)`.
fn parse_posting_list(bytes: &[u8]) -> io::Result<(&[u32], &[f32], usize)> {
    if bytes.len() < HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "posting list file too small for header",
        ));
    }
    let n_points = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;

    let ids_start = HEADER_BYTES;
    let ids_end = ids_start + 4 * n_points;
    let vectors_end = ids_end + 4 * n_points * dim;
    if bytes.len() < vectors_end {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "posting list file truncated",
        ));
    }

    let ids: &[u32] = cast_slice(&bytes[ids_start..ids_end]);
    let vectors: &[f32] = cast_slice(&bytes[ids_end..vectors_end]);
    Ok((ids, vectors, dim))
}

/// A lightweight owned copy of one member of a posting list. Only
/// constructed for the top-k candidates at the end of a query.
#[derive(Debug, Clone)]
pub struct PointData {
    pub point_id: usize,
    pub vector: Vec<f32>,
    /// Distance from the query at search time. Zero for results from
    /// places that don't compute a distance (e.g. standalone store
    /// construction); populated by `SpannIndex::query` / `query_into`.
    pub distance: f32,
}

/// Posting list backend. The enum dispatches dynamically between an
/// in-memory map and a directory of memory-mapped files.
pub enum PostingListBackend {
    InMemory(InMemoryPostingListStore),
    Mmap(MmapPostingListStore),
}

impl PostingListBackend {
    /// Inserts a posting list. Requires the backend to be in build mode
    /// (both variants support this, but `Mmap::load` produces a read-only
    /// handle that will error on insert).
    pub fn insert(
        &mut self,
        cluster_id: usize,
        point_ids: &[usize],
        vectors: &ArrayView2<f32>,
    ) -> io::Result<()> {
        match self {
            PostingListBackend::InMemory(s) => s.insert(cluster_id, point_ids, vectors),
            PostingListBackend::Mmap(s) => s.insert(cluster_id, point_ids, vectors),
        }
    }

    /// Finalize any deferred work (write index file for mmap-backed
    /// stores). No-op for in-memory.
    pub fn finalize(&self) -> io::Result<()> {
        match self {
            PostingListBackend::InMemory(_) => Ok(()),
            PostingListBackend::Mmap(s) => s.write_index(),
        }
    }

    /// Visits each `(point_id, vector)` in the posting list for
    /// `cluster_id`. Zero allocations. Returns `false` if the cluster
    /// doesn't exist, `true` otherwise.
    pub fn visit<F>(&self, cluster_id: usize, mut f: F) -> bool
    where
        F: FnMut(usize, &[f32]),
    {
        match self {
            PostingListBackend::InMemory(s) => s.visit(cluster_id, &mut f),
            PostingListBackend::Mmap(s) => s.visit(cluster_id, &mut f),
        }
    }
}

/// In-memory posting list store. Stores the same flat byte layout the
/// mmap store uses, so the visit path is shared.
pub struct InMemoryPostingListStore {
    lists: FxHashMap<usize, Vec<u8>>,
}

impl InMemoryPostingListStore {
    pub fn new() -> Self {
        Self {
            lists: FxHashMap::default(),
        }
    }

    pub fn insert(
        &mut self,
        cluster_id: usize,
        point_ids: &[usize],
        vectors: &ArrayView2<f32>,
    ) -> io::Result<()> {
        let blob = encode_posting_list(point_ids, vectors)?;
        self.lists.insert(cluster_id, blob);
        Ok(())
    }

    pub fn visit(&self, cluster_id: usize, f: &mut dyn FnMut(usize, &[f32])) -> bool {
        let Some(blob) = self.lists.get(&cluster_id) else {
            return false;
        };
        let Ok((ids, vectors, dim)) = parse_posting_list(blob) else {
            return false;
        };
        for (i, &id) in ids.iter().enumerate() {
            f(id as usize, &vectors[i * dim..(i + 1) * dim]);
        }
        true
    }

    pub fn cluster_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.lists.keys().copied()
    }
}

impl Default for InMemoryPostingListStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Memory-mapped posting list store. On build, writes each posting list
/// as a separate file; on load, memory-maps every file in the directory.
pub struct MmapPostingListStore {
    base_directory: PathBuf,
    cluster_ids: FxHashSet<usize>,
    mmaps: FxHashMap<usize, Mmap>,
}

impl MmapPostingListStore {
    /// Creates a new (empty) store rooted at `directory`, creating the
    /// directory if it doesn't exist.
    pub fn create(directory: &str) -> io::Result<Self> {
        let base_directory = PathBuf::from(directory);
        fs::create_dir_all(&base_directory)?;
        Ok(Self {
            base_directory,
            cluster_ids: FxHashSet::default(),
            mmaps: FxHashMap::default(),
        })
    }

    /// Loads a store previously written by [`Self::create`] +
    /// [`Self::write_index`], memory-mapping each posting list file.
    pub fn load(directory: &str) -> io::Result<Self> {
        let base_directory = PathBuf::from(directory);
        if !base_directory.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "posting list directory does not exist",
            ));
        }

        let index_path = base_directory.join(CLUSTER_IDS_FILE);
        let cluster_ids: FxHashSet<usize> = if index_path.exists() {
            let bytes = fs::read(&index_path)?;
            let ids: Vec<usize> = bincode::deserialize(&bytes).map_err(io::Error::other)?;
            ids.into_iter().collect()
        } else {
            FxHashSet::default()
        };

        let mut mmaps: FxHashMap<usize, Mmap> = FxHashMap::default();
        for &id in &cluster_ids {
            let path = posting_list_path(&base_directory, id);
            let file = fs::File::open(&path)?;
            // SAFETY: we hold the file open for the lifetime of the mmap
            // (stored alongside it below); callers don't mutate the file
            // while an `MmapPostingListStore` is live.
            let mmap = unsafe { Mmap::map(&file)? };
            mmaps.insert(id, mmap);
        }

        Ok(Self {
            base_directory,
            cluster_ids,
            mmaps,
        })
    }

    pub fn insert(
        &mut self,
        cluster_id: usize,
        point_ids: &[usize],
        vectors: &ArrayView2<f32>,
    ) -> io::Result<()> {
        let blob = encode_posting_list(point_ids, vectors)?;
        fs::write(posting_list_path(&self.base_directory, cluster_id), &blob)?;
        self.cluster_ids.insert(cluster_id);
        // Map the freshly written file immediately so the index works
        // end-to-end in memory after build, without requiring a reload.
        let file = fs::File::open(posting_list_path(&self.base_directory, cluster_id))?;
        let mmap = unsafe { Mmap::map(&file)? };
        self.mmaps.insert(cluster_id, mmap);
        Ok(())
    }

    /// Writes the cluster id index file. Call after all inserts.
    pub fn write_index(&self) -> io::Result<()> {
        let ids: Vec<usize> = self.cluster_ids.iter().copied().collect();
        let encoded = bincode::serialize(&ids).map_err(io::Error::other)?;
        fs::write(self.base_directory.join(CLUSTER_IDS_FILE), encoded)
    }

    pub fn visit(&self, cluster_id: usize, f: &mut dyn FnMut(usize, &[f32])) -> bool {
        let Some(mmap) = self.mmaps.get(&cluster_id) else {
            return false;
        };
        let Ok((ids, vectors, dim)) = parse_posting_list(mmap) else {
            return false;
        };
        for (i, &id) in ids.iter().enumerate() {
            f(id as usize, &vectors[i * dim..(i + 1) * dim]);
        }
        true
    }
}

fn posting_list_path(base: &Path, cluster_id: usize) -> PathBuf {
    base.join(format!("posting_list_{}.bin", cluster_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn encode_decode_roundtrip() {
        let ids = vec![3usize, 7, 11];
        let vecs = array![[1.0_f32, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let blob = encode_posting_list(&ids, &vecs.view()).unwrap();
        let (parsed_ids, parsed_vecs, dim) = parse_posting_list(&blob).unwrap();
        assert_eq!(dim, 2);
        assert_eq!(parsed_ids, &[3u32, 7, 11]);
        assert_eq!(parsed_vecs, &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn in_memory_visit() {
        let mut store = InMemoryPostingListStore::new();
        let vecs = array![[1.0_f32, 2.0], [3.0, 4.0]];
        store.insert(42, &[0, 1], &vecs.view()).unwrap();

        let mut seen: Vec<(usize, Vec<f32>)> = Vec::new();
        let found = store.visit(42, &mut |id, v| seen.push((id, v.to_vec())));
        assert!(found);
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], (0, vec![1.0, 2.0]));
        assert_eq!(seen[1], (1, vec![3.0, 4.0]));
    }

    #[test]
    fn mmap_roundtrip() {
        let tmp = tempdir_for("mmap_rt");
        let mut store = MmapPostingListStore::create(&tmp).unwrap();
        let vecs = array![[0.1_f32, 0.2, 0.3], [0.4, 0.5, 0.6]];
        store.insert(5, &[100, 200], &vecs.view()).unwrap();
        store.write_index().unwrap();

        let reloaded = MmapPostingListStore::load(&tmp).unwrap();
        let mut seen: Vec<(usize, Vec<f32>)> = Vec::new();
        let found = reloaded.visit(5, &mut |id, v| seen.push((id, v.to_vec())));
        assert!(found);
        assert_eq!(seen[0], (100, vec![0.1, 0.2, 0.3]));
        assert_eq!(seen[1], (200, vec![0.4, 0.5, 0.6]));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    fn tempdir_for(tag: &str) -> String {
        let mut p = std::env::temp_dir();
        p.push(format!("adriann-pl-{}-{}", tag, rand::random::<u64>()));
        std::fs::create_dir_all(&p).unwrap();
        p.to_string_lossy().into_owned()
    }
}
