use fxhash::FxHashSet;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::{fs, io, path::PathBuf};

const CLUSTER_IDS_FILE: &str = "cluster_ids.bin";

#[derive(Serialize, Deserialize, Debug)]
pub struct PointData {
    pub point_id: usize,
    pub vector: Vec<f32>,
}

pub trait PostingListStore: Sized {
    fn insert_posting_list(
        &mut self,
        cluster_id: usize,
        vectors: Array2<f32>,
        point_ids: Vec<usize>,
    ) -> io::Result<()>;
    fn get_posting_list(&self, cluster_id: usize) -> io::Result<Option<Vec<PointData>>>;
    fn save_to_directory(&self) -> io::Result<()>;
    fn load_from_directory(dir_path: &str) -> io::Result<Self>;
}

pub struct FileBasedPostingListStore {
    base_directory: PathBuf,
    cluster_ids: FxHashSet<usize>,
}

impl FileBasedPostingListStore {
    pub fn new(directory: &str) -> io::Result<Self> {
        let base_directory = PathBuf::from(directory);
        fs::create_dir_all(&base_directory)?;
        Ok(Self {
            base_directory,
            cluster_ids: FxHashSet::default(),
        })
    }

    fn get_posting_list_path(&self, cluster_id: usize) -> PathBuf {
        self.base_directory
            .join(format!("posting_list_{}.bin", cluster_id))
    }

    fn load_cluster_ids(directory: &Path) -> io::Result<FxHashSet<usize>> {
        let path = directory.join(CLUSTER_IDS_FILE);
        if !path.exists() {
            return Ok(FxHashSet::default());
        }
        let bytes = fs::read(path)?;
        let ids: Vec<usize> = bincode::deserialize(&bytes).map_err(io::Error::other)?;
        Ok(ids.into_iter().collect())
    }
}

impl PostingListStore for FileBasedPostingListStore {
    fn insert_posting_list(
        &mut self,
        cluster_id: usize,
        vectors: Array2<f32>,
        point_ids: Vec<usize>,
    ) -> io::Result<()> {
        if vectors.nrows() != point_ids.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "vector count ({}) does not match id count ({})",
                    vectors.nrows(),
                    point_ids.len()
                ),
            ));
        }

        let points: Vec<PointData> = vectors
            .rows()
            .into_iter()
            .zip(point_ids)
            .map(|(row, id)| PointData {
                point_id: id,
                vector: row.to_vec(),
            })
            .collect();

        let file_path = self.get_posting_list_path(cluster_id);
        let encoded = bincode::serialize(&points).map_err(io::Error::other)?;
        fs::write(&file_path, encoded)?;
        self.cluster_ids.insert(cluster_id);
        self.save_to_directory()?;
        Ok(())
    }

    fn get_posting_list(&self, cluster_id: usize) -> io::Result<Option<Vec<PointData>>> {
        if !self.cluster_ids.contains(&cluster_id) {
            return Ok(None);
        }
        let file_path = self.get_posting_list_path(cluster_id);
        let points = bincode::deserialize(&fs::read(&file_path)?).map_err(io::Error::other)?;
        Ok(Some(points))
    }

    fn save_to_directory(&self) -> io::Result<()> {
        let ids: Vec<usize> = self.cluster_ids.iter().copied().collect();
        let encoded = bincode::serialize(&ids).map_err(io::Error::other)?;
        fs::write(self.base_directory.join(CLUSTER_IDS_FILE), encoded)
    }

    fn load_from_directory(dir_path: &str) -> io::Result<Self> {
        let base_directory = PathBuf::from(dir_path);
        if !base_directory.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "directory does not exist",
            ));
        }
        let cluster_ids = Self::load_cluster_ids(&base_directory)?;
        Ok(Self {
            base_directory,
            cluster_ids,
        })
    }
}
