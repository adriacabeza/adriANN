<p align="center"><img src="./adriANN.png" width="440"/></p>
<h1 align="center"> adriANN </h1>

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](README.md)

**adriANN** is an **A**pproximate **N**earest **N**eighbors library in Rust, based on [SPANN: Highly-efficient Billion scale Approximate Nearest Neighbor Search]((https://arxiv.org/abs/2111.08566)). It aims to be:
- **Memory-Efficient Design**: SPANN stores only the centroid points of posting lists in memory, significantly reducing memory requirements. This is important as most of the algorithms mainly focus on how to do low latency and high recall search all in memory with offline pre-built indexes. When targeting to the super large scale vector search scenarios, such as web search, the memory cost becomes extremely expensive.
- **Optimized Disk Access**: Large posting lists are stored on disk. Each point is replicated into its `L` nearest centroids so boundary queries still find their neighbours without inflating posting lists.
- **High Recall, Low Latency**: The in-memory head index is a [kiddo](https://github.com/sdd/kiddo/tree/master) KD-tree over centroids. The SPANN paper selects centroids via a BK-tree-based hierarchical balanced clustering procedure; we use plain random sampling instead. Empirically this produces indistinguishable recall on real-world datasets: large inputs are covered by the law of large numbers, and small inputs are insensitive to minor head-index imbalance.

## Usage Examples

Building a Spann index:
```rust
use ndarray::{Array1, Array2};
use adriann::spann::config::Config;
use adriann::spann::spann_builder::SpannIndexBuilder;

fn main() {
    // 1. Load configuration from file
    // example_config.yaml
    //
    // clustering_params:
    //   distance_metric: Euclidean
    //   num_centroids: 4
    //   replica_count: 2
    // search_params:
    //   gamma: 0.2
    // output_path: data

    let config: Config =
        Config::from_file("examples/example_config.yaml").expect("Failed to load configuration");

    // 2. Prepare your dataset
    let data = Array2::from_shape_vec(
        (6, 2), 
        vec![
            1.0, 2.0,
            1.5, 2.5,
            8.0, 8.0,
            8.5, 8.5,
            4.0, 4.0,
            4.5, 4.5,
        ]
    ).unwrap();

    // 3. Build the index using a chosen dimension (here: 2)
    let spann_index = SpannIndexBuilder::<f32>::new(config)
        .with_data(data.view())
        .build::<2>()
        .expect("Failed to build SPANN index");

    println!("SPANN index built successfully!");
}
```

Querying the Spann index:
```rust
use ndarray::Array1;
use adriann::spann::config::Config;
use adriann::spann::spann_builder::SpannIndexBuilder;

fn main() {
    // 1. Load configuration
    let config: Config =
        Config::from_file("examples/example_config.yaml").expect("Failed to load configuration");

    // 2. Load the index from previously built data
    let spann_index = SpannIndexBuilder::<f32>::new(config)
        .load::<2>()
        .expect("Failed to build SPANN index");

    // 3. Query your vector
    let k = 1; // number of nearest neighbors
    let query_vector = Array1::from(vec![1.0, 2.0]);
    let result = spann_index
        .find_k_nearest_neighbor_spann(&query_vector.view(), k)
        .unwrap();

    // 4. Print result
    println!("Nearest neighbour: point_id: {:?} and vector: {:?}",
             result[0].point_id,
             result[0].vector);
}
```
## Configuration
A typical `config.yaml` might look like this:

```yaml
clustering_params:
  # Supported distance metrics: Euclidean, Manhattan
  distance_metric: Euclidean
  # Pick one (or omit both for K = ceil(sqrt(n_points))):
  num_centroids: 1024
  # centroid_ratio: 0.05
  # How many centroids each point is replicated into (SPANN multi-assignment).
  replica_count: 8
  # Optional RNG seed for reproducible clustering.
  rng_seed: null

search_params:
  # (1 + gamma) * dist(q, c1) threshold for SPANN centroid gating.
  gamma: 0.2

output_path: data
```

- `distance_metric`: How vectors are compared. Supported: `Euclidean`, `Manhattan`.
- `num_centroids` / `centroid_ratio`: Number of head-index centroids, as an absolute count or a fraction of the dataset. Omitting both defaults to `ceil(sqrt(n_points))`.
- `replica_count`: Each point is assigned to its `L` nearest centroids (SPANN's multi-assignment) for boundary coverage.
- `rng_seed`: Optional seed for deterministic clustering.
- `search_params.gamma`: The SPANN centroid-gating parameter at query time.
- `output_path`: Where the index and posting lists get stored.

### How does it work?
**- Index Structure**

The dataset is divided into groups called "posting lists" based on clusters of data points. Each group has a centroid, a kind of representative summary point for that group. These centroids are stored inside an in-memory index for fast access, while the actual data points in the groups are stored on disk.

**- Search Process**

When a query (like a question or search request) comes in, SPANN looks at the centroids in memory to quickly find the groups that are most relevant to the query. It then loads only those relevant groups from the disk into memory for a more detailed search to find the best matches.

**- Optimizations**

SPANN keeps the size of each group (posting list) manageable so it can load them quickly from disk. It also improves the groups by including additional nearby points to cover "boundary" cases where the best matches might be split across different groups. During the search, SPANN dynamically decides how many groups to check, ensuring a good balance between speed and accuracy.


## References
- [SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search](https://arxiv.org/abs/2111.08566)
- [SPFresh: Incremental In-Place Update for Billion-Scale Vector Search](https://arxiv.org/abs/2410.14452)
- [Paper's repo](https://github.com/microsoft/SPTAG)

<hr /> <div align="center"> <em> Made with ❤ and posting lists. <br/> We <strong>welcome contributions</strong>: issues, PRs, discussions. </em> </div>
