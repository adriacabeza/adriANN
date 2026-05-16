use adriann::spann::config::Config;
use adriann::spann::posting_lists::PointData;
use adriann::spann::spann_builder::SpannIndexBuilder;
use adriann::spann::SpannIndex;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use rand::distributions::Distribution;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::StandardNormal;

/// Generate random data matrix of specified size.
fn generate_random_data(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = StandardNormal;
    Array2::from_shape_fn((rows, cols), |_| normal.sample(&mut rng))
}

fn build_index<const D: usize>(data: &Array2<f32>) -> SpannIndex<D> {
    let config: Config =
        Config::from_file("examples/example_config.yaml").expect("Failed to load configuration");
    SpannIndexBuilder::new(config)
        .in_memory() // criterion runs many iterations; avoid touching disk
        .with_data(data.view())
        .build::<D>()
        .expect("Failed to build SPANN index")
}

fn bench_index_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("SPANN Index Build");
    // Criterion default sample count makes 1M × 128 impractical — use the
    // examples/bench_gist1m.rs runner for real-dataset numbers.
    let sizes = [(1_000usize, 128usize), (10_000, 128), (100_000, 128)];

    for (num_points, dims) in sizes {
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{}x{}", num_points, dims)),
            &(num_points, dims),
            |b, &(n, d)| {
                let data = generate_random_data(n, d, 42);
                b.iter(|| {
                    black_box(build_index::<128>(&data));
                });
            },
        );
    }
    group.finish();
}

fn bench_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("SPANN Search");
    let sizes = [
        (1_000usize, 128usize, 10usize),
        (10_000, 128, 10),
        (100_000, 128, 10),
    ];

    for (num_points, dims, k) in sizes {
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{}x{}_k{}", num_points, dims, k)),
            &(num_points, dims, k),
            |b, &(n, d, k)| {
                let data = generate_random_data(n, d, 42);
                let index = build_index::<128>(&data);
                let query_points = generate_random_data(100, d, 43);
                b.iter(|| {
                    for query in query_points.rows() {
                        black_box(
                            index
                                .query(query.as_slice().unwrap(), k)
                                .expect("Search failed"),
                        );
                    }
                });
            },
        );
    }
    group.finish();
}

/// Compares `query` (allocates a fresh Vec + heap per call) against
/// `query_into` (reuses caller-provided buffer). Expected result is a
/// modest allocation-driven win for `query_into` on tight loops.
fn bench_query_into(c: &mut Criterion) {
    let mut group = c.benchmark_group("SPANN query() vs query_into()");
    let n = 100_000;
    let d = 128;
    let k = 10;
    let data = generate_random_data(n, d, 42);
    let index = build_index::<128>(&data);
    let query_points = generate_random_data(100, d, 43);

    group.bench_function("query", |b| {
        b.iter(|| {
            for query in query_points.rows() {
                black_box(
                    index
                        .query(query.as_slice().unwrap(), k)
                        .expect("Search failed"),
                );
            }
        });
    });

    group.bench_function("query_into", |b| {
        let mut buf: Vec<Option<PointData>> = (0..k).map(|_| None).collect();
        b.iter(|| {
            for query in query_points.rows() {
                let n = index
                    .query_into(query.as_slice().unwrap(), &mut buf)
                    .expect("Search failed");
                black_box(n);
            }
        });
    });

    group.finish();
}

criterion_group!(benches, bench_index_build, bench_search, bench_query_into);
criterion_main!(benches);
