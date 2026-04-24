use adriann::io::{read_fvecs_as_array, read_groundtruth};
use adriann::spann::config::Config;
use adriann::spann::spann_builder::SpannIndexBuilder;
use log::info;

/// Compares search results with ground truth for accuracy benchmarking.
fn compare_results(result: &[usize], groundtruth: &[usize]) {
    let hits = result.iter().filter(|&&r| groundtruth.contains(&r)).count();
    let precision = hits as f32 / result.len() as f32;
    info!("Precision: {:.2}%", precision * 100.0);
}

fn get_groundtruth_k(groundtruth: &[Vec<usize>]) -> usize {
    groundtruth
        .first()
        .map(|row| row.len())
        .expect("ground truth is empty")
}

fn main() {
    let data = read_fvecs_as_array("data/sift_small/siftsmall_base.fvecs")
        .expect("Failed to read base vectors");
    let query = read_fvecs_as_array("data/sift_small/siftsmall_query.fvecs")
        .expect("Failed to read query vectors");
    let config: Config =
        Config::from_file("examples/example_config.yaml").expect("Failed to load configuration");

    let spann_index = SpannIndexBuilder::new(config)
        .with_data(data.view())
        .build::<128>()
        .expect("Failed to build SPANN index");

    let groundtruth = read_groundtruth("data/sift_small/siftsmall_groundtruth.ivecs")
        .expect("Failed to read ground truth");
    let k = get_groundtruth_k(&groundtruth);

    for (i, query_vector) in query.rows().into_iter().enumerate() {
        let query_slice = query_vector.as_slice().expect("row not contiguous");
        let result_points = spann_index.query(query_slice, k).expect("search failed");
        let result: Vec<usize> = result_points.iter().map(|point| point.point_id).collect();
        if let Some(gt) = groundtruth.get(i) {
            compare_results(&result, gt);
        }
    }
}
