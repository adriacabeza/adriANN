use ndarray::ArrayView1;

/// Trait for distance metrics over `f32` vectors.
pub trait DistanceMetric: Send + Sync {
    /// Computes the distance between two points. Callers must ensure
    /// both views have the same length; the builder validates this
    /// at dataset load time.
    fn compute(&self, a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> f32;
}

/// [Squared Euclidean distance](https://en.wikipedia.org/wiki/Euclidean_distance).
#[derive(Debug, Clone, Copy)]
pub struct SquaredEuclideanDistance;

impl DistanceMetric for SquaredEuclideanDistance {
    #[inline]
    fn compute(&self, a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> f32 {
        a.iter().zip(b.iter()).fold(0.0, |acc, (&x, &y)| {
            let d = x - y;
            acc + d * d
        })
    }
}

/// [Manhattan (L1) distance](https://en.wikipedia.org/wiki/Taxicab_geometry).
#[derive(Debug, Clone, Copy)]
pub struct ManhattanDistance;

impl DistanceMetric for ManhattanDistance {
    #[inline]
    fn compute(&self, a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> f32 {
        a.iter()
            .zip(b.iter())
            .fold(0.0, |acc, (&x, &y)| acc + (x - y).abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_squared_euclidean_distance() {
        let p = array![1.0_f32, 2.0, 3.0];
        let q = array![4.0_f32, 5.0, 6.0];
        let d = SquaredEuclideanDistance.compute(&p.view(), &q.view());
        assert!((d - 27.0).abs() < 1e-6);
    }

    #[test]
    fn test_manhattan_distance() {
        let p = array![1.0_f32, 2.0, 3.0];
        let q = array![4.0_f32, 5.0, 6.0];
        let d = ManhattanDistance.compute(&p.view(), &q.view());
        assert!((d - 9.0).abs() < 1e-6);
    }

    #[test]
    fn test_zero_distance() {
        let p = array![1.0_f32, 2.0, 3.0];
        let metrics: Vec<Box<dyn DistanceMetric>> = vec![
            Box::new(SquaredEuclideanDistance),
            Box::new(ManhattanDistance),
        ];
        for m in metrics {
            assert!(m.compute(&p.view(), &p.view()).abs() < 1e-9);
        }
    }
}
