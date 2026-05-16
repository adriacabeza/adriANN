//! Distance metrics over `f32` vectors.
//!
//! Inner loops are written as chunked `f32x8` SIMD with a scalar tail. With
//! `target-cpu=native` (see `.cargo/config.toml`) the compiler lowers
//! these to AVX2/AVX-512/NEON as available. `wide` keeps the code stable
//! Rust without the autovectorization roulette of plain iterator folds.

use wide::f32x8;

/// Trait for distance metrics over `f32` vectors.
pub trait DistanceMetric: Send + Sync {
    /// Computes the distance between two points. Callers must ensure
    /// both slices have the same length — enforced in debug builds.
    fn compute(&self, a: &[f32], b: &[f32]) -> f32;
}

/// [Squared Euclidean distance](https://en.wikipedia.org/wiki/Euclidean_distance).
#[derive(Debug, Clone, Copy)]
pub struct SquaredEuclideanDistance;

impl DistanceMetric for SquaredEuclideanDistance {
    #[inline]
    fn compute(&self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let chunks = a.len() / 8;
        let tail = chunks * 8;

        let mut acc = f32x8::ZERO;
        for i in 0..chunks {
            // `wide::f32x8::new` takes a `[f32; 8]`, so we slice-copy.
            let va = f32x8::new(a[i * 8..i * 8 + 8].try_into().unwrap());
            let vb = f32x8::new(b[i * 8..i * 8 + 8].try_into().unwrap());
            let d = va - vb;
            acc += d * d;
        }
        let mut sum = acc.reduce_add();
        for i in tail..a.len() {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }
}

/// [Manhattan (L1) distance](https://en.wikipedia.org/wiki/Taxicab_geometry).
#[derive(Debug, Clone, Copy)]
pub struct ManhattanDistance;

impl DistanceMetric for ManhattanDistance {
    #[inline]
    fn compute(&self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let chunks = a.len() / 8;
        let tail = chunks * 8;

        let mut acc = f32x8::ZERO;
        for i in 0..chunks {
            let va = f32x8::new(a[i * 8..i * 8 + 8].try_into().unwrap());
            let vb = f32x8::new(b[i * 8..i * 8 + 8].try_into().unwrap());
            acc += (va - vb).abs();
        }
        let mut sum = acc.reduce_add();
        for i in tail..a.len() {
            sum += (a[i] - b[i]).abs();
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_squared_euclidean_small() {
        let p = [1.0_f32, 2.0, 3.0];
        let q = [4.0_f32, 5.0, 6.0];
        let d = SquaredEuclideanDistance.compute(&p, &q);
        assert!((d - 27.0).abs() < 1e-6);
    }

    #[test]
    fn test_manhattan_small() {
        let p = [1.0_f32, 2.0, 3.0];
        let q = [4.0_f32, 5.0, 6.0];
        let d = ManhattanDistance.compute(&p, &q);
        assert!((d - 9.0).abs() < 1e-6);
    }

    #[test]
    fn test_zero_distance() {
        let p = [1.0_f32; 17]; // odd length exercises the scalar tail
        for m in [
            Box::new(SquaredEuclideanDistance) as Box<dyn DistanceMetric>,
            Box::new(ManhattanDistance),
        ] {
            assert!(m.compute(&p, &p).abs() < 1e-6);
        }
    }

    /// SIMD path and a pure scalar reference implementation must agree.
    #[test]
    fn test_simd_matches_scalar() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32) * 0.37).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32) * 0.19 + 1.5).collect();

        let scalar_sq: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum();
        let scalar_l1: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();

        assert!((SquaredEuclideanDistance.compute(&a, &b) - scalar_sq).abs() < 1e-3);
        assert!((ManhattanDistance.compute(&a, &b) - scalar_l1).abs() < 1e-4);
    }
}
