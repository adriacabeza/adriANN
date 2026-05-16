//! Readers for the ANN-benchmarks `fvecs`/`ivecs` binary formats.
//!
//! Both formats share the same layout: a sequence of records where each
//! record is `[i32 little-endian dim][dim × 4 bytes of payload]`. `fvecs`
//! has `f32` payloads, `ivecs` has `i32`.

use ndarray::Array2;
use std::fs::File;
use std::io::{self, BufReader, Read};

/// Reads an `fvecs` file into a row-major `Array2<f32>`.
pub fn read_fvecs_as_array(file_path: &str) -> io::Result<Array2<f32>> {
    let file = File::open(file_path)?;
    let mut reader = BufReader::new(file);
    let mut data: Vec<f32> = Vec::new();
    let mut row_count = 0;
    let mut dim = 0usize;

    loop {
        let mut dim_buffer = [0u8; 4];
        if reader.read_exact(&mut dim_buffer).is_err() {
            break; // EOF
        }
        dim = i32::from_le_bytes(dim_buffer) as usize;
        let mut vector_buffer = vec![0u8; dim * 4];
        reader.read_exact(&mut vector_buffer)?;
        let values: Vec<f32> = vector_buffer
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        data.extend(values);
        row_count += 1;
    }

    Array2::from_shape_vec((row_count, dim), data)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Reads an `ivecs` file as a `Vec<Vec<usize>>` — each row is a list of
/// neighbour indices (ground truth in ANN-benchmark datasets).
pub fn read_groundtruth(file_path: &str) -> io::Result<Vec<Vec<usize>>> {
    let file = File::open(file_path)?;
    let mut reader = BufReader::new(file);
    let mut rows = Vec::new();

    loop {
        let mut dim_buffer = [0u8; 4];
        if reader.read_exact(&mut dim_buffer).is_err() {
            break; // EOF
        }
        let dim = i32::from_le_bytes(dim_buffer) as usize;
        let mut vector_buffer = vec![0u8; dim * 4];
        reader.read_exact(&mut vector_buffer)?;
        let indices = vector_buffer
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()) as usize)
            .collect();
        rows.push(indices);
    }

    Ok(rows)
}
