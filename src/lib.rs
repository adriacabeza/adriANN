/// adriANN: An Approximate Nearest Neighbors library in Rust.
///
/// Based on SPANN, with random-sample head-index selection in place of the
/// paper's BK-tree-based hierarchical balanced clustering.
///
/// # Modules
/// - `clustering`: random-sample clustering for head-index centroid selection.
/// - `distances`: distance metrics and their serializable tag.
/// - `spann`: the SPANN index, its builder, and on-disk posting lists.
pub mod clustering;
pub mod distances;
pub mod io;
pub mod spann;
