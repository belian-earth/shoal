//! shoal's clustering and segmentation kernels, with no R in them: the
//! shoal R package's extendr crate binds them, and other crates (ramet's
//! engine) depend on them directly. Each takes plain slices or ndarray
//! arrays; thread pools are the caller's (`ThreadPool::install`).

pub mod dist;
pub mod emeans;
#[cfg(test)]
#[rustfmt::skip]
mod emeans_fixtures;
pub mod energy;
pub mod gmm;
pub mod hclust;
pub mod kdtree;
pub mod kmeans;
pub mod knn;
pub mod metrics;
pub mod slic;
