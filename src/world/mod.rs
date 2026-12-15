//! World-side types the renderer handles independently of the GPU (part handles etc.). See docs/HANDLE_API.md for the boundary
pub mod handle;
pub use handle::{GroupDesc, GroupId, GroupState, PartDesc, PartId, HIDDEN};
