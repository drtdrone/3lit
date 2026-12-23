//! 3lit (crate trilit): real-time 3D renderer on wgpu. It only loads and draws a scene bundle (scene); it knows nothing about physics, controllers, sound or menus.
//! The caller (app) creates the window and passes it to `render::Renderer::new`, then each frame passes a `View` (view and projection) and the 2D overlay triangles (`overlay`).
/// Re-exported so callers use the same wgpu version for its types (texture formats etc.)
pub use wgpu;
pub mod axes;
#[cfg(feature = "gltf")]
pub mod gltf;
pub mod ktx2;
pub mod error;
pub use error::Error;
pub mod quality;
pub mod options;
pub mod ext;
pub mod lod;
pub mod merge;
pub mod render;
pub mod overlay;
pub mod particles;
pub mod lightpoints;
pub mod lightpools;
pub mod moonmap;
pub mod screens;
pub mod sea;
pub mod underwater;
mod rays;
mod wet;
pub mod scene;
pub mod skin;
pub mod world;
pub mod backend;
pub mod passes;
pub mod cull;
mod joints;
mod latency;
mod materials;
mod uploads;
mod clouds;
mod grass;
