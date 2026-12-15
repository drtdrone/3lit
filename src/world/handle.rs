use glam::Mat4;

/// Part handle. Re-uploading the scene changes the generation (gen), so old handles change nothing
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PartId { pub(crate) idx: u32, pub(crate) gen: u32 }

/// Hidden instance matrix (scale 0). The renderer always excludes this instance in frustum culling
pub const HIDDEN: Mat4 = Mat4::ZERO;

/// Part added after scene upload. Material image indices refer to images
pub struct PartDesc { pub part: crate::scene::Part, pub images: Vec<crate::scene::Image> }

/// Cell group handle (after a scene re-upload, old handles change nothing)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GroupId { pub(crate) idx: u32, pub(crate) gen: u32 }

/// A group of parts that appear and disappear together (e.g. one cell of a wide area). Material image indices refer to images.
/// The renderer uploads it to the GPU bit by bit within a per-frame time budget and makes it visible at once when complete
pub struct GroupDesc { pub name: String, pub parts: Vec<crate::scene::Part>, pub images: Vec<crate::scene::Image> }

/// Group state: uploading (jobs done, total jobs), visible, absent (removed or scene changed)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GroupState { Pending { done: u32, total: u32 }, Ready, Gone }
