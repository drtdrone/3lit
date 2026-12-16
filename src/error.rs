//! Error type returned by renderer creation and frame drawing.

use std::fmt;

/// What went wrong. Messages are meant for people; match on the variant to react in code.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A window surface could not be created. `backends` is the backend set that was asked for (None = any)
    Surface { backends: Option<wgpu::Backends>, source: wgpu::CreateSurfaceError },
    /// No GPU adapter matches (no GPU, no driver, or none can draw to the window)
    NoAdapter(wgpu::RequestAdapterError),
    /// The adapter refused to open a device
    Device(wgpu::RequestDeviceError),
    /// Acquiring the window surface image failed validation
    Acquire,
    /// A worker thread could not be started
    Thread(std::io::Error),
    /// A worker thread ended without a result (it panicked)
    ThreadEnded(&'static str),
    /// `Starting::poll` was called again after it returned a result
    AlreadyFinished,
    /// Writing a screenshot file failed
    Shot(image::ImageError),
    /// A model file could not be read or parsed (`gltf` module)
    Model { file: String, msg: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Surface { backends: Some(b), source } => write!(f, "GPU backend {b:?} is not available here ({source})"),
            Error::Surface { backends: None, source } => write!(f, "cannot create a window surface ({source})"),
            Error::NoAdapter(e) => write!(f, "no GPU adapter ({e})"),
            Error::Device(e) => write!(f, "cannot open the GPU device ({e})"),
            Error::Acquire => write!(f, "acquire surface: validation error"),
            Error::Thread(e) => write!(f, "cannot start a renderer thread ({e})"),
            Error::ThreadEnded(name) => write!(f, "{name} thread ended"),
            Error::AlreadyFinished => write!(f, "already finished"),
            Error::Shot(e) => write!(f, "cannot write the screenshot ({e})"),
            Error::Model { file, msg } => write!(f, "cannot load model {file}: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Surface { source, .. } => Some(source),
            Error::NoAdapter(e) => Some(e),
            Error::Device(e) => Some(e),
            Error::Thread(e) => Some(e),
            Error::Shot(e) => Some(e),
            _ => None,
        }
    }
}

/// Lets code that reports errors as text keep using `?`
impl From<Error> for String {
    fn from(e: Error) -> String { e.to_string() }
}
