//! Compressed texture container parsing (KTX2) and block-compressed formats (BC7, BC5, ASTC).
//!
//! Zero-dependency pure Rust parser for uncompressed-supercompression KTX2 files (`supercompressionScheme == 0`).
//! Callers attach parsed [`CompressedImage`]s to [`crate::scene::Scene::compressed_images`] by image index;
//! the renderer uploads all mip levels directly to the GPU when the adapter supports the required feature
//! (`TEXTURE_COMPRESSION_BC` or `TEXTURE_COMPRESSION_ASTC`), and falls back gracefully otherwise.

/// Supported GPU block-compressed texture formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressedFormat {
    /// BC7 linear RGBA (desktop: Vulkan/DX12/Metal). 4×4 blocks, 16 bytes/block.
    Bc7Rgba,
    /// BC7 sRGB RGBA (desktop: Vulkan/DX12/Metal). 4×4 blocks, 16 bytes/block.
    Bc7RgbaSrgb,
    /// BC5 linear RG (ideal for tangent-space normal maps). 4×4 blocks, 16 bytes/block.
    Bc5Rg,
    /// ASTC 4×4 linear RGBA (Apple Silicon/Metal, mobile, WebGPU). 4×4 blocks, 16 bytes/block.
    Astc4x4,
    /// ASTC 4×4 sRGB RGBA. 4×4 blocks, 16 bytes/block.
    Astc4x4Srgb,
    /// ASTC 6×6 linear RGBA. 6×6 blocks, 16 bytes/block.
    Astc6x6,
    /// ASTC 6×6 sRGB RGBA. 6×6 blocks, 16 bytes/block.
    Astc6x6Srgb,
    /// ASTC 8×8 linear RGBA. 8×8 blocks, 16 bytes/block.
    Astc8x8,
    /// ASTC 8×8 sRGB RGBA. 8×8 blocks, 16 bytes/block.
    Astc8x8Srgb,
}

impl CompressedFormat {
    /// `(block_width, block_height, bytes_per_block)`.
    pub fn block_size(self) -> (u32, u32, u32) {
        match self {
            Self::Bc7Rgba | Self::Bc7RgbaSrgb | Self::Bc5Rg => (4, 4, 16),
            Self::Astc4x4 | Self::Astc4x4Srgb => (4, 4, 16),
            Self::Astc6x6 | Self::Astc6x6Srgb => (6, 6, 16),
            Self::Astc8x8 | Self::Astc8x8Srgb => (8, 8, 16),
        }
    }

    /// Corresponding `wgpu::TextureFormat` (linear and sRGB view formats).
    pub fn wgpu_formats(self) -> (wgpu::TextureFormat, wgpu::TextureFormat) {
        use wgpu::{AstcBlock, AstcChannel, TextureFormat};
        match self {
            Self::Bc7Rgba | Self::Bc7RgbaSrgb => (TextureFormat::Bc7RgbaUnorm, TextureFormat::Bc7RgbaUnormSrgb),
            Self::Bc5Rg => (TextureFormat::Bc5RgUnorm, TextureFormat::Bc5RgUnorm),
            Self::Astc4x4 | Self::Astc4x4Srgb => (
                TextureFormat::Astc { block: AstcBlock::B4x4, channel: AstcChannel::Unorm },
                TextureFormat::Astc { block: AstcBlock::B4x4, channel: AstcChannel::UnormSrgb },
            ),
            Self::Astc6x6 | Self::Astc6x6Srgb => (
                TextureFormat::Astc { block: AstcBlock::B6x6, channel: AstcChannel::Unorm },
                TextureFormat::Astc { block: AstcBlock::B6x6, channel: AstcChannel::UnormSrgb },
            ),
            Self::Astc8x8 | Self::Astc8x8Srgb => (
                TextureFormat::Astc { block: AstcBlock::B8x8, channel: AstcChannel::Unorm },
                TextureFormat::Astc { block: AstcBlock::B8x8, channel: AstcChannel::UnormSrgb },
            ),
        }
    }

    /// Primary `wgpu::TextureFormat` matching this format's color space.
    pub fn to_wgpu(self) -> wgpu::TextureFormat {
        let (lin, srgb) = self.wgpu_formats();
        match self {
            Self::Bc7RgbaSrgb | Self::Astc4x4Srgb | Self::Astc6x6Srgb | Self::Astc8x8Srgb => srgb,
            _ => lin,
        }
    }

    /// Required `wgpu::Features` flag to create/sample textures in this format.
    pub fn required_feature(self) -> wgpu::Features {
        match self {
            Self::Bc7Rgba | Self::Bc7RgbaSrgb | Self::Bc5Rg => wgpu::Features::TEXTURE_COMPRESSION_BC,
            Self::Astc4x4 | Self::Astc4x4Srgb | Self::Astc6x6 | Self::Astc6x6Srgb | Self::Astc8x8 | Self::Astc8x8Srgb => {
                wgpu::Features::TEXTURE_COMPRESSION_ASTC
            }
        }
    }

    /// Map a Vulkan `vkFormat` integer from a KTX2 header.
    pub fn from_vk_format(vk: u32) -> Option<Self> {
        match vk {
            141 => Some(Self::Bc5Rg),       // VK_FORMAT_BC5_UNORM_BLOCK
            145 => Some(Self::Bc7Rgba),     // VK_FORMAT_BC7_UNORM_BLOCK
            146 => Some(Self::Bc7RgbaSrgb), // VK_FORMAT_BC7_SRGB_BLOCK
            157 => Some(Self::Astc4x4),     // VK_FORMAT_ASTC_4x4_UNORM_BLOCK
            158 => Some(Self::Astc4x4Srgb), // VK_FORMAT_ASTC_4x4_SRGB_BLOCK
            165 => Some(Self::Astc6x6),     // VK_FORMAT_ASTC_6x6_UNORM_BLOCK
            166 => Some(Self::Astc6x6Srgb), // VK_FORMAT_ASTC_6x6_SRGB_BLOCK
            171 => Some(Self::Astc8x8),     // VK_FORMAT_ASTC_8x8_UNORM_BLOCK
            172 => Some(Self::Astc8x8Srgb), // VK_FORMAT_ASTC_8x8_SRGB_BLOCK
            _ => None,
        }
    }
}

/// Block-compressed 2D image with 1 or more mip levels (level 0 is largest).
#[derive(Clone, Debug)]
pub struct CompressedImage {
    pub w: u32,
    pub h: u32,
    pub format: CompressedFormat,
    pub mips: Vec<Vec<u8>>,
}

impl CompressedImage {
    /// Expected byte length for a single mip level `(mw, mh)`.
    pub fn level_bytes(format: CompressedFormat, mw: u32, mh: u32) -> usize {
        let (bw, bh, bpb) = format.block_size();
        let bx = mw.max(1).div_ceil(bw) as usize;
        let by = mh.max(1).div_ceil(bh) as usize;
        bx * by * bpb as usize
    }

    /// Construct directly from pre-encoded mip slices (validates non-empty & byte sizes).
    pub fn from_mips(w: u32, h: u32, format: CompressedFormat, mips: Vec<Vec<u8>>) -> Result<Self, String> {
        if w == 0 || h == 0 {
            return Err("compressed image dimensions must be non-zero".into());
        }
        if mips.is_empty() {
            return Err("compressed image must contain at least one mip level".into());
        }
        let (mut mw, mut mh) = (w, h);
        for (i, lvl) in mips.iter().enumerate() {
            let need = Self::level_bytes(format, mw, mh);
            if lvl.len() < need {
                return Err(format!("mip {i} ({mw}x{mh}) too small: got {} bytes, need {need}", lvl.len()));
            }
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }
        Ok(Self { w, h, format, mips })
    }
}

/// KTX2 12-byte magic identifier (`«KTX 20»\r\n\x1A\n`).
pub const KTX2_MAGIC: [u8; 12] = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];

fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}
fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

/// Parse a KTX2 container holding a 2D BC7, BC5, or ASTC texture (`supercompressionScheme == 0`).
pub fn parse_ktx2(bytes: &[u8]) -> Result<CompressedImage, String> {
    if bytes.len() < 80 {
        return Err("ktx2: file shorter than 80-byte header".into());
    }
    if bytes[..12] != KTX2_MAGIC {
        return Err("ktx2: invalid magic identifier".into());
    }
    let vk_format = read_u32(bytes, 12).ok_or("ktx2: truncated vkFormat")?;
    let format = CompressedFormat::from_vk_format(vk_format)
        .ok_or_else(|| format!("ktx2: unsupported vkFormat {vk_format}"))?;
    let w = read_u32(bytes, 20).ok_or("ktx2: truncated pixelWidth")?;
    let h = read_u32(bytes, 24).ok_or("ktx2: truncated pixelHeight")?;
    let depth = read_u32(bytes, 28).ok_or("ktx2: truncated pixelDepth")?;
    let layers = read_u32(bytes, 32).ok_or("ktx2: truncated layerCount")?;
    let faces = read_u32(bytes, 36).ok_or("ktx2: truncated faceCount")?;
    let level_count = read_u32(bytes, 40).ok_or("ktx2: truncated levelCount")?.max(1);
    let supercomp = read_u32(bytes, 44).ok_or("ktx2: truncated supercompressionScheme")?;

    if w == 0 || h == 0 || depth > 1 {
        return Err(format!("ktx2: only 2D textures supported (got {w}x{h}x{depth})"));
    }
    if layers > 1 || faces != 1 {
        return Err(format!("ktx2: arrays/cubemaps not supported (layers={layers}, faces={faces})"));
    }
    if supercomp != 0 {
        return Err(format!("ktx2: supercompressionScheme {supercomp} not supported yet (expected 0)"));
    }

    // Level index table starts right after the 80-byte header; each entry is 24 bytes:
    // (byteOffset: u64, byteLength: u64, uncompressedByteLength: u64)
    let mut mips = Vec::with_capacity(level_count as usize);
    for i in 0..level_count as usize {
        let entry = 80 + i * 24;
        let off = read_u64(bytes, entry).ok_or("ktx2: truncated level index offset")? as usize;
        let len = read_u64(bytes, entry + 8).ok_or("ktx2: truncated level index length")? as usize;
        let end = off.checked_add(len).ok_or("ktx2: level range overflow")?;
        let slice = bytes.get(off..end).ok_or_else(|| format!("ktx2: mip {i} out of bounds"))?;
        mips.push(slice.to_vec());
    }
    CompressedImage::from_mips(w, h, format, mips)
}

/// Build a minimal valid KTX2 container from raw block-compressed mip slices (useful for tests/tooling).
pub fn encode_ktx2(img: &CompressedImage) -> Vec<u8> {
    let vk_format: u32 = match img.format {
        CompressedFormat::Bc5Rg => 141,
        CompressedFormat::Bc7Rgba => 145,
        CompressedFormat::Bc7RgbaSrgb => 146,
        CompressedFormat::Astc4x4 => 157,
        CompressedFormat::Astc4x4Srgb => 158,
        CompressedFormat::Astc6x6 => 165,
        CompressedFormat::Astc6x6Srgb => 166,
        CompressedFormat::Astc8x8 => 171,
        CompressedFormat::Astc8x8Srgb => 172,
    };
    let n = img.mips.len();
    let header_and_index = 80 + n * 24;
    let total_data: usize = img.mips.iter().map(|m| m.len()).sum();
    let mut out = vec![0u8; header_and_index + total_data];
    out[..12].copy_from_slice(&KTX2_MAGIC);
    out[12..16].copy_from_slice(&vk_format.to_le_bytes());
    out[20..24].copy_from_slice(&img.w.to_le_bytes());
    out[24..28].copy_from_slice(&img.h.to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out[32..36].copy_from_slice(&0u32.to_le_bytes()); // layerCount
    out[36..40].copy_from_slice(&1u32.to_le_bytes()); // faceCount
    out[40..44].copy_from_slice(&(n as u32).to_le_bytes());
    out[44..48].copy_from_slice(&0u32.to_le_bytes()); // supercompressionScheme = none
    let mut cur = header_and_index;
    for (i, mip) in img.mips.iter().enumerate() {
        let entry = 80 + i * 24;
        out[entry..entry + 8].copy_from_slice(&(cur as u64).to_le_bytes());
        out[entry + 8..entry + 16].copy_from_slice(&(mip.len() as u64).to_le_bytes());
        out[entry + 16..entry + 24].copy_from_slice(&(mip.len() as u64).to_le_bytes());
        out[cur..cur + mip.len()].copy_from_slice(mip);
        cur += mip.len();
    }
    out
}
