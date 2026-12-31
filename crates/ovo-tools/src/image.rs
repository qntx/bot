// Ported from earendil-works/pi packages/coding-agent/src/utils/exif-orientation.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/image-process.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/image-resize-core.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/mime.ts (MIT).
//! Image type sniffing, dimensions, and inline-size processing.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use ovo_ai::types::model::ModelImageResizeOptions;

const IMAGE_TYPE_SNIFF_BYTES: usize = 4100;
const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

/// Result of preparing an image for a model request (upstream `ProcessImageResult`).
///
/// Unlike upstream, conversion of unsupported formats and re-encoding/resizing are
/// deliberately not implemented; oversized or unsupported images are omitted with
/// upstream's message instead of a Photon-produced derivative.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProcessedImage {
    /// The image can be sent inline unchanged.
    Pass {
        /// Base64-encoded image bytes.
        data: String,
        /// Normalized image MIME type.
        mime_type: String,
    },
    /// The image cannot be represented inline; the message is model-facing text.
    Failed {
        /// Upstream's omission message.
        message: String,
    },
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "image dimensions and byte counts are bounded by fixed header widths and the input length"
)]
/// Prepare image bytes for a model request (upstream `processImage`).
///
/// This ports upstream's supported-type normalization and inline-size checks.
/// The deliberate deviation from upstream (and its Photon/image pipeline) is
/// documented on [`ProcessedImage`]: unsupported or oversized images are omitted
/// rather than converted or re-encoded.
#[must_use]
pub fn process_image(
    bytes: &[u8],
    mime_type: &str,
    auto_resize: bool,
    resize: Option<ModelImageResizeOptions>,
) -> ProcessedImage {
    let Some(mime) = normalize_supported_image_mime_type(mime_type) else {
        return ProcessedImage::Failed {
            message: String::from(
                "[Image omitted: could not be converted to a supported inline image format.]",
            ),
        };
    };
    if !auto_resize {
        return ProcessedImage::Pass {
            data: STANDARD.encode(bytes),
            mime_type: mime,
        };
    }
    let options = resize.unwrap_or_default();
    let max_width = options.max_width.unwrap_or(2000);
    let max_height = options.max_height.unwrap_or(2000);
    let max_bytes = options.max_bytes.unwrap_or((4.5 * 1024.0 * 1024.0) as u64);
    let fits = image_dimensions(bytes, &mime).is_some_and(|(width, height)| {
        width <= max_width
            && height <= max_height
            && u64::try_from(bytes.len().div_ceil(3) * 4).unwrap_or(u64::MAX) < max_bytes
    });
    if fits {
        ProcessedImage::Pass {
            data: STANDARD.encode(bytes),
            mime_type: mime,
        }
    } else {
        ProcessedImage::Failed {
            message: String::from(
                "[Image omitted: could not be resized below the inline image size limit.]",
            ),
        }
    }
}

fn normalize_supported_image_mime_type(mime_type: &str) -> Option<String> {
    match mime_type
        .split(';')
        .next()
        .unwrap_or(mime_type)
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "image/png" => Some(String::from("image/png")),
        "image/jpeg" | "image/jpg" => Some(String::from("image/jpeg")),
        "image/gif" => Some(String::from("image/gif")),
        "image/webp" => Some(String::from("image/webp")),
        _ => None,
    }
}

/// Sniff the first bytes of a file for pi's supported image types (upstream
/// `detectSupportedImageMimeTypeFromFile`).
pub async fn detect_supported_image_mime_type_from_file(path: &str) -> Option<String> {
    let mut file = crate::async_file::AsyncReadFile::open(path).await.ok()?;
    let mut buffer = vec![0u8; IMAGE_TYPE_SNIFF_BYTES];
    let read = file.read(&mut buffer).await.ok()?;
    buffer.truncate(read);
    detect_supported_image_mime_type(&buffer)
}

/// Sniff a byte prefix for pi's supported image types (upstream
/// `detectSupportedImageMimeType`).
#[must_use]
pub fn detect_supported_image_mime_type(buffer: &[u8]) -> Option<String> {
    if buffer.starts_with(&[0xff, 0xd8, 0xff]) {
        return if buffer.get(3) == Some(&0xf7) {
            None
        } else {
            Some(String::from("image/jpeg"))
        };
    }
    if buffer.starts_with(&PNG_SIGNATURE) {
        return if is_png(buffer) && !is_animated_png(buffer) {
            Some(String::from("image/png"))
        } else {
            None
        };
    }
    if starts_with_ascii(buffer, 0, "GIF87a") || starts_with_ascii(buffer, 0, "GIF89a") {
        return Some(String::from("image/gif"));
    }
    if starts_with_ascii(buffer, 0, "RIFF") && starts_with_ascii(buffer, 8, "WEBP") {
        return Some(String::from("image/webp"));
    }
    if starts_with_ascii(buffer, 0, "BM") && is_bmp(buffer) {
        return Some(String::from("image/bmp"));
    }
    None
}

fn is_png(buffer: &[u8]) -> bool {
    buffer.len() >= 16
        && read_u32_be(buffer, PNG_SIGNATURE.len()) == 13
        && starts_with_ascii(buffer, 12, "IHDR")
}

fn is_animated_png(buffer: &[u8]) -> bool {
    let mut offset = PNG_SIGNATURE.len();
    while offset + 8 <= buffer.len() {
        let chunk_length = read_u32_be(buffer, offset) as usize;
        let chunk_type_offset = offset + 4;
        if starts_with_ascii(buffer, chunk_type_offset, "acTL") {
            return true;
        }
        if starts_with_ascii(buffer, chunk_type_offset, "IDAT") {
            return false;
        }
        let Some(next) = offset
            .checked_add(8)
            .and_then(|v| v.checked_add(chunk_length))
            .and_then(|v| v.checked_add(4))
        else {
            return false;
        };
        if next <= offset || next > buffer.len() {
            return false;
        }
        offset = next;
    }
    false
}

fn is_bmp(buffer: &[u8]) -> bool {
    if buffer.len() < 26 {
        return false;
    }
    let declared_file_size = read_u32_le(buffer, 2);
    let pixel_data_offset = read_u32_le(buffer, 10);
    let dib_header_size = read_u32_le(buffer, 14);
    if declared_file_size != 0 && declared_file_size < 26 {
        return false;
    }
    if pixel_data_offset < 14u32.saturating_add(dib_header_size) {
        return false;
    }
    if declared_file_size != 0 && pixel_data_offset >= declared_file_size {
        return false;
    }
    let (planes, bits) = if dib_header_size == 12 {
        (read_u16_le(buffer, 22), read_u16_le(buffer, 24))
    } else if (40..=124).contains(&dib_header_size) {
        if buffer.len() < 30 {
            return false;
        }
        (read_u16_le(buffer, 26), read_u16_le(buffer, 28))
    } else {
        return false;
    };
    planes == 1 && matches!(bits, 1 | 4 | 8 | 16 | 24 | 32)
}

fn starts_with_ascii(buffer: &[u8], offset: usize, text: &str) -> bool {
    buffer
        .get(offset..offset.saturating_add(text.len()))
        .is_some_and(|slice| slice == text.as_bytes())
}

fn read_u16_le(buffer: &[u8], offset: usize) -> u16 {
    u16::from(buffer.get(offset).copied().unwrap_or_default())
        | (u16::from(buffer.get(offset + 1).copied().unwrap_or_default()) << 8)
}

fn read_u16_be(buffer: &[u8], offset: usize) -> u16 {
    (u16::from(buffer.get(offset).copied().unwrap_or_default()) << 8)
        | u16::from(buffer.get(offset + 1).copied().unwrap_or_default())
}

fn read_u32_le(buffer: &[u8], offset: usize) -> u32 {
    u32::from(buffer.get(offset).copied().unwrap_or_default())
        | (u32::from(buffer.get(offset + 1).copied().unwrap_or_default()) << 8)
        | (u32::from(buffer.get(offset + 2).copied().unwrap_or_default()) << 16)
        | (u32::from(buffer.get(offset + 3).copied().unwrap_or_default()) << 24)
}

fn read_u32_be(buffer: &[u8], offset: usize) -> u32 {
    (u32::from(buffer.get(offset).copied().unwrap_or_default()) << 24)
        | (u32::from(buffer.get(offset + 1).copied().unwrap_or_default()) << 16)
        | (u32::from(buffer.get(offset + 2).copied().unwrap_or_default()) << 8)
        | u32::from(buffer.get(offset + 3).copied().unwrap_or_default())
}

fn image_dimensions(bytes: &[u8], mime: &str) -> Option<(u64, u64)> {
    let dimensions = match mime {
        "image/png" if bytes.len() >= 24 => Some((
            u64::from(read_u32_be(bytes, 16)),
            u64::from(read_u32_be(bytes, 20)),
        )),
        "image/gif" if bytes.len() >= 10 => Some((
            u64::from(read_u16_le(bytes, 6)),
            u64::from(read_u16_le(bytes, 8)),
        )),
        "image/jpeg" => jpeg_dimensions(bytes),
        "image/webp" => webp_dimensions(bytes),
        _ => None,
    }?;
    if matches!(exif_orientation(bytes), 5..=8) {
        Some((dimensions.1, dimensions.0))
    } else {
        Some(dimensions)
    }
}

fn jpeg_dimensions(bytes: &[u8]) -> Option<(u64, u64)> {
    let mut offset = 2usize;
    while offset + 9 < bytes.len() {
        if bytes.get(offset) != Some(&0xff) {
            return None;
        }
        let marker = bytes.get(offset + 1).copied().unwrap_or_default();
        if marker == 0xff {
            offset += 1;
            continue;
        }
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            return Some((
                u64::from(read_u16_be(bytes, offset + 7)),
                u64::from(read_u16_be(bytes, offset + 5)),
            ));
        }
        if matches!(marker, 0xd8 | 0x01 | 0xd0..=0xd7) {
            offset += 2;
            continue;
        }
        let length = usize::from(read_u16_be(bytes, offset + 2));
        if length < 2 {
            return None;
        }
        offset = offset.checked_add(2)?.checked_add(length)?;
    }
    None
}

fn webp_dimensions(bytes: &[u8]) -> Option<(u64, u64)> {
    if starts_with_ascii(bytes, 12, "VP8 ") && bytes.len() >= 30 {
        return Some((
            u64::from(read_u16_le(bytes, 26) & 0x3fff),
            u64::from(read_u16_le(bytes, 28) & 0x3fff),
        ));
    }
    if starts_with_ascii(bytes, 12, "VP8L") && bytes.len() >= 25 {
        let b0 = u32::from(bytes.get(21).copied().unwrap_or_default());
        let b1 = u32::from(bytes.get(22).copied().unwrap_or_default());
        let b2 = u32::from(bytes.get(23).copied().unwrap_or_default());
        let b3 = u32::from(bytes.get(24).copied().unwrap_or_default());
        let width = 1 + (b0 | ((b1 & 0x3f) << 8));
        let height = 1 + (((b1 & 0xc0) >> 6) | (b2 << 2) | ((b3 & 0x0f) << 10));
        return Some((u64::from(width), u64::from(height)));
    }
    if starts_with_ascii(bytes, 12, "VP8X") && bytes.len() >= 30 {
        let width = (1 + u32::from(bytes.get(24).copied().unwrap_or_default()))
            | (u32::from(bytes.get(25).copied().unwrap_or_default()) << 8)
            | (u32::from(bytes.get(26).copied().unwrap_or_default()) << 16);
        let height = (1 + u32::from(bytes.get(27).copied().unwrap_or_default()))
            | (u32::from(bytes.get(28).copied().unwrap_or_default()) << 8)
            | (u32::from(bytes.get(29).copied().unwrap_or_default()) << 16);
        return Some((u64::from(width), u64::from(height)));
    }
    None
}

#[expect(
    clippy::indexing_slicing,
    reason = "every TIFF offset is range-checked against the input before indexing"
)]
fn exif_orientation(bytes: &[u8]) -> u8 {
    let tiff = if bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8 {
        find_jpeg_tiff_offset(bytes)
    } else if starts_with_ascii(bytes, 0, "RIFF") && starts_with_ascii(bytes, 8, "WEBP") {
        find_webp_tiff_offset(bytes)
    } else {
        None
    };
    tiff.map_or(1, |offset| read_orientation_from_tiff(bytes, offset))
}

fn has_exif_header(bytes: &[u8], offset: usize) -> bool {
    bytes.get(offset..offset.saturating_add(6)) == Some(b"Exif\0\0")
}

fn find_jpeg_tiff_offset(bytes: &[u8]) -> Option<usize> {
    let mut offset = 2usize;
    while offset + 1 < bytes.len() {
        if bytes.get(offset) != Some(&0xff) {
            return None;
        }
        let marker = bytes.get(offset + 1).copied().unwrap_or_default();
        if marker == 0xff {
            offset += 1;
            continue;
        }
        if marker == 0xe1 {
            let segment_start = offset + 4;
            if segment_start + 6 <= bytes.len() && has_exif_header(bytes, segment_start) {
                return Some(segment_start + 6);
            }
        }
        if offset + 4 > bytes.len() {
            return None;
        }
        let length = usize::from(read_u16_be(bytes, offset + 2));
        offset = offset.checked_add(2)?.checked_add(length)?;
    }
    None
}

fn find_webp_tiff_offset(bytes: &[u8]) -> Option<usize> {
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let size = read_u32_le(bytes, offset + 4) as usize;
        let data_start = offset + 8;
        if starts_with_ascii(bytes, offset, "EXIF") {
            if data_start.checked_add(size)? > bytes.len() {
                return None;
            }
            return Some(if size >= 6 && has_exif_header(bytes, data_start) {
                data_start + 6
            } else {
                data_start
            });
        }
        offset = data_start.checked_add(size)?.checked_add(size % 2)?;
    }
    None
}

fn read_orientation_from_tiff(bytes: &[u8], tiff_start: usize) -> u8 {
    if tiff_start + 8 > bytes.len() {
        return 1;
    }
    let le = read_u16_be(bytes, tiff_start) == 0x4949;
    let read16 = |position: usize| -> u16 {
        if le {
            read_u16_le(bytes, position)
        } else {
            read_u16_be(bytes, position)
        }
    };
    let read32 = |position: usize| -> u32 {
        if le {
            read_u32_le(bytes, position)
        } else {
            read_u32_be(bytes, position)
        }
    };
    let ifd_offset = read32(tiff_start + 4) as usize;
    let Some(ifd_start) = tiff_start.checked_add(ifd_offset) else {
        return 1;
    };
    if ifd_start + 2 > bytes.len() {
        return 1;
    }
    let entries = usize::from(read16(ifd_start));
    for index in 0..entries {
        let entry = ifd_start + 2 + index * 12;
        if entry + 12 > bytes.len() {
            return 1;
        }
        if read16(entry) == 0x0112 {
            let value = read16(entry + 8);
            return if (1..=8).contains(&value) {
                u8::try_from(value).unwrap_or(1)
            } else {
                1
            };
        }
    }
    1
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "unit test constructs fixed-size WebP header fixtures"
)]
mod tests {
    use super::{ProcessedImage, process_image, webp_dimensions};

    fn vp8l_header(width: u32, height: u32) -> [u8; 25] {
        let w = width - 1;
        let h = height - 1;
        let mut bytes = [0u8; 25];
        bytes[0..4].copy_from_slice(b"RIFF");
        bytes[4..8].copy_from_slice(&17u32.to_le_bytes());
        bytes[8..12].copy_from_slice(b"WEBP");
        bytes[12..16].copy_from_slice(b"VP8L");
        bytes[16..20].copy_from_slice(&5u32.to_le_bytes());
        bytes[20] = 0x2f;
        bytes[21] = (w & 0xff) as u8;
        bytes[22] = (((w >> 8) & 0x3f) | ((h & 0x03) << 6)) as u8;
        bytes[23] = ((h >> 2) & 0xff) as u8;
        bytes[24] = ((h >> 10) & 0x0f) as u8;
        bytes
    }

    #[test]
    fn webp_vp8l_25_byte_header_parses_dimensions() {
        let vp8l = vp8l_header(320, 240);
        assert_eq!(webp_dimensions(&vp8l), Some((320, 240)));
        assert!(
            matches!(
                process_image(&vp8l, "image/webp", true, None),
                ProcessedImage::Pass { .. }
            ),
            "25-byte VP8L fitting default limits should pass"
        );
        let mut too_small = ovo_ai::types::model::ModelImageResizeOptions::default();
        too_small.max_width = Some(100);
        assert!(
            matches!(
                process_image(&vp8l, "image/webp", true, Some(too_small)),
                ProcessedImage::Failed { .. }
            ),
            "25-byte VP8L exceeding max_width should fail"
        );
        assert_eq!(webp_dimensions(&vp8l[..24]), None);

        let mut vp8 = [0u8; 29];
        vp8[0..4].copy_from_slice(b"RIFF");
        vp8[8..12].copy_from_slice(b"WEBP");
        vp8[12..16].copy_from_slice(b"VP8 ");
        assert_eq!(webp_dimensions(&vp8), None);

        let mut vp8x = vp8;
        vp8x[12..16].copy_from_slice(b"VP8X");
        assert_eq!(webp_dimensions(&vp8x), None);
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    reason = "vector fixtures are required to contain their declared fields"
)]
mod vector_tests {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use ovo_testkit::support::vector_cases;
    use serde_json::json;

    use super::detect_supported_image_mime_type;

    /// parity: TOOLS-MIME
    #[test]
    fn mime_vectors() {
        for case in vector_cases("vectors/tools/mime.json") {
            let bytes = STANDARD
                .decode(case["input"]["base64"].as_str().expect("base64"))
                .expect("valid base64");
            let actual = json!({"mimeType": detect_supported_image_mime_type(&bytes)});
            assert_eq!(actual, case["expected"], "{}", case["name"]);
        }
    }
}
