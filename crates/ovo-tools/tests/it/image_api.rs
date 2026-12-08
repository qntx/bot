//! Public image processing API tests.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use ovo_tools::{ProcessedImage, detect_supported_image_mime_type, process_image};

const PNG_1X1_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn bmp_1x1() -> Vec<u8> {
    let mut bytes = vec![0u8; 30];
    bytes[0] = b'B';
    bytes[1] = b'M';
    bytes[2..6].copy_from_slice(&30u32.to_le_bytes());
    bytes[10..14].copy_from_slice(&26u32.to_le_bytes());
    bytes[14..18].copy_from_slice(&12u32.to_le_bytes());
    bytes[18..22].copy_from_slice(&1u32.to_le_bytes());
    bytes[22..24].copy_from_slice(&1u16.to_le_bytes());
    bytes[24..26].copy_from_slice(&24u16.to_le_bytes());
    bytes
}

#[test]
fn process_image_public_api_passes_png_and_omits_bmp() {
    let png = STANDARD.decode(PNG_1X1_BASE64).expect("png fixture");
    assert_eq!(
        detect_supported_image_mime_type(&png).as_deref(),
        Some("image/png")
    );
    let processed = process_image(&png, "image/png", false, None);
    let ProcessedImage::Pass { data, mime_type } = processed else {
        panic!("valid png must pass through")
    };
    assert_eq!(data, PNG_1X1_BASE64);
    assert_eq!(mime_type, "image/png");

    let bmp = bmp_1x1();
    assert_eq!(
        detect_supported_image_mime_type(&bmp).as_deref(),
        Some("image/bmp")
    );
    let processed = process_image(&bmp, "image/bmp", false, None);
    let ProcessedImage::Failed { message } = processed else {
        panic!("bmp must be omitted when conversion is unavailable")
    };
    assert_eq!(
        message,
        "[Image omitted: could not be converted to a supported inline image format.]"
    );
}
