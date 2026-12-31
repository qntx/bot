//! JavaScript string operations not already provided by `ovo_ai::text`.

use encoding_rs::{CoderResult, UTF_8};
use ovo_ai::text::js_len;

/// The byte offset of a UTF-16 code-unit offset, or `None` when it falls
/// inside a surrogate pair.
pub(crate) fn utf16_to_byte_offset(text: &str, units: usize) -> Option<usize> {
    let mut position = 0usize;
    for (byte, ch) in text.char_indices() {
        if position == units {
            return Some(byte);
        }
        position += ch.len_utf16();
        if position == units {
            return Some(byte + ch.len_utf8());
        }
        if position > units {
            return None;
        }
    }
    (position == units).then_some(text.len())
}

/// The UTF-16 code-unit offset of a byte offset.
pub(crate) fn byte_to_utf16_offset(text: &str, byte: usize) -> usize {
    js_len(&text[..byte.min(text.len())])
}

/// `haystack.indexOf(needle, from)`, in UTF-16 units.
pub(crate) fn utf16_index_of(haystack: &str, needle: &str, from: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(from.min(js_len(haystack)));
    }
    let byte_from = utf16_to_byte_offset(haystack, from)?;
    haystack[byte_from..]
        .find(needle)
        .map(|byte| from + byte_to_utf16_offset(&haystack[byte_from..], byte))
}

/// `haystack.lastIndexOf(needle, position)`, in UTF-16 units. Unlike JS this
/// helper is only used at valid UTF-16 boundaries.
pub(crate) fn utf16_last_index_of(haystack: &str, needle: &str, position: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(position.min(js_len(haystack)));
    }
    let byte_pos = utf16_to_byte_offset(haystack, position).unwrap_or(haystack.len());
    haystack[..byte_pos.min(haystack.len())]
        .rfind(needle)
        .map(|byte| byte_to_utf16_offset(haystack, byte))
}

/// `text.slice(start, end)` where both are UTF-16 offsets known to be scalar
/// boundaries in this port's valid-Unicode input domain.
pub(crate) fn utf16_slice(text: &str, start: usize, end: usize) -> &str {
    if start >= end {
        return "";
    }
    let mut from = text.len();
    let mut to = text.len();
    let mut units = 0usize;
    for (offset, ch) in text.char_indices() {
        let next = units + ch.len_utf16();
        if units <= start && start < next {
            from = if start == units {
                offset
            } else {
                offset + ch.len_utf8()
            };
        }
        if units < end && end <= next {
            to = if end == next {
                offset + ch.len_utf8()
            } else {
                offset
            };
            break;
        }
        units = next;
    }
    text.get(from.min(to)..to).unwrap_or_default()
}

/// `text.split("\n")`.
pub(crate) fn split_lf(text: &str) -> Vec<String> {
    text.split('\n').map(str::to_owned).collect()
}

/// `Buffer.byteLength(text, "utf8")`.
pub(crate) const fn utf8_len(text: &str) -> usize {
    text.len()
}

/// Append formatted text without an intermediate `String`.
pub(crate) fn push_format(output: &mut String, arguments: std::fmt::Arguments<'_>) {
    use std::fmt::Write as _;

    match output.write_fmt(arguments) {
        Ok(()) | Err(_) => {}
    }
}

/// Streaming WHATWG UTF-8 decoder.
///
/// The default preserves an initial byte order mark, matching
/// `new TextDecoder("utf-8", { ignoreBOM: true })`;
/// [`Utf8StreamDecoder::stripping_bom`] matches `new TextDecoder()`.
#[derive(Debug)]
pub(crate) struct Utf8StreamDecoder {
    decoder: encoding_rs::Decoder,
    strip_bom: bool,
}

impl Default for Utf8StreamDecoder {
    fn default() -> Self {
        Self {
            decoder: utf8_decoder(false),
            strip_bom: false,
        }
    }
}

impl Utf8StreamDecoder {
    /// Decode with `TextDecoder()` semantics: an initial UTF-8 BOM is an
    /// encoding marker and is removed.
    pub(crate) fn stripping_bom() -> Self {
        Self {
            decoder: utf8_decoder(true),
            strip_bom: true,
        }
    }

    /// Decode one chunk with `stream: true`, retaining an incomplete trailing
    /// sequence and replacing malformed input exactly as WHATWG UTF-8 does.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> String {
        self.decode(bytes, false)
    }

    /// Finish the stream, replacing incomplete trailing input by U+FFFD. Like
    /// a reused JavaScript `TextDecoder`, later chunks start a fresh stream.
    pub(crate) fn finish(&mut self) -> String {
        let text = self.decode(&[], true);
        self.decoder = utf8_decoder(self.strip_bom);
        text
    }

    fn decode(&mut self, mut bytes: &[u8], last: bool) -> String {
        let mut output = String::new();
        loop {
            let additional = self
                .decoder
                .max_utf8_buffer_length(bytes.len())
                .unwrap_or_else(|| bytes.len().saturating_mul(3).saturating_add(4));
            output.reserve(additional.max(4));
            let (result, read, _) = self.decoder.decode_to_string(bytes, &mut output, last);
            bytes = bytes.get(read..).unwrap_or_default();
            if result == CoderResult::InputEmpty {
                break;
            }
        }
        output
    }
}

fn utf8_decoder(strip_bom: bool) -> encoding_rs::Decoder {
    if strip_bom {
        UTF_8.new_decoder_with_bom_removal()
    } else {
        UTF_8.new_decoder_without_bom_handling()
    }
}

/// Convert a byte count into JavaScript's fixed-one-decimal rendering.
pub(crate) fn to_fixed_one(value: f64) -> String {
    // JS Number#toFixed(1) rounds decimal ties away from zero. Floating point
    // inputs here are exact binary fractions, so formatting one extra digit is
    // not equivalent; round the scaled value explicitly like JS.
    let scaled = (value * 10.0).round() / 10.0;
    format!("{scaled:.1}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_offsets_cross_unicode() {
        let text = "a😀b";
        assert_eq!(utf16_to_byte_offset(text, 1), Some(1));
        assert_eq!(utf16_to_byte_offset(text, 3), Some(5));
        assert_eq!(utf16_to_byte_offset(text, 2), None);
        assert_eq!(utf16_index_of(text, "b", 0), Some(3));
        assert_eq!(utf16_slice(text, 0, 3), "a😀");
    }

    #[test]
    fn utf16_slice_handles_empty_and_surrogates() {
        let cases: &[(&str, usize, usize, &str)] = &[
            ("", 0, 0, ""),
            ("", 0, 5, ""),
            ("", 2, 1, ""),
            ("abc", 0, 0, ""),
            ("a😀b", 0, 0, ""),
            ("abc", 2, 2, ""),
            ("abc", 3, 1, ""),
            ("a😀b", 3, 1, ""),
            ("a😀b", 0, 100, "a😀b"),
            ("a😀b", 4, 10, ""),
            ("a😀b", 10, 20, ""),
            ("a😀b", 0, 1, "a"),
            ("a😀b", 0, 2, "a"),
            ("a😀b", 0, 3, "a😀"),
            ("a😀b", 1, 2, ""),
            ("a😀b", 1, 3, "😀"),
            ("a😀b", 2, 3, ""),
            ("a😀b", 2, 4, "b"),
            ("a😀b", 3, 4, "b"),
            ("😀", 0, 1, ""),
            ("😀", 1, 2, ""),
            ("😀", 0, 2, "😀"),
            ("é中😀", 1, 2, "中"),
            ("é中😀", 1, 3, "中"),
            ("é中😀", 1, 4, "中😀"),
        ];
        for &(text, start, end, expected) in cases {
            let actual: &str = utf16_slice(text, start, end);
            assert_eq!(actual, expected, "{text:?}[{start}..{end}]");
        }
    }

    #[test]
    fn utf8_decoder_replaces_malformed_input_like_text_decoder() {
        let cases: &[(&[u8], &str)] = &[
            (&[0xc0, 0xaf], "\u{fffd}\u{fffd}"),
            (&[0xe0, 0x80, 0x80], "\u{fffd}\u{fffd}\u{fffd}"),
            (&[0xe2, 0x28, 0xa1], "\u{fffd}(\u{fffd}"),
            (&[0xed, 0xa0, 0x80], "\u{fffd}\u{fffd}\u{fffd}"),
            (&[0x80, 0x80], "\u{fffd}\u{fffd}"),
            (
                &[0xf4, 0x90, 0x80, 0x80],
                "\u{fffd}\u{fffd}\u{fffd}\u{fffd}",
            ),
            (&[0xe0, 0xa0, 0x80], "\u{800}"),
        ];
        for (bytes, expected) in cases {
            let mut decoder = Utf8StreamDecoder::default();
            assert_eq!(decoder.push(bytes), *expected);
            assert_eq!(decoder.finish(), "");
        }
    }

    #[test]
    fn utf8_decoder_tracks_malformed_sequences_across_chunks() {
        let mut valid_split = Utf8StreamDecoder::default();
        assert_eq!(valid_split.push(&[0xf0, 0x9f]), "");
        assert_eq!(valid_split.push(&[0x98, 0x80]), "😀");
        assert_eq!(valid_split.finish(), "");

        let mut overlong_split = Utf8StreamDecoder::default();
        assert_eq!(overlong_split.push(&[0xe0]), "");
        assert_eq!(overlong_split.push(&[0x80]), "\u{fffd}\u{fffd}");
        assert_eq!(overlong_split.finish(), "");

        let mut invalid_middle = Utf8StreamDecoder::default();
        assert_eq!(invalid_middle.push(&[0xe2]), "");
        assert_eq!(invalid_middle.push(&[0x28]), "\u{fffd}(");
        assert_eq!(invalid_middle.finish(), "");

        let mut surrogate_split = Utf8StreamDecoder::default();
        assert_eq!(surrogate_split.push(&[0xed]), "");
        assert_eq!(surrogate_split.push(&[0xa0]), "\u{fffd}\u{fffd}");
        assert_eq!(surrogate_split.push(&[0x80]), "\u{fffd}");
        assert_eq!(surrogate_split.finish(), "");
    }

    #[test]
    fn utf8_decoder_flushes_incomplete_input_only_at_finish() {
        let mut decoder = Utf8StreamDecoder::default();
        assert_eq!(decoder.push(&[0xe2, 0x82]), "");
        assert_eq!(decoder.finish(), "\u{fffd}");
        assert_eq!(decoder.finish(), "");
    }

    #[test]
    fn utf8_decoder_bom_modes_match_text_decoder_options() {
        let mut stripping = Utf8StreamDecoder::stripping_bom();
        assert_eq!(stripping.push(&[0xef]), "");
        assert_eq!(stripping.push(&[0xbb]), "");
        assert_eq!(stripping.push(&[0xbf, 0x61]), "a");
        assert_eq!(stripping.finish(), "");

        let mut preserving = Utf8StreamDecoder::default();
        assert_eq!(preserving.push(&[0xef]), "");
        assert_eq!(preserving.push(&[0xbb]), "");
        assert_eq!(preserving.push(&[0xbf, 0x61]), "\u{feff}a");
        assert_eq!(preserving.finish(), "");
    }
}
