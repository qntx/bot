//! JavaScript string operations not already provided by `ovo_ai::text`.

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
pub(crate) fn utf16_slice(text: &str, start: usize, end: usize) -> String {
    let len = js_len(text);
    let start = start.min(len);
    let end = end.min(len);
    let Some(from) = utf16_to_byte_offset(text, start) else {
        return String::new();
    };
    let Some(to) = utf16_to_byte_offset(text, end) else {
        return String::new();
    };
    text.get(from.min(to)..to.max(from))
        .unwrap_or_default()
        .to_owned()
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

/// Streaming WHATWG UTF-8 decoder with `ignoreBOM: true` semantics.
#[derive(Debug)]
pub(crate) struct Utf8StreamDecoder {
    pending: Vec<u8>,
    strip_first_bom: bool,
    at_start: bool,
}

impl Default for Utf8StreamDecoder {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            strip_first_bom: false,
            at_start: true,
        }
    }
}

impl Utf8StreamDecoder {
    /// Decode one chunk, retaining an incomplete trailing sequence.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let complete = complete_utf8_prefix_len(&self.pending);
        let ready = self.pending.drain(..complete).collect::<Vec<_>>();
        let mut text = String::from_utf8_lossy(&ready).into_owned();
        if self.at_start && !text.is_empty() {
            self.at_start = false;
            if self.strip_first_bom && text.starts_with('\u{feff}') {
                text.remove(0);
            }
        }
        text
    }

    /// Decode with `TextDecoder()` semantics: an initial UTF-8 BOM is an
    /// encoding marker and is removed.
    pub(crate) const fn stripping_bom() -> Self {
        Self {
            pending: Vec::new(),
            strip_first_bom: true,
            at_start: true,
        }
    }

    /// Finish the stream, replacing incomplete trailing input by U+FFFD.
    pub(crate) fn finish(&mut self) -> String {
        let bytes = std::mem::take(&mut self.pending);
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if self.at_start && !text.is_empty() {
            self.at_start = false;
            if self.strip_first_bom && text.starts_with('\u{feff}') {
                text.remove(0);
            }
        }
        text
    }
}

#[expect(
    clippy::match_same_arms,
    reason = "the UTF-8 width arms intentionally share a body because only the width value differs upstream"
)]
fn complete_utf8_prefix_len(bytes: &[u8]) -> usize {
    let mut end = bytes.len();
    let mut continuation = 0usize;
    for (index, byte) in bytes.iter().enumerate().rev().take(4) {
        if byte & 0xc0 != 0x80 {
            let needed = match byte {
                0x00..=0x7f => 0,
                0xc0..=0xdf => 1,
                0xe0..=0xef => 2,
                0xf0..=0xf7 => 3,
                _ => 0,
            };
            let following = bytes.len() - index - 1;
            if needed > following {
                end = index;
                continuation = needed - following;
            }
            break;
        }
    }
    if continuation > 0 && end == bytes.len() {
        bytes.len()
    } else {
        end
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
}
