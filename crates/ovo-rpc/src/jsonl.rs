// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/jsonl.ts (MIT).
//! LF-only JSON records shared by RPC and event output.

/// Buffers incomplete records, including partial UTF-8 code points.
#[derive(Debug, Default)]
pub struct JsonlLines {
    tail: Vec<u8>,
}

impl JsonlLines {
    /// Decode each terminated record independently, including empty records.
    /// Invalid UTF-8 must not change a command into another executable string.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Result<String, std::str::Utf8Error>> {
        let mut lines = Vec::new();
        for chunk in bytes.split_inclusive(|byte| *byte == b'\n') {
            if let Some(end) = chunk.strip_suffix(b"\n") {
                self.tail.extend_from_slice(end);
                lines.push(self.line());
                self.tail.clear();
            } else {
                self.tail.extend_from_slice(chunk);
            }
        }
        lines
    }

    /// Emit a final record only if bytes remain before CR stripping.
    #[must_use]
    pub fn finish(self) -> Option<Result<String, std::str::Utf8Error>> {
        (!self.tail.is_empty()).then(|| self.line())
    }

    fn line(&self) -> Result<String, std::str::Utf8Error> {
        std::str::from_utf8(self.tail.strip_suffix(b"\r").unwrap_or(&self.tail)).map(str::to_owned)
    }
}

/// Encodes a single JSON value with one terminating LF.
#[derive(Clone, Copy, Debug)]
pub struct JsonlEncoder;

impl JsonlEncoder {
    /// # Errors
    /// Returns the serializer error for values outside the JSON contract.
    pub fn encode<T: serde::Serialize + ?Sized>(
        value: &T,
    ) -> Result<String, ovo_ai::json::JsonError> {
        let mut line = ovo_ai::json::to_string(value)?;
        line.push('\n');
        Ok(line)
    }
}
