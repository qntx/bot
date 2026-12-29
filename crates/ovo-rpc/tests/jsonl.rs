//! Byte-level framing against pi 1.10.0's jsonl reader.
#![expect(
    clippy::tests_outside_test_module,
    reason = "public codec integration test"
)]

use ovo_rpc::jsonl::{JsonlEncoder, JsonlLines};

/// parity: RPC-FRAMING
#[test]
fn framing_is_chunk_invariant() {
    let input = b"\n\r\n\r\r\n\xf0\x9f\x90\x88\xe2\x80\xa8\xe2\x80\xa9\r\n\xff\xc2x\n\xe2\x82";
    for first in 0..=input.len() {
        for second in first..=input.len() {
            let mut reader = JsonlLines::default();
            let mut lines = Vec::new();
            let (prefix, rest) = input.split_at(first);
            let (middle, tail) = rest.split_at(second - first);
            for chunk in [prefix, middle, tail] {
                lines.extend(reader.push(chunk));
            }
            assert!(lines.pop().expect("invalid line").is_err());
            assert_eq!(
                lines
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .expect("valid"),
                ["", "", "\r", "🐈\u{2028}\u{2029}"]
            );
            assert!(reader.finish().expect("incomplete code point").is_err());
        }
    }
    let mut reader = JsonlLines::default();
    assert_eq!(
        reader.push(b"one\ntwo\n"),
        [Ok("one".into()), Ok("two".into())]
    );
    assert_eq!(reader.finish(), None);
    let mut cr_tail = JsonlLines::default();
    assert_eq!(
        cr_tail.push(b"\r"),
        Vec::<Result<String, std::str::Utf8Error>>::new()
    );
    assert_eq!(cr_tail.finish(), Some(Ok(String::new())));
    assert_eq!(
        JsonlEncoder::encode("a\n\u{2028}\u{2029}").expect("encode"),
        "\"a\\n\u{2028}\u{2029}\"\n"
    );
}
