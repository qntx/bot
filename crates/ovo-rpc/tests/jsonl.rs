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
            assert_eq!(lines, ["", "", "\r", "🐈\u{2028}\u{2029}", "��x"]);
            assert_eq!(reader.finish().as_deref(), Some("�"));
        }
    }
    let mut reader = JsonlLines::default();
    assert_eq!(reader.push(b"one\ntwo\n"), ["one", "two"]);
    assert_eq!(reader.finish(), None);
    let mut cr_tail = JsonlLines::default();
    assert_eq!(cr_tail.push(b"\r"), Vec::<String>::new());
    assert_eq!(cr_tail.finish().as_deref(), Some(""));
    assert_eq!(
        JsonlEncoder::encode("a\n\u{2028}\u{2029}").expect("encode"),
        "\"a\\n\u{2028}\u{2029}\"\n"
    );
}
