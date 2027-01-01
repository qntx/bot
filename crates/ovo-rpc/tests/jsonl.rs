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

#[expect(
    clippy::expect_used,
    reason = "vector replay helper fails fast on malformed fixture JSON"
)]
fn byte_chunks(value: &serde_json::Value) -> Vec<Vec<u8>> {
    value
        .as_array()
        .expect("chunks")
        .iter()
        .map(|chunk| {
            chunk
                .as_array()
                .expect("chunk bytes")
                .iter()
                .map(|byte| u8::try_from(byte.as_u64().expect("byte")).expect("u8"))
                .collect()
        })
        .collect()
}

/// parity: SDK-JSONL
#[test]
#[expect(
    clippy::indexing_slicing,
    reason = "vector replay test requires the pinned fixture fields"
)]
fn sdk_jsonl_vectors_match_raw_framer() {
    let cases = ovo_testkit::support::vector_cases("vectors/sdk/jsonl.json");
    assert!(cases.len() >= 3, "expected at least 3 SDK-JSONL cases");
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        if name == "lf-and-crlf-records" {
            let values = case["input"]["encodeValues"]
                .as_array()
                .expect("encodeValues");
            let serialized = case["expected"]["serialized"]
                .as_array()
                .expect("serialized");
            for (value, expected) in values.iter().zip(serialized) {
                assert_eq!(
                    JsonlEncoder::encode(value).expect("encode"),
                    expected.as_str().expect("serialized string")
                );
            }
        }
        let samples = case["input"]["samples"].as_array().expect("samples");
        let pi_lines = case["expected"]["piLines"].as_array().expect("piLines");
        assert_eq!(samples.len(), pi_lines.len(), "{name}: sample count");
        for (sample, expected_lines) in samples.iter().zip(pi_lines) {
            let id = sample["id"].as_str().expect("sample id");
            let mut reader = JsonlLines::default();
            let mut actual = Vec::new();
            for chunk in byte_chunks(&sample["chunks"]) {
                actual.extend(reader.push(&chunk));
            }
            if let Some(tail) = reader.finish() {
                actual.push(tail);
            }
            if id == "invalid-utf8" {
                assert_eq!(actual.len(), 1, "{name}/{id}: one line");
                assert!(actual[0].is_err(), "{name}/{id}: invalid UTF-8 rejected");
                continue;
            }
            let actual: Vec<String> = actual
                .into_iter()
                .map(|line| line.expect("valid UTF-8 line"))
                .collect();
            let expected: Vec<&str> = expected_lines
                .as_array()
                .expect("expected lines")
                .iter()
                .map(|line| line.as_str().expect("line string"))
                .collect();
            assert_eq!(actual, expected, "{name}/{id}: raw lines");
        }
    }
}
