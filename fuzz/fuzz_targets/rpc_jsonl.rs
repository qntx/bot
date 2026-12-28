#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_rpc::jsonl::JsonlLines;

fuzz_target!(|input: &[u8]| {
    let Some((&size, bytes)) = input.split_first() else {
        return;
    };
    let mut reader = JsonlLines::default();
    let mut expected = bytes.split(|byte| *byte == b'\n');
    let tail = expected.next_back().filter(|raw| !raw.is_empty());
    let decode = |raw: &[u8]| {
        String::from_utf8(raw.strip_suffix(b"\r").unwrap_or(raw).to_vec())
            .map_err(|error| error.utf8_error())
    };
    for chunk in bytes.chunks(usize::from(size) + 1) {
        for line in reader.push(chunk) {
            let raw = expected.next().expect("unexpected record");
            assert_eq!(line, decode(raw));
        }
    }
    assert_eq!(expected.next(), None);
    assert_eq!(reader.finish(), tail.map(decode));
});
