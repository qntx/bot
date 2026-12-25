#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_rpc::jsonl::JsonlLines;

fuzz_target!(|input: &[u8]| {
    let Some((&size, bytes)) = input.split_first() else {
        return;
    };
    let mut reader = JsonlLines::default();
    let text = String::from_utf8_lossy(bytes);
    let mut expected = text.split_terminator('\n');
    for chunk in bytes.chunks(usize::from(size) + 1) {
        for line in reader.push(chunk) {
            let raw = expected.next().expect("unexpected record");
            assert_eq!(line, raw.strip_suffix('\r').unwrap_or(raw));
        }
    }
    assert_eq!(
        reader.finish().as_deref(),
        expected
            .next()
            .map(|raw| raw.strip_suffix('\r').unwrap_or(raw))
    );
    assert_eq!(expected.next(), None);
});
