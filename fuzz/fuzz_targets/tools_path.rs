//! Path fuzz: arbitrary path and cwd strings must never panic lexical path
//! resolution.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_tools::resolve_to_cwd;

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let mut parts = text.split('\0');
    let path = parts.next().unwrap_or_default();
    let cwd = parts.next().unwrap_or("/");
    let home = parts.next();
    let _ = resolve_to_cwd(path, cwd, home);
});
