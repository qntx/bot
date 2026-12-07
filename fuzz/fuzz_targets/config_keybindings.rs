//! Keybindings decoder fuzz: arbitrary bytes must never panic the
//! keybinding-file loader or key-id validation of decoded bindings.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_config::keybindings::{is_key_id, load_keybindings};

fuzz_target!(|bytes: &[u8]| {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("keybindings.json");
    std::fs::write(&path, bytes).unwrap();
    let loaded = load_keybindings(&path);
    let _ = loaded.error.as_ref().map(ToString::to_string);
    for value in loaded.bindings.values() {
        if let Some(key) = value.as_str() {
            let _ = is_key_id(key);
        }
    }
});
