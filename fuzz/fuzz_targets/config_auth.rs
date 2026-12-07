//! Auth decoder fuzz: arbitrary bytes must never panic credential
//! enumeration, per-provider decoding, or key resolution.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_ai::auth::MapEnv;
use ovo_config::AuthStore;
use ovo_config::auth::{KeyResolutionInput, resolve_api_key};

fuzz_target!(|bytes: &[u8]| {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("auth.json");
    std::fs::write(&path, bytes).unwrap();
    let store = AuthStore::new(&path);
    if let Ok(list) = store.list() {
        for info in list {
            if let Ok(Some(credential)) = store.read(&info.provider_id) {
                let input = KeyResolutionInput::new(&info.provider_id).stored(Some(&credential));
                let env = MapEnv::default();
                let _ = resolve_api_key(&input, &env);
            }
        }
    }
});
