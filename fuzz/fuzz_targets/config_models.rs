//! Models decoder fuzz: arbitrary text must never panic models.json
//! parsing, schema diagnostics, provider access, or composition.

#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use ovo_config::models::{ModelsConfig, compose_models};

fuzz_target!(|bytes: &[u8]| {
    let text = String::from_utf8_lossy(bytes);
    let loaded = ModelsConfig::parse(&text, Path::new("fuzz-models.json"));
    let _ = loaded.error.as_ref().map(ToString::to_string);
    for provider in loaded.config.providers() {
        let config = loaded.config.provider(provider);
        let _ = compose_models(provider, &[], config.as_ref());
    }
});
