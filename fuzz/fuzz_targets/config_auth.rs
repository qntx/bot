//! Auth decoder fuzz: arbitrary bytes must never panic pure credential
//! decoding, resolution, unknown-key-preserving update, or serialization.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_ai::auth::{ApiKeyCredential, Credential, MapEnv};
use ovo_config::auth::{KeyResolutionInput, resolve_api_key};
use ovo_config::fuzzing::auth as fuzz_auth;

fn input_text(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    let text = String::from_utf8_lossy(bytes);
    let without_bom = text.strip_prefix('\u{feff}').unwrap_or(&text);
    std::borrow::Cow::Owned(without_bom.to_owned())
}

fuzz_target!(|bytes: &[u8]| {
    let text = input_text(bytes);
    let Ok(document) = fuzz_auth::parse(&text) else {
        return;
    };

    let encoded = fuzz_auth::serialize(&document).expect("auth serialization");
    let reparsed = fuzz_auth::parse(&encoded).expect("auth reparse");
    let reencoded = fuzz_auth::serialize(&reparsed).expect("auth reserialization");
    assert_eq!(encoded, reencoded, "auth fixed point");

    if let Ok(list) = fuzz_auth::list(&document) {
        for info in list {
            if let Ok(Some(credential)) = fuzz_auth::read(&document, &info.provider_id) {
                let input = KeyResolutionInput::new(&info.provider_id).stored(Some(&credential));
                let env = MapEnv::default();
                let _ = resolve_api_key(&input, &env);
            }
        }
    }

    let provider = "fuzz-provider";
    let credential = Credential::ApiKey(ApiKeyCredential {
        key: None,
        env: None,
    });
    let updated = fuzz_auth::insert(&document, provider, &credential).expect("credential update");
    for (key, value) in &document {
        if key != provider {
            assert_eq!(
                updated.get(key),
                Some(value),
                "auth update changed an unrelated provider"
            );
        }
    }
    let expected_len = document.len() + usize::from(!document.contains_key(provider));
    assert_eq!(updated.len(), expected_len, "auth update changed key count");
    assert!(
        fuzz_auth::read(&updated, provider)
            .expect("updated credential validation")
            .is_some(),
        "updated credential missing"
    );

    let encoded = fuzz_auth::serialize(&updated).expect("updated auth serialization");
    let reparsed = fuzz_auth::parse(&encoded).expect("updated auth reparse");
    let reencoded = fuzz_auth::serialize(&reparsed).expect("updated auth reserialization");
    assert_eq!(encoded, reencoded, "updated auth fixed point");
});
