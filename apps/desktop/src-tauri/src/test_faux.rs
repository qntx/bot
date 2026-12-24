//! Compile-time-only scripted faux provider for manual desktop runs. This
//! module exists solely behind the `test-faux` cargo feature; release builds
//! never contain it, so no environment variable can select a fake provider in
//! a shipped binary.

use std::sync::Arc;

use ovo_testkit::faux::{
    FauxOptions, FauxResponseStep, faux_assistant_message_from_json,
    faux_model_definition_from_json, faux_provider, read_faux_script,
};

/// Select the scripted model when the operator explicitly supplies a script.
pub(crate) fn model_selection() -> Option<(String, String)> {
    std::env::var_os("OVO_TEST_FAUX_SCRIPT")
        .is_some()
        .then(|| ("faux".to_owned(), "faux-1".to_owned()))
}

/// Register the scripted faux provider when `OVO_TEST_FAUX_SCRIPT` is set.
/// The script format is shared with the command-line test provider.
pub(crate) fn provider_registration() -> ovo_host::ProviderRegistration {
    Arc::new(|models| {
        let Ok(path) = std::env::var("OVO_TEST_FAUX_SCRIPT") else {
            return Ok(());
        };
        let script = read_faux_script(path)?;
        let definitions = script
            .models
            .iter()
            .map(faux_model_definition_from_json)
            .collect();
        let steps = script
            .responses
            .iter()
            .map(faux_assistant_message_from_json)
            .map(|message| message.map(|message| FauxResponseStep::Message(Box::new(message))))
            .collect::<Result<Vec<_>, _>>()?;
        let provider = faux_provider(FauxOptions {
            api: Some("faux-desktop".to_owned()),
            provider: Some("faux".to_owned()),
            models: definitions,
            // Fixed four-token chunks at a human-visible pace make the running,
            // steering, and stopping states possible to verify manually.
            tokens_per_second: Some(24.0),
            token_size: Some(ovo_testkit::faux::FauxTokenSize {
                min: Some(4),
                max: Some(4),
            }),
            ..FauxOptions::default()
        })
        .map_err(|error| error.to_string())?;
        provider.set_responses(steps);
        models.set_provider(provider.provider);
        Ok(())
    })
}
