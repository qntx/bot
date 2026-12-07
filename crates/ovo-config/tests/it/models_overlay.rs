//! Integration of composed models.json catalogs with the ovo-ai overlay provider.

use std::path::Path;

use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::provider::{ModelOverlay, overlay_models};
use ovo_ai::types::model::AnyModel;
use ovo_config::models::{ModelsConfig, compose_models};
use ovo_testkit::faux::{FauxOptions, faux_provider};

#[test]
fn composed_overlay_installs_over_faux_provider() {
    let document = serde_json::json!({
        "providers": {
            "faux": {
                "baseUrl": "https://overlay.example.test",
                "api": "faux-api",
                "models": [{"id": "custom-model", "maxTokens": 33}],
                "modelOverrides": {"faux-1": {"name": "Changed", "maxTokens": 7}}
            }
        }
    });
    let text = ovo_ai::json::to_string(&document).unwrap_or_default();
    let load = ModelsConfig::parse(&text, Path::new("models.json"));
    assert!(load.error.is_none());
    let faux = faux_provider(FauxOptions::default()).unwrap_or_else(|error| panic!("{error}"));
    let base: Vec<AnyModel> = faux.provider.get_all_models().to_vec();
    let config = load
        .config
        .provider("faux")
        .unwrap_or_else(|| panic!("provider"));
    let models = compose_models("faux", &base, Some(&config))
        .unwrap_or_else(|error| panic!("compose: {error}"));
    let mut overlay = ModelOverlay::new(models);
    overlay.base_url = config.base_url().map(str::to_owned);
    overlay.name = config.name().map(str::to_owned);
    let provider = overlay_models(std::sync::Arc::clone(&faux.provider), overlay);
    let registry = create_models(CreateModelsOptions::default());
    registry.set_provider(provider);
    let model = registry
        .get_model("faux", "faux-1")
        .unwrap_or_else(|| panic!("overridden model"));
    assert_eq!(model.name, "Changed");
    assert_eq!(model.max_tokens, 7);
    assert!(registry.get_model("faux", "custom-model").is_some());
}
