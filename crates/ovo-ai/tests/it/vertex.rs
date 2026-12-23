//! parity: AI-API-VERTEX
//!
//! `AI-API-VERTEX` — `build_request` + the SDK wire transformation parity
//! for the API-key path, the ADC url composition matrix, and the GCP
//! token-exchange bytes (deterministic RS256).
use ovo_ai::api::google_shared::{GoogleApiThinkingLevel, GoogleThinking};
use ovo_testkit::support::vector;
use serde_json::Value;

fn thinking_level(level: &str) -> GoogleApiThinkingLevel {
    match level {
        "THINKING_LEVEL_UNSPECIFIED" => GoogleApiThinkingLevel::Unspecified,
        "MINIMAL" => GoogleApiThinkingLevel::Minimal,
        "LOW" => GoogleApiThinkingLevel::Low,
        "MEDIUM" => GoogleApiThinkingLevel::Medium,
        "HIGH" => GoogleApiThinkingLevel::High,
        "XHIGH" => GoogleApiThinkingLevel::Xhigh,
        other => panic!("unknown thinking level {other}"),
    }
}

/// `GoogleVertexOptions` from a vector case's options.
fn vertex_options(options: &Value) -> ovo_ai::api::google_vertex::GoogleVertexOptions {
    let mut value = ovo_ai::api::google_vertex::GoogleVertexOptions::default();
    value.base.api_key = options["apiKey"]
        .as_str()
        .map(|k| secrecy::SecretString::from(k.to_owned()));
    value.base.temperature = options["temperature"].as_f64();
    value.base.max_tokens = options["maxTokens"].as_u64();
    value.base.session_id = options["sessionId"].as_str().map(str::to_owned);
    value.base.headers = options["headers"].as_object().cloned();
    value.base.env = options["env"].as_object().cloned();
    value.project = options["project"].as_str().map(str::to_owned);
    value.location = options["location"].as_str().map(str::to_owned);
    value.tool_choice = options["toolChoice"].as_str().map(str::to_owned);
    if let Some(thinking) = options.get("thinking").filter(|v| v.is_object()) {
        value.thinking = Some(GoogleThinking {
            enabled: thinking["enabled"].as_bool().unwrap_or_default(),
            budget_tokens: thinking["budgetTokens"].as_i64(),
            level: thinking["level"].as_str().map(thinking_level),
        });
    }
    value
}

fn parse_model(case: &Value) -> ovo_ai::types::model::Model {
    let name = case["name"].as_str().unwrap_or("?");
    serde_json::from_value(case["model"].clone()).unwrap_or_else(|e| panic!("{name}: model: {e}"))
}

/// parity: AI-API-VERTEX
#[test]
fn vertex_request() {
    let vectors = vector("vectors/ai/vertex-request.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    let cases: Vec<Value> = cases
        .into_iter()
        .filter(|case| case["kind"].as_str() == Some("request"))
        .collect();
    assert!(!cases.is_empty(), "no request cases");
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let model = parse_model(case);
        let context: ovo_ai::types::context::Context =
            serde_json::from_value(case["context"].clone())
                .unwrap_or_else(|e| panic!("{name}: context: {e}"));
        let transcript = ovo_ai::transcript::normalize_context(&context);
        let options = vertex_options(&case["options"]);
        if case["request"]["error"].is_string() {
            // The ADC fallback cases: the key is rejected (placeholder,
            // marker, whitespace-only), so auth resolution falls to ADC.
            // With the ADC environment absent, project resolution fails
            // before any credential file is touched; the upstream error is
            // deterministic and pinned byte-for-byte.
            assert!(
                ovo_ai::api::google_vertex::resolve_api_key(&options).is_none(),
                "{name}: key should be rejected"
            );
            let ambient = ovo_ai::auth::MapEnv::default();
            let error =
                ovo_ai::api::google_vertex::resolve_project(&options, &ambient).unwrap_err();
            assert_eq!(
                error,
                case["request"]["error"].as_str().unwrap_or_default(),
                "{name}: ADC fallback error"
            );
            continue;
        }
        let built = ovo_ai::api::google_vertex::build_request(&model, &transcript, &options, None);
        let request = built.unwrap_or_else(|e| panic!("{name}: build_request: {e}"));
        let (url, body) = ovo_ai::api::google_vertex::wire_request(
            &request.url_base,
            &Value::Object(request.params.clone()),
        )
        .unwrap_or_else(|e| panic!("{name}: wire_request: {e}"));
        assert_eq!(
            url,
            case["request"]["url"].as_str().unwrap_or_default(),
            "{name}: url"
        );
        let expected = case["request"]["body"].as_str().unwrap_or_default();
        assert_eq!(
            String::from_utf8_lossy(&body),
            expected,
            "{name}: body\n  got: {}\n  want: {expected}",
            String::from_utf8_lossy(&body)
        );
        for (key, value) in case["request"]["headers"]
            .as_object()
            .cloned()
            .unwrap_or_default()
        {
            // `sdk-headers` difference class: the SDK's own user-agent is
            // not reproducible (nor desirable) outside the JS SDK.
            if key == "user-agent" {
                continue;
            }
            assert_eq!(
                request
                    .headers
                    .iter()
                    .find(|(header, _)| header.eq_ignore_ascii_case(&key))
                    .and_then(|(_, sent)| sent.as_str())
                    .unwrap_or_default(),
                value.as_str().unwrap_or_default(),
                "{name}: header {key}"
            );
        }
    }
}

/// parity: AI-API-VERTEX
#[test]
fn vertex_adc_url_matrix() {
    let vectors = vector("vectors/ai/vertex-request.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    let cases: Vec<Value> = cases
        .into_iter()
        .filter(|case| case["kind"].as_str() == Some("sdkUrl"))
        .collect();
    assert!(!cases.is_empty(), "no sdkUrl cases");
    // The generator drove the SDK with the fixed project `probe-project`;
    // the url shape does not depend on auth. The model is the
    // placeholder-base catalog shape.
    let template = vectors["cases"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .find(|case| case["kind"].as_str() == Some("request"))
        .unwrap_or_else(|| panic!("no request case for the model template"));
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        let mut model = parse_model(&template);
        model.id = case["model"].as_str().unwrap_or_default().to_owned();
        let location = case["location"].as_str().unwrap_or_default();
        let model_path = ovo_ai::api::google_shared::wire::t_model(
            &Value::from(model.id.as_str()),
            ovo_ai::api::google_shared::wire::Variant::Vertex,
        )
        .unwrap_or_else(|error| panic!("{name}: model path: {error}"));
        let url_base = ovo_ai::api::google_vertex::vertex_url_base(
            &model,
            false,
            Some("probe-project"),
            Some(location),
            &model_path,
        );
        let url = format!(
            "{}/{model_path}:streamGenerateContent?alt=sse",
            url_base.trim_end_matches('/')
        );
        assert_eq!(
            url,
            case["request"]["url"].as_str().unwrap_or_default(),
            "{name}: adc url"
        );
    }
}

/// parity: AI-API-VERTEX
#[cfg(feature = "http")]
#[test]
fn vertex_auth_vectors() {
    let vectors = vector("vectors/ai/vertex-request.json");
    let cases = vectors["cases"].as_array().cloned().unwrap_or_default();
    let cases: Vec<Value> = cases
        .into_iter()
        .filter(|case| case["kind"].as_str() == Some("auth"))
        .collect();
    assert_eq!(cases.len(), 2, "auth cases");
    let fixture = &vectors["serviceAccount"];
    let credentials = ovo_ai::auth::gcp::parse_credentials(fixture)
        .unwrap_or_else(|e| panic!("parse credentials: {e}"));
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("?");
        match name {
            "service-account-jwt-bearer" => {
                let ovo_ai::auth::gcp::GcpCredentials::ServiceAccount {
                    client_email,
                    private_key,
                } = &credentials
                else {
                    panic!("{name}: fixture is not a service account");
                };
                // RS256 PKCS1v15 is deterministic: signing the reference
                // payload (fixed iat) must reproduce the reference JWT
                // byte-for-byte.
                let reference = &case["referenceAssertion"];
                let iat = reference["iat"].as_i64().unwrap_or_default();
                let jwt = ovo_ai::auth::gcp::jws_sign(
                    client_email,
                    "https://www.googleapis.com/auth/cloud-platform",
                    private_key,
                    iat,
                    None,
                )
                .unwrap_or_else(|e| panic!("{name}: jws_sign: {e}"));
                assert_eq!(
                    jwt,
                    reference["jwt"].as_str().unwrap_or_default(),
                    "{name}: jwt bytes"
                );
                // The form body carries the assertion behind the
                // fixed grant-type prefix.
                let form = ovo_ai::auth::gcp::jwt_bearer_form(&jwt);
                assert!(
                    form.starts_with(case["bodyPrefix"].as_str().unwrap_or_default()),
                    "{name}: form prefix"
                );
                assert_eq!(
                    form,
                    format!("{}{}", case["bodyPrefix"].as_str().unwrap_or_default(), jwt),
                    "{name}: form body — the assertion is already urlsafe"
                );
            }
            "authorized-user-refresh" => {
                let form = ovo_ai::auth::gcp::refresh_token_form(
                    "probe-client-id.apps.googleusercontent.com",
                    "probe-client-secret",
                    "probe-refresh-token",
                );
                assert_eq!(
                    form,
                    case["body"].as_str().unwrap_or_default(),
                    "{name}: form body"
                );
            }
            other => panic!("unknown auth case {other}"),
        }
    }
}
