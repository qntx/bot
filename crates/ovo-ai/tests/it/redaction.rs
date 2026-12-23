//! Secret-bearing values never appear in `Debug` output — `api_key`
//! fields, `AuthResult`, env snapshots and headers print names only.

use ovo_ai::auth::env::MapEnv;
use ovo_ai::auth::gcp::{CachedToken, GcpCredentials, TokenCache};
use ovo_ai::auth::types::{AuthResult, ModelAuth};
use ovo_ai::options::{RequestOptions, StreamOptions};
use serde_json::json;

#[test]
fn secrets_are_redacted_in_debug_output() {
    let key = "sk-secret-123";
    let token = "tok-456";

    let stream = {
        let mut value = StreamOptions::default();
        value.api_key = Some(secrecy::SecretString::from(key.to_owned()));
        value.headers = Some(
            json!({"authorization": format!("Bearer {token}")})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        );
        value
    };
    let request = {
        let mut value = RequestOptions::default();
        value.api_key = stream.api_key.clone();
        value.headers = stream.headers.clone();
        value
    };
    let auth = AuthResult {
        auth: ModelAuth {
            api_key: stream.api_key.clone(),
            headers: stream.headers.clone(),
            ..ModelAuth::default()
        },
        env: None,
        source: Some(String::from("test")),
    };
    let env = MapEnv::new([
        (String::from("SECRET"), String::from(key)),
        (String::from("TOKEN"), String::from(token)),
    ]);
    let parts = ovo_ai::models::RequestParts {
        api_key: stream.api_key.clone(),
        headers: stream.headers.clone(),
        env: None,
        identity: None,
    };

    for (label, debug) in [
        ("StreamOptions", format!("{stream:?}")),
        ("RequestOptions", format!("{request:?}")),
        ("AuthResult", format!("{auth:?}")),
        ("MapEnv", format!("{env:?}")),
        ("RequestParts", format!("{parts:?}")),
    ] {
        assert!(!debug.contains(key), "{label} leaked the key: {debug}");
        assert!(!debug.contains(token), "{label} leaked the token: {debug}");
    }
    // The assertions above could pass vacuously if Debug dropped the
    // fields entirely — the key sites must show a redaction marker.
    for (label, debug) in [
        ("StreamOptions", format!("{stream:?}")),
        ("RequestOptions", format!("{request:?}")),
        ("AuthResult", format!("{auth:?}")),
        ("RequestParts", format!("{parts:?}")),
    ] {
        assert!(
            debug.contains("<redacted>") || debug.contains("[REDACTED]"),
            "{label} shows no redaction marker: {debug}"
        );
    }
}

#[test]
fn gcp_credentials_and_tokens_are_redacted_in_debug_output() {
    let private_key = "pem-private-key-secret";
    let client_secret = "client-secret-value";
    let refresh_token = "refresh-token-value";
    let access_token = "access-token-value";

    let client_email = "svc@example.test";
    let client_id = "client-id";
    let service_account = GcpCredentials::ServiceAccount {
        client_email: String::from(client_email),
        private_key: String::from(private_key),
    };
    let authorized_user = GcpCredentials::AuthorizedUser {
        client_id: String::from(client_id),
        client_secret: String::from(client_secret),
        refresh_token: String::from(refresh_token),
    };
    let cache = TokenCache::new();
    cache.insert(
        "cache-key",
        CachedToken {
            access_token: String::from(access_token),
            expires_at_ms: 1,
        },
    );

    for (label, debug) in [
        ("service account", format!("{service_account:?}")),
        ("authorized user", format!("{authorized_user:?}")),
        ("token cache", format!("{cache:?}")),
    ] {
        for secret in [
            private_key,
            client_secret,
            refresh_token,
            access_token,
            client_email,
            client_id,
        ] {
            assert!(
                !debug.contains(secret),
                "{label} leaked a credential or token: {debug}"
            );
        }
    }
}

#[test]
fn token_cache_does_not_reuse_a_token_inside_the_refresh_margin() {
    let cache = TokenCache::new();
    cache.insert(
        "key",
        CachedToken {
            access_token: String::from("stale"),
            expires_at_ms: 1_000,
        },
    );
    assert_eq!(cache.get("key", 0, 1_000), None);
    assert_eq!(cache.get("key", 0, 1_001), None);

    cache.insert(
        "key",
        CachedToken {
            access_token: String::from("fresh"),
            expires_at_ms: 2_000,
        },
    );
    assert_eq!(cache.get("key", 0, 999).as_deref(), Some("fresh"));
}

#[test]
fn google_wire_requests_redact_auth_headers_in_debug_output() {
    let api_key = "google-debug-key";
    let bearer = "google-debug-token";
    let headers = json!({
        "x-goog-api-key": api_key,
        "authorization": format!("Bearer {bearer}"),
        "content-type": "application/json"
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    let google = ovo_ai::api::google_generative_ai::GoogleRequest {
        url_base: String::from("https://generativelanguage.googleapis.com/v1"),
        headers: headers.clone(),
        params: serde_json::Map::new(),
    };
    let vertex = ovo_ai::api::google_vertex::VertexRequest {
        url_base: String::from("https://aiplatform.googleapis.com/v1"),
        headers,
        params: serde_json::Map::new(),
    };

    for (label, debug) in [
        ("GoogleRequest", format!("{google:?}")),
        ("VertexRequest", format!("{vertex:?}")),
    ] {
        assert!(!debug.contains(api_key), "{label} leaked the key: {debug}");
        assert!(
            !debug.contains(bearer),
            "{label} leaked the bearer token: {debug}"
        );
    }
}

/// The adapters derive `Debug` through the shared HTTP client. Its proxy
/// configuration can carry a process env snapshot, so values such as provider
/// API keys must never appear through that chain.
#[test]
fn google_adapters_redact_http_env_values_in_debug_output() {
    use std::sync::Arc;

    use ovo_ai::api::google_generative_ai::GoogleGenerativeAiApi;
    use ovo_ai::api::google_vertex::GoogleVertexApi;
    use ovo_ai::auth::file_read::NoFileRead;
    use ovo_ai::http::client::{HttpClient, HttpClientConfig};

    let gemini_key = "debug-gemini-env-secret";
    let vertex_key = "debug-vertex-env-secret";
    let mut env = serde_json::Map::new();
    env.insert(String::from("GEMINI_API_KEY"), json!(gemini_key));
    env.insert(String::from("GOOGLE_CLOUD_API_KEY"), json!(vertex_key));
    let mut config = HttpClientConfig::default();
    config.env = Some(env);
    config.idle_timeout = None;
    let http = Arc::new(HttpClient::new(config));
    let gemini = GoogleGenerativeAiApi::new(Arc::clone(&http));
    let vertex = GoogleVertexApi::new(http, Arc::new(MapEnv::new([])), Arc::new(NoFileRead));

    for (label, debug) in [
        ("gemini", format!("{gemini:?}")),
        ("vertex", format!("{vertex:?}")),
    ] {
        assert!(
            !debug.contains(gemini_key),
            "{label} leaked Gemini key: {debug}"
        );
        assert!(
            !debug.contains(vertex_key),
            "{label} leaked Vertex key: {debug}"
        );
    }
}
