use std::sync::Arc;

use serde_json::json;
use wiremock::matchers::{body_string, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::*;
use crate::auth::resolve::{OAuthWindow, openai_codex_oauth, refresh_stored_oauth_credential};
use crate::auth::{AuthError, Credential, CredentialStore, InMemoryCredentialStore};

fn jwt(account: &str) -> String {
    let claims = json!({"https://api.openai.com/auth": {"chatgpt_account_id": account}});
    let payload = base64::engine::general_purpose::STANDARD_NO_PAD
        .encode(crate::json::to_vec(&claims).unwrap());
    format!("header.{payload}.sig")
}

#[test]
fn account_id_comes_out_of_the_jwt_claim_path() {
    assert_eq!(account_id(&jwt("acct-1")).as_deref(), Some("acct-1"));
    for invalid in ["not-a-jwt", "a.b", "a.b.c.d", "a.e30.b", &jwt("")] {
        assert_eq!(account_id(invalid), None);
    }
    let standard = jwt("???");
    assert!(standard.contains('/'));
    assert_eq!(account_id(&standard).as_deref(), Some("???"));
    assert_eq!(account_id(&standard.replace('/', "_")), None);
}

fn response() -> Value {
    json!({"access_token": jwt("acct"), "refresh_token": "next", "expires_in": 3600})
}

async fn exchange(template: ResponseTemplate) -> Result<OAuthCredential, AuthError> {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .and(header("content-type", "application/x-www-form-urlencoded"))
        .and(body_string("grant_type=refresh_token&refresh_token=old%2B%26&client_id=app_EMoamEEZ73f0CkXaXp7hrann"))
        .respond_with(template)
        .expect(1)
        .mount(&server).await;
    let credential = OAuthCredential {
        access: "old".into(),
        refresh: "old+&".into(),
        expires: 0.0,
        extra: serde_json::Map::from_iter([("future".to_owned(), json!({"nested": 42}))]),
        key_order: vec![],
    };
    let clock: AuthClock = Arc::new(|| 1_800_000_000_000.0);
    let store: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
    let original = Credential::OAuth(credential);
    let seed = original.clone();
    store
        .modify(
            "openai-codex",
            Box::new(move |_| Box::pin(async move { Ok(Some(seed)) })),
        )
        .await?;
    let http = Arc::new(HttpClient::new(
        crate::http::client::HttpClientConfig::default(),
    ));
    let mut oauth = openai_codex_oauth(&http, &clock);
    let endpoint = format!("{}/oauth/token", server.uri());
    let now = Arc::clone(&clock);
    oauth.refresh = Arc::new(move |credential, signal| {
        let http = Arc::clone(&http);
        let endpoint = endpoint.clone();
        let now = Arc::clone(&now);
        Box::pin(
            async move { refresh_access_token(&http, credential, &signal, &endpoint, &now).await },
        )
    });
    let result = refresh_stored_oauth_credential(
        Arc::clone(&store),
        "openai-codex",
        &oauth,
        &OAuthWindow {
            clock: &clock,
            margin_ms: 0,
        },
        &CancellationToken::new(),
    )
    .await;
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
    if result.is_err() {
        assert_eq!(
            store.read("openai-codex").await?,
            Some(original),
            "rejected response replaced the credential"
        );
    }
    result.map(|value| value.expect("stored OAuth"))
}

/// parity: AI-AUTH-OAUTH
#[tokio::test]
async fn oauth_rotation_transport() {
    let mut exact = crate::json::to_vec(&response()).unwrap();
    exact.resize(1024 * 1024, b' ');
    let rotated = exchange(ResponseTemplate::new(200).set_body_bytes(exact.clone()))
        .await
        .unwrap();
    assert_eq!(rotated.access.expose_secret(), jwt("acct"));
    assert_eq!(rotated.refresh.expose_secret(), "next");
    assert_eq!(rotated.expires, 1_800_003_600_000.0);
    assert_eq!(rotated.extra.get("accountId"), Some(&json!("acct")));
    assert_eq!(rotated.extra.get("future"), Some(&json!({"nested": 42})));
    exact.push(b' ');
    for rejected in [
        ResponseTemplate::new(200).set_body_bytes(exact),
        ResponseTemplate::new(200),
        ResponseTemplate::new(200).set_body_string("{not-json"),
        ResponseTemplate::new(200).set_body_json(json!([jwt("acct"), "next", 3600])),
        ResponseTemplate::new(307).insert_header("location", "/redirect"),
        ResponseTemplate::new(400).set_body_string("private-detail"),
        ResponseTemplate::new(503).set_body_json(response()),
    ] {
        let error = exchange(rejected).await.unwrap_err();
        assert_eq!(error.to_string(), "OAuth refresh failed for openai-codex");
    }
    for (field, bad) in [
        ("expires_in", None),
        ("expires_in", Some(json!(1e308))),
        ("access_token", Some(json!("bad"))),
        ("refresh_token", Some(json!(""))),
    ] {
        let mut body = response();
        let fields = body.as_object_mut().unwrap();
        fields.shift_remove(field);
        if let Some(value) = bad {
            fields.insert(field.into(), value);
        }
        assert!(
            exchange(ResponseTemplate::new(200).set_body_json(body))
                .await
                .is_err()
        );
    }
}
