//! Exercise the real AWS SDK with disposable profile files and no live transport.

use std::sync::{Arc, Mutex};

use aws_smithy_runtime_api::client::http::{
    HttpConnector, HttpConnectorFuture, SharedHttpConnector, http_client_fn,
};
use aws_smithy_runtime_api::client::orchestrator::{HttpRequest, HttpResponse};
use aws_smithy_types::body::SdkBody;
use ovo_ai::api::bedrock_converse_stream::{BedrockConverseStreamApi, BedrockOptions};
use ovo_ai::auth::{AwsCredentialChain, MapEnv, SdkAwsCredentialChain};
use ovo_ai::http::client::HttpClient;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::StopReason;
use ovo_testkit::support::vector;
use serde_json::json;
use wiremock::{Mock, MockServer, ResponseTemplate};

#[derive(Clone, Debug)]
struct Services {
    calls: Arc<Mutex<Vec<&'static str>>>,
    refuse: bool,
}

impl HttpConnector for Services {
    fn call(&self, request: HttpRequest) -> HttpConnectorFuture {
        let uri = request.uri();
        let (name, body) = if uri.contains("/federation/credentials") {
            assert!(
                matches!(
                    request.headers().get("x-amz-sso_bearer_token"),
                    Some("cached-marker")
                ),
                "SSO must use the cached token"
            );
            ("sso", json!({"roleCredentials":{"accessKeyId":"sso-id","secretAccessKey":"sso-marker","sessionToken":"sso-session","expiration":4_102_444_800_000_u64}}).to_string())
        } else if uri.contains("sts.") {
            assert!(
                request
                    .headers()
                    .get("authorization")
                    .is_some_and(|auth| auth.contains("Credential=profile-id/")),
                "role must use source profile"
            );
            ("role", "<AssumeRoleResponse xmlns=\"https://sts.amazonaws.com/doc/2011-06-15/\"><AssumeRoleResult><Credentials><AccessKeyId>role-id</AccessKeyId><SecretAccessKey>role-marker</SecretAccessKey><SessionToken>role-session</SessionToken><Expiration>2100-01-01T00:00:00Z</Expiration></Credentials></AssumeRoleResult></AssumeRoleResponse>".into())
        } else if uri.ends_with("/api/token") {
            assert_eq!(request.method(), "PUT", "IMDSv2 handshake");
            ("token", "metadata-marker".into())
        } else {
            assert!(
                matches!(
                    request.headers().get("x-aws-ec2-metadata-token"),
                    Some("metadata-marker")
                ),
                "missing IMDSv2 token"
            );
            if uri.ends_with("/security-credentials/") {
                ("list", "test-role".into())
            } else {
                assert!(
                    uri.ends_with("/security-credentials/test-role"),
                    "wrong metadata role"
                );
                ("imds",json!({"Code":"Success", "AccessKeyId":"imds-id", "SecretAccessKey":"imds-marker", "Token":"imds-session", "Expiration":"2100-01-01T00:00:00Z"}).to_string())
            }
        };
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(name);
        let refused = self.refuse && matches!(name, "sso" | "role" | "imds");
        let status = if refused { 403_u16 } else { 200 };
        let mut response = HttpResponse::new(
            status.try_into().unwrap_or_else(|_| panic!("status")),
            SdkBody::from(if refused {
                "denied private-marker".to_owned()
            } else {
                body
            }),
        );
        if name == "token" {
            response
                .headers_mut()
                .insert("x-aws-ec2-metadata-token-ttl-seconds", "600");
        }
        HttpConnectorFuture::ready(Ok(response))
    }
}

/// parity: AI-API-BEDROCK
#[test]
fn bedrock_sdk_chain_matches_pi() -> Result<(), Box<dyn std::error::Error>> {
    // Only the child sees these profiles. Do not mutate process-wide AWS state
    // while other tests are running, or inherit any developer credentials.
    let dir = tempfile::tempdir()?;
    let home = dir.path();
    let cache = home.join(".aws/sso/cache");
    std::fs::create_dir_all(&cache)?;
    std::fs::write(
        home.join("credentials"),
        ["profile", "west", "central"]
            .map(|name| {
                format!(
                    "[{name}]\naws_access_key_id={name}-id\naws_secret_access_key={name}-marker\n"
                )
            })
            .concat(),
    )?;
    std::fs::write(
        home.join("config"),
        "[profile west]\nregion=eu-west-1\n[profile central]\nregion=eu-central-1\n[profile role]\nrole_arn=arn:aws:iam::000000000000:role/example\nsource_profile=profile\n[profile sso]\nsso_start_url=https://example.invalid/start\nsso_region=us-east-1\nsso_account_id=000000000000\nsso_role_name=example\n",
    )?;
    // The SDK keys legacy cached tokens by SHA-1 of the start URL.
    std::fs::write(
        cache.join("1a456e1a50f672d76dbb7e005eadd369d967380a.json"),
        r#"{"startUrl":"https://example.invalid/start","region":"us-east-1","accessToken":"cached-marker","expiresAt":"2100-01-01T00:00:00Z"}"#,
    )?;
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "bedrock_credentials::isolated_aws_chain",
            "--nocapture",
        ])
        .env_clear()
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("AWS_CONFIG_FILE", home.join("config"))
        .env("AWS_SHARED_CREDENTIALS_FILE", home.join("credentials"))
        .env("OVO_ISOLATED_AWS", "1")
        .status()?;
    if !status.success() {
        return Err("isolated SDK replay failed".into());
    }
    Ok(())
}

#[tokio::test]
async fn isolated_aws_chain() {
    if std::env::var_os("OVO_ISOLATED_AWS").is_none() {
        return;
    }
    let server = MockServer::start().await;
    let fixture = vector("vectors/ai/bedrock-stream.json");
    let mut model: ovo_ai::types::model::Model =
        serde_json::from_value(fixture["model"].clone()).unwrap_or_else(|_| panic!("model"));
    model.base_url = server.uri();
    let context =
        serde_json::from_value(fixture["context"].clone()).unwrap_or_else(|_| panic!("context"));
    check_profile_regions(&server, &model, &context).await;
    check_credential_sources(&server, &model, &context).await;
}

async fn check_profile_regions(
    server: &MockServer,
    model: &ovo_ai::types::model::Model,
    context: &ovo_ai::types::context::Context,
) {
    let client = http_client_fn(|_, _| panic!("region lookup must not access the network"));
    let chain: Arc<dyn AwsCredentialChain> = Arc::new(SdkAwsCredentialChain::new(client));
    for (name, override_region, expected) in [
        ("west", None, Some("eu-west-1")),
        ("central", None, Some("eu-central-1")),
        ("west", Some("us-west-2"), Some("us-west-2")),
        ("profile", None, None),
    ] {
        server.reset().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(ResponseTemplate::new(403))
            .mount(server)
            .await;
        let env = MapEnv::new([("AWS_PROFILE".into(), name.to_owned())]);
        let api = BedrockConverseStreamApi::new(Arc::new(HttpClient::default()), Arc::new(env))
            .with_credential_chain(Arc::clone(&chain));
        let mut options = BedrockOptions::default();
        options.region = override_region.map(str::to_owned);
        let result = api
            .stream_with(model, normalize_context(context), options)
            .result()
            .await;
        let requests = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("capture"));
        assert_eq!(
            requests.len(),
            usize::from(expected.is_some()),
            "{name} region missing must fail closed"
        );
        if let Some(region) = expected {
            assert!(
                requests[0].headers["authorization"]
                    .to_str()
                    .is_ok_and(|s| s.contains(&format!("/{region}/bedrock/aws4_request"))),
                "wrong region for {name}"
            );
        } else {
            assert!(
                result
                    .error_message
                    .as_deref()
                    .is_some_and(|s| s.contains("region")),
                "missing region diagnostic"
            );
        }
    }
}

async fn check_credential_sources(
    server: &MockServer,
    model: &ovo_ai::types::model::Model,
    context: &ovo_ai::types::context::Context,
) {
    let mut observed = Vec::new();
    for (profile, expected_calls, refuse) in [
        (Some("profile"), &[][..], false),
        (Some("missing"), &[], true),
        (Some("role"), &["role"], false),
        (Some("role"), &["role"], true),
        (Some("sso"), &["sso"], false),
        (Some("sso"), &["sso"], true),
        (None, &["token", "list", "imds"], false),
        (None, &["token", "list", "imds"], true),
    ] {
        server.reset().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(ResponseTemplate::new(403))
            .mount(server)
            .await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let services = Services {
            calls: Arc::clone(&calls),
            refuse,
        };
        let client = http_client_fn(move |_, _| SharedHttpConnector::new(services.clone()));
        let env = if profile.is_some() {
            MapEnv::new([
                ("AWS_ACCESS_KEY_ID".into(), "ambient-id".into()),
                ("AWS_SECRET_ACCESS_KEY".into(), "ambient-marker".into()),
            ])
        } else {
            MapEnv::default()
        };
        let api = BedrockConverseStreamApi::new(Arc::new(HttpClient::default()), Arc::new(env))
            .with_credential_chain(Arc::new(SdkAwsCredentialChain::new(client)));
        let mut options = BedrockOptions::default();
        options.profile = profile.map(str::to_owned);
        let message = api
            .stream_with(model, normalize_context(context), options)
            .result()
            .await;
        assert_eq!(message.stop_reason, StopReason::Error, "expected refusal");
        assert!(
            !format!("{message:?} {api:?}").contains("-marker"),
            "credential in debug output"
        );
        let sent = server
            .received_requests()
            .await
            .unwrap_or_else(|| panic!("capture"));
        assert_eq!(sent.len(), usize::from(!refuse), "{profile:?}");
        let name = profile.unwrap_or("imds");
        let signed = sent.first().is_some_and(|req| {
            req.headers["authorization"]
                .to_str()
                .is_ok_and(|auth| auth.contains(&format!("Credential={name}-id/")))
        });
        let temporary = sent
            .first()
            .is_some_and(|req| req.headers.contains_key("x-amz-security-token"));
        observed
            .push(json!({"profile":profile,"refuse":refuse,"signed":signed,"temporary":temporary}));
        assert_eq!(
            *calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            expected_calls,
            "unexpected credential service calls for {profile:?}"
        );
        if refuse {
            assert!(
                matches!(
                    message.error_message.as_deref(),
                    Some("Could not load credentials from any providers")
                ),
                "SDK error must be opaque"
            );
        }
    }
    assert_eq!(
        observed,
        ovo_testkit::support::vector_cases("vectors/ai/bedrock-auth.json"),
        "AWS SDK identity differs from pi"
    );
}
