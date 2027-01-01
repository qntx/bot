//! Bedrock `SigV4` endpoint, header and authorization integration evidence.

#![expect(
    clippy::panic_in_result_fn,
    reason = "assertions check protocol behavior while ? propagates fixture and I/O errors"
)]

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::api::bedrock_converse_stream::{BedrockConverseStreamApi, BedrockOptions};
use ovo_ai::auth::{AwsCredentialChain, AwsCredentialError, Env, MapEnv};
use ovo_ai::http::client::HttpClient;
use ovo_ai::provider::BoxFuture;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use ovo_testkit::support::{vector, vector_cases};
use serde_json::{Value, json};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn model_and_context(base: String) -> (Model, Context) {
    let vectors = vector("vectors/ai/bedrock-stream.json");
    let mut model: Model =
        serde_json::from_value(vectors["model"].clone()).unwrap_or_else(|e| panic!("model: {e}"));
    model.base_url = base;
    let context = serde_json::from_value(vectors["context"].clone())
        .unwrap_or_else(|e| panic!("context: {e}"));
    (model, context)
}

fn signed_api(id: &str, secret: &str) -> BedrockConverseStreamApi {
    let env = MapEnv::new([
        ("AWS_ACCESS_KEY_ID".into(), id.into()),
        ("AWS_SECRET_ACCESS_KEY".into(), secret.into()),
        ("AWS_REGION".into(), "us-east-1".into()),
        ("AWS_PROFILE".into(), "ambient".into()),
    ]);
    BedrockConverseStreamApi::new(Arc::new(HttpClient::default()), Arc::new(env))
}

fn header<'a>(request: &'a Request, name: &str) -> &'a str {
    request
        .headers
        .get(name)
        .and_then(|h| h.to_str().ok())
        .unwrap_or_else(|| panic!("missing {name}"))
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_signed_request() -> Result<(), Box<dyn std::error::Error>> {
    for (index, case) in vector_cases("vectors/ai/bedrock-signing.json")
        .into_iter()
        .enumerate()
    {
        if case["reset"] == true || case["strict"] == true {
            continue;
        }
        let server = MockServer::start().await;
        let (mut model, context) = model_and_context(format!("{}/private/", server.uri()));
        let before = aws_smithy_types::DateTime::from(std::time::SystemTime::now()).secs();
        mock_attempts(&server, &case, before).await?;
        let token = format!("session-{index}");
        let api = signed_api(&format!("access-{index}"), &format!("secret-{index}"));
        let mut options = BedrockOptions::default();
        let mut env = serde_json::Map::from_iter([
            ("AWS_SESSION_TOKEN".into(), Value::from(token.clone())),
            ("AWS_REGION".into(), Value::from("us-west-2")),
            ("AWS_BEDROCK_FORCE_HTTP1".into(), Value::from("1")),
        ]);
        if let Some(n) = case["attempts"].as_u64() {
            env.insert("AWS_MAX_ATTEMPTS".into(), Value::from(n.to_string()));
        }
        options.base.env = Some(env);
        options.base.max_retries = Some(8);
        model.headers = Some(serde_json::from_value(
            json!({"x-remove":"model","x-probe":"model"}),
        )?);
        options.base.headers = Some(serde_json::from_value(json!({
            "X-Remove":null,"X-Probe":"present","Host":"ignored","Authorization":"ignored","X-Amz-Date":"ignored","X-Amz-Other":"ignored"
        }))?);
        let responses = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&responses);
        options.base.on_response = Some(Arc::new(move |meta, _| {
            let observed = Arc::clone(&observed);
            let observed_status = meta.status;
            Box::pin(async move {
                tokio::task::yield_now().await;
                observed
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(observed_status);
            })
        }));
        let result = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        let requests = server
            .received_requests()
            .await
            .ok_or("no request capture")?;
        let expected = case["requests"].as_array().ok_or("requests")?;
        assert_eq!(requests.len(), expected.len(), "case {index}");
        assert_eq!(
            result.stop_reason,
            if case["responses"].as_array().and_then(|a| a.last()) == Some(&json!(200)) {
                StopReason::Stop
            } else {
                StopReason::Error
            }
        );
        assert_eq!(
            json!(*responses.lock().unwrap_or_else(PoisonError::into_inner)),
            case["responses"]
        );
        for (request, trace) in requests.iter().zip(expected) {
            let auth = header(request, "authorization");
            assert!(auth.starts_with(&format!("AWS4-HMAC-SHA256 Credential=access-{index}/")));
            assert!(auth.contains("SignedHeaders=") && auth.contains("Signature="));
            assert!(header(request, "x-amz-date") != "ignored");
            assert_eq!(header(request, "x-amz-content-sha256").len(), 64);
            assert!(
                !request.headers.contains_key("x-remove")
                    && !request.headers.contains_key("x-amz-other")
            );
            assert!(header(request, "user-agent").starts_with("ovo/"));
            let mut actual = json!({
                "path":request.url.path(),
                "signed":auth.contains("/us-west-2/bedrock/aws4_request"),
                "temporary":header(request,"x-amz-security-token")==token,
                "custom":header(request,"x-probe")=="present" && auth.contains("x-probe")
            });
            if let Some(offset) = trace["signingOffset"].as_i64() {
                assert_offset(request, before, offset)?;
                actual["signingOffset"] = json!(offset);
            }
            assert_eq!(actual, *trace);
            let parsed: Value = serde_json::from_slice(&request.body)?;
            assert_eq!(parsed["messages"][0]["content"][0]["text"], "hi");
        }
    }
    Ok(())
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_offset_server_time() -> Result<(), Box<dyn std::error::Error>> {
    for minutes in [-480, 330] {
        for cached in [true, false] {
            let server = MockServer::start().await;
            let (model, context) = model_and_context(server.uri());
            let case = json!({"status":403,"code":"InvalidSignatureException", "serverTimeSeconds":600, "cached":cached, "offsetMinutes":minutes});
            let before = aws_smithy_types::DateTime::from(std::time::SystemTime::now()).secs();
            mock_attempts(&server, &case, before).await?;
            let result = signed_api("access-marker", "secret-marker")
                .stream_with(
                    &model,
                    normalize_context(&context),
                    BedrockOptions::default(),
                )
                .result()
                .await;
            let requests = server.received_requests().await.ok_or("no capture")?;
            assert_eq!(requests.len(), if cached { 1 } else { 2 });
            if cached {
                assert_eq!(result.stop_reason, StopReason::Error);
            } else {
                assert_eq!(result.stop_reason, StopReason::Stop);
                assert_offset(&requests[1], before, 600)?;
            }
        }
    }
    Ok(())
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_http_errors_hide_echoes() -> Result<(), Box<dyn std::error::Error>> {
    use ovo_ai::http::client::{MAX_ERROR_BODY_BYTES, RequestPolicy, SendError};
    for long in [false, true] {
        let server = MockServer::start().await;
        let token = format!("private-{}", server.address().port());
        let body = format!(
            "denied {token}{}",
            "x".repeat(if long { MAX_ERROR_BODY_BYTES } else { 0 })
        );
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(429)
                    .set_body_bytes(body)
                    .insert_header(
                        "content-type",
                        format!("text/plain; probe={token}").as_str(),
                    )
                    .insert_header("retry-after", "120"),
            )
            .mount(&server)
            .await;
        let mut policy = RequestPolicy::default();
        policy.max_retries = 1;
        policy.max_retry_delay_ms = Some(1000.0);
        let auth = format!("Bearer {token}");
        let Err(SendError::Provider(error)) = HttpClient::default()
            .post_json(
                &server.uri(),
                &bytes::Bytes::new(),
                &[("authorization", &auth)],
                &policy,
                &tokio_util::sync::CancellationToken::new(),
                &|| 0.5,
            )
            .await
        else {
            return Err("expected 429".into());
        };
        assert_eq!(error.status, Some(429));
        assert!(error.retry_delay_cap.is_some());
        assert!(
            !format!(
                "{error} {error:?} {:?} {:?}",
                error.body, error.content_type
            )
            .contains(&token)
        );
        assert!(
            error
                .message
                .contains(if long { "exceeded" } else { "denied" })
        );
    }
    Ok(())
}

#[tokio::test]
async fn bedrock_credentials_are_resolved_per_call() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let (model, context) = model_and_context(server.uri());
    let api = signed_api("ambient-id", "ambient-secret");
    for (env, profile, expected) in [
        (json!({}), None, Some("ambient-id")),
        (
            json!({"AWS_ACCESS_KEY_ID":"scoped-id"}),
            None,
            Some("scoped-id"),
        ),
        (json!({"AWS_PROFILE":"scoped"}), None, None),
        (json!({}), Some("chosen"), None),
        (
            json!({"AWS_BEDROCK_SKIP_AUTH":"1","AWS_SESSION_TOKEN":"ignored","AWS_BEARER_TOKEN_BEDROCK":"ignored"}),
            Some("chosen"),
            Some("dummy-access-key"),
        ),
    ] {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;
        let mut options = BedrockOptions::default();
        options.profile = profile.map(str::to_owned);
        options.base.env = Some(serde_json::from_value(env)?);
        let result = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        let requests = server.received_requests().await.ok_or("capture")?;
        if let Some(id) = expected {
            assert_eq!(requests.len(), 1);
            assert!(
                header(&requests[0], "authorization")
                    .starts_with(&format!("AWS4-HMAC-SHA256 Credential={id}/"))
            );
            assert!(!requests[0].headers.contains_key("x-amz-security-token"));
        } else {
            assert!(requests.is_empty());
            assert_eq!(
                result.error_message.as_deref(),
                Some("Could not load credentials from any providers")
            );
        }
        server.reset().await;
    }
    Ok(())
}

#[tokio::test]
async fn bedrock_signed_echoes_are_private() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let (model, context) = model_and_context(server.uri());
    let markers: Vec<_> = (0..3).map(|n| format!("private-{n}+/%")).collect();
    let api = signed_api(&markers[0], &markers[1]);
    let mut options = BedrockOptions::default();
    options.base.env = Some(serde_json::from_value(
        json!({"AWS_SESSION_TOKEN":markers[2]}),
    )?);
    let gateway = format!("gateway-{}", server.address().port());
    options.base.headers = Some(serde_json::from_value(
        json!({"cf-aig-authorization":format!("Bearer {gateway}")}),
    )?);
    let callback = Arc::new(Mutex::new(None));
    let recorded = Arc::clone(&callback);
    options.base.on_response = Some(Arc::new(move |meta, _| {
        *recorded.lock().unwrap_or_else(PoisonError::into_inner) = Some((
            meta.headers["x-amzn-requestid"].clone(),
            format!("{meta:?} {:?}", meta.headers),
        ));
        Box::pin(async {})
    }));
    let echo = markers.join(" ");
    let signature = Arc::new(Mutex::new(String::new()));
    let observed = Arc::clone(&signature);
    Mock::given(method("POST"))
        .respond_with(move |req: &Request| {
            let auth = header(req, "authorization");
            let (_, sig) = auth
                .rsplit_once("Signature=")
                .unwrap_or_else(|| panic!("missing signature"));
            sig.clone_into(&mut observed.lock().unwrap_or_else(PoisonError::into_inner));
            let encoded: String = url::form_urlencoded::byte_serialize(auth.as_bytes()).collect();
            let token = header(req, "cf-aig-authorization").trim_start_matches("Bearer ");
            let message = format!("denied {token} {echo} {auth} {sig} {encoded}");
            ResponseTemplate::new(403)
                .insert_header("x-amzn-requestid", sig)
                .insert_header(sig, "echo")
                .set_body_json(json!({"__type":"AccessDeniedException","message":message}))
        })
        .mount(&server)
        .await;
    let mut output = format!("{options:?} {api:?}");
    let mut stream = api.stream_with(&model, normalize_context(&context), options);
    let mut errors = 0;
    while let Some(event) = stream.next().await {
        if matches!(event, AssistantMessageEvent::Error { .. }) {
            errors += 1;
        }
        write!(output, "{event:?} {:?}", stream.partial())?;
    }
    let result = stream.result().await;
    assert_eq!(errors, 1);
    assert!(
        result
            .error_message
            .as_deref()
            .is_some_and(|s| s.contains("denied"))
    );
    output.push_str(&ovo_ai::json::to_string(&serde_json::to_value(&result)?)?);
    let (raw, debug) = callback
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
        .ok_or("missing callback")?;
    let sig = signature
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert!(
        raw.as_str() == Some("<redacted>"),
        "response hook exposed signature"
    );
    assert_eq!(
        (output.contains(&gateway), debug.contains(&sig)),
        (false, false)
    );
    assert!(!output.contains("private-"));
    assert!(!output.contains(&sig));
    assert_eq!(server.received_requests().await.ok_or("capture")?.len(), 1);
    Ok(())
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_byte_headers() {
    let server = MockServer::start().await;
    let (model, context) = model_and_context(server.uri());
    let marker = format!("probe-é-{}", server.address().port());
    Mock::given(method("POST"))
        .respond_with(|req: &Request| {
            ResponseTemplate::new(403)
                .insert_header("x-echo", req.headers["x-api-key"].clone())
                .insert_header("x-clean", "control")
        })
        .mount(&server)
        .await;
    let mut options = BedrockOptions::default();
    options.bearer_token = Some("bearer-marker".into());
    options.base.headers = Some(serde_json::Map::from_iter([(
        "X-Api-Key".into(),
        json!(marker),
    )]));
    let safe = Arc::new(Mutex::new(false));
    let seen = Arc::clone(&safe);
    options.base.on_response = Some(Arc::new(move |metadata, _| {
        *seen.lock().unwrap_or_else(PoisonError::into_inner) =
            metadata.headers["x-echo"] == "<redacted>" && metadata.headers["x-clean"] == "control";
        Box::pin(async {})
    }));
    signed_api("access", "secret")
        .stream_with(&model, normalize_context(&context), options)
        .result()
        .await;
    assert!(
        *safe.lock().unwrap_or_else(PoisonError::into_inner),
        "byte-string echo reached the hook"
    );
}

#[tokio::test]
async fn bedrock_invalid_dispatch_never_sends() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let api = signed_api("access-marker", "secret-marker");
    for (prefix, env, expected) in [
        ("?query=private", json!({}), "Invalid Bedrock endpoint"),
        (
            "",
            json!({"AWS_MAX_ATTEMPTS":"invalid"}),
            "Invalid AWS_MAX_ATTEMPTS",
        ),
        (
            "",
            json!({"AWS_SESSION_TOKEN":"private\nmarker"}),
            "Could not sign Bedrock request",
        ),
    ] {
        let (model, context) = model_and_context(format!("{}{prefix}", server.uri()));
        let mut options = BedrockOptions::default();
        options.base.env = Some(serde_json::from_value(env)?);
        let result = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        assert!(
            result
                .error_message
                .as_deref()
                .is_some_and(|e| e.starts_with(expected))
        );
        assert!(!format!("{result:?}").contains("private"));
    }
    assert!(
        server
            .received_requests()
            .await
            .ok_or("capture")?
            .is_empty()
    );
    Ok(())
}

#[tokio::test]
async fn bedrock_cancels_retry_during_backoff() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let (model, context) = model_and_context(server.uri());
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "60"))
        .mount(&server)
        .await;
    let signal = tokio_util::sync::CancellationToken::new();
    let mut options = BedrockOptions::default();
    options.base.signal = Some(signal.clone());
    let seen = Arc::new(tokio::sync::Notify::new());
    let response = Arc::clone(&seen);
    options.base.on_response = Some(Arc::new(move |_, _| {
        response.notify_one();
        Box::pin(async {})
    }));
    let stream = signed_api("marker-id", "marker-secret").stream_with(
        &model,
        normalize_context(&context),
        options,
    );
    tokio::time::timeout(Duration::from_secs(10), seen.notified()).await?;
    signal.cancel();
    let result = tokio::time::timeout(Duration::from_secs(10), stream.result()).await?;
    assert_eq!(result.stop_reason, StopReason::Aborted);
    assert_eq!(server.received_requests().await.ok_or("capture")?.len(), 1);
    Ok(())
}

#[tokio::test]
async fn bedrock_signed_proxy_and_redirect_policy() -> Result<(), Box<dyn std::error::Error>> {
    use ovo_ai::http::client::HttpClientConfig;
    let proxy = MockServer::start().await;
    let origin = MockServer::start().await;
    let destination = MockServer::start().await;
    let (model, context) = model_and_context(origin.uri());
    for server in [&proxy, &origin] {
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(307).insert_header("location", destination.uri().as_str()),
            )
            .mount(server)
            .await;
    }
    for bypass in ["", "127.0.0.1"] {
        let mut config = HttpClientConfig::default();
        config.env = Some(serde_json::from_value(
            json!({"HTTP_PROXY":proxy.uri(),"NO_PROXY":bypass}),
        )?);
        let mut options = BedrockOptions::default();
        options.base.env = Some(serde_json::from_value(
            json!({"AWS_BEDROCK_FORCE_HTTP1":"1","AWS_BEDROCK_SKIP_AUTH":"1"}),
        )?);
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::new(config)),
            Arc::new(MapEnv::default()),
        );
        let result = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(result.stop_reason, StopReason::Error);
        assert_eq!(proxy.received_requests().await.ok_or("proxy")?.len(), 1);
        assert_eq!(
            origin.received_requests().await.ok_or("origin")?.len(),
            usize::from(!bypass.is_empty())
        );
        assert!(
            destination
                .received_requests()
                .await
                .ok_or("destination")?
                .is_empty()
        );
    }
    Ok(())
}

#[tokio::test]
async fn bedrock_rejects_partial_credential_at_error_body_cap()
-> Result<(), Box<dyn std::error::Error>> {
    use ovo_ai::http::client::MAX_ERROR_BODY_BYTES;
    let server = MockServer::start().await;
    let (model, context) = model_and_context(server.uri());
    let marker = format!("private-{}", server.address().port());
    let body = format!("{}{marker}", "x".repeat(MAX_ERROR_BODY_BYTES - 8));
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(403).set_body_string(body))
        .mount(&server)
        .await;
    let result = signed_api(&marker, "secret-marker")
        .stream_with(
            &model,
            normalize_context(&context),
            BedrockOptions::default(),
        )
        .result()
        .await;
    assert_eq!(result.stop_reason, StopReason::Error);
    assert!(!format!("{result:?}").contains("private-"));
    assert!(
        result
            .error_message
            .as_deref()
            .is_some_and(|e| e.contains("exceeded"))
    );
    Ok(())
}

async fn mock_attempts(
    server: &MockServer,
    case: &Value,
    before: i64,
) -> Result<(), Box<dyn std::error::Error>> {
    use aws_smithy_types::date_time::{DateTime, Format};
    let status: u16 = serde_json::from_value(case["status"].clone())?;
    let mut error = json!({"__type":case["code"],"message":"probe"});
    if let Some(seconds) = case["serverTimeSeconds"].as_i64() {
        let shift = case["offsetMinutes"].as_i64().unwrap_or(0);
        let stamp = DateTime::from_secs(before + seconds + shift * 60).fmt(Format::DateTime)?;
        error["ServerTime"] = json!(if shift == 0 {
            stamp
        } else {
            stamp.replace(
                'Z',
                &format!("{:+03}:{:02}", shift / 60, shift.unsigned_abs() % 60),
            )
        });
    }
    let mut response = ResponseTemplate::new(status).set_body_json(error);
    if let Some(hint) = case["retryAfter"].as_str() {
        response = response.insert_header("retry-after", hint);
    }
    if let Some(hint) = case["amzRetryAfter"].as_str() {
        response = response.insert_header("x-amz-retry-after", hint);
    }

    if case["serverTimeSeconds"].is_number() {
        response = response.insert_header(
            "date",
            DateTime::from_secs(before).fmt(Format::HttpDate)?.as_str(),
        );
        if case["cached"] == true {
            response = response.insert_header("age", "0");
        }
        Mock::given(method("POST"))
            .respond_with(response)
            .up_to_n_times(1)
            .mount(server)
            .await;
        let vectors = vector("vectors/ai/bedrock-stream.json");
        let simple = vectors["cases"]
            .as_array()
            .ok_or("cases")?
            .iter()
            .find(|c| c["name"] == "simple")
            .ok_or("simple")?;
        let mut frames = Vec::new();
        for chunk in simple["chunks"].as_array().ok_or("chunks")? {
            use base64::Engine as _;
            frames.extend(
                base64::engine::general_purpose::STANDARD.decode(chunk.as_str().ok_or("chunk")?)?,
            );
        }
        response = ResponseTemplate::new(200)
            .set_body_bytes(frames)
            .insert_header("content-type", "application/vnd.amazon.eventstream");
    } else if let Some(seconds) = case["skewSeconds"].as_i64() {
        let date = DateTime::from_secs(before + seconds).fmt(Format::HttpDate)?;
        response = response.insert_header("date", date.as_str());
        Mock::given(method("POST"))
            .respond_with(response.clone())
            .up_to_n_times(1)
            .mount(server)
            .await;
        response = response.insert_header("age", "0");
    }
    Mock::given(method("POST"))
        .respond_with(response)
        .mount(server)
        .await;

    Ok(())
}

pub(super) fn assert_offset(
    request: &Request,
    before: i64,
    offset: i64,
) -> Result<(), Box<dyn std::error::Error>> {
    use aws_smithy_types::date_time::{DateTime, Format};
    let after = DateTime::from(std::time::SystemTime::now()).secs();
    let compact = |secs| {
        DateTime::from_secs(secs)
            .fmt(Format::DateTime)
            .map(|s| s.replace(['-', ':'], ""))
    };
    let signed = header(request, "x-amz-date");
    assert!(
        (compact(before + offset)?..=compact(after + offset)?).contains(&signed.to_owned()),
        "unexpected signing time for {offset}s offset"
    );

    Ok(())
}

#[derive(Debug)]
struct GatedProfile {
    skip: AtomicBool,
    gate: tokio::sync::Barrier,
}

impl Env for GatedProfile {
    fn get(&self, name: &str) -> Option<String> {
        match name {
            "AWS_PROFILE" => Some("west".into()),
            "AWS_BEDROCK_SKIP_AUTH" if self.skip.load(Ordering::SeqCst) => Some("1".into()),
            "AWS_ACCESS_KEY_ID" => Some("ambient-id".into()),
            "AWS_SECRET_ACCESS_KEY" => Some("ambient-secret".into()),
            "AWS_SESSION_TOKEN" => Some("ambient-session".into()),
            _ => None,
        }
    }
}

impl AwsCredentialChain for GatedProfile {
    fn profile_region<'a>(&'a self, profile: &'a str) -> BoxFuture<'a, Option<String>> {
        Box::pin(async move {
            assert_eq!(profile, "west", "unexpected profile");
            self.gate.wait().await;
            self.gate.wait().await;
            Some("eu-west-1".into())
        })
    }

    fn credentials<'a>(
        &'a self,
        _: Option<&'a str>,
        _: &'a str,
    ) -> BoxFuture<'a, Result<aws_credential_types::Credentials, AwsCredentialError>> {
        Box::pin(async { Err(AwsCredentialError) })
    }
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_skip_auth_snapshot() -> Result<(), Box<dyn std::error::Error>> {
    for skip in [true, false] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;
        let (model, context) = model_and_context(server.uri());
        let profile = Arc::new(GatedProfile {
            skip: AtomicBool::new(skip),
            gate: tokio::sync::Barrier::new(2),
        });
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::default()),
            Arc::<GatedProfile>::clone(&profile),
        )
        .with_credential_chain(Arc::<GatedProfile>::clone(&profile));
        let mut options = BedrockOptions::default();
        options.bearer_token = skip.then(|| "explicit-marker".into());
        let stream = api.stream_with(&model, normalize_context(&context), options);
        tokio::time::timeout(Duration::from_secs(15), async {
            profile.gate.wait().await;
            profile.skip.store(!skip, Ordering::SeqCst);
            profile.gate.wait().await;
        })
        .await?;
        let result = stream.result().await;
        assert_eq!(result.stop_reason, StopReason::Error);
        let requests = server.received_requests().await.ok_or("capture")?;
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        let auth = header(request, "authorization");
        let expected = if skip {
            "dummy-access-key"
        } else {
            "ambient-id"
        };
        assert!(
            auth.contains(&format!("Credential={expected}/")),
            "signing identity changed during region lookup"
        );
        assert!(auth.contains("/eu-west-1/bedrock/aws4_request"));
        assert_eq!(request.headers.contains_key("x-amz-security-token"), !skip);
        if skip {
            assert!(
                request
                    .headers
                    .values()
                    .all(|value| !value.as_bytes().windows(8).any(|part| part == b"ambient-")),
                "ambient material reached the gateway"
            );
        }
    }
    Ok(())
}

/// parity: AI-API-BEDROCK
#[tokio::test]
async fn bedrock_custom_bearer_ignores_ambient_profile() -> Result<(), Box<dyn std::error::Error>> {
    use base64::Engine as _;

    let vectors = vector("vectors/ai/bedrock-stream.json");
    let simple = vectors["cases"]
        .as_array()
        .ok_or("cases")?
        .iter()
        .find(|c| c["name"] == "simple")
        .ok_or("simple")?;
    let mut frames = Vec::new();
    for chunk in simple["chunks"].as_array().ok_or("chunks")? {
        frames.extend(
            base64::engine::general_purpose::STANDARD.decode(chunk.as_str().ok_or("chunk")?)?,
        );
    }

    for ambient in [vec![("AWS_PROFILE".into(), "west".into())], vec![]] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(frames.clone())
                    .insert_header("content-type", "application/vnd.amazon.eventstream"),
            )
            .mount(&server)
            .await;
        let (model, context) = model_and_context(server.uri());
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::default()),
            Arc::new(MapEnv::new(ambient)),
        );
        let mut options = BedrockOptions::default();
        options.bearer_token = Some("synthetic-bearer".into());
        let result = api
            .stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        assert_eq!(
            result.stop_reason,
            StopReason::Stop,
            "custom bearer failed: {:?}",
            result.error_message
        );
        let requests = server.received_requests().await.ok_or("capture")?;
        assert_eq!(requests.len(), 1);
        assert_eq!(
            header(&requests[0], "authorization"),
            "Bearer synthetic-bearer"
        );
    }

    let server = MockServer::start().await;
    let (model, context) = model_and_context(server.uri());
    let api = BedrockConverseStreamApi::new(
        Arc::new(HttpClient::default()),
        Arc::new(MapEnv::new([
            ("AWS_PROFILE".into(), "west".into()),
            ("AWS_ACCESS_KEY_ID".into(), "access-marker".into()),
            ("AWS_SECRET_ACCESS_KEY".into(), "secret-marker".into()),
        ])),
    );
    let result = api
        .stream_with(
            &model,
            normalize_context(&context),
            BedrockOptions::default(),
        )
        .result()
        .await;
    assert_eq!(result.stop_reason, StopReason::Error);
    assert_eq!(
        result.error_message.as_deref(),
        Some("Invalid Bedrock endpoint or region")
    );
    assert!(
        server
            .received_requests()
            .await
            .ok_or("capture")?
            .is_empty()
    );
    Ok(())
}
