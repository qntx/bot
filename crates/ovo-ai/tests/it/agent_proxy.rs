//! `AGENT-PROXY` — proxy transport request and failure behavior.

use std::sync::Arc;

use ovo_ai::agent_proxy::{ProxyStreamOptions, stream_proxy};
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::transcript::normalize_context;
use ovo_ai::types::context::Context;
use ovo_ai::types::model::Model;
use serde_json::json;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn model() -> Model {
    serde_json::from_value(json!({
        "id":"faux-1","name":"Faux","api":"faux","provider":"faux","baseUrl":"https://provider.invalid",
        "input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},
        "reasoning":false,"contextWindow":128000,"maxTokens":16384
    }))
    .expect("model")
}

fn context() -> Context {
    serde_json::from_value(json!({
        "messages":[{"role":"user","content":"hi","timestamp":1}]
    }))
    .expect("context")
}

fn proxy_options(server: &MockServer) -> ProxyStreamOptions {
    ProxyStreamOptions {
        proxy_url: server.uri().parse().expect("proxy url"),
        auth_token: secrecy::SecretString::from(String::from("proxy-token")),
        options: SimpleStreamOptions::default(),
    }
}

async fn finish(
    stream: ovo_ai::stream::AssistantStream,
) -> ovo_ai::types::message::AssistantMessage {
    stream.result().await
}

/// parity: AGENT-PROXY
#[tokio::test]
async fn proxy_stream_matches_pi() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/stream"))
        .and(header("authorization", "Bearer proxy-token"))
        .and(header("content-type", "application/json"))
        .respond_with(ResponseTemplate::new(401).set_body_string(r#"{"error":"denied"}"#))
        .mount(&server)
        .await;

    let stream = stream_proxy(
        Arc::new(HttpClient::new(HttpClientConfig::default())),
        model(),
        normalize_context(&context()),
        proxy_options(&server),
    )
    .expect("proxy stream spawns");
    let message = finish(stream).await;

    assert_eq!(
        message.stop_reason,
        ovo_ai::types::content::StopReason::Error
    );
    assert_eq!(
        message.error_message.as_deref(),
        Some("Proxy error: denied")
    );
    let requests = server.received_requests().await.expect("requests");
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].body,
        br#"{"model":{"id":"faux-1","name":"Faux","api":"faux","provider":"faux","baseUrl":"https://provider.invalid","input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},"reasoning":false,"contextWindow":128000,"maxTokens":16384},"context":{"messages":[{"role":"user","content":"hi","timestamp":1}]},"options":{}}"#
    );
}
