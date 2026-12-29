//! The clock and timezone belong to a dedicated replay process, not the test runner.

use std::sync::{Arc, OnceLock};

use ovo_testkit::support::vector;
use serde::Deserialize;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::{HeaderMap, HeaderRecord, HttpClient};
use crate::api::anthropic_messages::{AnthropicMessagesApi, AnthropicOptions};
use crate::transcript::normalize_context;
use crate::types::context::Context;
use crate::types::model::Model;

pub(super) static NOW_MS: OnceLock<f64> = OnceLock::new();

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Replay {
    model: Model,
    context: Context,
    retry_dates: Dates,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Dates {
    zone: String,
    now_ms: f64,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Case {
    retry_after: String,
    utc: String,
    request_count: usize,
    error: String,
}

/// parity: AI-API-ANTHROPIC
#[test]
fn stream_replays_upstream_events_retry_dates() -> Result<(), Box<dyn std::error::Error>> {
    let replay: Replay = serde_json::from_value(vector("vectors/ai/anthropic-stream.json"))?;
    if std::env::var_os("OVO_REPLAY_RETRY_DATES").is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "http::client::retry_dates::stream_replays_upstream_events_retry_dates",
                "--nocapture",
            ])
            .env("OVO_REPLAY_RETRY_DATES", "1")
            .env("TZ", replay.retry_dates.zone)
            .status()?;
        if !status.success() {
            return Err(format!("date replay failed: {status}").into());
        }
        return Ok(());
    }
    run_replay(replay)
}

#[tokio::main(flavor = "current_thread")]
async fn run_replay(mut replay: Replay) -> Result<(), Box<dyn std::error::Error>> {
    let dates = replay.retry_dates;
    NOW_MS.set(dates.now_ms).map_err(|_| "clock already set")?;
    let api = AnthropicMessagesApi::new(Arc::new(HttpClient::default()));
    if dates.cases.is_empty() {
        return Err("missing date cases".into());
    }
    for case in dates.cases {
        let date = case.retry_after.as_str();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", date)
                    .set_body_string("busy"),
            )
            .mount(&server)
            .await;
        replay.model.base_url = server.uri();
        let mut options = AnthropicOptions::default();
        options.base.api_key = Some("synthetic-base".into());
        options.base.max_retries = Some(1);
        let stream = api.stream_with(&replay.model, normalize_context(&replay.context), options);
        let result =
            tokio::time::timeout(std::time::Duration::from_secs(5), stream.result()).await?;
        let count = server
            .received_requests()
            .await
            .ok_or("missing requests")?
            .len();
        let error = result.error_message.ok_or("missing error")?;
        if count != case.request_count || error != case.error {
            return Err(format!("{date}: got {count} requests and {error}").into());
        }

        // A past date and an unparsed date both retry, but only the latter uses backoff.
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", date.parse()?);
        let hints = HeaderRecord::fetch_retry_hints(&headers).await;
        if hints.get("retry-after") != Some(&case.utc) {
            return Err(format!("{date}: expected {}", case.utc).into());
        }
    }
    Ok(())
}
