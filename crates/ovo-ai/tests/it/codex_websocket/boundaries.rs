//! Turn boundaries that depend on real buffering, byte counts and timers.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::content::{AssistantContentBlock, StopReason};
use serde_json::json;

use super::{ConnectionScript, FrameScript, scripted_stream};

const ADDED: &str = r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"message","content":[]}}"#;
const DONE: &str = r#"{"type":"response.completed","response":{"status":"completed","output":[]}}"#;

fn text(data: &str) -> FrameScript {
    FrameScript::Text {
        data: data.to_owned(),
    }
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_cancel_stops_coalesced_events() {
    // Cancel at each position in a prefix of ignored events. The next event
    // is already readable, so a select around the entire turn cannot help.
    for prefix in 1..=4 {
        let mut frames = vec![text(r#"{"type":""}"#); prefix];
        frames.extend([
            text(ADDED),
            text(r#"{"type":"response.output_text.delta","output_index":0,"delta":"late"}"#),
            text(DONE),
        ]);
        let script = ConnectionScript {
            frames,
            frame_delay_ms: Some(0),
            ..ConnectionScript::default()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let (server, mut stream, _) = scripted_stream(script, |options| {
            let calls = Arc::clone(&calls);
            let signal = options
                .signal
                .clone()
                .unwrap_or_else(|| panic!("missing signal"));
            options.on_provider_stream_event = Some(Arc::new(move |_, _| {
                if calls.fetch_add(1, Ordering::Relaxed) + 1 == prefix {
                    signal.cancel();
                }
                Box::pin(std::future::ready(()))
            }));
        })
        .await;
        assert!(
            matches!(
                stream.next().await,
                Some(AssistantMessageEvent::Error { .. })
            ),
            "only the abort is observable"
        );
        assert!(stream.next().await.is_none(), "single terminal");
        let message = stream.result().await;
        assert_eq!(
            message.stop_reason,
            StopReason::Aborted,
            "hook cancellation"
        );
        assert_eq!(calls.load(Ordering::Relaxed), prefix, "no later hooks");
        let wire = server.recording();
        assert_eq!(wire.upgrades.len(), 1, "no fresh socket");
        assert!(wire.posts.is_empty(), "no SSE fallback");
    }
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_websocket_limits_cumulative_bytes() {
    const LIMIT: usize = 16 * 1024 * 1024;
    const COUNT: usize = 16;
    const DELTA: &str = r#"{"type":"response.output_text.delta","output_index":0,"delta":""}"#;
    // Move the boundary from exactly after the terminal, through the terminal,
    // to one byte inside the final delta. Alternate text and binary messages.
    for extra in [0, 1, DONE.len() + 1] {
        let mut frames = vec![text(ADDED)];
        let total = LIMIT - ADDED.len() - COUNT * DELTA.len() - DONE.len() + extra;
        let mut accepted = 0;
        for i in 0..COUNT {
            let n = total / COUNT + usize::from(i < total % COUNT);
            let data = DELTA.replace("\"\"", &format!("\"{}\"", "x".repeat(n)));
            if i < COUNT - 1 || extra <= DONE.len() {
                accepted += n;
            }
            frames.push(if i % 2 == 0 {
                FrameScript::Text { data }
            } else {
                FrameScript::Binary {
                    data: data.into_bytes(),
                }
            });
        }
        frames.push(text(DONE));
        let calls = Arc::new(AtomicUsize::new(0));
        let script = ConnectionScript {
            frames,
            ..ConnectionScript::default()
        };
        let (server, stream, _) = scripted_stream(script, |options| {
            let calls = Arc::clone(&calls);
            options.on_provider_stream_event = Some(Arc::new(move |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                Box::pin(std::future::ready(()))
            }));
        })
        .await;
        let message = stream.result().await;
        let Some(AssistantContentBlock::Text(output)) = message.content.first() else {
            panic!("missing accepted prefix")
        };
        assert_eq!(
            output.text.len(),
            accepted,
            "accepted bytes with {extra} extra"
        );
        let rejected = usize::from(extra > 0) + usize::from(extra > DONE.len());
        assert_eq!(
            calls.load(Ordering::Relaxed),
            COUNT + 2 - rejected,
            "only accepted records reach the hook"
        );
        if extra == 0 {
            assert_eq!(
                message.stop_reason,
                StopReason::Stop,
                "terminal exactly fits"
            );
        } else {
            assert_eq!(
                message.stop_reason,
                StopReason::Error,
                "over-budget message"
            );
            assert_eq!(
                message.error_message.as_deref(),
                Some("Codex response exceeded the 16777216 byte limit"),
                "SSE limit diagnostic"
            );
        }
        assert!(
            server.recording().posts.is_empty(),
            "no replay after a partial"
        );
    }
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_websocket_retry_shares_inbound_budget() {
    // The server repeats the same binary response on the fresh socket. Only
    // counting decoded text would miss the overflow by dropping both BOMs.
    let mut data = b"\xef\xbb\xbf".to_vec();
    data.extend_from_slice(br#"{"type":"error","code":"websocket_connection_limit_reached"}"#);
    data.resize(8 * 1024 * 1024 + 1, b' ');
    let script = ConnectionScript {
        frames: vec![FrameScript::Binary { data }],
        ..ConnectionScript::default()
    };
    let (server, stream, _) = scripted_stream(script, |_| {}).await;
    let message = stream.result().await;
    assert_eq!(
        message.error_message.as_deref(),
        Some("Codex response exceeded the 16777216 byte limit"),
        "pre-start budget error"
    );
    let wire = server.recording();
    assert_eq!(wire.upgrades.len(), 2, "one connection-limit retry");
    assert!(wire.posts.is_empty(), "no fallback on overflow");
}

async fn check_timer(connect: bool) {
    let max = i32::MAX.unsigned_abs();
    for ms in [u64::from(max) + 1, u64::from(max), 0] {
        let overflow = ms > u64::from(max);
        let script = ConnectionScript {
            never_open: connect && overflow,
            open_delay_ms: Some(15),
            frame_delay_ms: Some(15),
            frames: if overflow {
                Vec::new()
            } else {
                vec![text(DONE)]
            },
            ..ConnectionScript::default()
        };
        let (server, stream, _) = scripted_stream(script, |options| {
            if connect {
                options.websocket_connect_timeout_ms = Some(ms);
            } else {
                options.timeout_ms = Some(ms);
            }
        })
        .await;
        let outcome = tokio::time::timeout(Duration::from_secs(2), stream.result())
            .await
            .unwrap_or_else(|_| panic!("timer {ms} never fired"));
        assert_eq!(outcome.stop_reason, StopReason::Stop, "timer {ms}");
        assert_eq!(
            server.recording().posts.len(),
            usize::from(overflow),
            "SSE only on overflow"
        );
        if overflow {
            let phase = if connect { "connect" } else { "idle" };
            assert_eq!(
                json!(outcome)["diagnostics"][0]["error"]["message"],
                format!("WebSocket {phase} timeout after {ms}ms"),
                "original delay in diagnostic"
            );
        }
    }
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_websocket_connect_timer_range() {
    check_timer(true).await;
}

/// parity: AI-API-CODEX
#[tokio::test]
async fn codex_websocket_idle_timer_range() {
    check_timer(false).await;
}
