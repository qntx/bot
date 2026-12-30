//! A separate test process owns the global logger. Exclude only the loopback
//! server: its own WebSocket implementation sees the same markers.
#![allow(
    unused_crate_dependencies,
    reason = "isolated logger test uses a subset of ovo-ai dependencies"
)]

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::time::Duration;

    use base64::Engine as _;
    use futures::{SinkExt, StreamExt};
    use ovo_ai::api::openai_codex_responses::{
        OpenAiCodexResponsesApi, OpenAiCodexResponsesOptions,
    };
    use ovo_ai::http::client::{HttpClient, HttpClientConfig};
    use ovo_ai::transcript::normalize_context;
    use ovo_ai::types::model::Model;
    use ovo_testkit::support::vector;
    use serde_json::json;
    use tokio_tungstenite::tungstenite::{Message, protocol::CloseFrame};

    tokio::task_local! {
        static SERVER: ();
    }

    thread_local! {
        static RECORDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    struct Recorder;

    impl log::Log for Recorder {
        fn enabled(&self, _: &log::Metadata<'_>) -> bool {
            true
        }

        fn log(&self, record: &log::Record<'_>) {
            if SERVER.try_with(|()| ()).is_err() {
                RECORDS.with_borrow_mut(|records| records.push(record.args().to_string()));
            }
        }

        fn flush(&self) {}
    }

    type TestError = Box<dyn std::error::Error + Send + Sync>;

    async fn exchange(
        prompt: &str,
        response: &str,
        header: &str,
    ) -> Result<(bool, Option<String>), TestError> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let vectors = vector("vectors/ai/codex-websocket.json");
        let model = vectors.pointer("/cases/0/model").ok_or("missing model")?;
        let mut model: Model = serde_json::from_value(model.clone())?;
        model.base_url = format!("http://{}", listener.local_addr()?);
        let context = serde_json::from_value(
            json!({"messages":[{"role":"user","content":prompt,"timestamp":0}]}),
        )?;
        let mut options = OpenAiCodexResponsesOptions::default();
        let payload = ovo_ai::json::to_vec(
            &json!({"https://api.openai.com/auth":{"chatgpt_account_id":"test-account"}}),
        )?;
        let claim = base64::engine::general_purpose::STANDARD.encode(payload);
        options.base.api_key = Some(format!("header.{claim}.signature").into());
        options.base.headers = json!({"x-private":header}).as_object().cloned();
        let reply = json!({"type":"response.created","response":{"id":response}}).to_string();
        let server = SERVER.scope((), async {
            let (socket, _) = listener.accept().await?;
            let mut ws = tokio_tungstenite::accept_async(socket).await?;
            let request = ws.next().await.ok_or("missing request")??.into_text()?;
            ws.send(Message::text(reply)).await?;
            ws.close(Some(CloseFrame {
                code: 1011.into(),
                reason: header.to_owned().into(),
            }))
            .await?;
            Ok::<_, TestError>(request.contains(prompt))
        });
        let api =
            OpenAiCodexResponsesApi::new(Arc::new(HttpClient::new(HttpClientConfig::default())));
        let stream = api.stream_with(&model, normalize_context(&context), options);
        let (received, message) = tokio::join!(server, stream.result());
        Ok((received?, message.error_message))
    }

    /// parity: AI-API-CODEX
    #[tokio::test]
    async fn codex_websocket_never_logs_wire_content() {
        log::set_logger(&Recorder).expect("logger in use");
        log::set_max_level(log::LevelFilter::Trace);
        log::trace!("recorder active");
        let [prompt, response, header] = std::array::from_fn(|_| uuid::Uuid::now_v7().to_string());
        let (received, error) = tokio::time::timeout(
            Duration::from_secs(5),
            exchange(&prompt, &response, &header),
        )
        .await
        .expect("loopback timeout")
        .expect("loopback failed");
        assert!(received, "request marker reached the server");
        assert_eq!(
            error.as_deref(),
            Some("WebSocket closed 1011 <redacted>"),
            "post-start close"
        );
        let records = RECORDS.take();
        assert!(
            records.iter().any(|line| line == "recorder active"),
            "trace capture enabled"
        );
        for (source, marker) in [
            ("close reason", header),
            ("request", prompt),
            ("response", response),
        ] {
            assert!(
                !records.iter().any(|line| line.contains(&marker)),
                "{source} appeared in a log record"
            );
        }
    }
}
