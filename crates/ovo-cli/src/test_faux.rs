//! Design §4.6 — the compile-time-only scripted faux provider and frozen
//! clock. This module exists solely behind the `test-faux` cargo feature;
//! release builds never contain it, so no environment variable can select a
//! fake provider in a shipped binary.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ovo_session::Sources;
use ovo_testkit::faux::{FauxOptions, FauxResponseStep, faux_provider};

/// Frozen clock and deterministic ids (`OVO_TEST_CLOCK_MS`): `now_ms` is the
/// frozen instant, `random_uuid` is `${hex8(n)}-0000-4000-8000-${hex12(n)}`
/// from n = 1, and `uuid_v7` reproduces pi-ai's `uuidv7()` when
/// `getRandomValues` fills zeros — frozen timestamp, sequence 0 on the first
/// call, +1 per call.
pub(crate) struct FrozenSources {
    now_ms: i64,
    counter: AtomicU64,
    sequence: AtomicU64,
}

impl FrozenSources {
    /// Freeze at `now_ms`.
    #[must_use]
    pub(crate) fn new(now_ms: i64) -> Self {
        Self {
            now_ms,
            counter: AtomicU64::new(1),
            sequence: AtomicU64::new(0),
        }
    }
}

impl Sources for FrozenSources {
    fn now_ms(&self) -> i64 {
        self.now_ms
    }

    fn random_uuid(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        uuid_v7_zero(self.now_ms, sequence)
    }
}

/// `packages/ai/src/utils/uuid.ts uuidv7` with zero-filled randomness:
/// bytes start zeroed, the initial sequence is 0, and each call increments.
fn uuid_v7_zero(timestamp_ms: i64, sequence: u64) -> String {
    let mut bytes = [0u8; 16];
    let timestamp = u64::try_from(timestamp_ms).unwrap_or(0) & 0xffff_ffff_ffff;
    for index in 0..6 {
        bytes[5 - index] = (timestamp >> (index * 8)) as u8;
    }
    bytes[6] = 0x70 | ((sequence >> 37) & 0x0f) as u8;
    bytes[7] = (sequence >> 29) as u8;
    bytes[8] = 0x80 | ((sequence >> 23) & 0x3f) as u8;
    bytes[9] = (sequence >> 15) as u8;
    bytes[10] = (sequence >> 7) as u8;
    bytes[11] = ((sequence & 0x7f) << 1) as u8;
    let hex: Vec<String> = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        hex[0..4].concat(),
        hex[4..6].concat(),
        hex[6..8].concat(),
        hex[8..10].concat(),
        hex[10..].concat()
    )
}

/// Read and parse `OVO_TEST_FAUX_SCRIPT`; `None` when unset.
///
/// # Errors
/// Malformed JSON or shape is a plain error message: this is a test-only
/// path, the harness controls the input.
pub(crate) fn script_from_env()
-> Result<Option<(Vec<serde_json::Value>, Vec<serde_json::Value>)>, String> {
    let Ok(path) = std::env::var("OVO_TEST_FAUX_SCRIPT") else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let models = json["models"].as_array().cloned().unwrap_or_default();
    let responses = json["responses"].as_array().cloned().unwrap_or_default();
    Ok(Some((models, responses)))
}

/// Register the scripted faux provider into `models`. Each scripted response
/// becomes a factory step that appends one `{context, options}` line to
/// `OVO_TEST_FAUX_LOG` (keys omitted when absent, like JS `undefined`) before
/// returning the message.
pub(crate) fn register(
    models: &ovo_ai::models::Models,
    script_models: &[serde_json::Value],
    responses: &[serde_json::Value],
    frozen_now_ms: Option<i64>,
) -> Result<(), String> {
    let definitions = script_models
        .iter()
        .map(|model| ovo_testkit::faux::FauxModelDefinition {
            id: model["id"].as_str().unwrap_or("faux-1").to_owned(),
            name: None,
            reasoning: model["reasoning"].as_bool().unwrap_or(false),
            context_window: 200_000,
            max_tokens: 8_192,
        })
        .collect();
    let log_path = std::env::var("OVO_TEST_FAUX_LOG").ok();
    let log = Arc::new(Mutex::new(()));
    let steps: Vec<FauxResponseStep> = responses
        .iter()
        .map(|response| {
            let message: ovo_ai::types::message::AssistantMessage =
                match serde_json::from_value(response.clone()) {
                    Ok(message) => message,
                    Err(error) => panic!("invalid scripted assistant message: {error}"),
                };
            let log_path = log_path.clone();
            let log = Arc::clone(&log);
            FauxResponseStep::Factory(Box::new(
                move |context: &ovo_ai::transcript::TranscriptContext,
                      options: &ovo_ai::options::SimpleStreamOptions,
                      _state: &ovo_testkit::faux::FauxState,
                      _model: &ovo_ai::types::model::Model| {
                    if let Some(path) = &log_path {
                        let mut record = serde_json::Map::new();
                        record.insert(
                            "context".to_owned(),
                            serde_json::json!({"messages": context.messages()}),
                        );
                        let mut opts = serde_json::Map::new();
                        if let Some(reasoning) = options.reasoning {
                            opts.insert(
                                "reasoning".to_owned(),
                                serde_json::to_value(reasoning).unwrap_or(serde_json::Value::Null),
                            );
                        }
                        if let Some(session_id) = options.base.session_id.as_ref() {
                            opts.insert(
                                "sessionId".to_owned(),
                                serde_json::Value::String(session_id.clone()),
                            );
                        }
                        record.insert("options".to_owned(), serde_json::Value::Object(opts));
                        let line = ovo_ai::json::to_string(&serde_json::Value::Object(record))
                            .unwrap_or_default();
                        let _guard = log.lock();
                        if let Ok(mut file) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(path)
                        {
                            let _ignored = writeln!(file, "{line}");
                        }
                    }
                    let message = message.clone();
                    Box::pin(async move { Ok(message) })
                },
            ))
        })
        .collect();
    let provider = faux_provider(FauxOptions {
        api: Some("faux-cli".to_owned()),
        provider: Some("faux".to_owned()),
        models: definitions,
        token_size: Some(ovo_testkit::faux::FauxTokenSize {
            min: Some(4),
            max: Some(4),
        }),
        frozen_now_ms,
        ..FauxOptions::default()
    })
    .map_err(|e| e.to_string())?;
    provider.set_responses(steps);
    models.set_provider(Arc::clone(&provider.provider));
    Ok(())
}
