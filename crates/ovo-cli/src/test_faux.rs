// Ported from earendil-works/pi packages/ai/src/utils/uuid.ts (MIT).
//! Design §4.6 — the compile-time-only scripted faux provider and frozen
//! clock. This module exists solely behind the `test-faux` cargo feature;
//! release builds never contain it, so no environment variable can select a
//! fake provider in a shipped binary.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::model::Model;
use ovo_session::Sources;
use ovo_testkit::faux::{
    FauxOptions, FauxProvider, FauxResponseFactoryFuture, FauxResponseStep, FauxState,
    faux_provider,
};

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
    pub(crate) const fn new(now_ms: i64) -> Self {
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

#[expect(
    clippy::cast_possible_truncation,
    reason = "the uuid bit math masks every shifted value into its byte before the cast"
)]
/// `packages/ai/src/utils/uuid.ts uuidv7` with zero-filled randomness:
/// bytes start zeroed, the initial sequence is 0, and each call increments.
fn uuid_v7_zero(timestamp_ms: i64, sequence: u64) -> String {
    let mut bytes = [0u8; 16];
    let timestamp = u64::try_from(timestamp_ms).unwrap_or(0) & 0xffff_ffff_ffff;
    for index in 0..6usize {
        if let Some(slot) = bytes.get_mut(5 - index) {
            *slot = (timestamp >> (index * 8)) as u8;
        }
    }
    bytes[6] = 0x70 | ((sequence >> 37) & 0x0f) as u8;
    bytes[7] = (sequence >> 29) as u8;
    bytes[8] = 0x80 | ((sequence >> 23) & 0x3f) as u8;
    bytes[9] = (sequence >> 15) as u8;
    bytes[10] = (sequence >> 7) as u8;
    bytes[11] = ((sequence & 0x7f) << 1) as u8;
    let mut out = String::new();
    for (index, byte) in bytes.iter().enumerate() {
        use std::fmt::Write as _;
        let _never = write!(out, "{byte:02x}");
        if matches!(index, 3 | 5 | 7 | 9) {
            out.push('-');
        }
    }
    out
}

/// Parsed `OVO_TEST_FAUX_SCRIPT`: model definitions and scripted responses.
type FauxScript = (Vec<serde_json::Value>, Vec<serde_json::Value>);

/// Read and parse `OVO_TEST_FAUX_SCRIPT`; `None` when unset.
///
/// # Errors
/// Malformed JSON or shape is a plain error message: this is a test-only
/// path, the harness controls the input.
pub(crate) fn script_from_env() -> Result<Option<FauxScript>, String> {
    let Ok(path) = std::env::var("OVO_TEST_FAUX_SCRIPT") else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let models = json
        .get("models")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let responses = json
        .get("responses")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(Some((models, responses)))
}

type SharedLog = Arc<Mutex<()>>;

/// Append one `{context, options}` line to the request log, keys omitted
/// when absent like JS `undefined`.
fn append_request_log(
    path: &str,
    context: &TranscriptContext,
    options: &ovo_ai::options::SimpleStreamOptions,
    log: &SharedLog,
) {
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
    // `PI_FAUX_LOG_API_KEY`: the config scenarios record the resolved key.
    if std::env::var("OVO_TEST_FAUX_LOG_API_KEY").is_ok()
        && let Some(api_key) = options.base.api_key.as_ref()
    {
        opts.insert(
            "apiKey".to_owned(),
            serde_json::Value::String(secrecy::ExposeSecret::expose_secret(api_key).to_owned()),
        );
    }
    record.insert("options".to_owned(), serde_json::Value::Object(opts));
    let Ok(line) = ovo_ai::json::to_string(&serde_json::Value::Object(record)) else {
        return;
    };
    let _guard = log.lock();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        drop(writeln!(file, "{line}"));
    }
}

fn logging_step(
    response: &serde_json::Value,
    log_path: Option<&str>,
    log: &SharedLog,
) -> Result<FauxResponseStep, String> {
    let message: AssistantMessage = serde_json::from_value(response.clone())
        .map_err(|e| format!("invalid scripted assistant message: {e}"))?;
    let log_path = log_path.map(str::to_owned);
    let log = Arc::clone(log);
    Ok(FauxResponseStep::Factory(Box::new(
        move |context: &TranscriptContext,
              options: &ovo_ai::options::SimpleStreamOptions,
              _state: &FauxState,
              _model: &Model|
              -> FauxResponseFactoryFuture {
            if let Some(path) = &log_path {
                append_request_log(path, context, options, &log);
            }
            let message = message.clone();
            Box::pin(async move { Ok(message) })
        },
    )))
}

/// Register the scripted faux provider into `models`. Each scripted response
/// becomes a factory step that appends one `{context, options}` line to
/// `OVO_TEST_FAUX_LOG` before returning the message.
///
/// # Errors
/// The script shape is a plain error message (test-only path).
pub(crate) fn register(
    models: &ovo_ai::models::Models,
    script_models: &[serde_json::Value],
    responses: &[serde_json::Value],
    frozen_now_ms: Option<i64>,
) -> Result<(), String> {
    let definitions = script_models
        .iter()
        .map(|model| ovo_testkit::faux::FauxModelDefinition {
            id: model
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("faux-1")
                .to_owned(),
            name: None,
            reasoning: model
                .get("reasoning")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            context_window: model
                .get("contextWindow")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(128_000),
            max_tokens: model
                .get("maxTokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(16_384),
            input: model
                .get("input")
                .and_then(serde_json::Value::as_array)
                .map(|input| {
                    input
                        .iter()
                        .filter_map(|entry| match entry.as_str() {
                            Some("text") => Some(ovo_ai::types::model::ModelInputModality::Text),
                            Some("image") => Some(ovo_ai::types::model::ModelInputModality::Image),
                            _ => None,
                        })
                        .collect()
                }),
            rank: model.get("rank").and_then(serde_json::Value::as_f64),
            label: model
                .get("label")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
        })
        .collect();
    let log_path = std::env::var("OVO_TEST_FAUX_LOG").ok();
    let log: SharedLog = Arc::new(Mutex::new(()));
    let steps: Vec<FauxResponseStep> = responses
        .iter()
        .map(|response| logging_step(response, log_path.as_deref(), &log))
        .collect::<Result<_, _>>()?;
    let provider: FauxProvider = faux_provider(FauxOptions {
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

    // Upstream's faux extension registers through `registerProvider`, whose
    // composition has no base provider: the auth is `composeApiKeyAuth` with
    // no inherited auth and the extension's `apiKey` as the configured key
    // (`PI_FAUX_API_KEY ?? "faux-key"`, empty meaning keyless). A stored
    // credential therefore wins over the configured key, exactly like
    // upstream.
    let raw_key = match std::env::var("OVO_TEST_FAUX_API_KEY") {
        Ok(key) if key.is_empty() => None,
        Ok(key) => Some(key),
        Err(_) => Some(String::from("faux-key")),
    };
    let composition_env = Arc::new(ovo_harness::providers::CompositionEnv {
        runner: Arc::new(ovo_ai::auth::resolve::ProcessCommandRunner::default()),
        cache: Arc::new(ovo_ai::auth::config_value::CommandCache::default()),
    });
    let composed_auth = ovo_harness::providers::compose_api_key_auth(
        None,
        raw_key.as_deref(),
        Vec::new(),
        false,
        &composition_env,
    );
    let wrapped: Arc<dyn ovo_ai::provider::Provider> =
        Arc::new(ovo_harness::providers::AuthComposedProvider {
            base: Arc::clone(&provider.provider),
            auth: ovo_ai::provider::ProviderAuth {
                api_key: Some(composed_auth),
                oauth: None,
            },
        });
    let _ = &provider;
    models.set_provider(wrapped);
    Ok(())
}

#[derive(serde::Deserialize)]
struct TestExtensionsSpec {
    log: Option<std::path::PathBuf>,
    #[serde(default)]
    extensions: Vec<TestExtensionSpec>,
}

#[derive(serde::Deserialize)]
struct TestExtensionSpec {
    id: String,
    #[serde(default)]
    kind: TestExtensionKind,
    #[serde(default)]
    flags: Vec<TestFlagSpec>,
    #[serde(default)]
    tools: Vec<TestToolSpec>,
    #[serde(default)]
    ui_script: Option<TestUiScriptSpec>,
}

#[derive(Clone, serde::Deserialize)]
struct TestUiScriptSpec {
    #[serde(default)]
    startup_confirm: bool,
    #[serde(default)]
    concurrent_on_new: bool,
    #[serde(default)]
    flow_command: Option<String>,
}

#[derive(Clone, serde::Deserialize)]
struct TestToolSpec {
    name: String,
    #[serde(default)]
    description: String,
}

struct TestEchoTool {
    tool: ovo_ai::types::tool::Tool,
}

impl ovo_agent::AgentTool for TestEchoTool {
    fn tool(&self) -> &ovo_ai::types::tool::Tool {
        &self.tool
    }

    fn label(&self) -> &str {
        &self.tool.name
    }

    fn execute(&self, call: ovo_agent::ToolCallRequest) -> ovo_agent::ToolRun {
        let text = call.params.to_string();
        Box::pin(futures::stream::once(async move {
            ovo_agent::ToolRunEvent::Finished(Ok(ovo_agent::AgentToolResult::text(text)))
        }))
    }
}

#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum TestExtensionKind {
    #[default]
    Linked,
    Builtin,
    Replaceable,
}

#[derive(Clone, serde::Deserialize)]
struct TestFlagSpec {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    default: Option<serde_json::Value>,
    description: Option<String>,
}

struct TestFlagExtension {
    id: String,
    kind: ovo_ext::ExtensionKind,
    flags: Vec<TestFlagSpec>,
    tools: Vec<TestToolSpec>,
    ui_script: Option<TestUiScriptSpec>,
    log: Option<std::path::PathBuf>,
}

impl ovo_ext::Extension for TestFlagExtension {
    fn id(&self) -> &str {
        &self.id
    }

    fn kind(&self) -> ovo_ext::ExtensionKind {
        self.kind
    }

    fn register<'a>(
        &'a self,
        r: &'a mut ovo_ext::Registrar,
    ) -> ovo_ai::provider::BoxFuture<'a, Result<(), ovo_ext::ExtensionError>> {
        Box::pin(async move { self.register_flags(r) })
    }
}

impl TestFlagExtension {
    fn register_flags(&self, r: &mut ovo_ext::Registrar) -> Result<(), ovo_ext::ExtensionError> {
        let mut names = Vec::with_capacity(self.flags.len());
        for spec in &self.flags {
            let kind = match spec.kind.as_str() {
                "boolean" => ovo_ext::FlagKind::Boolean(
                    spec.default.as_ref().and_then(serde_json::Value::as_bool),
                ),
                "string" => ovo_ext::FlagKind::String(
                    spec.default
                        .as_ref()
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned),
                ),
                _ => return Err(ovo_ext::ExtensionError::Failed),
            };
            names.push(spec.name.clone());
            r.register_flag(ovo_ext::Flag {
                name: spec.name.clone(),
                description: spec.description.clone(),
                kind,
            })?;
        }
        for spec in &self.tools {
            let mut parameters = serde_json::Map::new();
            parameters.insert("type".to_owned(), serde_json::json!("object"));
            parameters.insert("properties".to_owned(), serde_json::json!({}));
            r.register_tool(Arc::new(TestEchoTool {
                tool: ovo_ai::types::tool::Tool {
                    name: spec.name.clone(),
                    description: spec.description.clone(),
                    parameters,
                    constrained_sampling: None,
                },
            }))?;
        }
        if let Some(log) = self.log.clone() {
            let owner = self.id.clone();
            r.on(ovo_ext::Handler::SessionStart(Box::new(move |_, bus| {
                log_session_start(&log, &owner, &names, bus);
                Box::pin(std::future::ready(Ok(())))
            })));
        }
        if let Some(script) = &self.ui_script {
            self.register_ui_script(r, script)?;
        }
        Ok(())
    }

    fn register_ui_script(
        &self,
        r: &mut ovo_ext::Registrar,
        script: &TestUiScriptSpec,
    ) -> Result<(), ovo_ext::ExtensionError> {
        let Some(log) = self.log.clone() else {
            return Ok(());
        };
        if script.startup_confirm {
            register_trust_confirm(r, log.clone());
        }
        if script.concurrent_on_new {
            register_replace_dialogs(r, log.clone())?;
        }
        if let Some(cmd_name) = &script.flow_command {
            register_ui_flow_command(r, cmd_name.clone(), log)?;
        }
        Ok(())
    }
}

async fn run_trust_confirm(
    ui: Arc<dyn ovo_ext::TrustUi>,
    log: std::path::PathBuf,
) -> Result<ovo_ext::TrustDecision, ovo_ext::ExtensionError> {
    let answer = ui
        .confirm(ovo_ext::ConfirmRequest {
            title: "Trust workspace".to_owned(),
            message: "Allow project config?".to_owned(),
            timeout: None,
        })
        .await;
    append_json_log(
        &log,
        &serde_json::json!({ "event": "project_trust", "confirmed": answer }),
    );
    Ok(if answer == Some(true) {
        ovo_ext::TrustDecision::Yes { remember: false }
    } else {
        ovo_ext::TrustDecision::No { remember: false }
    })
}

fn register_trust_confirm(r: &mut ovo_ext::Registrar, log: std::path::PathBuf) {
    r.on(ovo_ext::Handler::ProjectTrust(Box::new(move |event| {
        Box::pin(run_trust_confirm(Arc::clone(&event.ui), log.clone()))
    })));
}

async fn run_replace_dialogs(
    ui: Arc<dyn ovo_ext::ExtensionUi>,
    log: std::path::PathBuf,
    round: usize,
) -> Result<(), ovo_ext::ExtensionError> {
    let u1 = Arc::clone(&ui);
    let u2 = Arc::clone(&ui);
    let (a1, a2) = futures::join!(
        u1.input(ovo_ext::InputRequest {
            title: format!("r{round}-first"),
            placeholder: None,
            timeout: None,
        }),
        u2.input(ovo_ext::InputRequest {
            title: format!("r{round}-second"),
            placeholder: None,
            timeout: None,
        }),
    );
    append_json_log(
        &log,
        &serde_json::json!({
            "event": "replace_dialogs",
            "round": round,
            "first": a1,
            "second": a2,
        }),
    );
    Ok(())
}

fn register_replace_dialogs(
    r: &mut ovo_ext::Registrar,
    log: std::path::PathBuf,
) -> Result<(), ovo_ext::ExtensionError> {
    let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    r.register_command(ovo_ext::Command {
        name: "replace-dialogs".to_owned(),
        description: Some("Open two concurrent dialogs on the active UI".to_owned()),
        handler: Arc::new(move |_args, ctx| {
            let round = count.fetch_add(1, Ordering::SeqCst);
            Box::pin(run_replace_dialogs(ctx.ui(), log.clone(), round))
        }),
    })
}

async fn run_ui_flow(
    ui: Arc<dyn ovo_ext::ExtensionUi>,
    log: std::path::PathBuf,
) -> Result<(), ovo_ext::ExtensionError> {
    ui.notify("interop info".to_owned(), ovo_ext::NotifyKind::Info);
    ui.set_status("st".to_owned(), Some("working".to_owned()));
    ui.set_widget(
        "wg".to_owned(),
        Some(vec!["row".to_owned()]),
        Some(ovo_ext::WidgetPlacement::AboveEditor),
    );
    ui.set_title("ovo-interop".to_owned());
    ui.set_editor_text("draft-text".to_owned());
    let selected = ui
        .select(ovo_ext::SelectRequest {
            title: "Choose".to_owned(),
            options: vec!["one".to_owned(), "two".to_owned()],
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .await;
    let input = ui
        .input(ovo_ext::InputRequest {
            title: "Enter".to_owned(),
            placeholder: Some("hint".to_owned()),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .await;
    let edited = ui
        .editor(ovo_ext::EditorRequest {
            title: "Write".to_owned(),
            prefill: Some("seed".to_owned()),
        })
        .await;
    let cancelled = ui
        .confirm(ovo_ext::ConfirmRequest {
            title: "Cancel?".to_owned(),
            message: "Cancel this dialog".to_owned(),
            timeout: None,
        })
        .await;
    append_json_log(
        &log,
        &serde_json::json!({
            "event": "ui_flow",
            "selected": selected,
            "input": input,
            "edited": edited,
            "cancelled": cancelled,
        }),
    );
    Ok(())
}

fn register_ui_flow_command(
    r: &mut ovo_ext::Registrar,
    name: String,
    log: std::path::PathBuf,
) -> Result<(), ovo_ext::ExtensionError> {
    r.register_command(ovo_ext::Command {
        name,
        description: Some("Exercise all 9 RPC extension UI methods".to_owned()),
        handler: Arc::new(move |_args, ctx| Box::pin(run_ui_flow(ctx.ui(), log.clone()))),
    })
}

fn append_json_log(log: &std::path::Path, record: &serde_json::Value) {
    if let Ok(line) = ovo_ai::json::to_string(record)
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
    {
        drop(writeln!(file, "{line}"));
    }
}

fn log_session_start(log: &std::path::Path, owner: &str, names: &[String], bus: ovo_ext::Bus<'_>) {
    let mut flags = serde_json::Map::new();
    for name in names {
        let value = match bus.flag(name) {
            Some(ovo_ext::FlagValue::Bool(flag)) => serde_json::Value::Bool(*flag),
            Some(ovo_ext::FlagValue::String(text)) => serde_json::Value::String(text.clone()),
            None => serde_json::Value::Null,
        };
        flags.insert(name.clone(), value);
    }
    let record = serde_json::json!({
        "event": "session_start",
        "owner": owner,
        "flags": flags,
    });
    if let Ok(line) = ovo_ai::json::to_string(&record)
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
    {
        drop(writeln!(file, "{line}"));
    }
}

/// Load scripted test extensions declared by `OVO_TEST_FAUX_EXTENSIONS`.
///
/// # Errors
/// Returns a plain error message when the spec file cannot be read or decoded.
pub(crate) fn extensions_from_env() -> Result<Vec<Arc<dyn ovo_ext::Extension>>, String> {
    let Ok(path) = std::env::var("OVO_TEST_FAUX_EXTENSIONS") else {
        return Ok(Vec::new());
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let spec: TestExtensionsSpec =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    Ok(spec
        .extensions
        .into_iter()
        .map(|ext| {
            let kind = match ext.kind {
                TestExtensionKind::Linked => ovo_ext::ExtensionKind::Linked,
                TestExtensionKind::Builtin => ovo_ext::ExtensionKind::Builtin,
                TestExtensionKind::Replaceable => ovo_ext::ExtensionKind::Replaceable,
            };
            let ext: Arc<dyn ovo_ext::Extension> = Arc::new(TestFlagExtension {
                id: ext.id,
                kind,
                flags: ext.flags,
                tools: ext.tools,
                ui_script: ext.ui_script,
                log: spec.log.clone(),
            });
            ext
        })
        .collect())
}
