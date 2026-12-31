//! Shared vector replay support.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::StreamExt as _;
use ovo_agent::{ToolCallRequest, ToolRunEvent};
use ovo_ai::types::model::Model;
use ovo_tools::Executor;
use ovo_tools::{ImageOptions, SessionContext, ToolContext};
use serde_json::{Map, Value, json};
use sha2::Digest as _;
use tokio_util::sync::CancellationToken;

pub(crate) struct DummyExecutor;

impl Executor for DummyExecutor {
    fn open_stdio(
        &self,
        _: ovo_tools::ExecRequest,
    ) -> futures::future::BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>>
    {
        panic!("unexpected stdio launch")
    }

    fn exec(&self, _request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        futures::stream::empty().boxed()
    }
}

pub(crate) struct ScriptedExecutor {
    script: Value,
}

#[expect(
    clippy::literal_string_with_formatting_args,
    reason = "the scripted-vector template language uses the literal token {n}"
)]
fn script_events(script: &Value) -> Vec<ovo_tools::ExecEvent> {
    let mut events = Vec::new();
    if let Some(chunks) = script.get("chunks").and_then(Value::as_array) {
        for chunk in chunks {
            if let Some(split) = chunk.get("split") {
                let bytes = spec_bytes(split);
                let size = chunk.get("size").and_then(Value::as_u64).unwrap_or(1) as usize;
                for piece in bytes.chunks(size.max(1)) {
                    events.push(ovo_tools::ExecEvent::Output(bytes::Bytes::copy_from_slice(
                        piece,
                    )));
                }
            } else if let Some(each) = chunk.get("each") {
                let count = each.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
                let from = each.get("from").and_then(Value::as_u64).unwrap_or(1) as usize;
                let pad = each.get("pad").and_then(Value::as_u64).unwrap_or(0) as usize;
                let template = each.get("template").and_then(Value::as_str).unwrap_or("");
                for index in 0..count {
                    let n = format!("{:0width$}", from + index, width = pad);
                    events.push(ovo_tools::ExecEvent::Output(bytes::Bytes::copy_from_slice(
                        template.replace("{n}", &n).as_bytes(),
                    )));
                }
            } else {
                events.push(ovo_tools::ExecEvent::Output(bytes::Bytes::copy_from_slice(
                    &spec_bytes(chunk),
                )));
            }
        }
    }
    let end = script
        .get("end")
        .cloned()
        .unwrap_or_else(|| json!({"exitCode":0}));
    if let Some(message) = end.get("throw").and_then(Value::as_str) {
        let error = if message == "aborted" {
            ovo_tools::ExecError::Aborted
        } else if let Some(seconds) = message.strip_prefix("timeout:") {
            ovo_tools::ExecError::TimedOut {
                timeout: std::time::Duration::from_secs_f64(seconds.parse().unwrap_or(0.0)),
                shell_exit: None,
            }
        } else {
            ovo_tools::ExecError::Backend(message.to_owned())
        };
        events.push(ovo_tools::ExecEvent::Exit(Err(error)));
    } else {
        let code = end
            .get("exitCode")
            .and_then(Value::as_i64)
            .map(|code| code as i32);
        events.push(ovo_tools::ExecEvent::Exit(Ok(ovo_tools::ExecExit::new(
            code,
        ))));
    }
    if let Some(late) = script.get("late").and_then(Value::as_array) {
        for chunk in late {
            events.push(ovo_tools::ExecEvent::Output(bytes::Bytes::copy_from_slice(
                &spec_bytes(chunk),
            )));
        }
    }
    events
}

impl ScriptedExecutor {
    pub(crate) fn from_script(script: &Value) -> Self {
        Self {
            script: script.clone(),
        }
    }
}

impl Executor for ScriptedExecutor {
    fn open_stdio(
        &self,
        _: ovo_tools::ExecRequest,
    ) -> futures::future::BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>>
    {
        panic!("unexpected stdio launch")
    }

    fn exec(&self, _request: ovo_tools::ExecRequest) -> ovo_tools::ExecRun {
        futures::stream::iter(script_events(&self.script)).boxed()
    }
}

pub(crate) struct VectorSession {
    pub id: String,
    pub file: Option<PathBuf>,
    pub model: Option<Model>,
    pub thinking: Option<String>,
}

impl SessionContext for VectorSession {
    fn session_id(&self) -> String {
        self.id.clone()
    }
    fn session_file(&self) -> Option<PathBuf> {
        self.file.clone()
    }
    fn model(&self) -> Option<Model> {
        self.model.clone()
    }
    fn thinking_level(&self) -> Option<String> {
        self.thinking.clone()
    }
}

pub(crate) fn spec_bytes(spec: &Value) -> Vec<u8> {
    if let Some(text) = spec.get("text").and_then(Value::as_str) {
        return text.as_bytes().to_vec();
    }
    if let Some(base64) = spec.get("base64").and_then(Value::as_str) {
        return STANDARD.decode(base64).expect("base64 spec");
    }
    if let Some(lines) = spec.get("lines") {
        return lines_text(lines).into_bytes();
    }
    if let Some(repeat) = spec.get("repeat") {
        let text = repeat.get("text").and_then(Value::as_str).unwrap_or("");
        return text
            .repeat(repeat.get("count").and_then(Value::as_u64).unwrap_or(0) as usize)
            .into_bytes();
    }
    panic!("no content in spec {spec}")
}

pub(crate) fn lines_text(spec: &Value) -> String {
    let from = spec.get("from").and_then(Value::as_u64).unwrap_or(1) as usize;
    let count = spec.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
    let pad = spec.get("pad").and_then(Value::as_u64).unwrap_or(0) as usize;
    let sep = spec.get("sep").and_then(Value::as_str).unwrap_or("\n");
    let suffix = spec.get("suffix").and_then(Value::as_str).unwrap_or("");
    let template = spec.get("template").and_then(Value::as_str).unwrap_or("");
    let parts = (0..count)
        .map(|index| template.replace("{n}", &format!("{:0width$}", from + index, width = pad)))
        .collect::<Vec<_>>();
    parts.join(sep) + suffix
}

pub(crate) fn expand_root(value: &Value, root: &str) -> Value {
    match value {
        Value::String(text) => Value::String(text.replace("$ROOT", root)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| expand_root(item, root)).collect())
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (key.clone(), expand_root(item, root)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

pub(crate) struct CaseRoot {
    _temp: tempfile::TempDir,
    pub root: PathBuf,
}

impl CaseRoot {
    pub(crate) fn new() -> Self {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().canonicalize().expect("canonical tempdir");
        for dir in ["work", "home", "tmp", "agent"] {
            std::fs::create_dir_all(root.join(dir)).expect("base dir");
        }
        Self { _temp: temp, root }
    }

    pub(crate) fn root_string(&self) -> String {
        self.root.to_string_lossy().into_owned()
    }
}

pub(crate) fn setup_files(root: &Path, setup: &[Value]) {
    for entry in setup {
        let path = root.join(
            entry
                .get("path")
                .and_then(Value::as_str)
                .expect("setup path"),
        );
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("setup parent");
        }
        if entry.get("dir") == Some(&Value::Bool(true)) {
            std::fs::create_dir_all(&path).expect("setup dir");
        } else if let Some(target) = entry.get("symlink").and_then(Value::as_str) {
            #[cfg(unix)]
            std::os::unix::fs::symlink(target, &path).expect("setup symlink");
        } else if let Some(text) = entry.get("utf16le").and_then(Value::as_str) {
            let bytes = text
                .encode_utf16()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>();
            std::fs::write(&path, bytes).expect("setup utf16le");
        } else {
            std::fs::write(&path, spec_bytes(entry)).expect("setup file");
        }
        if let Some(mode) = entry.get("mode").and_then(Value::as_u64) {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode as u32))
                    .expect("setup mode");
            }
        }
    }
}

pub(crate) fn snapshot(root: &Path) -> Vec<Value> {
    fn walk(dir: &Path, prefix: &str, entries: &mut Vec<Value>) {
        let mut names = std::fs::read_dir(dir)
            .expect("snapshot readdir")
            .map(|entry| entry.expect("entry").file_name())
            .collect::<Vec<_>>();
        names.sort();
        for name in names {
            let path = dir.join(&name);
            let name = name.to_string_lossy();
            let rel = if prefix.is_empty() {
                name.into_owned()
            } else {
                format!("{prefix}/{name}")
            };
            let stat = std::fs::symlink_metadata(&path).expect("snapshot stat");
            if stat.file_type().is_symlink() {
                entries.push(json!({"path": rel, "symlink": std::fs::read_link(&path).expect("readlink").to_string_lossy()}));
            } else if stat.is_dir() {
                entries.push(json!({"path": rel, "dir": true}));
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
                }
                walk(&path, &rel, entries);
            } else {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644));
                }
                let bytes = std::fs::read(&path).expect("snapshot read");
                if bytes.len() <= 16 * 1024 {
                    entries.push(json!({"path": rel, "base64": STANDARD.encode(bytes)}));
                } else {
                    entries.push(json!({"path": rel, "size": bytes.len(), "sha256": hex_sha256_bytes(&bytes)}));
                }
            }
        }
    }
    let mut entries = Vec::new();
    walk(root, "", &mut entries);
    entries
}

pub(crate) fn hex_sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(sha2::Sha256::digest(bytes))
}

pub(crate) fn normalize(value: &Value, root: &str) -> Value {
    match value {
        Value::String(text) => Value::String(text.replace(root, "$ROOT")),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| normalize(item, root)).collect())
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (key.replace(root, "$ROOT"), normalize(item, root)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

pub(crate) fn compact_large(value: &Value) -> Value {
    match value {
        Value::String(text) if text.len() > 4096 => {
            let units = text.encode_utf16().collect::<Vec<_>>();
            let head_units = units.iter().take(200).copied().collect::<Vec<_>>();
            let tail_units = units
                .iter()
                .skip(units.len().saturating_sub(200))
                .copied()
                .collect::<Vec<_>>();
            json!({"$large":{
                "bytes": text.len(),
                "sha256": hex_sha256_bytes(text.as_bytes()),
                "head": String::from_utf16_lossy(&head_units),
                "tail": String::from_utf16_lossy(&tail_units),
            }})
        }
        Value::Array(items) => Value::Array(items.iter().map(compact_large).collect()),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (key.clone(), compact_large(item)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

fn strip_large(value: &Value) -> Value {
    match value {
        Value::Object(object) if object.len() == 1 && object.get("$large").is_some() => {
            let large = object
                .get("$large")
                .and_then(Value::as_object)
                .expect("large");
            let mut out = Map::new();
            out.insert(
                String::from("bytes"),
                large.get("bytes").cloned().expect("bytes"),
            );
            out.insert(
                String::from("sha256"),
                large.get("sha256").cloned().expect("sha256"),
            );
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(strip_large).collect()),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (key.clone(), strip_large(item)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

pub(crate) fn assert_json_eq(case: &str, label: &str, actual: &Value, expected: &Value) {
    let actual = strip_large(actual);
    let expected = strip_large(expected);
    if !ovo_testkit::support::js_value_eq(&actual, &expected) {
        let path = first_diff(&actual, &expected, String::new());
        panic!(
            "{case}: {label} mismatch at {path}\nactual:   {}\nexpected: {}",
            serde_json::to_string_pretty(&actual).expect("actual"),
            serde_json::to_string_pretty(&expected).expect("expected")
        );
    }
}

fn first_diff(actual: &Value, expected: &Value, path: String) -> String {
    if ovo_testkit::support::js_value_eq(actual, expected) {
        return path;
    }
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            for key in a.keys().chain(b.keys()) {
                if !a.contains_key(key) || !b.contains_key(key) {
                    return format!("{path}.{key}");
                }
                if !ovo_testkit::support::js_value_eq(&a[key], &b[key]) {
                    return first_diff(&a[key], &b[key], format!("{path}.{key}"));
                }
            }
            path
        }
        (Value::Array(a), Value::Array(b)) => {
            for index in 0..a.len().max(b.len()) {
                if index >= a.len() || index >= b.len() {
                    return format!("{path}[{index}]");
                }
                if !ovo_testkit::support::js_value_eq(&a[index], &b[index]) {
                    return first_diff(&a[index], &b[index], format!("{path}[{index}]"));
                }
            }
            path
        }
        _ => path,
    }
}

#[test]
fn first_diff_reports_nested_object_key() {
    assert_eq!(
        first_diff(
            &json!({"a": {"b": 1}}),
            &json!({"a": {"b": 2}}),
            String::new()
        ),
        ".a.b"
    );
    assert_eq!(
        first_diff(
            &json!({"a": {"b": {"c": 1}}}),
            &json!({"a": {"b": {"d": 1}}}),
            String::new()
        ),
        ".a.b.c"
    );
    assert_eq!(
        first_diff(
            &json!({"a": [{"x": 1}]}),
            &json!({"a": [{"x": 2}]}),
            String::new()
        ),
        ".a[0].x"
    );
}

pub(crate) fn make_context(
    root: &CaseRoot,
    input: &Value,
    executor: Arc<dyn Executor>,
) -> ToolContext {
    let cwd = root
        .root
        .join(input.get("cwd").and_then(Value::as_str).unwrap_or("work"));
    let mut context = ToolContext::new(cwd, executor)
        .expect("context")
        .with_home_dir(Some(root.root.join("home")))
        .with_temp_dir(root.root.join("tmp"))
        .with_bin_dir(Some(root.root.join("agent/bin")));
    if let Some(options) = input.get("options") {
        let mut images = ImageOptions::new();
        if let Some(auto) = options.get("autoResizeImages").and_then(Value::as_bool) {
            images.auto_resize = auto;
        }
        context = context.with_images(images);
    }
    if let Some(env) = input.get("env").and_then(Value::as_object) {
        let mut entries = std::env::vars_os().collect::<Vec<_>>();
        for (key, value) in env {
            let key = std::ffi::OsString::from(key);
            entries.retain(|(existing, _)| existing != &key);
            entries.push((key, std::ffi::OsString::from(value.as_str().unwrap_or(""))));
        }
        context = context.with_env_base(ovo_tools::EnvBase::Explicit(entries));
    }
    if let Some(ctx) = input.get("ctx") {
        let expanded = expand_root(ctx, &root.root_string());
        let session = expanded
            .get("session")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let model = expanded.get("model").map(build_model);
        context = context.with_session(Some(Arc::new(VectorSession {
            id: session
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            file: session
                .get("file")
                .and_then(Value::as_str)
                .map(PathBuf::from),
            model,
            thinking: expanded
                .get("thinkingLevel")
                .and_then(Value::as_str)
                .map(str::to_owned),
        })));
    }
    context
}

fn build_model(value: &Value) -> Model {
    let mut object = value.as_object().cloned().expect("model object");
    object
        .entry("name".to_owned())
        .or_insert_with(|| json!("vector model"));
    object
        .entry("api".to_owned())
        .or_insert_with(|| json!("openai-responses"));
    object
        .entry("baseUrl".to_owned())
        .or_insert_with(|| json!("https://example.invalid"));
    object
        .entry("cost".to_owned())
        .or_insert_with(|| json!({"input":0,"output":0,"cacheRead":0,"cacheWrite":0}));
    object
        .entry("reasoning".to_owned())
        .or_insert_with(|| json!(false));
    object
        .entry("contextWindow".to_owned())
        .or_insert_with(|| json!(1000));
    object
        .entry("maxTokens".to_owned())
        .or_insert_with(|| json!(1000));
    serde_json::from_value(Value::Object(object)).expect("vector model")
}

pub(crate) struct ToolOutcome {
    pub result: Option<Value>,
    pub error: Option<String>,
    pub updates: Vec<Value>,
}

pub(crate) async fn execute_tool(
    tool: Arc<dyn ovo_agent::AgentTool>,
    params: Value,
    signal: CancellationToken,
    cancel_on_first_output: bool,
) -> ToolOutcome {
    let mut run = tool.execute(ToolCallRequest::new(
        String::from("call-1"),
        params,
        signal.clone(),
    ));
    let mut updates = Vec::new();
    while let Some(item) = run.next().await {
        match item {
            ToolRunEvent::Update(update) => {
                let value = serde_json::to_value(update).expect("update json");
                let has_text =
                    value
                        .get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|content| {
                            content.iter().any(|block| {
                                block
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(|text| !text.is_empty())
                            })
                        });
                updates.push(value);
                if cancel_on_first_output && has_text && !signal.is_cancelled() {
                    signal.cancel();
                }
            }
            ToolRunEvent::Finished(Ok(result)) => {
                return ToolOutcome {
                    result: Some(serde_json::to_value(result).expect("result json")),
                    error: None,
                    updates,
                };
            }
            ToolRunEvent::Finished(Err(error)) => {
                return ToolOutcome {
                    result: None,
                    error: Some(error.to_string()),
                    updates,
                };
            }
            _ => {}
        }
    }
    panic!("tool finished without a result")
}

fn mask_output_file_names(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find("pi-bash-") {
        out.push_str(&rest[..index]);
        let after = &rest[index + 8..];
        let hex_len = after
            .as_bytes()
            .iter()
            .take_while(|byte| byte.is_ascii_hexdigit())
            .count();
        if hex_len >= 16 && after.as_bytes().get(16..20) == Some(b".log") {
            out.push_str("pi-bash-<random>.log");
            rest = &after[20..];
        } else {
            out.push_str("pi-bash-");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn normalize_shell_line(line: &str) -> String {
    let prefix_end = if let Some(rest) = line.strip_prefix("bash: ") {
        Some(line.len() - rest.len())
    } else if line.starts_with('/') {
        line.find("bash: ").and_then(|index| {
            let before = &line[..index];
            if before
                .chars()
                .all(|ch| ch == '/' || ch == '_' || ch.is_ascii_alphanumeric())
            {
                Some(index + 5)
            } else {
                None
            }
        })
    } else {
        None
    };
    let Some(end) = prefix_end else {
        return line.to_owned();
    };
    let mut rest = &line[end + 1..];
    if let Some(line_rest) = rest.strip_prefix("line ") {
        let digits = line_rest.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 && line_rest.as_bytes().get(digits..digits + 2) == Some(b": ") {
            rest = &line_rest[digits + 2..];
        }
    }
    format!("<bash>: {rest}")
}

fn normalize_shell_text(text: &str) -> String {
    let mut out = String::new();
    let mut start = 0usize;
    for (index, ch) in text.char_indices() {
        if ch == '\n' {
            out.push_str(&normalize_shell_line(&text[start..index]));
            out.push('\n');
            start = index + 1;
        }
    }
    if start <= text.len() {
        out.push_str(&normalize_shell_line(&text[start..]));
    }
    out
}

fn normalize_bash_values(value: &Value, shell: bool) -> Value {
    match value {
        Value::String(text) => {
            let mut text = mask_output_file_names(text);
            if shell {
                text = normalize_shell_text(&text);
            }
            Value::String(text)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| normalize_bash_values(item, shell))
                .collect(),
        ),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| {
                    if key == "wall_time_seconds" {
                        (key.clone(), Value::from(0))
                    } else {
                        (key.clone(), normalize_bash_values(item, shell))
                    }
                })
                .collect(),
        ),
        _ => value.clone(),
    }
}

pub(crate) async fn run_tool_case(case: &Value, tool_name: &str) -> (Value, CaseRoot) {
    let input = case.get("input").expect("input");
    let root = CaseRoot::new();
    if let Some(setup) = input.get("setup").and_then(Value::as_array) {
        setup_files(&root.root, setup);
    }
    if let Some(mode) = input.get("tmpMode").and_then(Value::as_u64) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(
                root.root.join("tmp"),
                std::fs::Permissions::from_mode(mode as u32),
            )
            .expect("tmp mode");
        }
    }
    let executor: Arc<dyn Executor> = if input.get("script").is_some() {
        Arc::new(ScriptedExecutor::from_script(
            input.get("script").expect("script"),
        ))
    } else {
        Arc::new(ovo_tools::LocalExecutor::new())
    };
    let context = make_context(&root, input, executor);
    let tool: Arc<dyn ovo_agent::AgentTool> = match tool_name {
        "read" => Arc::new(ovo_tools::ReadTool::new(&context)),
        "write" => Arc::new(ovo_tools::WriteTool::new(&context)),
        "edit" => Arc::new(ovo_tools::EditTool::new(&context)),
        "bash" => {
            let expanded_options = input
                .get("options")
                .map(|options| expand_root(options, &root.root_string()));
            let mut options = ovo_tools::BashOptions::default();
            if let Some(value) = expanded_options
                .as_ref()
                .and_then(|v| v.get("commandPrefix"))
                .and_then(Value::as_str)
            {
                options.command_prefix = Some(value.to_owned());
            }
            if let Some(value) = expanded_options
                .as_ref()
                .and_then(|v| v.get("shellPath"))
                .and_then(Value::as_str)
            {
                options.shell_path = Some(PathBuf::from(value));
            }
            if let Some(value) = expanded_options
                .as_ref()
                .and_then(|v| v.get("exposeSessionEnvironment"))
                .and_then(Value::as_bool)
            {
                options.expose_session_environment = value;
            }
            Arc::new(ovo_tools::BashTool::new(&context, options))
        }
        _ => panic!("unsupported tool {tool_name}"),
    };
    let mut params = expand_root(input.get("params").expect("params"), &root.root_string());
    let mut output = Map::new();
    if input.get("prepare") == Some(&Value::Bool(true)) {
        let Some(object) = params.as_object().cloned() else {
            panic!("prepare params object")
        };
        params = Value::Object(tool.prepare_arguments(object));
        output.insert(
            String::from("prepared"),
            normalize(&params, &root.root_string()),
        );
    }
    let token = CancellationToken::new();
    if input.get("abort").and_then(Value::as_str) == Some("before") {
        token.cancel();
    }
    let outcome = execute_tool(
        tool,
        params,
        token.clone(),
        input.get("abort").and_then(Value::as_str) == Some("firstOutput"),
    )
    .await;
    if let Some(result) = outcome.result {
        output.insert(String::from("result"), result);
    }
    if let Some(error) = outcome.error {
        output.insert(String::from("error"), Value::String(error));
    }
    if input.get("script").is_some() {
        output.insert(String::from("updates"), Value::Array(outcome.updates));
    }
    output.insert(String::from("files"), Value::Array(snapshot(&root.root)));
    let normalized = normalize(&Value::Object(output), &root.root_string());
    let shell = input.get("normalizeShell") == Some(&Value::Bool(true));
    (
        compact_large(&normalize_bash_values(&normalized, shell)),
        root,
    )
}
