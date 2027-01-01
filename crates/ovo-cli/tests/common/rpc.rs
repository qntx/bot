#![expect(
    clippy::indexing_slicing,
    reason = "the frozen RPC cases require these JSON fields"
)]

use std::io;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::{Child, Command};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Step {
    send: Vec<String>,
    wait_for: Wait,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum Wait {
    Response { id: Option<String> },
    ResponseSuccess { id: Option<String> },
    ResponseError { id: Option<String> },
    Event { r#type: String },
    Lines { count: usize },
    Quiet,
}

impl Wait {
    fn reached(&self, line: &Value, total: usize) -> bool {
        let id = match self {
            Self::Event { r#type } => return line["type"] == *r#type,
            Self::Lines { count } => return total >= *count,
            Self::Quiet => return false,
            Self::Response { id } | Self::ResponseSuccess { id } | Self::ResponseError { id } => id,
        };
        line["type"] == "response"
            && line.get("id").and_then(Value::as_str) == id.as_deref()
            && (matches!(self, Self::Response { .. })
                || line["success"] == matches!(self, Self::ResponseSuccess { .. }))
    }
}

async fn dialogue(child: &mut Child, steps: Vec<Step>) -> io::Result<Vec<Value>> {
    let mut input = child.stdin.take().expect("stdin");
    let mut output = BufReader::new(child.stdout.take().expect("stdout")).lines();
    let mut stdout = Vec::new();
    for step in steps {
        for line in step.send {
            input.write_all(format!("{line}\n").as_bytes()).await?;
        }
        if matches!(step.wait_for, Wait::Quiet) {
            drop(input);
            while let Some(line) = output.next_line().await? {
                stdout.push(serde_json::from_str(&line)?);
            }
            break;
        }
        loop {
            let Some(line) = output.next_line().await? else {
                return Err(io::Error::other(format!("premature EOF: {stdout:?}")));
            };
            let record: Value = serde_json::from_str(&line)?;
            let reached = step.wait_for.reached(&record, stdout.len() + 1);
            stdout.push(record);
            if reached {
                break;
            }
        }
    }
    Ok(stdout)
}

async fn exchange(child: &mut Child, steps: Vec<Step>) -> io::Result<Value> {
    let mut errors = child.stderr.take().expect("stderr");
    let mut stderr = String::new();
    let (stdout, _) = tokio::try_join!(dialogue(child, steps), errors.read_to_string(&mut stderr))?;
    let status = child.wait().await?;
    Ok(json!({"stdout":stdout,"stderr":stderr,"exitCode":status.code()}))
}

async fn run(mut command: Command, steps: Vec<Step>) -> Value {
    let mut child = command
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .expect("ovo");
    let result = tokio::time::timeout(Duration::from_secs(120), exchange(&mut child, steps)).await;
    if !matches!(result, Ok(Ok(_)))
        && let Some(pid) = child.id()
    {
        Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .status()
            .await
            .expect("kill");
        child.wait().await.expect("reap");
    }
    result.expect("RPC timeout").expect("RPC exchange")
}

pub(super) fn run_case(input: &Value) -> Value {
    let temp = tempfile::tempdir().expect("temp");
    let root = super::common::padded_root(&temp.path().canonicalize().expect("path"));
    for dir in ["work", "home", "tmp", "agent"] {
        std::fs::create_dir(root.join(dir)).expect("dir");
    }
    for (path, text) in input["files"].as_object().expect("files") {
        let file = root.join(path);
        std::fs::create_dir_all(file.parent().expect("parent")).expect("directory");
        std::fs::write(
            file,
            text.as_str()
                .expect("content")
                .replace("$ROOT", &root.to_string_lossy()),
        )
        .expect("fixture");
    }
    let script = root.join("script.json");
    std::fs::write(&script, input["script"].to_string()).expect("script");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ovo"));
    command
        .args(
            input["argv"]
                .as_array()
                .expect("args")
                .iter()
                .map(|arg| arg.as_str().expect("arg")),
        )
        .current_dir(root.join("work"))
        .env_clear()
        .env("HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("TZ", "UTC")
        .env("OVO_CODING_AGENT_DIR", root.join("agent"))
        .env("OVO_PACKAGE_DIR", "/pi-package")
        .env("OVO_TEST_FAUX_LOG", root.join("requests.jsonl"))
        .env("OVO_TEST_FAUX_SCRIPT", script)
        // pi runs these scenarios with `PI_OFFLINE=1`; the background
        // catalog refresh must stay out of replayed transcripts too.
        .env("OVO_OFFLINE", "1")
        .env("OVO_TEST_CLOCK_MS", input["t0"].to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut steps: Vec<Step> = serde_json::from_value(input["steps"].clone()).expect("steps");
    for line in steps.iter_mut().flat_map(|step| &mut step.send) {
        *line = line.replace("$ROOT", &root.to_string_lossy());
    }
    let mut result = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(run(command, steps));
    assert!(!root.join("work/branch.html").try_exists().expect("export"));
    let mut files = serde_json::Map::new();
    super::common::collect_jsonl(&root, &root, &mut files);
    if let Some(history) = files.get("work/history.jsonl") {
        let store = ovo_session::SessionStore::new(
            root.join("agent"),
            std::sync::Arc::new(ovo_session::SystemSources),
        );
        let reopened = store
            .open(
                &root.join("work/history.jsonl"),
                ovo_session::OpenOptions::default(),
            )
            .expect("reopen history");
        let entries = reopened
            .session()
            .entries()
            .map(ovo_session::Entry::as_map)
            .collect::<Vec<_>>();
        assert_eq!(
            json!(entries),
            json!(
                history
                    .as_array()
                    .expect("history")
                    .iter()
                    .skip(1)
                    .collect::<Vec<_>>()
            )
        );
    }
    result["files"] = files.into();
    super::common::normalize_root(&mut result, &root, &super::common::encoded_cwd(&root));
    result
}

// pi's parentSession path allocates an extra, discarded manager id. Compare
// generated identities by first appearance, including every filename, header,
// parent reference and provider request. Reusing an identity stays observable.
fn normalize_session_ids(result: &mut Value) {
    let mut ids = Vec::new();
    for record in result["stdout"].as_array().expect("records") {
        if let Some(id) = record["data"]["sessionId"].as_str()
            && let Some((prefix, sequence)) = id.rsplit_once('-')
            && !ids.contains(&(id, prefix))
        {
            assert_eq!(sequence.len(), 12);
            assert!(sequence.bytes().all(|byte| byte.is_ascii_hexdigit()));
            ids.push((id, prefix));
        }
    }
    let mut text = result.to_string();
    for (index, (id, prefix)) in ids.into_iter().enumerate() {
        text = text.replace(id, &format!("{prefix}-$SESSION{index}"));
    }
    *result = serde_json::from_str(&text).expect("normalized JSON");
}

pub(super) fn replay(case: &Value) {
    let name = &case["name"];
    let mut actual = run_case(&case["input"]);
    let mut expected = case["expected"].clone();
    for result in [&mut actual, &mut expected] {
        if name == "replacement" {
            normalize_session_ids(result);
        }
        for record in result["stdout"].as_array_mut().expect("records") {
            if record["command"] == "parse" {
                let detail = record["error"]
                    .as_str()
                    .expect("error")
                    .strip_prefix("Failed to parse command: ")
                    .expect("parse template");
                assert_ne!(detail, "", "missing engine detail");
                record["error"] = Value::from("Failed to parse command: <engine>");
            }
        }
    }
    assert_eq!(actual, expected, "{name}");
}
