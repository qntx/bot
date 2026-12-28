//! RPC boundaries where publication or persistence can change the result.

use std::fs;
use std::os::unix::fs::PermissionsExt as _;

use super::*;

#[tokio::test]
async fn accepted_answer_reports_lost_history_even_at_eof() {
    for close_after in ["message_end", "agent_settled"] {
        for shells in 0..=2 {
            check_history_loss(close_after, shells).await;
        }
    }
}

async fn check_history_loss(close_after: &str, shells: usize) {
    let dir = tempfile::tempdir().expect("directory");
    let host = Host::start(dir.path(), "agent", SessionMode::Create, FAUX_MODEL, None).await;
    let file = host.runtime.session().session_file().expect("file");
    let state = Arc::clone(&host.faux.state);
    let dispatched = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    let started = Arc::clone(&dispatched);
    let gate = Arc::clone(&release);
    host.faux
        .set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |_, _, _, _| {
                started.add_permits(1);
                let wait = Arc::clone(&gate);
                Box::pin(async move {
                    wait.acquire().await.expect("release").forget();
                    Ok(faux_assistant_message(vec![faux_text("answer")]))
                })
            },
        ))]);
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.send(json!({"type":"prompt","message":"test"})).await;
        assert_eq!(client.next().await["data"]["disposition"], "started");
        let mut records = client.until("message_end").await;
        assert_eq!(records.last().expect("system")["message"]["role"], "system");
        records.extend(client.until("message_end").await);
        assert_eq!(records.last().expect("user")["message"]["role"], "user");
        dispatched.acquire().await.expect("model").forget();
        for _ in 0..shells {
            client
                .send(json!({"type":"bash","command":"printf ready"}))
                .await;
            let responses = client.until("response").await;
            let reply = responses.last().expect("shell");
            assert_eq!(reply["command"], "bash");
            assert_eq!(reply["data"]["output"], "ready");
        }
        fs::rename(&file, file.with_extension("before")).expect("preserve");
        fs::create_dir(&file).expect("refuse append");
        release.add_permits(1);
        records.extend(client.until(close_after).await);
        records.extend(client.close().await);
        assert!(records.iter().all(|r| r["type"] != "response"));
        assert!(
            records
                .iter()
                .any(|r| r["type"] == "message_end" && r["message"]["stopReason"] == "stop")
        );
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(state.lock().expect("state").call_count, 1);
    let mut expected = vec!["Prompt failed after startup: session persistence failed"];
    match shells {
        0 => {}
        1 => expected.push("Shell completed but session persistence failed"),
        _ => expected.push("2 shells completed but session persistence failed"),
    }
    assert_eq!(errors, expected, "{shells} shells, EOF at {close_after}");
}

async fn save(host: Host, name: &str) -> Value {
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client
            .send(json!({"type":name,"mode":"all","id":"save"}))
            .await;
        let reply = client.next().await;
        assert_eq!(client.close().await, Vec::<Value>::new());
        reply
    };
    let (errors, reply) =
        bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
    reply
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).expect("file").permissions().mode() & 0o777
}

#[tokio::test]
async fn mode_edits_preserve_exact_integers() {
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("agent/settings.json");
    fs::create_dir_all(file.parent().expect("dir")).expect("agent");
    let mut expected = json!({"other":[9_007_199_254_740_993_u64, u64::MAX, i64::MIN + 1]});
    fs::write(&file, expected.to_string()).expect("seed");
    for (name, field) in [
        ("set_steering_mode", "steeringMode"),
        ("set_follow_up_mode", "followUpMode"),
    ] {
        let reply = save(Host::memory(dir.path()).await, name).await;
        assert_eq!(reply["success"], true);
        expected[field] = json!("all");
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(&file).expect("file")).expect("json"),
            expected
        );
    }
}

#[tokio::test]
async fn settings_creation_and_replacement_are_private() {
    for prior in [None, Some(0o644), Some(0o660)] {
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("agent/settings.json");
        fs::create_dir_all(file.parent().expect("dir")).expect("agent");
        if let Some(mode) = prior {
            fs::write(&file, r#"{"shellCommandPrefix":"true"}"#).expect("seed");
            fs::set_permissions(&file, fs::Permissions::from_mode(mode)).expect("seed mode");
        }
        assert_eq!(
            save(Host::memory(dir.path()).await, "set_follow_up_mode").await["success"],
            true
        );
        assert_eq!(mode(&file), 0o600);
    }
}

#[tokio::test]
async fn bad_settings_are_refused_on_load_and_locked_reread() {
    for before in [true, false] {
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("agent/settings.json");
        fs::create_dir_all(file.parent().expect("dir")).expect("agent");
        let bytes = b"{\"other\":\"A\xffB\"}";
        let corrupt = || {
            fs::write(&file, bytes).expect("seed");
            fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).expect("seed mode");
        };
        if before {
            corrupt();
        }
        let host = Host::memory(dir.path()).await;
        if !before {
            corrupt();
        }
        let reply = save(host, "set_steering_mode").await;
        assert_eq!(
            reply,
            json!({"command":"set_steering_mode","success":false,"error":"Failed to save queue mode","type":"response","id":"save"})
        );
        assert_eq!(fs::read(&file).expect("file"), bytes);
        assert_eq!(mode(&file), 0o640);
    }
}

#[tokio::test]
async fn simultaneous_first_mode_edits_merge() {
    for names in [
        ["set_steering_mode", "set_follow_up_mode"],
        ["set_follow_up_mode", "set_steering_mode"],
    ] {
        let dir = tempfile::tempdir().expect("dir");
        let a = Host::memory(dir.path()).await;
        let b = Host::memory(dir.path()).await;
        let file = dir.path().join("agent/settings.json");
        let lock = file.with_extension("json.lock");
        fs::create_dir_all(&lock).expect("hold");
        let first = Arc::clone(a.runtime.session());
        let second = Arc::clone(b.runtime.session());
        let unlock = async {
            wait_mode(&first, names[0]).await;
            wait_mode(&second, names[1]).await;
            fs::remove_dir(lock).expect("unlock");
        };
        let (one, two, ()) = bounded(async {
            tokio::join!(
                Box::pin(save(a, names[0])),
                Box::pin(save(b, names[1])),
                unlock
            )
        })
        .await;
        assert_eq!(one["success"], true);
        assert_eq!(two["success"], true);
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(&file).expect("settings")).expect("json"),
            json!({"steeringMode":"all","followUpMode":"all"})
        );
    }
}

#[tokio::test]
async fn query_bursts_are_backpressured_not_rejected() {
    check_query_burst(257).await;
    check_query_burst(1024).await;
}

async fn check_query_burst(count: usize) {
    let dir = tempfile::tempdir().expect("dir");
    let host = Host::memory(dir.path()).await;
    let (client, _, output) = pipes();
    let input = if count == 257 {
        // This entire burst fits in one read, before any handler runs.
        "{\"type\":\"get_messages\"}\n".repeat(count)
    } else {
        use std::fmt::Write as _;
        let mut input = String::new();
        for n in 0..count {
            writeln!(input, r#"{{"type":"get_messages","id":"{n}"}}"#).expect("string");
        }
        input
    };
    let (errors, records) =
        bounded(async { tokio::join!(host.run(input.as_bytes(), output, 0), client.close()) })
            .await;
    assert_eq!(errors, Vec::<String>::new());
    assert_eq!(records.len(), count);
    let mut ids = std::collections::HashSet::new();
    for reply in records {
        assert_eq!(reply["success"], true);
        assert_eq!(reply["data"]["messages"], json!([]));
        if count == 257 {
            assert!(reply.get("id").is_none());
            continue;
        }
        let id = reply["id"]
            .as_str()
            .expect("id")
            .parse::<usize>()
            .expect("number");
        assert!(id < count && ids.insert(id));
    }
}

#[tokio::test]
async fn invalid_utf8_cannot_execute_and_next_line_survives() {
    let dir = tempfile::tempdir().expect("dir");
    let host = Host::memory(dir.path()).await;
    let (mut client, input, output) = pipes();
    let exercise = async move {
        client.input.write_all(b"{\"type\":\"bash\",\"id\":\"b\",\"command\":\"touch unexpected; printf a\xffb\"}\n").await.expect("input");
        assert_eq!(
            client.next().await,
            json!({"type":"response","command":"parse","success":false,"error":"Failed to parse command: Invalid UTF-8"})
        );
        client.send(json!({"type":"get_messages"})).await;
        assert_eq!(client.next().await["data"]["messages"], json!([]));
        assert_eq!(client.close().await, Vec::<Value>::new());
    };
    let (errors, ()) = bounded(async { tokio::join!(host.run(input, output, 0), exercise) }).await;
    assert_eq!(errors, Vec::<String>::new());
    assert!(!dir.path().join("unexpected").exists());
}

async fn rejected_request(header: Value, message: &str, retry: bool) -> (Value, Vec<String>) {
    serve_failures(
        move |url| {
            proxy_case(
                url,
                OPENAI,
                &header,
                &json!({"enabled":retry,"maxRetries":1,"baseDelayMs":1}),
            )
        },
        |_| message,
    )
    .await
}

async fn serve_failures<'a>(
    run: impl FnOnce(&str) -> Value + Send + 'static,
    error_at: impl Fn(usize) -> &'a str + Send + Sync,
) -> (Value, Vec<String>) {
    let proxy = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("http://{}", proxy.local_addr().expect("addr"));
    let mut prompt = tokio::task::spawn_blocking(move || run(&url));
    let mut requests = Vec::new();
    bounded(async {
        loop {
            tokio::select! {
                result = &mut prompt => return (result.expect("prompt"), requests),
                (mut socket, headers) = proxy_request(&proxy) => {
                    requests.push(headers);
                    let body = json!({"error":{"message":error_at(requests.len())}}).to_string();
                    let reply = format!("HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    socket.write_all(reply.as_bytes()).await.expect("response");
                }
            }
        }
    })
    .await
}

#[tokio::test]
async fn cookie_values_are_private_from_first_partial_through_history() {
    let a = format!("OvoCookieA{}", std::process::id());
    let b = format!("OvoCookieB{}==", std::process::id());
    for cookie in [
        format!("session={a}"),
        format!("session={a}; other=\"{b}\""),
    ] {
        let echo = if cookie.contains(';') {
            format!("{a} / {b}")
        } else {
            a.clone()
        };
        let (result, requests) = rejected_request(
            json!({"Cookie":cookie}),
            &format!("invalid session: {echo}"),
            false,
        )
        .await;
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains(&format!("cookie: {cookie}\r\n")));
        let (events, assistant) = proxy_result(&result, &[&a, &b]);
        assert!(
            assistant["errorMessage"]
                .as_str()
                .expect("error")
                .contains("invalid session: <redacted>")
        );
        assert!(events.iter().any(|r| r["type"] == "message_start"
            && r["message"]["errorMessage"] == assistant["errorMessage"]));
    }
}

fn projection_case(proxy: &str, key: &str, shells: usize) -> Value {
    let models = json!({"providers":{"openai":{
        "baseUrl":"http://127.0.0.1:0", "apiKey":"!printf OvoProbe",
        "headers":{"X-Auth-Token":key},
        "models":[{"id":"probe","api":"openai-responses","contextWindow":128_000}]
    }}});
    let prompt = |id| json!({"send":[json!({"type":"prompt","id":id,"message":id}).to_string()],"waitFor":{"kind":"event","type":"agent_settled"}});
    let mut steps = vec![prompt("warmup"), prompt("one")];
    for _ in 0..shells {
        steps.push(json!({"send":[r#"{"type":"bash","command":"printf ready"}"#],"waitFor":{"kind":"responseSuccess"}}));
    }
    steps.push(prompt("two"));
    steps.push(json!({"send":[],"waitFor":{"kind":"quiet"}}));
    super::super::rpc::run_case(&json!({
        "argv":["--mode","rpc","--model","openai/probe"],"script":{},"t0":1_767_323_045_678_i64,
        "files":{
            "agent/models.json":models.to_string(),
            "agent/settings.json":json!({"httpProxy":proxy,"retry":{"enabled":false},"compaction":{"keepRecentTokens":1}}).to_string()
        },
        "steps":steps
    }))
}

#[tokio::test]
async fn shell_refresh_keeps_live_overflow_decision() {
    for (key, shells) in [
        ("other", 1),
        ("rate limit", 0),
        ("rate limit", 1),
        ("rate limit", 2),
    ] {
        let (result, requests) = serve_failures(
            move |url| projection_case(url, key, shells),
            |n| match n {
                2 => "rate limit: prompt is too long",
                _ => "test failure",
            },
        )
        .await;
        assert_eq!(result["exitCode"], 0);
        assert_eq!(result["stderr"], "");
        assert!(
            requests
                .iter()
                .all(|r| r.contains(&format!("x-auth-token: {key}\r\n")))
        );
        let events = result["stdout"].as_array().expect("events");
        assert_eq!(
            events
                .iter()
                .filter(|r| r["type"] == "agent_settled")
                .count(),
            3
        );
        assert_eq!(
            events
                .iter()
                .filter(|r| r["data"]["disposition"] == "started")
                .count(),
            3
        );
        assert_eq!(
            events
                .iter()
                .filter(|r| r["data"]["output"] == "ready")
                .count(),
            shells
        );
        let files = result["files"].as_object().expect("history");
        assert_eq!(files.len(), 1);
        let edits = files
            .values()
            .flat_map(|file| file.as_array().expect("entries"))
            .filter(|entry| entry["type"] == "context_edit")
            .count();
        let visible = result.to_string();
        assert!(!visible.contains("errorClassification"));
        if key == "rate limit" {
            assert!(!visible.contains(key));
            assert!(visible.contains("<redacted>: prompt is too long"));
        }
        assert_eq!((requests.len(), edits), (3, 0), "{shells} shell rebuilds");
    }
}

#[tokio::test]
async fn redaction_never_changes_retry_dispatch() {
    for (message, header, retry) in [
        ("billing: overloaded", "UnrelatedControl", false),
        ("billing: overloaded", "billing", false),
        ("overloaded", "overloaded", true),
        (
            "prompt is too long: overloaded",
            "prompt is too long",
            false,
        ),
    ] {
        let (result, requests) =
            rejected_request(json!({"X-Auth-Token":header}), message, true).await;
        assert!(requests[0].contains(&format!("x-auth-token: {header}\r\n")));
        assert_eq!(requests.len(), 1 + usize::from(retry), "{message}");
        let (events, _) = proxy_result(&result, &[header]);
        let retries: Vec<_> = events
            .iter()
            .filter(|r| r["type"] == "agent_end")
            .map(|r| &r["willRetry"])
            .collect();
        assert_eq!(retries[0], retry, "{message}");
    }
}
