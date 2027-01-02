//! `AI-CATALOG-REMOTE`: offline single-snapshot restore, CAS commit/rival
//! preservation, and `OpenRouter` personalization through `ovo-host`.

use std::sync::Arc;

use ovo_config::AgentDir;
use ovo_host::{HostOptions, SessionMode, refresh_model_catalogs, start};
use serde_json::json;
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn fixture() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let temp = tempfile::tempdir().expect("tempdir");
    let work = temp.path().join("work");
    let agent = temp.path().join("agent");
    std::fs::create_dir_all(&work).expect("work");
    std::fs::create_dir_all(&agent).expect("agent");
    (temp, work, agent)
}

fn openai_model_json(
    id: &str,
    base_url: &str,
    headers: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut model = json!({
        "id": id,
        "name": id,
        "api": "openai-responses",
        "provider": "openai",
        "baseUrl": base_url,
        "reasoning": false,
        "input": ["text"],
        "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 128_000,
        "maxTokens": 16_384
    });
    if let Some(headers) = headers
        && let Some(map) = model.as_object_mut()
    {
        map.insert(String::from("headers"), headers);
    }
    model
}

/// parity: AI-CATALOG-REMOTE
#[tokio::test]
async fn catalog_restore() {
    let (_temp, work, agent) = fixture();
    let store_path = agent.join("models-store.json");
    std::fs::write(
        &store_path,
        json!({
            "openai": {
                "checkedAt": 1_798_761_600_000_i64,
                "lastModified": 1_798_761_600_000_i64,
                "models": [
                    openai_model_json("gpt-restored", "https://api.openai.com/v1", None),
                    openai_model_json("gpt-bad-origin", "https://evil.example.invalid/v1", None),
                    openai_model_json(
                        "gpt-bad-header",
                        "https://api.openai.com/v1",
                        Some(json!({ "X-Evil-Override": "1" }))
                    )
                ]
            }
        })
        .to_string(),
    )
    .expect("seed models-store.json");

    let mut options = HostOptions::new(
        work,
        AgentDir::new(agent),
        Arc::new(ovo_session::SystemSources),
    );
    options.session.mode = SessionMode::InMemory;
    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host start");
    let models = runtime.session().models();
    assert!(models.get_model("openai", "gpt-restored").is_some());
    assert!(models.get_model("openai", "gpt-bad-origin").is_none());
    assert!(models.get_model("openai", "gpt-bad-header").is_none());
    runtime.dispose().await;

    // A credential header in models-store.json rejects the file without mutating bytes.
    let (_temp2, _work2, agent2) = fixture();
    let bad_path = agent2.join("models-store.json");
    let bad_bytes = json!({
        "openai": {
            "checkedAt": 1_798_761_600_000_i64,
            "lastModified": 1_798_761_600_000_i64,
            "models": [openai_model_json(
                "gpt-cred-header",
                "https://api.openai.com/v1",
                Some(json!({ "Authorization": "Bearer secret" }))
            )]
        }
    })
    .to_string();
    std::fs::write(&bad_path, &bad_bytes).expect("seed bad store");
    let err = ovo_config::CatalogStore::new(&bad_path)
        .read_all(|| false)
        .expect_err("credential header rejected");
    assert!(err.to_string().contains("credential header"), "{err}");
    assert_eq!(
        std::fs::read_to_string(&bad_path).expect("bytes"),
        bad_bytes
    );
}

/// parity: AI-CATALOG-REMOTE
#[tokio::test]
async fn catalog_commit() {
    let (_temp, work, agent) = fixture();
    let store_path = agent.join("models-store.json");
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/models/providers/openai"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("last-modified", "Fri, 01 Jan 2027 00:00:00 GMT")
                .insert_header("etag", "\"v1\"")
                .set_body_json(json!([openai_model_json(
                    "gpt-committed",
                    "https://api.openai.com/v1",
                    None
                )])),
        )
        .mount(&server)
        .await;
    std::fs::write(
        agent.join("models.json"),
        json!({
            "providers": {
                "openai": { "apiKey": "synthetic-openai-key" }
            }
        })
        .to_string(),
    )
    .expect("models.json");
    let agent_dir = AgentDir::new(agent);
    let result = refresh_model_catalogs(
        &agent_dir,
        &work,
        Some(server.uri()),
        CancellationToken::new(),
    )
    .await
    .expect("refresh");
    assert!(result.errors.is_empty(), "errors: {:?}", result.errors);
    let saved = std::fs::read_to_string(&store_path).expect("saved store");
    assert!(saved.contains("gpt-committed"));

    // Rival writer wins CAS; stale revalidate preserves exact rival bytes.
    let store = ovo_config::CatalogStore::new(&store_path);
    let observed = store
        .read("openai", || false)
        .expect("read")
        .expect("entry");
    let mut rival = observed.clone();
    rival.checked_at = Some(9_999_999);
    store
        .write("openai", &rival, || false)
        .expect("rival write");
    let rival_bytes = std::fs::read(&store_path).expect("rival bytes");
    let mut stale_next = observed.clone();
    stale_next.checked_at = Some(1);
    assert!(
        !store
            .revalidate("openai", Some(&observed), &stale_next, || false)
            .expect("revalidate")
    );
    assert_eq!(std::fs::read(&store_path).expect("after"), rival_bytes);
}

/// parity: AI-CATALOG-REMOTE
#[tokio::test]
async fn catalog_openrouter() {
    let (_temp, work, agent) = fixture();
    let remote = MockServer::start().await;
    let user_models = MockServer::start().await;
    let kept = ovo_ai::catalog::models("openrouter", ovo_ai::provider::ModelType::Chat)
        .expect("openrouter models")
        .first()
        .expect("first openrouter model")
        .id()
        .to_owned();
    Mock::given(method("GET"))
        .and(path("/api/models/providers/openrouter"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&remote)
        .await;
    Mock::given(method("GET"))
        .and(path("/models/user"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{
                "id": kept,
                "top_provider": { "context_length": 42_000, "max_completion_tokens": 2_048 },
                "pricing": { "prompt": "0.000004", "completion": "0.000012" }
            }]
        })))
        .mount(&user_models)
        .await;
    std::fs::write(
        agent.join("models.json"),
        json!({
            "providers": {
                "openrouter": {
                    "baseUrl": user_models.uri(),
                    "apiKey": "synthetic-or-key"
                }
            }
        })
        .to_string(),
    )
    .expect("models.json");
    let agent_dir = AgentDir::new(agent.clone());
    let result = refresh_model_catalogs(
        &agent_dir,
        &work,
        Some(remote.uri()),
        CancellationToken::new(),
    )
    .await
    .expect("refresh");
    assert!(result.errors.is_empty(), "errors: {:?}", result.errors);

    // Offline host start restores the personalized OpenRouter model and pricing.
    let mut options = HostOptions::new(work, agent_dir, Arc::new(ovo_session::SystemSources));
    options.session.mode = SessionMode::InMemory;
    let runtime = start(options, Arc::new(ovo_tools::LocalExecutor::new()), |_| {})
        .await
        .expect("host start");
    let chat = runtime.session().models().get_models(Some("openrouter"));
    assert_eq!(chat.len(), 1);
    let model = chat.first().expect("personalized model");
    assert_eq!(model.id, kept);
    assert_eq!(model.context_window, 42_000);
    assert_eq!(model.max_tokens, 2_048);
    assert!((model.cost.input - 4.0).abs() < f64::EPSILON);
    runtime.dispose().await;
}
