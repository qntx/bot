//! Replay pi's resolution, interruption and competing-write schedules.

use super::oauth_rotation_rig::{PROVIDER, Rig, resolved_access};
use super::oauth_rotation_support::{Exchange, NOW, access_of, oauth_credential};
use super::*;

#[derive(serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Next {
    Repeat,
    Restart,
    Delete,
    Switch,
}

#[derive(serde::Deserialize)]
struct Schedule {
    name: String,
    remaining: Option<u32>,
    next: Next,
    stop: bool,
    expected: Value,
}

/// parity: AI-AUTH-OAUTH
pub(super) async fn replay() {
    for case in ovo_testkit::support::vector_cases("vectors/ai/auth-oauth.json") {
        let schedule: Schedule = serde_json::from_value(case).unwrap();
        let actual = run(&schedule).await;
        assert_eq!(actual, schedule.expected, "{}", schedule.name);
    }
}

async fn run(schedule: &Schedule) -> Value {
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let step = if schedule.stop {
        Exchange::Gated {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }
    } else {
        Exchange::Rotate
    };
    let rig = Rig::new(vec![step]);
    if let Some(remaining) = schedule.remaining {
        rig.seed(NOW + f64::from(remaining)).await;
    }
    let first = if schedule.stop {
        let signal = CancellationToken::new();
        let options = AuthResolutionOverrides {
            signal: Some(signal.clone()),
            ..AuthResolutionOverrides::default()
        };
        let request = rig.models.get_auth(ProviderOrModel::Id(PROVIDER), &options);
        tokio::pin!(request);
        tokio::select! {
            () = entered.notified() => signal.cancel(),
            result = &mut request => panic!("expected in-flight rotation: {result:?}"),
        }
        assert_eq!(
            request.await.unwrap_err().to_string(),
            "This operation was aborted"
        );
        Some(String::from("stopped"))
    } else {
        resolved_access(rig.resolve().await.unwrap())
    };
    let mutation = async {
        match schedule.next {
            Next::Delete => rig.models.logout(PROVIDER).await.unwrap(),
            Next::Switch => rig
                .models
                .login(
                    PROVIDER,
                    Credential::OAuth(oauth_credential("other", "synthetic", NOW + 3_600_000.0)),
                )
                .await
                .unwrap(),
            Next::Repeat | Next::Restart => {
                rig.store
                    .modify(PROVIDER, Box::new(|_| Box::pin(async { Ok(None) })))
                    .await
                    .unwrap();
            }
        }
    };
    tokio::pin!(mutation);
    if schedule.stop {
        assert!(
            futures::poll!(&mut mutation).is_pending(),
            "write overtook rotation"
        );
        release.notify_one();
    }
    mutation.await;
    let stored = match rig.store.read(PROVIDER).await.unwrap() {
        Some(Credential::OAuth(token)) => Some(access_of(&token)),
        None => None,
        _ => panic!("unexpected credential kind"),
    };
    let restarted;
    let models = if matches!(schedule.next, Next::Restart) {
        restarted = Rig::with_store(Vec::new(), Arc::clone(&rig.store));
        &restarted
    } else {
        &rig
    };
    let repeat = resolved_access(models.resolve().await.unwrap());
    let exchanges = rig.scripted.count()
        + if matches!(schedule.next, Next::Restart) {
            models.scripted.count()
        } else {
            0
        };
    json!({"first": first, "stored": stored, "repeat": repeat, "exchanges": exchanges})
}
