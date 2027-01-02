// Ported from earendil-works/pi packages/coding-agent/src/package-manager-cli.ts (MIT).
//! CLI `update --models` command handler (isolated here for future `auth` subcommands).

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use ovo_ai::models_error::ModelsErrorCode;
use tokio_util::sync::CancellationToken;

use crate::app::{stderr_line, stdout_write};

const UPDATE_MODELS_USAGE: &str = "Usage: ovo update --models";
const UPDATE_MODELS_TIMEOUT: Duration = Duration::from_secs(15);

pub(crate) async fn run_update(
    args: &[String],
    agent: &ovo_config::AgentDir,
    cwd: &Path,
) -> ExitCode {
    let mut models = false;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                stdout_write(&format!(
                    "ovo update --models\n\nRefresh remote model catalogs and write models-store.json.\n\n{UPDATE_MODELS_USAGE}\n"
                ));
                return ExitCode::SUCCESS;
            }
            "--models" => models = true,
            "--self" | "--extensions" | "--all" | "--extension" => {
                stderr_line(&format!(
                    "Error: --models cannot be combined with {arg} (only --models is supported)"
                ));
                stderr_line(UPDATE_MODELS_USAGE);
                return ExitCode::from(1);
            }
            other if other.starts_with('-') => {
                stderr_line(&format!("Error: Unknown option {other}"));
                stderr_line(UPDATE_MODELS_USAGE);
                return ExitCode::from(1);
            }
            other => {
                stderr_line(&format!("Error: Unexpected argument {other}"));
                stderr_line(UPDATE_MODELS_USAGE);
                return ExitCode::from(1);
            }
        }
    }
    if !models {
        stderr_line("Error: Only `ovo update --models` is supported by ovo yet.");
        stderr_line(UPDATE_MODELS_USAGE);
        return ExitCode::from(1);
    }

    #[cfg(feature = "test-faux")]
    let catalog_base_url = std::env::var("OVO_TEST_CATALOG_BASE_URL").ok();
    #[cfg(not(feature = "test-faux"))]
    let catalog_base_url: Option<String> = None;

    let token = CancellationToken::new();
    let refresh_token = token.clone();
    let refresh = ovo_host::refresh_model_catalogs(agent, cwd, catalog_base_url, refresh_token);
    let outcome = tokio::time::timeout(UPDATE_MODELS_TIMEOUT, refresh).await;
    let result = match outcome {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            stderr_line(&format!("Error: {error}"));
            return ExitCode::from(1);
        }
        Err(_) => {
            token.cancel();
            stderr_line("Error: Model catalog refresh timed out.");
            return ExitCode::from(1);
        }
    };
    if result.aborted {
        stderr_line("Error: Model catalog refresh timed out.");
        return ExitCode::from(1);
    }
    let mut errors: Vec<(String, ovo_ai::models_error::ModelsError)> =
        result.errors.into_iter().collect();
    errors.sort_by(|left, right| left.0.cmp(&right.0));
    let mut failures = Vec::new();
    for (provider, error) in errors {
        if error.code == ModelsErrorCode::Oauth {
            stderr_line(&format!(
                "Warning: skipped model catalog for {provider}: {error}\nLog in again with `ovo auth login {provider}` to refresh it."
            ));
        } else {
            failures.push(format!("{provider}: {error}"));
        }
    }
    if !failures.is_empty() {
        stderr_line(&format!(
            "Error: Could not refresh model catalogs: {}",
            failures.join("; ")
        ));
        return ExitCode::from(1);
    }
    stdout_write("Model catalogs refreshed\n");
    ExitCode::SUCCESS
}
