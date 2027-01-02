// Ported from earendil-works/pi packages/coding-agent/src/cli/auth-check.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/cli/auth-command.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/cli/auth-login.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/cli/auth-logout.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/cli/credential-print.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/provider-matching.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/package-manager-cli.ts (MIT).
//! CLI `update --models` and `auth` subcommand handlers.

use std::collections::BTreeMap;
use std::io::IsTerminal as _;
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_ai::auth::resolve::AuthResolutionOverrides;
use ovo_ai::auth::types::{
    AuthEvent, AuthInteraction, AuthPrompt, AuthPromptKind, AuthResult, AuthSelectOption,
    Credential, LoginOptions,
};
use ovo_ai::models::AuthType;
use ovo_ai::models_error::{ModelsError, ModelsErrorCode};
use ovo_ai::provider::Provider;
use ovo_config::APP_NAME;
use ovo_host::AuthPurpose;
use secrecy::ExposeSecret as _;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::app::{stderr_line, stdout_write};
use crate::args::{DiagnosticKind, parse_args};
use crate::auth_terminal::{
    display_url, open_browser, read_question, read_secret, replace_control_characters, web_url,
};

const UPDATE_MODELS_USAGE: &str = "Usage: ovo update --models";
const AUTH_LOGIN_USAGE: &str = "ovo auth login <provider> [--api-key] [--no-browser]";
const AUTH_LOGOUT_USAGE: &str = "ovo auth logout <provider>";
const UPDATE_MODELS_TIMEOUT: Duration = Duration::from_secs(15);
const AUTH_COMMAND_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_BEARER_TOKEN_MIN_EXPIRY_MS: u64 = 30 * 60_000;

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

    let catalog_base_url = test_catalog_base_url();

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
    let mut errors: Vec<(String, ModelsError)> = result.errors.into_iter().collect();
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuthCommandKind {
    Check,
    ApiKey,
    BearerToken,
}

impl AuthCommandKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Check => "auth check",
            Self::ApiKey => "auth print-api-key",
            Self::BearerToken => "auth print-bearer-token",
        }
    }
}

struct ParsedAuthCommand {
    kind: AuthCommandKind,
    args: Vec<String>,
    json: bool,
    credentials: bool,
    no_refresh: bool,
    min_expiry_ms: Option<u64>,
}

struct AuthTarget {
    provider: Option<String>,
    model: Option<String>,
}

struct CheckResult {
    status: &'static str,
    provider: String,
    reason: Option<&'static str>,
    auth_type: Option<&'static str>,
}

impl CheckResult {
    const fn invalid(provider: String) -> Self {
        Self {
            status: "invalid",
            provider,
            reason: Some("invalid_state"),
            auth_type: None,
        }
    }

    const fn not_ready(provider: String, reason: &'static str) -> Self {
        Self {
            status: "not_ready",
            provider,
            reason: Some(reason),
            auth_type: None,
        }
    }

    const fn ready(provider: String, auth_type: &'static str) -> Self {
        Self {
            status: "ready",
            provider,
            reason: None,
            auth_type: Some(auth_type),
        }
    }

    const fn exit_code(&self) -> u8 {
        match self.status.as_bytes() {
            b"ready" => 0,
            b"not_ready" => 1,
            _ => 2,
        }
    }

    fn to_json(&self, credential: Option<&str>) -> String {
        let mut map = Map::new();
        map.insert(String::from("status"), Value::from(self.status));
        map.insert(String::from("provider"), Value::from(self.provider.clone()));
        if let Some(reason) = self.reason {
            map.insert(String::from("reason"), Value::from(reason));
        }
        if let Some(auth_type) = self.auth_type {
            map.insert(String::from("authType"), Value::from(auth_type));
        }
        if let Some(credential) = credential {
            map.insert(String::from("credentials"), Value::from(credential));
        }
        ovo_ai::json::to_string(&Value::Object(map))
            .unwrap_or_else(|_| String::from(r#"{"status":"invalid","reason":"invalid_state"}"#))
    }
}

fn is_auth_help(args: &[String]) -> bool {
    args.is_empty()
        || args.first().map(String::as_str) == Some("help")
        || args.iter().any(|arg| arg == "--help" || arg == "-h")
}

fn auth_help_text() -> String {
    format!(
        "Usage:\n\
         \x20 {APP_NAME} auth login <provider> [--api-key] [--no-browser]\n\
         \x20 {APP_NAME} auth logout <provider>\n\
         \x20 {APP_NAME} auth print-api-key [--provider <provider>] [--model <model>]\n\
         \x20 {APP_NAME} auth print-bearer-token [--provider <provider>] [--model <model>] [--min-expiry <duration>]\n\
         \x20 {APP_NAME} auth check [--provider <provider>] [--model <model>] [--json] [--credentials] [--no-refresh]\n\
         \n\
         Log in to and out of model providers, print their credentials for external clients, or check that they are ready.\n\
         Credentials are stored in auth.json in your agent directory.\n\
         \n\
         Commands:\n\
         \x20 login <provider>        Sign in with an account in the browser, or save an API key, then exit\n\
         \x20 logout <provider>       Remove the stored credentials; environment variables and models.json stay\n\
         \x20 print-api-key           Print the resolved API key\n\
         \x20 print-bearer-token      Print a resolved OAuth bearer token (refreshes if expired)\n\
         \x20 check                   Print ready, not_ready, or invalid; exit with 0, 1, or 2\n\
         \n\
         Options for print-api-key, print-bearer-token, and check (at least one is required):\n\
         \x20 --provider <provider>   Resolve credentials for a provider\n\
         \x20 --model <model>         Resolve credentials from a model\n\
         \n\
         Options for login:\n\
         \x20 --api-key               Save an API key instead of signing in with an account\n\
         \x20 --no-browser            Do not open a browser; use another sign-in method, e.g. device code\n\
         \n\
         Other options:\n\
         \x20 --min-expiry <duration> Minimum remaining token lifetime for print-bearer-token, e.g. 30m or 1h\n\
         \x20 --json                  Print the check result as JSON\n\
         \x20 --credentials           Emit the credential from check, or include it in JSON output\n\
         \x20 --no-refresh            Do not refresh expired OAuth credentials during check\n"
    )
}

fn parse_min_expiry_ms(value: &str) -> Result<u64, String> {
    let digits_end = value.bytes().take_while(u8::is_ascii_digit).count();
    if digits_end == 0 || digits_end == value.len() {
        return Err(String::from(
            "--min-expiry must use a duration such as 30m or 1h",
        ));
    }
    let (digits, unit) = value.split_at(digits_end);
    let amount = digits
        .parse::<u64>()
        .map_err(|_| String::from("--min-expiry must use a duration such as 30m or 1h"))?;
    let multiplier = match unit.to_ascii_lowercase().as_str() {
        "ms" => 1_u64,
        "s" => 1_000_u64,
        "m" => 60_000_u64,
        "h" => 3_600_000_u64,
        _ => {
            return Err(String::from(
                "--min-expiry must use a duration such as 30m or 1h",
            ));
        }
    };
    amount
        .checked_mul(multiplier)
        .ok_or_else(|| String::from("--min-expiry duration is too large"))
}

fn parse_auth_command(args: &[String]) -> Result<ParsedAuthCommand, String> {
    let (first, rest) = args.split_first().ok_or_else(|| {
        format!(
            "Unknown auth command \"\". Use \"{APP_NAME} auth login\", \"{APP_NAME} auth logout\", \"{APP_NAME} auth print-api-key\", \"{APP_NAME} auth print-bearer-token\", or \"{APP_NAME} auth check\"."
        )
    })?;
    let kind = match first.as_str() {
        "check" => AuthCommandKind::Check,
        "print-api-key" => AuthCommandKind::ApiKey,
        "print-bearer-token" => AuthCommandKind::BearerToken,
        other => {
            return Err(format!(
                "Unknown auth command \"{other}\". Use \"{APP_NAME} auth login\", \"{APP_NAME} auth logout\", \"{APP_NAME} auth print-api-key\", \"{APP_NAME} auth print-bearer-token\", or \"{APP_NAME} auth check\"."
            ));
        }
    };
    let mut command_args = Vec::new();
    let mut json = false;
    let mut credentials = false;
    let mut no_refresh = false;
    let mut min_expiry_ms = None;
    let mut index = 0;
    while let Some(arg) = rest.get(index) {
        index += 1;
        match arg.as_str() {
            "--min-expiry" => {
                if kind != AuthCommandKind::BearerToken {
                    return Err(String::from(
                        "--min-expiry is only supported by print-bearer-token",
                    ));
                }
                let value = rest.get(index).ok_or_else(|| {
                    String::from("--min-expiry must use a duration such as 30m or 1h")
                })?;
                index += 1;
                min_expiry_ms = Some(parse_min_expiry_ms(value)?);
            }
            "--json" | "--credentials" | "--no-refresh" => {
                if kind != AuthCommandKind::Check {
                    return Err(format!("{arg} is only supported by auth check"));
                }
                match arg.as_str() {
                    "--json" => json = true,
                    "--credentials" => credentials = true,
                    _ => no_refresh = true,
                }
            }
            _ => command_args.push(arg.clone()),
        }
    }
    Ok(ParsedAuthCommand {
        kind,
        args: command_args,
        json,
        credentials,
        no_refresh,
        min_expiry_ms,
    })
}

fn validate_auth_target(
    parsed: &crate::args::Args,
    kind: AuthCommandKind,
) -> Result<AuthTarget, String> {
    if let Some(flag) = parsed.unknown_flags.first() {
        return Err(format!(
            "Unknown option --{} for \"{}\".",
            flag.name,
            kind.name()
        ));
    }
    if parsed
        .diagnostics
        .iter()
        .any(|diag| diag.kind == DiagnosticKind::Error)
    {
        return Err(parsed
            .diagnostics
            .iter()
            .filter(|diag| diag.kind == DiagnosticKind::Error)
            .map(|diag| diag.message.as_str())
            .collect::<Vec<_>>()
            .join("\n"));
    }
    if parsed.api_key.is_some() || !parsed.messages.is_empty() || !parsed.file_args.is_empty() {
        return Err(String::from(
            "Auth commands only accept --provider and --model",
        ));
    }
    let provider = parsed
        .provider
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let model = parsed
        .model
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    if provider.is_none() && model.is_none() {
        return Err(if kind == AuthCommandKind::Check {
            String::from("Auth checks require --provider <provider> or --model <model>")
        } else {
            String::from("Credential printing requires --provider <provider> or --model <model>")
        });
    }
    Ok(AuthTarget { provider, model })
}

fn extract_auth_credential(auth: Option<&AuthResult>) -> Option<String> {
    let auth = auth?;
    if let Some(key) = &auth.auth.api_key {
        let value = key.expose_secret();
        if !value.is_empty() {
            return Some(value.to_owned());
        }
    }
    let header = auth
        .auth
        .headers
        .as_ref()?
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))?
        .1
        .as_str()?;
    let trimmed = header.trim();
    let (scheme, token) = trimmed.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_owned())
}

async fn resolve_check_provider(
    target: &AuthTarget,
    models: &ovo_ai::models::Models,
) -> Result<String, String> {
    if let Some(cli_model) = &target.model {
        let resolved = ovo_harness::model::resolve_cli_model(
            models,
            target.provider.as_deref(),
            cli_model,
            None,
            false,
        )
        .await
        .map_err(|error| error.to_string())?;
        return Ok(resolved.model.provider.to_string());
    }
    target
        .provider
        .clone()
        .ok_or_else(|| String::from("Unable to resolve an auth provider"))
}

async fn run_auth_check(
    command: &ParsedAuthCommand,
    target: &AuthTarget,
    agent: &ovo_config::AgentDir,
    cwd: &Path,
) -> ExitCode {
    let purpose = if command.no_refresh {
        AuthPurpose::CheckReadOnly
    } else {
        AuthPurpose::CheckRefresh
    };
    let fallback_provider = target
        .provider
        .clone()
        .or_else(|| target.model.clone())
        .unwrap_or_default();
    let (mut result, credential) =
        match ovo_host::build_auth_models(purpose, agent, cwd, None).await {
            Ok(auth_models) => check_with_models(command, target, &auth_models).await,
            Err(_) => (CheckResult::invalid(fallback_provider), None),
        };
    if command.credentials && result.status == "ready" && credential.is_none() {
        result = CheckResult::not_ready(result.provider, "credential_not_available");
    }
    let output = if command.json {
        result.to_json(credential.as_deref())
    } else if let Some(secret) = credential {
        secret
    } else {
        result.status.to_owned()
    };
    stdout_write(&format!("{output}\n"));
    ExitCode::from(result.exit_code())
}

async fn check_with_models(
    command: &ParsedAuthCommand,
    target: &AuthTarget,
    auth_models: &ovo_host::AuthModels,
) -> (CheckResult, Option<String>) {
    let fallback_provider = target
        .provider
        .clone()
        .or_else(|| target.model.clone())
        .unwrap_or_default();
    let Ok(provider) = resolve_check_provider(target, &auth_models.models).await else {
        return (CheckResult::invalid(fallback_provider), None);
    };
    if auth_models.models_error.is_some() {
        return (CheckResult::invalid(provider), None);
    }
    if auth_models.models.get_provider(&provider).is_none() {
        return (CheckResult::not_ready(provider, "provider_not_found"), None);
    }
    let auth = match auth_models.models.check_auth(&provider).await {
        Ok(Some(auth)) => auth,
        Ok(None) => {
            return (
                CheckResult::not_ready(provider, "credentials_not_configured"),
                None,
            );
        }
        Err(_) => return (CheckResult::invalid(provider), None),
    };
    let signal = CancellationToken::new();
    let overrides = AuthResolutionOverrides {
        signal: Some(signal),
        ..AuthResolutionOverrides::default()
    };
    if !command.no_refresh {
        match auth_models
            .models
            .get_auth(ovo_ai::models::ProviderOrModel::Id(&provider), &overrides)
            .await
        {
            Ok(Some(_)) => {}
            Ok(None) => {
                return (
                    CheckResult::not_ready(provider, "credentials_not_configured"),
                    None,
                );
            }
            Err(_) => return (CheckResult::invalid(provider), None),
        }
    }
    let credential = if command.credentials {
        get_check_credential(&provider, auth_models, !command.no_refresh, &overrides).await
    } else {
        None
    };
    (CheckResult::ready(provider, auth.kind.as_str()), credential)
}

async fn get_check_credential(
    provider_id: &str,
    auth_models: &ovo_host::AuthModels,
    refresh: bool,
    overrides: &AuthResolutionOverrides,
) -> Option<String> {
    let stored = auth_models.credentials.read(provider_id).await.ok()?;
    if !refresh && let Some(Credential::OAuth(oauth)) = stored {
        let access = oauth.access.expose_secret();
        return (!access.is_empty()).then(|| access.to_owned());
    }
    let resolved = auth_models
        .models
        .get_auth(ovo_ai::models::ProviderOrModel::Id(provider_id), overrides)
        .await
        .ok()?;
    extract_auth_credential(resolved.as_ref())
}

async fn resolve_credential_for_print(
    command: &ParsedAuthCommand,
    target: &AuthTarget,
    auth_models: &ovo_host::AuthModels,
    signal: &CancellationToken,
) -> Result<String, String> {
    let models = &auth_models.models;
    let credential_types: BTreeMap<String, &'static str> = models
        .list_credentials()
        .await
        .map_err(|_| String::from("Failed to read stored credentials"))?
        .into_iter()
        .map(|info| (info.provider_id, info.type_))
        .collect();
    let candidates = collect_print_candidates(target, models, &credential_types).await?;
    let min_expiry_ms = (command.kind == AuthCommandKind::BearerToken).then(|| {
        command
            .min_expiry_ms
            .unwrap_or(DEFAULT_BEARER_TOKEN_MIN_EXPIRY_MS)
    });
    let mut matches: Vec<(String, String)> = Vec::new();
    for (provider_id, model) in &candidates {
        let stored_type = credential_types.get(provider_id).copied();
        if command.kind == AuthCommandKind::ApiKey && stored_type == Some("oauth") {
            continue;
        }
        if command.kind == AuthCommandKind::BearerToken && stored_type != Some("oauth") {
            continue;
        }
        let overrides = AuthResolutionOverrides {
            min_oauth_validity_ms: min_expiry_ms,
            signal: Some(signal.clone()),
            ..AuthResolutionOverrides::default()
        };
        let resolved = match model {
            Some(chat_model) => {
                let any = ovo_ai::types::model::AnyModel::Chat(Box::new(chat_model.clone()));
                models
                    .get_auth(ovo_ai::models::ProviderOrModel::Model(&any), &overrides)
                    .await
            }
            None => {
                models
                    .get_auth(ovo_ai::models::ProviderOrModel::Id(provider_id), &overrides)
                    .await
            }
        }
        .map_err(|error| {
            if command.kind == AuthCommandKind::BearerToken {
                format!("Failed to resolve OAuth bearer token for \"{provider_id}\"")
            } else {
                format!("Failed to resolve API key for \"{provider_id}\": {error}")
            }
        })?;
        if let Some(value) = extract_auth_credential(resolved.as_ref()) {
            matches.push((provider_id.clone(), value));
        }
    }
    if matches.len() == 1 {
        return Ok(matches.remove(0).1);
    }
    if matches.is_empty() {
        let provider_id = candidates.first().map(|(id, _)| id.as_str());
        let stored_type = provider_id.and_then(|id| credential_types.get(id).copied());
        if target.provider.is_some()
            && command.kind == AuthCommandKind::ApiKey
            && stored_type == Some("oauth")
        {
            return Err(format!(
                "Provider \"{}\" is configured with OAuth, not an API key",
                provider_id.unwrap_or_default()
            ));
        }
        if target.provider.is_some()
            && command.kind == AuthCommandKind::BearerToken
            && stored_type != Some("oauth")
        {
            return Err(format!(
                "Provider \"{}\" is not configured with an OAuth bearer token",
                provider_id.unwrap_or_default()
            ));
        }
        let kind_label = if command.kind == AuthCommandKind::ApiKey {
            "API key"
        } else {
            "OAuth bearer token"
        };
        return Err(format!("No usable {kind_label} is configured"));
    }
    let ids = matches
        .iter()
        .map(|(provider_id, _)| provider_id.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "Multiple configured providers matched ({ids}). Specify --provider."
    ))
}

async fn collect_print_candidates(
    target: &AuthTarget,
    models: &ovo_ai::models::Models,
    credential_types: &BTreeMap<String, &'static str>,
) -> Result<Vec<(String, Option<ovo_ai::types::model::Model>)>, String> {
    if let Some(cli_provider) = &target.provider {
        let Some(provider) = models.get_provider(cli_provider) else {
            return Err(format!(
                "Unknown provider \"{cli_provider}\". Use --list-models to see available providers."
            ));
        };
        if let Some(cli_model) = &target.model {
            let resolved = ovo_harness::model::resolve_cli_model(
                models,
                Some(provider.id()),
                cli_model,
                None,
                false,
            )
            .await
            .map_err(|error| error.to_string())?;
            return Ok(vec![(provider.id().to_owned(), Some(resolved.model))]);
        }
        return Ok(vec![(provider.id().to_owned(), None)]);
    }
    let cli_model = target.model.as_deref().unwrap_or_default();
    let all_models = models.get_models(None);
    let mut candidates = Vec::new();
    for provider in models.get_providers() {
        let id = provider.id();
        let configured = credential_types.contains_key(id)
            || models.check_auth(id).await.ok().flatten().is_some();
        if !configured {
            continue;
        }
        if let Some(model) =
            ovo_harness::model::resolve_model_reference_for_provider(&all_models, id, cli_model)
        {
            candidates.push((id.to_owned(), Some(model)));
        }
    }
    if candidates.is_empty() {
        return Err(format!(
            "Model \"{cli_model}\" not found. Use --list-models to see available models."
        ));
    }
    Ok(candidates)
}

fn test_catalog_base_url() -> Option<String> {
    #[cfg(feature = "test-faux")]
    {
        std::env::var("OVO_TEST_CATALOG_BASE_URL").ok()
    }
    #[cfg(not(feature = "test-faux"))]
    {
        None
    }
}

pub(crate) async fn run_auth(
    args: &[String],
    agent: &ovo_config::AgentDir,
    cwd: &Path,
) -> ExitCode {
    if is_auth_help(args) {
        stdout_write(&auth_help_text());
        return ExitCode::SUCCESS;
    }
    match args
        .split_first()
        .map(|(first, rest)| (first.as_str(), rest))
    {
        Some(("login", rest)) => {
            let offline_flag = rest.iter().any(|arg| arg.as_str() == "--offline");
            let filtered: Vec<String> = rest
                .iter()
                .filter(|arg| arg.as_str() != "--offline")
                .cloned()
                .collect();
            return run_auth_login(&filtered, agent, cwd, crate::app::is_offline(offline_flag))
                .await;
        }
        Some(("logout", rest)) => {
            let filtered: Vec<String> = rest
                .iter()
                .filter(|arg| arg.as_str() != "--offline")
                .cloned()
                .collect();
            return run_auth_logout(&filtered, agent, cwd).await;
        }
        _ => {}
    }
    let command = match parse_auth_command(args) {
        Ok(command) => command,
        Err(message) => {
            stderr_line(&format!("Error: {message}"));
            return ExitCode::from(1);
        }
    };
    let parsed = parse_args(&command.args);
    let target = match validate_auth_target(&parsed, command.kind) {
        Ok(target) => target,
        Err(message) => {
            stderr_line(&format!("Error: {message}"));
            return ExitCode::from(1);
        }
    };
    if command.kind == AuthCommandKind::Check {
        return run_auth_check(&command, &target, agent, cwd).await;
    }
    let token = CancellationToken::new();
    let cancel = token.clone();
    let work = async {
        let auth_models = ovo_host::build_auth_models(AuthPurpose::Print, agent, cwd, None)
            .await
            .map_err(|error| error.to_string())?;
        resolve_credential_for_print(&command, &target, &auth_models, &cancel).await
    };
    match tokio::time::timeout(AUTH_COMMAND_TIMEOUT, work).await {
        Ok(Ok(secret)) => {
            stdout_write(&format!("{secret}\n"));
            ExitCode::SUCCESS
        }
        Ok(Err(message)) => {
            stderr_line(&format!("Error: {message}"));
            ExitCode::from(1)
        }
        Err(_) => {
            token.cancel();
            stderr_line("Error: Credential resolution timed out.");
            ExitCode::from(1)
        }
    }
}

struct LoginRequest {
    provider_ref: String,
    api_key: bool,
    browser: bool,
}

fn parse_login_request(args: &[String]) -> Result<LoginRequest, String> {
    let usage = || format!("Usage: {AUTH_LOGIN_USAGE}");
    let mut provider_ref = String::new();
    let mut api_key = false;
    let mut browser = true;
    for arg in args {
        match arg.as_str() {
            "--api-key" => api_key = true,
            "--no-browser" => browser = false,
            other if other.starts_with('-') || !provider_ref.is_empty() => return Err(usage()),
            other => other.clone_into(&mut provider_ref),
        }
    }
    if provider_ref.is_empty() {
        return Err(usage());
    }
    if api_key && !browser {
        return Err(String::from(
            "--no-browser only applies to account sign-in; omit it with --api-key.",
        ));
    }
    Ok(LoginRequest {
        provider_ref,
        api_key,
        browser,
    })
}

fn find_matching_provider(
    providers: &[Arc<dyn Provider>],
    provider_ref: &str,
) -> Option<Arc<dyn Provider>> {
    let normalized = provider_ref.trim().to_lowercase();
    if normalized.is_empty() {
        return None;
    }
    providers
        .iter()
        .find(|provider| {
            provider.id().to_lowercase() == normalized
                || provider.name().to_lowercase() == normalized
        })
        .cloned()
}

fn select_auth_type(provider: &dyn Provider, api_key: bool) -> Result<AuthType, String> {
    let auth = provider.auth();
    let has_api_key_login = auth.api_key.as_ref().is_some_and(|m| m.login.is_some());
    if !api_key && auth.oauth.is_some() {
        return Ok(AuthType::OAuth);
    }
    if has_api_key_login {
        return Ok(AuthType::ApiKey);
    }
    if api_key && auth.oauth.is_some() {
        return Err(format!(
            "{} has no API key login. Omit --api-key to sign in.",
            provider.name()
        ));
    }
    let method = auth
        .api_key
        .as_ref()
        .map_or("ambient credentials", |m| m.name.as_str());
    Err(format!(
        "{} is configured outside {APP_NAME} ({method}).",
        provider.name()
    ))
}

#[derive(Clone, Copy)]
enum MethodChoice {
    Ask,
    Browser,
    Other,
}

struct CliLoginInteraction {
    provider_id: String,
    browser: bool,
    method_choice: MethodChoice,
    signal: CancellationToken,
    skipped_methods: Mutex<Vec<String>>,
}

impl CliLoginInteraction {
    fn select_method(
        &self,
        message: String,
        options: Vec<AuthSelectOption>,
        signal: CancellationToken,
    ) -> ovo_ai::provider::BoxFuture<'_, Result<String, ModelsError>> {
        Box::pin(async move {
            let Some((first, others)) = options.split_first() else {
                return Err(ModelsError::new(
                    ModelsErrorCode::Auth,
                    "No sign-in methods available",
                ));
            };
            match self.method_choice {
                MethodChoice::Ask => {
                    select_in_terminal(&message, &options, signal, self.signal.clone()).await
                }
                MethodChoice::Browser => {
                    *self
                        .skipped_methods
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        others.iter().map(|option| option.label.clone()).collect();
                    Ok(first.id.clone())
                }
                MethodChoice::Other => match others {
                    [] => Ok(first.id.clone()),
                    [only] => {
                        stdout_write(&format!("{message} {}\n", only.label));
                        Ok(only.id.clone())
                    }
                    more => select_in_terminal(&message, more, signal, self.signal.clone()).await,
                },
            }
        })
    }

    fn notify_auth_url(&self, url: &str, instructions: Option<&str>) {
        stdout_write(&format!(
            "Open this URL to sign in:\n  {}\n",
            display_url(url)
        ));
        if let Some(instructions) = instructions {
            stdout_write(&format!("{instructions}\n"));
        }
        if self.browser
            && let Some(target) = web_url(url)
        {
            open_browser(&target);
        }
        let skipped = self
            .skipped_methods
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let rerun = format!(
            "\"{APP_NAME} auth login {} --no-browser\"",
            self.provider_id
        );
        match skipped.as_slice() {
            [] => {}
            [only] => stdout_write(&format!("To use \"{only}\" instead, run {rerun}\n")),
            many => {
                let labels = many
                    .iter()
                    .map(|label| format!("\"{label}\""))
                    .collect::<Vec<_>>()
                    .join(", ");
                stdout_write(&format!(
                    "Other sign-in methods: {labels}. Run {rerun} to choose one.\n"
                ));
            }
        }
    }
}

impl AuthInteraction for CliLoginInteraction {
    fn signal(&self) -> CancellationToken {
        self.signal.clone()
    }

    fn prompt(
        &self,
        prompt: AuthPrompt,
    ) -> ovo_ai::provider::BoxFuture<'_, Result<String, ModelsError>> {
        let combined = prompt.signal.map_or_else(
            || self.signal.clone(),
            |prompt_signal| self.signal.child_token().tap_cancel(prompt_signal),
        );
        Box::pin(async move {
            match prompt.kind {
                AuthPromptKind::Select { message, options } => {
                    self.select_method(message, options, combined).await
                }
                AuthPromptKind::Secret {
                    message,
                    placeholder,
                } => {
                    let suffix = placeholder.map_or_default(|text| format!(" ({text})"));
                    let prompt_text = format!("{message}{suffix}: ");
                    read_secret(&prompt_text, combined, self.signal.clone())
                        .await
                        .map_err(|err| ModelsError::new(ModelsErrorCode::Auth, err))
                }
                AuthPromptKind::Text {
                    message,
                    placeholder,
                }
                | AuthPromptKind::ManualCode {
                    message,
                    placeholder,
                } => {
                    let suffix = placeholder.map_or_default(|text| format!(" ({text})"));
                    let prompt_text = format!("{message}{suffix}: ");
                    read_question(&prompt_text, combined, self.signal.clone())
                        .await
                        .map_err(|err| ModelsError::new(ModelsErrorCode::Auth, err))
                }
                _ => Err(ModelsError::new(
                    ModelsErrorCode::Auth,
                    "Unsupported auth prompt kind",
                )),
            }
        })
    }

    fn notify(&self, event: AuthEvent) {
        match event {
            AuthEvent::AuthUrl { url, instructions } => {
                self.notify_auth_url(&url, instructions.as_deref());
            }
            AuthEvent::DeviceCode {
                user_code,
                verification_uri,
                open_browser_on_confirm,
                ..
            } => {
                stdout_write(&format!(
                    "Open {} and enter code: {user_code}\n",
                    display_url(&verification_uri)
                ));
                if self.browser
                    && open_browser_on_confirm
                    && let Some(target) = web_url(&verification_uri)
                {
                    open_browser(&target);
                }
                stdout_write("Waiting for authentication...\n");
            }
            AuthEvent::Info { message, links } => {
                stdout_write(&format!("{message}\n"));
                for link in links {
                    let prefix = link.label.map_or_default(|label| format!("{label}: "));
                    stdout_write(&format!("  {prefix}{}\n", display_url(&link.url)));
                }
            }
            AuthEvent::Progress { message } => {
                stdout_write(&format!("{message}\n"));
            }
            _ => {}
        }
    }
}

trait TokenCombine {
    fn tap_cancel(self, other: CancellationToken) -> Self;
}

impl TokenCombine for CancellationToken {
    fn tap_cancel(self, other: CancellationToken) -> Self {
        let linked = self.clone();
        tokio::spawn(async move {
            tokio::select! {
                () = other.cancelled() => linked.cancel(),
                () = linked.cancelled() => {}
            }
        });
        self
    }
}

async fn select_in_terminal(
    message: &str,
    options: &[AuthSelectOption],
    signal: CancellationToken,
    interrupt: CancellationToken,
) -> Result<String, ModelsError> {
    stdout_write(&format!("{message}\n"));
    for (index, option) in options.iter().enumerate() {
        let desc = option
            .description
            .as_deref()
            .map_or_default(|text| format!(" - {text}"));
        stdout_write(&format!("  {}. {}{desc}\n", index + 1, option.label));
    }
    loop {
        let answer = read_question(
            &format!("Select 1-{}: ", options.len()),
            signal.clone(),
            interrupt.clone(),
        )
        .await
        .map_err(|err| ModelsError::new(ModelsErrorCode::Auth, err))?;
        let trimmed = answer.trim();
        if let Ok(number) = trimmed.parse::<usize>()
            && number >= 1
            && let Some(option) = options.get(number - 1)
        {
            return Ok(option.id.clone());
        }
        stdout_write(&format!("Enter a number from 1 to {}.\n", options.len()));
    }
}

fn spawn_ctrl_c_listener(signal: CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            signal.cancel();
        }
    })
}

async fn run_auth_login(
    args: &[String],
    agent: &ovo_config::AgentDir,
    cwd: &Path,
    offline: bool,
) -> ExitCode {
    let request = match parse_login_request(args) {
        Ok(request) => request,
        Err(message) => {
            stderr_line(&message);
            return ExitCode::from(1);
        }
    };
    let auth_models = match ovo_host::build_auth_models(
        AuthPurpose::LoginLogout,
        agent,
        cwd,
        test_catalog_base_url(),
    )
    .await
    {
        Ok(models) => models,
        Err(error) => {
            stderr_line(&format!("Error: {error}"));
            return ExitCode::from(1);
        }
    };
    let providers = auth_models.models.get_providers();
    let Some(provider) = find_matching_provider(&providers, &request.provider_ref) else {
        let mut login_ids: Vec<&str> = providers
            .iter()
            .filter(|candidate| {
                let auth = candidate.auth();
                auth.oauth.is_some() || auth.api_key.as_ref().is_some_and(|m| m.login.is_some())
            })
            .map(|candidate| candidate.id())
            .collect();
        login_ids.sort_unstable();
        stderr_line(&format!(
            "Unknown provider \"{}\".",
            replace_control_characters(&request.provider_ref)
        ));
        stderr_line(&format!("Providers: {}", login_ids.join(", ")));
        return ExitCode::from(1);
    };
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        stderr_line(&format!(
            "\"{AUTH_LOGIN_USAGE}\" requires an interactive terminal"
        ));
        return ExitCode::from(1);
    }
    let auth_type = match select_auth_type(provider.as_ref(), request.api_key) {
        Ok(auth_type) => auth_type,
        Err(message) => {
            stderr_line(&message);
            return ExitCode::from(1);
        }
    };
    let signed_in_label = provider
        .auth()
        .oauth
        .as_ref()
        .and_then(|oauth| oauth.signed_in_label.clone())
        .unwrap_or_else(|| format!("Logged in to {}", provider.name()));
    let signal = CancellationToken::new();
    let ctrl_c = spawn_ctrl_c_listener(signal.clone());
    let method_choice = if auth_type == AuthType::ApiKey {
        MethodChoice::Ask
    } else if request.browser {
        MethodChoice::Browser
    } else {
        MethodChoice::Other
    };
    let interaction: Arc<dyn AuthInteraction> = Arc::new(CliLoginInteraction {
        provider_id: provider.id().to_owned(),
        browser: request.browser,
        method_choice,
        signal: signal.clone(),
        skipped_methods: Mutex::new(Vec::new()),
    });
    let device_agent = agent.clone();
    let device_cwd = cwd.to_path_buf();
    let mut login_options = LoginOptions::default();
    login_options.get_device_id = Some(Arc::new(move || {
        let mut settings = ovo_config::SettingsManager::load(&device_agent, &device_cwd, false);
        settings
            .device_id_or_create(|| uuid::Uuid::new_v4().to_string())
            .map_err(|error| error.to_string())
    }));
    let login_result = auth_models
        .models
        .login(provider.id(), auth_type, interaction, login_options)
        .await;
    if let Err(error) = login_result {
        ctrl_c.abort();
        let message = error.to_string();
        if signal.is_cancelled() || message == "Login cancelled" {
            stderr_line("Login cancelled.");
        } else {
            stderr_line(&format!(
                "Failed to log in to {}: {message}",
                provider.name()
            ));
        }
        return ExitCode::from(1);
    }
    let saved_label = if auth_type == AuthType::OAuth {
        signed_in_label
    } else {
        format!("Saved API key for {}", provider.name())
    };
    stdout_write(&format!(
        "{saved_label}. Credentials saved to {}\n",
        agent.auth_path().display()
    ));
    refresh_provider_catalog(provider.as_ref(), &auth_models.models, &signal, offline).await;
    ctrl_c.abort();
    // Extension point for post-login provider integration (e.g. Radius MCP config).
    ExitCode::SUCCESS
}

async fn refresh_provider_catalog(
    provider: &dyn Provider,
    models: &ovo_ai::models::Models,
    signal: &CancellationToken,
    offline: bool,
) {
    let refresh_signal = signal.child_token();
    let mut options = ovo_ai::models::ModelsRefreshOptions::default();
    options.providers = Some(vec![provider.id().to_owned()]);
    options.allow_network = Some(!offline);
    options.signal = Some(refresh_signal.clone());
    let outcome = tokio::select! {
        biased;
        () = signal.cancelled() => {
            refresh_signal.cancel();
            stdout_write(&format!(
                "Skipped the {} model catalog refresh; {APP_NAME} refreshes it on next start.\n",
                provider.name()
            ));
            return;
        }
        outcome = tokio::time::timeout(UPDATE_MODELS_TIMEOUT, models.refresh(options)) => outcome,
    };
    match outcome {
        Ok(result) if signal.is_cancelled() => {
            let _ = result;
            stdout_write(&format!(
                "Skipped the {} model catalog refresh; {APP_NAME} refreshes it on next start.\n",
                provider.name()
            ));
        }
        Ok(result) if result.aborted => {
            stdout_write(&format!(
                "The {} model catalog refresh timed out; {APP_NAME} refreshes it on next start.\n",
                provider.name()
            ));
        }
        Ok(result) if !result.errors.is_empty() => {
            stdout_write(&format!(
                "The {} model catalog could not be refreshed; {APP_NAME} retries on next start.\n",
                provider.name()
            ));
        }
        Err(_) => {
            refresh_signal.cancel();
            stdout_write(&format!(
                "The {} model catalog refresh timed out; {APP_NAME} refreshes it on next start.\n",
                provider.name()
            ));
        }
        Ok(_) => {}
    }
}

async fn run_auth_logout(args: &[String], agent: &ovo_config::AgentDir, cwd: &Path) -> ExitCode {
    let Some((provider_ref, rest)) = args.split_first() else {
        stderr_line(&format!("Usage: {AUTH_LOGOUT_USAGE}"));
        return ExitCode::from(1);
    };
    if provider_ref.starts_with('-') || !rest.is_empty() {
        stderr_line(&format!("Usage: {AUTH_LOGOUT_USAGE}"));
        return ExitCode::from(1);
    }
    let snapshot = match ovo_config::AuthStore::new(&agent.auth_path()).read_only_snapshot() {
        Ok(snapshot) => snapshot,
        Err(error) => {
            stderr_line(&format!("Could not read stored credentials: {error}"));
            return ExitCode::from(1);
        }
    };
    let stored = snapshot.list();
    let auth_models =
        match ovo_host::build_auth_models(AuthPurpose::LoginLogout, agent, cwd, None).await {
            Ok(models) => models,
            Err(error) => {
                stderr_line(&format!("Error: {error}"));
                return ExitCode::from(1);
            }
        };
    let provider = find_matching_provider(&auth_models.models.get_providers(), provider_ref);
    let target_id = provider
        .as_ref()
        .map_or(provider_ref.as_str(), |candidate| candidate.id());
    let credential = stored.iter().find(|item| item.provider_id == target_id);
    if provider.is_none() && credential.is_none() {
        let mut stored_ids: Vec<&str> = stored
            .iter()
            .map(|item| item.provider_id.as_str())
            .collect();
        stored_ids.sort_unstable();
        stderr_line(&format!(
            "Unknown provider \"{}\".",
            replace_control_characters(provider_ref)
        ));
        let listed = if stored_ids.is_empty() {
            String::from("none")
        } else {
            stored_ids.join(", ")
        };
        stderr_line(&format!("Stored credentials: {listed}"));
        return ExitCode::from(1);
    }
    let provider_name = provider
        .as_ref()
        .map_or(provider_ref.as_str(), |candidate| candidate.name());
    let Some(credential) = credential else {
        stdout_write(&format!(
            "No stored credentials for {provider_name}. Environment variables and models.json config are unchanged.\n"
        ));
        return ExitCode::SUCCESS;
    };
    let signal = CancellationToken::new();
    let result = tokio::time::timeout(
        AUTH_COMMAND_TIMEOUT,
        auth_models
            .models
            .logout(&credential.provider_id, Some(&signal)),
    )
    .await;
    match result {
        Ok(Ok(())) => {
            if credential.type_ == "oauth" {
                stdout_write(&format!("Logged out of {provider_name}.\n"));
            } else {
                stdout_write(&format!(
                    "Removed stored API key for {provider_name}. Environment variables and models.json config are unchanged.\n"
                ));
            }
            ExitCode::SUCCESS
        }
        Ok(Err(error)) => {
            stderr_line(&format!("Logout failed: {error}"));
            ExitCode::from(1)
        }
        Err(_) => {
            signal.cancel();
            stderr_line("Logout timed out.");
            ExitCode::from(1)
        }
    }
}
