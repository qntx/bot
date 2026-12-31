// Ported from earendil-works/pi packages/coding-agent/src/core/http-dispatcher.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/settings-defaults.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/settings-manager.ts (MIT).
//! Typed settings accessors.

use std::path::Path;

use ovo_ai::auth::{Env, env_get};
use ovo_ai::text::{js_number_from_str, js_trim};
use ovo_ai::types::model::ModelThinkingLevel;
use serde_json::{Map, Number, Value};

use super::{
    BranchSummarySettings, CacheWarmingMode, CompactionSettings, DefaultProjectTrust,
    PackageSource, ProviderRetrySettings, QuietStartup, RetrySettings, SessionShareDestination,
    SettingsManager, SettingsScope, SettingsValueError, SettingsWriteError, SteeringMode,
    Transport, bool_value, nested, number_value, object, strings,
};
use crate::paths;

fn string(document: &Map<String, Value>, key: &str) -> Option<String> {
    document.get(key).and_then(Value::as_str).map(str::to_owned)
}

pub(super) fn value_string(value: Option<&Value>) -> Option<String> {
    value.and_then(Value::as_str).map(str::to_owned)
}

pub(super) fn enum_value<T>(
    document: &Map<String, Value>,
    key: &str,
    parse: fn(&str) -> Option<T>,
    default: T,
) -> T {
    document
        .get(key)
        .and_then(Value::as_str)
        .and_then(parse)
        .unwrap_or(default)
}

fn thinking(text: &str) -> Option<ModelThinkingLevel> {
    match text {
        "off" => Some(ModelThinkingLevel::Off),
        "minimal" => Some(ModelThinkingLevel::Minimal),
        "low" => Some(ModelThinkingLevel::Low),
        "medium" => Some(ModelThinkingLevel::Medium),
        "high" => Some(ModelThinkingLevel::High),
        "xhigh" => Some(ModelThinkingLevel::Xhigh),
        "max" => Some(ModelThinkingLevel::Max),
        _ => None,
    }
}

#[expect(
    clippy::match_same_arms,
    reason = "future non-exhaustive levels use the disabled fallback"
)]
const fn thinking_name(level: ModelThinkingLevel) -> &'static str {
    match level {
        ModelThinkingLevel::Off => "off",
        ModelThinkingLevel::Minimal => "minimal",
        ModelThinkingLevel::Low => "low",
        ModelThinkingLevel::Medium => "medium",
        ModelThinkingLevel::High => "high",
        ModelThinkingLevel::Xhigh => "xhigh",
        ModelThinkingLevel::Max => "max",
        _ => "off",
    }
}

pub(super) fn number(value: Option<&Value>, default: f64) -> f64 {
    number_value(value).unwrap_or(default)
}

fn parse_timeout(value: Option<&Value>) -> Option<f64> {
    match value? {
        Value::String(text) => {
            let trimmed = js_trim(text);
            if trimmed.eq_ignore_ascii_case("disabled") {
                return Some(0.0);
            }
            if trimmed.is_empty() {
                return None;
            }
            let number = js_number_from_str(trimmed);
            (number.is_finite() && number >= 0.0).then_some(number.floor())
        }
        Value::Number(number) => number
            .as_f64()
            .filter(|number| number.is_finite() && *number >= 0.0)
            .map(f64::floor),
        _ => None,
    }
}

fn timeout_error(
    name: &str,
    value: Option<&Value>,
    default: Option<f64>,
) -> Result<Option<f64>, SettingsValueError> {
    if let Some(parsed) = parse_timeout(value) {
        return Ok(Some(parsed));
    }
    if let Some(value) = value {
        return Err(SettingsValueError::invalid(name, value, ""));
    }
    Ok(default)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the range and integer checks above make the conversion exact"
)]
fn non_negative_safe_integer(value: &Value) -> Option<u64> {
    let number = value.as_f64()?;
    (number.is_finite()
        && number.fract() == 0.0
        && (0.0..=9_007_199_254_740_991.0).contains(&number))
    .then_some(number.round_ties_even() as u64)
}

fn compaction_token(
    document: &Map<String, Value>,
    field: &str,
    model: Option<(&str, &str)>,
) -> Result<u64, SettingsValueError> {
    const EXPECT_INTEGER: &str = ". Expected a non-negative safe integer.";
    let compaction = object(document, "compaction");
    let ordinary = compaction.and_then(|object| object.get(field));
    if let Some(value) = ordinary.filter(|value| non_negative_safe_integer(value).is_none()) {
        return Err(SettingsValueError::invalid(
            &format!("compaction.{field}"),
            value,
            EXPECT_INTEGER,
        ));
    }
    let mut override_value = None;
    if let Some((provider, model_id)) = model {
        let key = format!("{provider}/{model_id}");
        let entry = compaction
            .and_then(|object| object.get("modelOverrides"))
            .and_then(Value::as_object)
            .and_then(|overrides| overrides.get(&key));
        if let Some(entry) = entry {
            let Some(entry_object) = entry.as_object() else {
                return Err(SettingsValueError::invalid(
                    &format!("compaction.modelOverrides[\"{key}\"]"),
                    entry,
                    ". Expected an object.",
                ));
            };
            override_value = entry_object.get(field);
            if let Some(value) =
                override_value.filter(|value| non_negative_safe_integer(value).is_none())
            {
                return Err(SettingsValueError::invalid(
                    &format!("compaction.modelOverrides[\"{key}\"].{field}"),
                    value,
                    EXPECT_INTEGER,
                ));
            }
        }
    }
    Ok(override_value
        .or(ordinary)
        .and_then(non_negative_safe_integer)
        .unwrap_or(if field == "reserveTokens" {
            16_384
        } else {
            20_000
        }))
}

fn normalize_non_empty(value: Option<String>, home: &Path) -> Option<String> {
    let value = value?;
    if value.is_empty() {
        return Some(value);
    }
    Some(
        paths::normalize(&value, home)
            .to_string_lossy()
            .into_owned(),
    )
}

fn external_editor(configured: Option<&Value>, env: &dyn Env, windows: bool) -> String {
    if let Some(command) = configured
        .and_then(Value::as_str)
        .filter(|command| !js_trim(command).is_empty())
    {
        return command.to_owned();
    }
    if let Some(command) = env_get(env, "VISUAL").or_else(|| env_get(env, "EDITOR")) {
        return command;
    }
    if windows { "notepad" } else { "nano" }.to_owned()
}

impl SettingsManager {
    /// Last seen changelog version.
    #[must_use]
    pub fn last_changelog_version(&self) -> Option<String> {
        string(self.settings(), "lastChangelogVersion")
    }

    /// Sets the last seen changelog version.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_last_changelog_version(&mut self, version: &str) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "lastChangelogVersion",
            Some(Value::String(version.to_owned())),
        )
    }

    /// Whether the one-time Radius intro has been shown.
    #[must_use]
    pub fn radius_intro_shown(&self) -> bool {
        self.settings().get("radiusIntroShown") == Some(&Value::Bool(true))
    }

    /// Marks the one-time Radius intro as shown.
    ///
    /// # Errors
    /// Returns an error when persistence fails.
    pub fn set_radius_intro_shown(&mut self) -> Result<(), SettingsWriteError> {
        self.set_global_value("radiusIntroShown", Some(Value::Bool(true)))
    }

    /// Last seen changelog version of one extension.
    #[must_use]
    pub fn extension_changelog_version(&self, key: &str) -> Option<String> {
        value_string(nested(self.settings(), "extensionChangelogVersions", key))
    }

    /// Sets one extension changelog version.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_extension_changelog_version(
        &mut self,
        key: &str,
        version: &str,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_nested(
            "extensionChangelogVersions",
            key,
            Value::String(version.to_owned()),
        )
    }

    /// Configured session directory, normalized like upstream.
    #[must_use]
    pub fn session_dir(&self, home: &Path) -> Option<String> {
        normalize_non_empty(string(self.settings(), "sessionDir"), home)
    }

    /// Default provider.
    #[must_use]
    pub fn default_provider(&self) -> Option<String> {
        string(self.settings(), "defaultProvider")
    }

    /// Default model id.
    #[must_use]
    pub fn default_model(&self) -> Option<String> {
        string(self.settings(), "defaultModel")
    }

    /// Sets the default provider.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_default_provider(&mut self, provider: &str) -> Result<(), SettingsWriteError> {
        self.set_global_value("defaultProvider", Some(Value::String(provider.to_owned())))
    }

    /// Sets the default model.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_default_model(&mut self, model: &str) -> Result<(), SettingsWriteError> {
        self.set_global_value("defaultModel", Some(Value::String(model.to_owned())))
    }

    /// Sets default provider and model in one write.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_default_model_and_provider(
        &mut self,
        provider: &str,
        model: &str,
    ) -> Result<(), SettingsWriteError> {
        self.global.insert(
            "defaultProvider".to_owned(),
            Value::String(provider.to_owned()),
        );
        self.global
            .insert("defaultModel".to_owned(), Value::String(model.to_owned()));
        self.persist(
            SettingsScope::Global,
            &["defaultProvider".into(), "defaultModel".into()],
            &[],
        )
    }

    /// Steering mode; invalid or empty values fall back to one-at-a-time.
    #[must_use]
    pub fn steering_mode(&self) -> SteeringMode {
        enum_value(
            self.settings(),
            "steeringMode",
            SteeringMode::parse,
            SteeringMode::OneAtATime,
        )
    }

    /// Sets the steering mode.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_steering_mode(&mut self, mode: SteeringMode) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "steeringMode",
            Some(Value::String(mode.as_str().to_owned())),
        )
    }

    /// Follow-up mode.
    #[must_use]
    pub fn follow_up_mode(&self) -> SteeringMode {
        enum_value(
            self.settings(),
            "followUpMode",
            SteeringMode::parse,
            SteeringMode::OneAtATime,
        )
    }

    /// Sets follow-up mode.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_follow_up_mode(&mut self, mode: SteeringMode) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "followUpMode",
            Some(Value::String(mode.as_str().to_owned())),
        )
    }

    /// Raw theme setting.
    #[must_use]
    pub fn theme_setting(&self) -> Option<String> {
        string(self.settings(), "theme")
    }

    /// Built-in theme name; path-like themes return none.
    #[must_use]
    pub fn theme(&self) -> Option<String> {
        self.theme_setting().filter(|theme| !theme.contains('/'))
    }

    /// Sets the theme.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_theme(&mut self, theme: &str) -> Result<(), SettingsWriteError> {
        self.set_global_value("theme", Some(Value::String(theme.to_owned())))
    }

    /// Default thinking level.
    #[must_use]
    pub fn default_thinking_level(&self) -> Option<ModelThinkingLevel> {
        self.settings()
            .get("defaultThinkingLevel")
            .and_then(Value::as_str)
            .and_then(thinking)
    }

    /// Sets the default thinking level.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_default_thinking_level(
        &mut self,
        level: ModelThinkingLevel,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "defaultThinkingLevel",
            Some(Value::String(thinking_name(level).to_owned())),
        )
    }

    /// Thinking level for one model.
    #[must_use]
    pub fn model_thinking_level(&self, provider: &str, model: &str) -> Option<ModelThinkingLevel> {
        let key = format!("{provider}/{model}");
        nested(self.settings(), "modelThinkingLevels", &key)
            .and_then(Value::as_str)
            .and_then(thinking)
    }

    /// All model thinking levels in document order.
    #[must_use]
    pub fn all_model_thinking_levels(&self) -> Vec<(String, ModelThinkingLevel)> {
        object(self.settings(), "modelThinkingLevels").map_or_else(Vec::new, |levels| {
            levels
                .iter()
                .filter_map(|(key, value)| {
                    value
                        .as_str()
                        .and_then(thinking)
                        .map(|level| (key.clone(), level))
                })
                .collect()
        })
    }

    /// Sets one model thinking level.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_model_thinking_level(
        &mut self,
        provider: &str,
        model: &str,
        level: ModelThinkingLevel,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_nested(
            "modelThinkingLevels",
            &format!("{provider}/{model}"),
            Value::String(thinking_name(level).to_owned()),
        )
    }

    /// Removes one model thinking level and removes an empty map.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn remove_model_thinking_level(
        &mut self,
        provider: &str,
        model: &str,
    ) -> Result<(), SettingsWriteError> {
        let key = format!("{provider}/{model}");
        if let Some(Value::Object(levels)) = self.global.get_mut("modelThinkingLevels") {
            levels.shift_remove(&key);
            if levels.is_empty() {
                self.global.shift_remove("modelThinkingLevels");
            }
        }
        self.save(SettingsScope::Global, move |current, snapshot| {
            let Some(Value::Object(levels)) = current.get("modelThinkingLevels") else {
                return None;
            };
            if !levels.contains_key(&key) {
                return None;
            }
            let fields = ["modelThinkingLevels".to_owned()];
            let nested = [("modelThinkingLevels".to_owned(), vec![key])];
            Some(super::persist_merge(current, snapshot, &fields, &nested))
        })
    }

    /// Transport setting.
    #[must_use]
    pub fn transport(&self) -> Transport {
        enum_value(
            self.settings(),
            "transport",
            Transport::parse,
            Transport::Auto,
        )
    }

    /// Sets the transport.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_transport(&mut self, transport: Transport) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "transport",
            Some(Value::String(transport.as_str().to_owned())),
        )
    }

    /// Session share destination; only explicit gist/radius override auto.
    #[must_use]
    pub fn session_share_destination(&self) -> SessionShareDestination {
        match self
            .settings()
            .get("sessionShareDestination")
            .and_then(Value::as_str)
        {
            Some("gist") => SessionShareDestination::Gist,
            Some("radius") => SessionShareDestination::Radius,
            _ => SessionShareDestination::Auto,
        }
    }

    /// Sets the session share destination.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_session_share_destination(
        &mut self,
        destination: SessionShareDestination,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "sessionShareDestination",
            Some(Value::String(destination.as_str().to_owned())),
        )
    }

    /// Whether compaction is enabled.
    #[must_use]
    pub fn compaction_enabled(&self) -> bool {
        bool_value(nested(self.settings(), "compaction", "enabled")).unwrap_or(true)
    }

    /// Sets compaction enabled.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_compaction_enabled(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("compaction", "enabled", Value::Bool(enabled))
    }

    /// Compaction reserve tokens.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn compaction_reserve_tokens(
        &self,
        model: Option<(&str, &str)>,
    ) -> Result<u64, SettingsValueError> {
        compaction_token(self.settings(), "reserveTokens", model)
    }

    /// Compaction keep-recent tokens.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn compaction_keep_recent_tokens(
        &self,
        model: Option<(&str, &str)>,
    ) -> Result<u64, SettingsValueError> {
        compaction_token(self.settings(), "keepRecentTokens", model)
    }

    /// Resolved compaction settings.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn compaction_settings(
        &self,
        model: Option<(&str, &str)>,
    ) -> Result<CompactionSettings, SettingsValueError> {
        Ok(CompactionSettings {
            enabled: self.compaction_enabled(),
            reserve_tokens: self.compaction_reserve_tokens(model)?,
            keep_recent_tokens: self.compaction_keep_recent_tokens(model)?,
        })
    }

    /// Branch-summary settings.
    #[must_use]
    pub fn branch_summary_settings(&self) -> BranchSummarySettings {
        BranchSummarySettings {
            reserve_tokens: number(
                nested(self.settings(), "branchSummary", "reserveTokens"),
                16_384.0,
            ),
            skip_prompt: bool_value(nested(self.settings(), "branchSummary", "skipPrompt"))
                .unwrap_or(false),
        }
    }

    /// Whether branch summaries skip prompting.
    #[must_use]
    pub fn branch_summary_skip_prompt(&self) -> bool {
        self.branch_summary_settings().skip_prompt
    }

    /// Whether retries are enabled.
    #[must_use]
    pub fn retry_enabled(&self) -> bool {
        bool_value(nested(self.settings(), "retry", "enabled")).unwrap_or(true)
    }

    /// Sets retry enabled.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_retry_enabled(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("retry", "enabled", Value::Bool(enabled))
    }

    /// Resolved retry settings.
    #[must_use]
    pub fn retry_settings(&self) -> RetrySettings {
        RetrySettings {
            enabled: self.retry_enabled(),
            max_retries: number(nested(self.settings(), "retry", "maxRetries"), 3.0),
            base_delay_ms: number(nested(self.settings(), "retry", "baseDelayMs"), 2000.0),
            max_agent_delay_ms: number(
                nested(self.settings(), "retry", "maxAgentDelayMs"),
                60_000.0,
            ),
        }
    }

    /// HTTP idle timeout in milliseconds.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn http_idle_timeout_ms(&self) -> Result<f64, SettingsValueError> {
        Ok(timeout_error(
            "httpIdleTimeoutMs",
            self.settings().get("httpIdleTimeoutMs"),
            Some(300_000.0),
        )?
        .unwrap_or(300_000.0))
    }

    /// Sets the HTTP idle timeout.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_http_idle_timeout_ms(&mut self, timeout: f64) -> Result<(), SettingsWriteError> {
        if !timeout.is_finite() || timeout < 0.0 {
            let rejected = Number::from_f64(timeout).map_or_else(
                || Value::String(ovo_ai::text::js_number_to_string(timeout)),
                Value::Number,
            );
            return Err(SettingsWriteError::InvalidValue(
                SettingsValueError::invalid("httpIdleTimeoutMs", &rejected, ""),
            ));
        }
        self.set_global_value("httpIdleTimeoutMs", Some(float_value(timeout.floor())))
    }

    /// Cache-warming mode, read only from global settings.
    #[must_use]
    pub fn cache_warming_mode(&self) -> CacheWarmingMode {
        enum_value(
            self.global_settings(),
            "cacheWarming",
            CacheWarmingMode::parse,
            CacheWarmingMode::Idle,
        )
    }

    /// Sets cache-warming mode.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_cache_warming_mode(
        &mut self,
        mode: CacheWarmingMode,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "cacheWarming",
            Some(Value::String(mode.as_str().to_owned())),
        )
    }

    /// Provider retry settings.
    #[must_use]
    pub fn provider_retry_settings(&self) -> ProviderRetrySettings {
        let provider = nested(self.settings(), "retry", "provider").and_then(Value::as_object);
        ProviderRetrySettings {
            timeout_ms: provider
                .and_then(|object| object.get("timeoutMs"))
                .and_then(Value::as_f64),
            max_retries: provider
                .and_then(|object| object.get("maxRetries"))
                .and_then(Value::as_f64),
            max_retry_delay_ms: provider
                .and_then(|object| object.get("maxRetryDelayMs"))
                .and_then(Value::as_f64)
                .unwrap_or(60_000.0),
        }
    }

    /// WebSocket connect timeout.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn websocket_connect_timeout_ms(&self) -> Result<Option<f64>, SettingsValueError> {
        timeout_error(
            "websocketConnectTimeoutMs",
            self.settings().get("websocketConnectTimeoutMs"),
            None,
        )
    }

    /// Whether thinking blocks are hidden.
    #[must_use]
    pub fn hide_thinking_block(&self) -> bool {
        bool_value(self.settings().get("hideThinkingBlock")).unwrap_or(false)
    }

    /// External editor command.
    #[must_use]
    pub fn external_editor_command(&self, env: &dyn Env) -> String {
        external_editor(self.settings().get("externalEditor"), env, cfg!(windows))
    }

    /// Sets whether thinking blocks are hidden.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_hide_thinking_block(&mut self, hide: bool) -> Result<(), SettingsWriteError> {
        self.set_global_value("hideThinkingBlock", Some(Value::Bool(hide)))
    }

    /// Shell path, normalized when non-empty.
    #[must_use]
    pub fn shell_path(&self, home: &Path) -> Option<String> {
        normalize_non_empty(string(self.settings(), "shellPath"), home)
    }

    /// `httpProxy` — the proxy URL applied to provider traffic when the
    /// process environment sets neither `HTTP_PROXY` nor `HTTPS_PROXY`
    /// (http-dispatcher.ts `applyHttpProxySettings`).
    #[must_use]
    pub fn http_proxy(&self) -> Option<String> {
        string(self.settings(), "httpProxy").filter(|proxy| !proxy.trim().is_empty())
    }

    /// Sets or removes the shell path.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_shell_path(&mut self, path: Option<&str>) -> Result<(), SettingsWriteError> {
        self.set_global_value("shellPath", path.map(|path| Value::String(path.to_owned())))
    }

    /// Startup output verbosity.
    #[must_use]
    pub fn quiet_startup(&self) -> QuietStartup {
        match self.settings().get("quietStartup") {
            Some(Value::Bool(true)) => QuietStartup::On,
            Some(Value::String(text)) if text == "header" => QuietStartup::Header,
            _ => QuietStartup::Off,
        }
    }

    /// Sets startup output verbosity.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_quiet_startup(&mut self, quiet: QuietStartup) -> Result<(), SettingsWriteError> {
        self.set_global_value("quietStartup", Some(quiet.as_value()))
    }

    /// Whether session commands require a sandbox. Only global settings apply.
    ///
    /// # Errors
    /// Returns an error if the global file failed to load or the value is not boolean.
    pub fn process_sandbox(&self) -> Result<bool, SettingsValueError> {
        match (
            self.global_load_error,
            self.global_settings().get("processSandbox"),
        ) {
            (false, None) => Ok(false),
            (false, Some(Value::Bool(enabled))) => Ok(*enabled),
            _ => Err(SettingsValueError::fixed(
                "Cannot determine processSandbox from global settings. Command blocked.",
            )),
        }
    }

    /// Default project trust, global-only.
    #[must_use]
    pub fn default_project_trust(&self) -> DefaultProjectTrust {
        match self
            .global_settings()
            .get("defaultProjectTrust")
            .and_then(Value::as_str)
        {
            Some("always") => DefaultProjectTrust::Always,
            Some("never") => DefaultProjectTrust::Never,
            _ => DefaultProjectTrust::Ask,
        }
    }

    /// Sets default project trust.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_default_project_trust(
        &mut self,
        trust: DefaultProjectTrust,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "defaultProjectTrust",
            Some(Value::String(trust.as_str().to_owned())),
        )
    }

    /// Shell command prefix.
    #[must_use]
    pub fn shell_command_prefix(&self) -> Option<String> {
        string(self.settings(), "shellCommandPrefix")
    }

    /// Sets or removes the shell command prefix.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_shell_command_prefix(
        &mut self,
        prefix: Option<&str>,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "shellCommandPrefix",
            prefix.map(|prefix| Value::String(prefix.to_owned())),
        )
    }

    /// npm command argv.
    #[must_use]
    pub fn npm_command(&self) -> Option<Vec<String>> {
        strings(self.settings().get("npmCommand"))
    }

    /// Sets or removes npm command argv.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_npm_command(
        &mut self,
        command: Option<Vec<String>>,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "npmCommand",
            command.map(|items| Value::Array(items.into_iter().map(Value::String).collect())),
        )
    }

    /// Whether changelogs are collapsed.
    #[must_use]
    pub fn collapse_changelog(&self) -> bool {
        bool_value(self.settings().get("collapseChangelog")).unwrap_or(false)
    }

    /// Sets changelog collapsing.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_collapse_changelog(&mut self, collapse: bool) -> Result<(), SettingsWriteError> {
        self.set_global_value("collapseChangelog", Some(Value::Bool(collapse)))
    }

    /// Whether analytics are enabled.
    #[must_use]
    pub fn enable_analytics(&self) -> bool {
        bool_value(self.settings().get("enableAnalytics")).unwrap_or(false)
    }

    /// Analytics tracking id.
    #[must_use]
    pub fn tracking_id(&self) -> Option<String> {
        string(self.settings(), "trackingId")
    }

    // A generated id is only a candidate until the locked document is read.
    // Publish the winning id together with the fields that require it.
    fn persist_id(
        &mut self,
        key: &str,
        mut id: String,
        fields: &[String],
    ) -> Result<String, SettingsWriteError> {
        self.save(SettingsScope::Global, |current, snapshot| {
            let mut merged = super::persist_merge(current, snapshot, fields, &[]);
            if let Some(existing) = string(current, key).filter(|value| !value.is_empty()) {
                id = existing;
            } else {
                merged.insert(key.to_owned(), Value::String(id.clone()));
            }
            Some(merged)
        })?;
        self.global
            .insert(key.to_owned(), Value::String(id.clone()));
        self.recompute();
        Ok(id)
    }

    /// Sets analytics opt-in and creates a tracking id on first opt-in.
    /// An explicit retry reuses the live id unless another writer saved one first.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_enable_analytics(
        &mut self,
        enabled: bool,
        new_id: impl FnOnce() -> String,
    ) -> Result<(), SettingsWriteError> {
        if !enabled {
            return self.set_global_value("enableAnalytics", Some(Value::Bool(false)));
        }
        let id = string(&self.global, "trackingId")
            .filter(|value| !value.is_empty())
            .unwrap_or_else(new_id);
        self.global
            .insert("enableAnalytics".to_owned(), Value::Bool(true));
        self.global
            .insert("trackingId".to_owned(), Value::String(id.clone()));
        self.persist_id("trackingId", id, &["enableAnalytics".into()])?;
        Ok(())
    }

    /// Returns the stable global device id, creating it on first use.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn device_id_or_create(
        &mut self,
        new_id: impl FnOnce() -> String,
    ) -> Result<String, SettingsWriteError> {
        if let Some(id) = string(self.global_settings(), "deviceId").filter(|id| !id.is_empty()) {
            return Ok(id);
        }
        self.persist_id("deviceId", new_id(), &[])
    }
}

pub(super) fn float_value(value: f64) -> Value {
    Number::from_f64(value).map_or_else(|| Value::from(0), Value::Number)
}

pub(super) fn string_array(items: Vec<String>) -> Value {
    Value::Array(items.into_iter().map(Value::String).collect())
}

pub(super) fn package_value(packages: Vec<PackageSource>) -> Value {
    Value::Array(
        packages
            .into_iter()
            .map(|package| match package {
                PackageSource::All(source) => Value::String(source),
                PackageSource::Filtered(object) => Value::Object(object),
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use ovo_ai::auth::MapEnv;
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn rejected_timeouts_keep_raw_text_only_at_the_accessor(timeout in i32::MIN..-1) {
            let mut settings = Map::new();
            settings.insert("httpIdleTimeoutMs".into(), Value::from(timeout));
            let mut manager = SettingsManager::in_memory(settings);
            let read = manager.http_idle_timeout_ms().expect_err("negative timeout");
            let Err(SettingsWriteError::InvalidValue(write)) =
                manager.set_http_idle_timeout_ms(f64::from(timeout))
            else {
                return Err(TestCaseError::fail("negative timeout must be rejected"));
            };
            for error in [read, write] {
                let raw = format!("Invalid httpIdleTimeoutMs setting: {timeout}");
                prop_assert_eq!(error.to_string(), raw);
                prop_assert_eq!(error.public_message(), "Invalid httpIdleTimeoutMs setting");
                let debug = format!("{error:?}");
                prop_assert!(!debug.contains(&timeout.to_string()));
            }
        }
    }

    #[test]
    fn windows_external_editor_defaults_to_notepad() {
        assert_eq!(external_editor(None, &MapEnv::default(), true), "notepad");
    }

    #[test]
    fn tool_list_error_messages_match_upstream() {
        assert_eq!(super::super::tool_list_error(&["read".to_owned()]), None);
        assert_eq!(
            super::super::tool_list_error(&["+read".to_owned(), "-bash".to_owned()]),
            None
        );
        assert_eq!(
            super::super::tool_list_error(&["read".to_owned(), "+grep".to_owned()]).as_deref(),
            Some("tool names cannot be mixed with +name or -name entries")
        );
        assert_eq!(
            super::super::tool_list_error(&["+*".to_owned()]).as_deref(),
            Some("+name and -name entries take exact tool names, not patterns: +*")
        );
    }

    #[test]
    fn tool_modifiers_apply_in_order() {
        let base = vec!["read".to_owned(), "bash".to_owned()];
        assert_eq!(
            super::super::apply_tool_modifiers(
                &base,
                &["-bash".to_owned(), "+write".to_owned(), "+read".to_owned()]
            ),
            vec!["read".to_owned(), "write".to_owned()]
        );
    }
}
