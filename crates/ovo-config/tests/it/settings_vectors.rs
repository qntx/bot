//! `CONFIG-SETTINGS` vector replay.

// parity: CONFIG-SETTINGS

use std::fs;
use std::path::Path;

use ovo_ai::auth::MapEnv;
use ovo_config::settings::*;
use ovo_config::{AgentDir, CONFIG_DIR_NAME};
use ovo_testkit::support::{js_value_eq, vector_cases};
use serde_json::{Map, Value, json};

fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn opt_strings(value: Option<&Value>) -> Option<Vec<String>> {
    value.and_then(Value::as_array).map(|a| {
        a.iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect()
    })
}

fn object_arg(value: Option<&Value>) -> Option<(&str, &str)> {
    let object = value?.as_object()?;
    Some((
        object.get("provider")?.as_str()?,
        object.get("id")?.as_str()?,
    ))
}

fn packages(value: Option<&Value>) -> Vec<PackageSource> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|v| match v {
            Value::String(s) => Some(PackageSource::All(s.clone())),
            Value::Object(o) => Some(PackageSource::Filtered(o.clone())),
            _ => None,
        })
        .collect()
}

fn enum_value<T>(value: Option<&Value>, parse: fn(&str) -> Option<T>) -> T
where
    T: Copy,
{
    parse(value.and_then(Value::as_str).unwrap_or_default())
        .unwrap_or_else(|| parse("").unwrap_or_else(|| panic!("missing enum default")))
}

fn quiet(value: Option<&Value>) -> QuietStartup {
    match value {
        Some(Value::Bool(true)) => QuietStartup::On,
        Some(Value::String(s)) if s == "header" => QuietStartup::Header,
        _ => QuietStartup::Off,
    }
}

fn wheel(value: Option<&Value>) -> WheelScrollLines {
    match value {
        Some(Value::String(s)) if s == "auto" => WheelScrollLines::Auto,
        Some(Value::Number(n)) => WheelScrollLines::Lines(n.as_u64().unwrap_or(1) as u32),
        _ => WheelScrollLines::Auto,
    }
}

fn get(
    manager: &SettingsManager,
    name: &str,
    args: &[Value],
    env: &MapEnv,
    home: &Path,
) -> Result<Value, String> {
    macro_rules! v {
        ($e:expr) => {{ serde_json::to_value($e).unwrap_or(Value::Null) }};
    }
    let out = match name {
        "settings" => v!(manager.settings()),
        "globalSettings" => v!(manager.global_settings()),
        "projectSettings" => v!(manager.project_settings()),
        "isProjectTrusted" => v!(manager.is_project_trusted()),
        "lastChangelogVersion" => v!(manager.last_changelog_version()),
        "radiusIntroShown" => v!(manager.radius_intro_shown()),
        "extensionChangelogVersion" => v!(manager.extension_changelog_version(args.first().and_then(Value::as_str).unwrap_or_default())),
        "sessionDir" => v!(manager.session_dir(home)),
        "defaultProvider" => v!(manager.default_provider()),
        "defaultModel" => v!(manager.default_model()),
        "steeringMode" => v!(manager.steering_mode().as_str()),
        "followUpMode" => v!(manager.follow_up_mode().as_str()),
        "themeSetting" => v!(manager.theme_setting()),
        "theme" => v!(manager.theme()),
        "defaultThinkingLevel" => manager.default_thinking_level().map(|x| Value::String(thinking_name(x).to_owned())).unwrap_or(Value::Null),
        "modelThinkingLevel" => manager.model_thinking_level(args.first().and_then(Value::as_str).unwrap_or_default(), args.get(1).and_then(Value::as_str).unwrap_or_default()).map(|x| Value::String(thinking_name(x).to_owned())).unwrap_or(Value::Null),
        "allModelThinkingLevels" => Value::Object(manager.all_model_thinking_levels().into_iter().map(|(k,x)| (k,Value::String(thinking_name(x).to_owned()))).collect()),
        "transport" => v!(manager.transport().as_str()),
        "sessionShareDestination" => v!(manager.session_share_destination().as_str()),
        "compactionEnabled" => v!(manager.compaction_enabled()),
        "compactionReserveTokens" => return manager.compaction_reserve_tokens(object_arg(args.first())).map(|x| v!(x)).map_err(|e| e.to_string()),
        "compactionKeepRecentTokens" => return manager.compaction_keep_recent_tokens(object_arg(args.first())).map(|x| v!(x)).map_err(|e| e.to_string()),
        "compactionSettings" => return manager.compaction_settings(object_arg(args.first())).map(|x| json!({"enabled":x.enabled,"reserveTokens":x.reserve_tokens,"keepRecentTokens":x.keep_recent_tokens})).map_err(|e| e.to_string()),
        "branchSummarySettings" => { let x=manager.branch_summary_settings(); json!({"reserveTokens":x.reserve_tokens,"skipPrompt":x.skip_prompt}) },
        "branchSummarySkipPrompt" => v!(manager.branch_summary_skip_prompt()),
        "retryEnabled" => v!(manager.retry_enabled()),
        "retrySettings" => { let x=manager.retry_settings(); json!({"enabled":x.enabled,"maxRetries":x.max_retries,"baseDelayMs":x.base_delay_ms,"maxAgentDelayMs":x.max_agent_delay_ms}) },
        "httpIdleTimeoutMs" => return manager.http_idle_timeout_ms().map(|x| v!(x)).map_err(|e| e.to_string()),
        "cacheWarmingMode" => v!(manager.cache_warming_mode().as_str()),
        "providerRetrySettings" => { let x=manager.provider_retry_settings(); let mut o=Map::new(); if let Some(vv)=x.timeout_ms{o.insert("timeoutMs".into(),v!(vv));} if let Some(vv)=x.max_retries{o.insert("maxRetries".into(),v!(vv));} o.insert("maxRetryDelayMs".into(),v!(x.max_retry_delay_ms)); Value::Object(o) },
        "websocketConnectTimeoutMs" => return manager.websocket_connect_timeout_ms().map(|x| v!(x)).map_err(|e| e.to_string()),
        "hideThinkingBlock" => v!(manager.hide_thinking_block()),
        "externalEditorCommand" => v!(manager.external_editor_command(env)),
        "shellPath" => v!(manager.shell_path(home)),
        "quietStartup" => match manager.quiet_startup() { QuietStartup::On => v!(true), QuietStartup::Header => v!("header"), _ => v!(false) },
        "defaultProjectTrust" => v!(manager.default_project_trust().as_str()),
        "shellCommandPrefix" => v!(manager.shell_command_prefix()),
        "npmCommand" => v!(manager.npm_command()),
        "collapseChangelog" => v!(manager.collapse_changelog()),
        "enableAnalytics" => v!(manager.enable_analytics()),
        "trackingId" => v!(manager.tracking_id()),
        "packages" => v!(manager.packages().into_iter().map(|p| match p {PackageSource::All(s)=>Value::String(s),PackageSource::Filtered(o)=>Value::Object(o),_=>Value::Null}).collect::<Vec<_>>()),
        "extensionPaths" => v!(manager.extension_paths()),
        "skillPaths" => v!(manager.skill_paths()),
        "promptTemplatePaths" => v!(manager.prompt_template_paths()),
        "themePaths" => v!(manager.theme_paths()),
        "enableSkillCommands" => v!(manager.enable_skill_commands()),
        "thinkingBudgets" => manager.thinking_budgets().map(|x| Value::Object(x.raw)).unwrap_or(Value::Null),
        "terminalCapabilityOverrides" => { let x=manager.terminal_capability_overrides(); let mut o=Map::new(); if let Some(i)=x.images {o.insert("images".into(), i.map(|p|Value::String(p.as_str().to_owned())).unwrap_or(Value::Null));} if let Some(b)=x.true_color{o.insert("trueColor".into(),v!(b));} if let Some(b)=x.hyperlinks{o.insert("hyperlinks".into(),v!(b));} Value::Object(o) },
        "showImages" => v!(manager.show_images()),
        "imageWidthCells" => v!(manager.image_width_cells()),
        "clearOnShrink" => v!(manager.clear_on_shrink(env)),
        "showTerminalProgress" => v!(manager.show_terminal_progress()),
        "tuiMode" => v!(manager.tui_mode().as_str()),
        "fullscreenExitOutput" => v!(manager.fullscreen_exit_output().as_str()),
        "fullscreenScrollbar" => v!(manager.fullscreen_scrollbar().as_str()),
        "fullscreenCopyOnSelect" => v!(manager.fullscreen_copy_on_select()),
        "fullscreenWheelScrollLines" => match manager.fullscreen_wheel_scroll_lines() { WheelScrollLines::Auto=>v!("auto"),WheelScrollLines::Lines(n)=>v!(n),_=>v!("auto") },
        "imageAutoResize" => v!(manager.image_auto_resize()),
        "blockImages" => v!(manager.block_images()),
        "enabledModels" => v!(manager.enabled_models()),
        "defaultTools" => v!(manager.default_tools()),
        "doubleEscapeAction" => v!(manager.double_escape_action().as_str()),
        "treeFilterMode" => v!(manager.tree_filter_mode().as_str()),
        "showHardwareCursor" => v!(manager.show_hardware_cursor(env)),
        "editorPaddingX" => v!(manager.editor_padding_x()),
        "outputPad" => v!(manager.output_pad()),
        "autocompleteMaxVisible" => v!(manager.autocomplete_max_visible()),
        "codeBlockIndent" => v!(manager.code_block_indent()),
        "mermaidRenderingMode" => v!(manager.mermaid_rendering_mode().as_str()),
        "warnings" => Value::Object(manager.warnings().raw),
        "notices" => {let n=manager.notices();json!({"cacheMisses":n.cache_misses,"cacheWarming":n.cache_warming,"compactionCosts":n.compaction_costs,"reasoningDrops":n.reasoning_drops})},
        _ => panic!("unknown getter {name}"),
    };
    Ok(out)
}

fn thinking_name(level: ovo_ai::types::model::ModelThinkingLevel) -> &'static str {
    match level {
        ovo_ai::types::model::ModelThinkingLevel::Off => "off",
        ovo_ai::types::model::ModelThinkingLevel::Minimal => "minimal",
        ovo_ai::types::model::ModelThinkingLevel::Low => "low",
        ovo_ai::types::model::ModelThinkingLevel::Medium => "medium",
        ovo_ai::types::model::ModelThinkingLevel::High => "high",
        ovo_ai::types::model::ModelThinkingLevel::Xhigh => "xhigh",
        ovo_ai::types::model::ModelThinkingLevel::Max => "max",
        _ => "off",
    }
}
fn thinking(value: Option<&Value>) -> ovo_ai::types::model::ModelThinkingLevel {
    match value.and_then(Value::as_str) {
        Some("minimal") => ovo_ai::types::model::ModelThinkingLevel::Minimal,
        Some("low") => ovo_ai::types::model::ModelThinkingLevel::Low,
        Some("medium") => ovo_ai::types::model::ModelThinkingLevel::Medium,
        Some("high") => ovo_ai::types::model::ModelThinkingLevel::High,
        Some("xhigh") => ovo_ai::types::model::ModelThinkingLevel::Xhigh,
        Some("max") => ovo_ai::types::model::ModelThinkingLevel::Max,
        _ => ovo_ai::types::model::ModelThinkingLevel::Off,
    }
}

fn set(
    manager: &mut SettingsManager,
    name: &str,
    args: &[Value],
    uuid: &mut usize,
) -> Result<Option<Value>, SettingsWriteError> {
    let a = |i: usize| args.get(i);
    let s = |i: usize| a(i).and_then(Value::as_str).unwrap_or_default();
    let b = |i: usize| a(i).and_then(Value::as_bool).unwrap_or(false);
    let n = |i: usize| a(i).and_then(Value::as_f64).unwrap_or(0.0);
    let r = match name {
        "setLastChangelogVersion" => manager.set_last_changelog_version(s(0)),
        "setRadiusIntroShown" => manager.set_radius_intro_shown(),
        "setExtensionChangelogVersion" => manager.set_extension_changelog_version(s(0), s(1)),
        "setDefaultProvider" => manager.set_default_provider(s(0)),
        "setDefaultModel" => manager.set_default_model(s(0)),
        "setDefaultModelAndProvider" => manager.set_default_model_and_provider(s(0), s(1)),
        "setSteeringMode" => manager.set_steering_mode(enum_value(a(0), SteeringMode::parse)),
        "setFollowUpMode" => manager.set_follow_up_mode(enum_value(a(0), SteeringMode::parse)),
        "setTheme" => manager.set_theme(s(0)),
        "setDefaultThinkingLevel" => manager.set_default_thinking_level(thinking(a(0))),
        "setModelThinkingLevel" => manager.set_model_thinking_level(s(0), s(1), thinking(a(2))),
        "removeModelThinkingLevel" => manager.remove_model_thinking_level(s(0), s(1)),
        "setTransport" => manager.set_transport(enum_value(a(0), Transport::parse)),
        "setSessionShareDestination" => {
            manager.set_session_share_destination(enum_value(a(0), SessionShareDestination::parse))
        }
        "setCompactionEnabled" => manager.set_compaction_enabled(b(0)),
        "setRetryEnabled" => manager.set_retry_enabled(b(0)),
        "setHttpIdleTimeoutMs" => manager.set_http_idle_timeout_ms(n(0)),
        "setCacheWarmingMode" => {
            manager.set_cache_warming_mode(enum_value(a(0), CacheWarmingMode::parse))
        }
        "setHideThinkingBlock" => manager.set_hide_thinking_block(b(0)),
        "setShellPath" => manager.set_shell_path(a(0).and_then(Value::as_str)),
        "setQuietStartup" => manager.set_quiet_startup(quiet(a(0))),
        "setDefaultProjectTrust" => {
            manager.set_default_project_trust(enum_value(a(0), DefaultProjectTrust::parse))
        }
        "setShellCommandPrefix" => manager.set_shell_command_prefix(a(0).and_then(Value::as_str)),
        "setNpmCommand" => manager.set_npm_command(opt_strings(a(0))),
        "setCollapseChangelog" => manager.set_collapse_changelog(b(0)),
        "setEnableAnalytics" => manager.set_enable_analytics(b(0), || {
            *uuid += 1;
            format!("{:08x}-0000-4000-8000-{:08x}0000", *uuid, *uuid)
        }),
        "getOrCreateDeviceId" => {
            return manager
                .device_id_or_create(|| {
                    *uuid += 1;
                    format!("{:08x}-0000-4000-8000-{:08x}0000", *uuid, *uuid)
                })
                .map(|v| Some(Value::String(v)));
        }
        "setPackages" => manager.set_packages(packages(a(0))),
        "setProjectPackages" => manager.set_project_packages(packages(a(0))),
        "setExtensionPaths" => manager.set_extension_paths(strings(a(0))),
        "setProjectExtensionPaths" => manager.set_project_extension_paths(strings(a(0))),
        "setSkillPaths" => manager.set_skill_paths(strings(a(0))),
        "setProjectSkillPaths" => manager.set_project_skill_paths(strings(a(0))),
        "setPromptTemplatePaths" => manager.set_prompt_template_paths(strings(a(0))),
        "setProjectPromptTemplatePaths" => manager.set_project_prompt_template_paths(strings(a(0))),
        "setThemePaths" => manager.set_theme_paths(strings(a(0))),
        "setProjectThemePaths" => manager.set_project_theme_paths(strings(a(0))),
        "setEnableSkillCommands" => manager.set_enable_skill_commands(b(0)),
        "setShowImages" => manager.set_show_images(b(0)),
        "setImageWidthCells" => manager.set_image_width_cells(n(0)),
        "setClearOnShrink" => manager.set_clear_on_shrink(b(0)),
        "setShowTerminalProgress" => manager.set_show_terminal_progress(b(0)),
        "setTuiMode" => manager.set_tui_mode(enum_value(a(0), TuiMode::parse)),
        "setFullscreenExitOutput" => {
            manager.set_fullscreen_exit_output(enum_value(a(0), FullscreenExitOutput::parse))
        }
        "setFullscreenScrollbar" => {
            manager.set_fullscreen_scrollbar(enum_value(a(0), FullscreenScrollbar::parse))
        }
        "setFullscreenCopyOnSelect" => manager.set_fullscreen_copy_on_select(b(0)),
        "setFullscreenWheelScrollLines" => manager.set_fullscreen_wheel_scroll_lines(wheel(a(0))),
        "setImageAutoResize" => manager.set_image_auto_resize(b(0)),
        "setBlockImages" => manager.set_block_images(b(0)),
        "setEnabledModels" => manager.set_enabled_models(opt_strings(a(0))),
        "setDoubleEscapeAction" => {
            manager.set_double_escape_action(enum_value(a(0), DoubleEscapeAction::parse))
        }
        "setTreeFilterMode" => {
            manager.set_tree_filter_mode(enum_value(a(0), TreeFilterMode::parse))
        }
        "setShowHardwareCursor" => manager.set_show_hardware_cursor(b(0)),
        "setEditorPaddingX" => manager.set_editor_padding_x(n(0)),
        "setOutputPad" => manager.set_output_pad(n(0) as u8),
        "setAutocompleteMaxVisible" => manager.set_autocomplete_max_visible(n(0)),
        "setMermaidRenderingMode" => {
            manager.set_mermaid_rendering_mode(enum_value(a(0), MermaidRenderingMode::parse))
        }
        "setWarnings" => manager.set_warnings(Warnings::new(
            a(0).and_then(Value::as_object).cloned().unwrap_or_default(),
        )),
        "setNotice" => manager.set_notice(
            match s(0) {
                "cacheMisses" => NoticeKey::CacheMisses,
                "cacheWarming" => NoticeKey::CacheWarming,
                "compactionCosts" => NoticeKey::CompactionCosts,
                _ => NoticeKey::ReasoningDrops,
            },
            b(1),
        ),
        _ => panic!("unknown setter {name}"),
    };
    r.map(|_| None)
}

fn substitute(value: &mut Value, root: &str, home: &str) {
    match value {
        Value::String(s) => {
            *s = s
                .replace(home, "$HOME")
                .replace(root, "$ROOT")
                .replace("/.ovo/", "/.pi/");
        }
        Value::Array(a) => a.iter_mut().for_each(|v| substitute(v, root, home)),
        Value::Object(o) => o.values_mut().for_each(|v| substitute(v, root, home)),
        _ => {}
    }
}

fn file_text(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

fn input_object(input: &Value, scope: &str) -> Map<String, Value> {
    input
        .get("files")
        .and_then(|files| files.get(scope))
        .and_then(Value::as_str)
        .and_then(|text| ovo_ai::json::from_str::<Value>(text).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default()
}

fn legacy_keys(document: &Map<String, Value>) -> Vec<String> {
    let mut keys = Vec::new();
    if document.contains_key("queueMode") && !document.contains_key("steeringMode") {
        keys.push("queueMode".to_owned());
    }
    if document.get("websockets").is_some_and(Value::is_boolean)
        && !document.contains_key("transport")
    {
        keys.push("websockets".to_owned());
    }
    if document
        .get("showCacheMissNotices")
        .is_some_and(Value::is_boolean)
    {
        keys.push("showCacheMissNotices".to_owned());
    }
    if matches!(document.get("skills"), Some(Value::Object(_))) {
        keys.push("skills".to_owned());
    }
    if document
        .get("retry")
        .and_then(Value::as_object)
        .is_some_and(|retry| retry.get("maxDelayMs").is_some_and(Value::is_number))
    {
        keys.push("retry.maxDelayMs".to_owned());
    }
    keys
}

fn input_legacy_keys(input: &Value) -> Vec<(&'static str, String)> {
    let mut keys = legacy_keys(&input_object(input, "global"))
        .into_iter()
        .map(|key| ("global", key))
        .collect::<Vec<_>>();
    keys.extend(
        legacy_keys(&input_object(input, "project"))
            .into_iter()
            .map(|key| ("project", key)),
    );
    keys
}

fn unmigrated_value(name: &str, document: &Map<String, Value>) -> Value {
    match name {
        "globalSettings" => Value::Object(document.clone()),
        "steeringMode" => Value::String(
            document
                .get("steeringMode")
                .and_then(Value::as_str)
                .filter(|value| matches!(*value, "one-at-a-time" | "all"))
                .unwrap_or("one-at-a-time")
                .to_owned(),
        ),
        "transport" => Value::String(
            document
                .get("transport")
                .and_then(Value::as_str)
                .filter(|value| matches!(*value, "auto" | "sse" | "websocket"))
                .unwrap_or("auto")
                .to_owned(),
        ),
        "notices" => {
            let notices = document.get("notices").and_then(Value::as_object);
            let get = |key| {
                notices
                    .and_then(|object| object.get(key))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            };
            json!({
                "cacheMisses": get("cacheMisses"),
                "cacheWarming": get("cacheWarming"),
                "compactionCosts": get("compactionCosts"),
                "reasoningDrops": get("reasoningDrops"),
            })
        }
        "enableSkillCommands" => Value::Bool(
            document
                .get("enableSkillCommands")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        ),
        "skillPaths" => Value::Array(
            document
                .get("skills")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|value| value.as_str().map(|text| Value::String(text.to_owned())))
                .collect(),
        ),
        "providerRetrySettings" => {
            let provider = document
                .get("retry")
                .and_then(Value::as_object)
                .and_then(|retry| retry.get("provider"))
                .and_then(Value::as_object);
            let mut out = Map::new();
            if let Some(value) = provider
                .and_then(|object| object.get("timeoutMs"))
                .and_then(Value::as_f64)
            {
                out.insert("timeoutMs".to_owned(), json!(value));
            }
            if let Some(value) = provider
                .and_then(|object| object.get("maxRetries"))
                .and_then(Value::as_f64)
            {
                out.insert("maxRetries".to_owned(), json!(value));
            }
            out.insert(
                "maxRetryDelayMs".to_owned(),
                json!(
                    provider
                        .and_then(|object| object.get("maxRetryDelayMs"))
                        .and_then(Value::as_f64)
                        .unwrap_or(60_000.0)
                ),
            );
            Value::Object(out)
        }
        other => panic!("unhandled no-migrations getter {other}"),
    }
}

fn assert_legacy_verbatim(root: &Path, input: &Value) {
    for (scope, key) in input_legacy_keys(input) {
        let path = if scope == "global" {
            root.join("agent/settings.json")
        } else {
            root.join("project")
                .join(CONFIG_DIR_NAME)
                .join("settings.json")
        };
        let actual = file_text(&path)
            .and_then(|text| ovo_ai::json::from_str::<Value>(&text).ok())
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        let original = input_object(input, scope);
        if key == "retry.maxDelayMs" {
            let original_value = original
                .get("retry")
                .and_then(Value::as_object)
                .and_then(|retry| retry.get("maxDelayMs"));
            let actual_value = actual
                .get("retry")
                .and_then(Value::as_object)
                .and_then(|retry| retry.get("maxDelayMs"));
            assert_eq!(actual_value, original_value, "legacy key {key} changed");
        } else {
            assert_eq!(
                actual.get(&key),
                original.get(&key),
                "legacy key {key} changed"
            );
        }
    }
}

fn compare_files(root: &Path, expected: &Value, step: usize, case: &str) {
    let Some(files) = expected.get("files") else {
        return;
    };
    let global = file_text(&root.join("agent/settings.json"));
    let project = file_text(
        &root
            .join("project")
            .join(CONFIG_DIR_NAME)
            .join("settings.json"),
    );
    let eg = files.get("global").and_then(|v| {
        if v.is_null() {
            None
        } else {
            v.get("text").and_then(Value::as_str).map(str::to_owned)
        }
    });
    let ep = files.get("project").and_then(|v| {
        if v.is_null() {
            None
        } else {
            v.get("text").and_then(Value::as_str).map(str::to_owned)
        }
    });
    assert_eq!(global, eg, "case {case} step {step} global file");
    assert_eq!(project, ep, "case {case} step {step} project file");
    assert_eq!(
        root.join("project").join(CONFIG_DIR_NAME).is_dir(),
        files
            .get("projectConfigDir")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        "case {case} step {step} project dir"
    );
}

#[test]
fn settings_vectors() {
    for case in vector_cases("vectors/config/settings.json") {
        let name = case
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_path_buf();
        let home = root.join("home");
        fs::create_dir_all(root.join("agent")).unwrap();
        let input = case.get("input").cloned().unwrap_or_default();
        let no_migrations = case
            .get("classes")
            .and_then(Value::as_array)
            .is_some_and(|classes| {
                classes
                    .iter()
                    .any(|class| class.as_str() == Some("no-migrations"))
            });
        let project_dir = root.join("project").join(CONFIG_DIR_NAME);
        if input.get("projectConfigDir").and_then(Value::as_bool) != Some(false) {
            fs::create_dir_all(&project_dir).unwrap()
        } else {
            fs::create_dir_all(root.join("project")).unwrap()
        }
        if let Some(f) = input.get("files") {
            if let Some(x) = f.get("global").and_then(Value::as_str) {
                fs::write(root.join("agent/settings.json"), x).unwrap()
            }
            if let Some(x) = f.get("project").and_then(Value::as_str) {
                fs::create_dir_all(&project_dir).unwrap();
                fs::write(project_dir.join("settings.json"), x).unwrap()
            }
        }
        let trusted = input
            .get("trusted")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let make = |trusted: bool| {
            if input.get("init").and_then(Value::as_str) == Some("inMemory") {
                SettingsManager::in_memory(
                    input
                        .get("inMemory")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default(),
                )
            } else {
                SettingsManager::load(
                    &AgentDir::new(root.join("agent")),
                    &root.join("project"),
                    trusted,
                )
            }
        };
        let mut manager = make(trusted);
        let mut legacy_pending = input_legacy_keys(&input);
        let mut uuid = 0usize;
        let steps = input
            .get("steps")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let expected = case
            .get("expected")
            .and_then(|x| x.get("steps"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut file_expectation = Map::new();
        for (i, step) in steps.iter().enumerate() {
            let want = expected.get(i).cloned().unwrap_or_default();
            let op = step.get("op").and_then(Value::as_str).unwrap_or_default();
            match op {
                "writeFile" => {
                    let path = if step.get("scope").and_then(Value::as_str) == Some("global") {
                        root.join("agent/settings.json")
                    } else {
                        project_dir.join("settings.json")
                    };
                    if let Some(p) = path.parent() {
                        fs::create_dir_all(p).unwrap()
                    }
                    fs::write(
                        path,
                        step.get("content")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    )
                    .unwrap()
                }
                "deleteFile" => {
                    let path = if step.get("scope").and_then(Value::as_str) == Some("global") {
                        root.join("agent/settings.json")
                    } else {
                        project_dir.join("settings.json")
                    };
                    let _ = fs::remove_file(path);
                }
                "recreate" => {
                    manager = make(
                        step.get("trusted")
                            .and_then(Value::as_bool)
                            .unwrap_or(trusted),
                    )
                }
                "reload" => manager.reload(),
                "setProjectTrusted" => manager.set_project_trusted(
                    step.get("trusted")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                ),
                "applyOverrides" => manager.apply_overrides(
                    &step
                        .get("overrides")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default(),
                ),
                "get" => {
                    let env = MapEnv::new(
                        step.get("env")
                            .and_then(Value::as_object)
                            .map(|o| {
                                o.iter()
                                    .filter_map(|(k, v)| {
                                        v.as_str().map(|v| (k.replace("PI_", "OVO_"), v.to_owned()))
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default(),
                    );
                    let result = get(
                        &manager,
                        step.get("name").and_then(Value::as_str).unwrap_or_default(),
                        &step
                            .get("args")
                            .and_then(Value::as_array)
                            .cloned()
                            .unwrap_or_default(),
                        &env,
                        &home,
                    );
                    if no_migrations {
                        let mut got = result.unwrap();
                        substitute(&mut got, &root.to_string_lossy(), &home.to_string_lossy());
                        let getter = step.get("name").and_then(Value::as_str).unwrap_or_default();
                        assert!(
                            js_value_eq(
                                &got,
                                &unmigrated_value(getter, &input_object(&input, "global"))
                            ),
                            "case {name} step {i}: got {got}"
                        );
                    } else if let Some(e) = want.get("error") {
                        assert_eq!(result.err().as_deref(), e.as_str(), "case {name} step {i}")
                    } else {
                        let mut got = result.unwrap();
                        substitute(&mut got, &root.to_string_lossy(), &home.to_string_lossy());
                        assert!(
                            js_value_eq(&got, want.get("value").unwrap_or(&Value::Null)),
                            "case {name} step {i}: got {got}, want {}",
                            want.get("value").unwrap_or(&Value::Null)
                        )
                    }
                }
                "set" => {
                    let result = set(
                        &mut manager,
                        step.get("name").and_then(Value::as_str).unwrap_or_default(),
                        &step
                            .get("args")
                            .and_then(Value::as_array)
                            .cloned()
                            .unwrap_or_default(),
                        &mut uuid,
                    );
                    if let Some(e) = want.get("thrown") {
                        assert_eq!(
                            result.err().map(|x| x.to_string()).as_deref(),
                            e.as_str(),
                            "case {name} step {i}"
                        )
                    } else if want.get("writeErrors").is_some() {
                        assert!(result.is_err(), "case {name} step {i} expected write error")
                    } else {
                        assert!(
                            matches!(result, Ok(_) | Err(SettingsWriteError::NotLoaded { .. })),
                            "case {name} step {i}: {result:?}"
                        )
                    }
                }
                "drainErrors" => {
                    let errors = manager.drain_errors();
                    let got=errors.iter().map(|e|json!({"scope":e.scope.as_str(),"path":e.path.as_ref().map(|p|p.to_string_lossy().replace(&root.to_string_lossy().into_owned(),"$ROOT").replace("/.ovo/","/.pi/")),"message":e.kind.to_string(),"diagnostic":e.to_string().replace(&root.to_string_lossy().into_owned(),"$ROOT").replace("/.ovo/","/.pi/")})).collect::<Vec<_>>();
                    if no_migrations {
                        assert_eq!(
                            got.len(),
                            legacy_pending.len(),
                            "case {name} step {i} legacy error count"
                        );
                        for ((scope, key), error) in legacy_pending.iter().zip(got.iter()) {
                            let path = if *scope == "global" {
                                "$ROOT/agent/settings.json"
                            } else {
                                "$ROOT/project/.pi/settings.json"
                            };
                            assert_eq!(error.get("scope").and_then(Value::as_str), Some(*scope));
                            assert_eq!(
                                error.get("path").and_then(Value::as_str),
                                Some(path),
                                "case {name} step {i} legacy path"
                            );
                            assert_eq!(
                                error.get("message").and_then(Value::as_str),
                                Some(format!("legacy setting `{key}` is not migrated").as_str()),
                                "case {name} step {i} legacy kind"
                            );
                        }
                        legacy_pending.clear();
                    } else if case
                        .get("classes")
                        .and_then(Value::as_array)
                        .is_some_and(|classes| {
                            classes
                                .iter()
                                .any(|class| class.as_str() == Some("engine-error-text"))
                        })
                    {
                        let expected = want
                            .get("errors")
                            .and_then(Value::as_array)
                            .cloned()
                            .unwrap_or_default();
                        assert_eq!(
                            got.len(),
                            expected.len(),
                            "case {name} step {i} error count"
                        );
                        for (got, expected) in got.iter().zip(expected.iter()) {
                            assert_eq!(got.get("scope"), expected.get("scope"));
                            assert_eq!(got.get("path"), expected.get("path"));
                            let diagnostic = got
                                .get("diagnostic")
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            let prefix = expected
                                .get("diagnostic")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .split("settings.json: ")
                                .next()
                                .unwrap_or_default();
                            assert!(
                                diagnostic.starts_with(prefix),
                                "case {name} step {i} diagnostic prefix"
                            );
                            assert!(
                                diagnostic.len() > prefix.len(),
                                "case {name} step {i} diagnostic message"
                            );
                        }
                    } else {
                        assert_eq!(
                            &Value::Array(got),
                            want.get("errors").unwrap_or(&Value::Null),
                            "case {name} step {i}"
                        );
                    }
                }
                _ => panic!("unknown op {op}"),
            }
            if let Some(files) = want.get("files").and_then(Value::as_object) {
                for key in ["global", "project", "projectConfigDir"] {
                    if let Some(value) = files.get(key) {
                        file_expectation.insert(key.to_owned(), value.clone());
                    }
                }
            }
            if no_migrations {
                assert_legacy_verbatim(&root, &input);
                assert_eq!(
                    root.join("project").join(CONFIG_DIR_NAME).is_dir(),
                    file_expectation
                        .get("projectConfigDir")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    "case {name} step {i} project dir"
                );
            } else {
                compare_files(
                    &root,
                    &Value::Object(Map::from_iter([(
                        "files".to_owned(),
                        Value::Object(file_expectation.clone()),
                    )])),
                    i,
                    &name,
                );
            }
        }
    }
}
