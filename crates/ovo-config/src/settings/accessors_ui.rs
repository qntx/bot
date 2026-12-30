// Ported from earendil-works/pi packages/coding-agent/src/core/settings-manager.ts (MIT).
//! Application, resource, terminal, and notice settings accessors.

use ovo_ai::auth::Env;
use serde_json::Value;

use super::accessors::{
    enum_value, float_value, number, package_value, string_array, value_string,
};
use super::{
    DEFAULT_TOOL_NAMES, DoubleEscapeAction, FullscreenExitOutput, FullscreenScrollbar,
    MermaidRenderingMode, NoticeKey, Notices, PackageSource, SettingsManager, SettingsWriteError,
    TerminalCapabilityOverrides, TerminalImageProtocol, ThinkingBudgets, TreeFilterMode, TuiMode,
    Warnings, WheelScrollLines, apply_tool_modifiers, bool_value, nested, object, strings,
};

impl SettingsManager {
    /// Package sources.
    #[must_use]
    pub fn packages(&self) -> Vec<PackageSource> {
        self.settings()
            .get("packages")
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |items| {
                items
                    .iter()
                    .filter_map(|item| match item {
                        Value::String(source) => Some(PackageSource::All(source.clone())),
                        Value::Object(object) => Some(PackageSource::Filtered(object.clone())),
                        _ => None,
                    })
                    .collect()
            })
    }

    /// Sets global package sources.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_packages(&mut self, packages: Vec<PackageSource>) -> Result<(), SettingsWriteError> {
        self.set_global_value("packages", Some(package_value(packages)))
    }

    /// Sets project package sources.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_project_packages(
        &mut self,
        packages: Vec<PackageSource>,
    ) -> Result<(), SettingsWriteError> {
        self.set_project_value("packages", package_value(packages))
    }

    /// Extension paths.
    #[must_use]
    pub fn extension_paths(&self) -> Vec<String> {
        strings(self.settings().get("extensions")).unwrap_or_default()
    }

    /// Sets global extension paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_extension_paths(&mut self, paths: Vec<String>) -> Result<(), SettingsWriteError> {
        self.set_global_value("extensions", Some(string_array(paths)))
    }

    /// Sets project extension paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_project_extension_paths(
        &mut self,
        paths: Vec<String>,
    ) -> Result<(), SettingsWriteError> {
        self.set_project_value("extensions", string_array(paths))
    }

    /// Skill paths.
    #[must_use]
    pub fn skill_paths(&self) -> Vec<String> {
        strings(self.settings().get("skills")).unwrap_or_default()
    }

    /// Sets global skill paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_skill_paths(&mut self, paths: Vec<String>) -> Result<(), SettingsWriteError> {
        self.set_global_value("skills", Some(string_array(paths)))
    }

    /// Sets project skill paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_project_skill_paths(
        &mut self,
        paths: Vec<String>,
    ) -> Result<(), SettingsWriteError> {
        self.set_project_value("skills", string_array(paths))
    }

    /// Prompt template paths.
    #[must_use]
    pub fn prompt_template_paths(&self) -> Vec<String> {
        strings(self.settings().get("prompts")).unwrap_or_default()
    }

    /// Sets global prompt template paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_prompt_template_paths(
        &mut self,
        paths: Vec<String>,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value("prompts", Some(string_array(paths)))
    }

    /// Sets project prompt template paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_project_prompt_template_paths(
        &mut self,
        paths: Vec<String>,
    ) -> Result<(), SettingsWriteError> {
        self.set_project_value("prompts", string_array(paths))
    }

    /// Theme paths.
    #[must_use]
    pub fn theme_paths(&self) -> Vec<String> {
        strings(self.settings().get("themes")).unwrap_or_default()
    }

    /// Sets global theme paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_theme_paths(&mut self, paths: Vec<String>) -> Result<(), SettingsWriteError> {
        self.set_global_value("themes", Some(string_array(paths)))
    }

    /// Sets project theme paths.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_project_theme_paths(
        &mut self,
        paths: Vec<String>,
    ) -> Result<(), SettingsWriteError> {
        self.set_project_value("themes", string_array(paths))
    }

    /// Whether skill commands are enabled.
    #[must_use]
    pub fn enable_skill_commands(&self) -> bool {
        bool_value(self.settings().get("enableSkillCommands")).unwrap_or(true)
    }

    /// Sets skill commands enabled.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_enable_skill_commands(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_value("enableSkillCommands", Some(Value::Bool(enabled)))
    }

    /// Custom thinking budgets.
    #[must_use]
    pub fn thinking_budgets(&self) -> Option<ThinkingBudgets> {
        object(self.settings(), "thinkingBudgets")
            .cloned()
            .map(|raw| ThinkingBudgets { raw })
    }

    /// Terminal capability overrides.
    #[must_use]
    pub fn terminal_capability_overrides(&self) -> TerminalCapabilityOverrides {
        let terminal = object(self.settings(), "terminal");
        let images =
            terminal
                .and_then(|object| object.get("images"))
                .and_then(|value| match value {
                    Value::String(text) => TerminalImageProtocol::parse(text).map(Some),
                    Value::Bool(false) => Some(None),
                    _ => None,
                });
        TerminalCapabilityOverrides {
            images,
            true_color: terminal
                .and_then(|object| object.get("trueColor"))
                .and_then(Value::as_bool),
            hyperlinks: terminal
                .and_then(|object| object.get("hyperlinks"))
                .and_then(Value::as_bool),
        }
    }

    /// Whether images are shown.
    #[must_use]
    pub fn show_images(&self) -> bool {
        bool_value(nested(self.settings(), "terminal", "showImages")).unwrap_or(true)
    }

    /// Sets image visibility.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_show_images(&mut self, show: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("terminal", "showImages", Value::Bool(show))
    }

    /// Image width in terminal cells.
    #[must_use]
    pub fn image_width_cells(&self) -> f64 {
        number(nested(self.settings(), "terminal", "imageWidthCells"), 60.0)
            .floor()
            .max(1.0)
    }

    /// Sets image width in terminal cells.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_image_width_cells(&mut self, width: f64) -> Result<(), SettingsWriteError> {
        self.set_global_nested(
            "terminal",
            "imageWidthCells",
            float_value(width.floor().max(1.0)),
        )
    }

    /// Whether the terminal clears on shrink.
    #[must_use]
    pub fn clear_on_shrink(&self, env: &dyn Env) -> bool {
        if let Some(value) = bool_value(nested(self.settings(), "terminal", "clearOnShrink")) {
            return value;
        }
        env.get("OVO_CLEAR_ON_SHRINK")
            .is_some_and(|value| value == "1")
    }

    /// Sets clear-on-shrink.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_clear_on_shrink(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("terminal", "clearOnShrink", Value::Bool(enabled))
    }

    /// Whether terminal progress is shown.
    #[must_use]
    pub fn show_terminal_progress(&self) -> bool {
        bool_value(nested(self.settings(), "terminal", "showTerminalProgress")).unwrap_or(false)
    }

    /// Sets terminal progress visibility.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_show_terminal_progress(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("terminal", "showTerminalProgress", Value::Bool(enabled))
    }

    /// TUI mode.
    #[must_use]
    pub fn tui_mode(&self) -> TuiMode {
        if self.settings().get("tuiMode").and_then(Value::as_str) == Some("regular") {
            TuiMode::Regular
        } else {
            TuiMode::Fullscreen
        }
    }

    /// Sets TUI mode.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_tui_mode(&mut self, mode: TuiMode) -> Result<(), SettingsWriteError> {
        self.set_global_value("tuiMode", Some(Value::String(mode.as_str().to_owned())))
    }

    /// Fullscreen exit output behavior.
    #[must_use]
    pub fn fullscreen_exit_output(&self) -> FullscreenExitOutput {
        if self
            .settings()
            .get("fullscreenExitOutput")
            .and_then(Value::as_str)
            == Some("resume-hint")
        {
            FullscreenExitOutput::ResumeHint
        } else {
            FullscreenExitOutput::Transcript
        }
    }

    /// Sets fullscreen exit output behavior.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_fullscreen_exit_output(
        &mut self,
        output: FullscreenExitOutput,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "fullscreenExitOutput",
            Some(Value::String(output.as_str().to_owned())),
        )
    }

    /// Fullscreen scrollbar behavior.
    #[must_use]
    pub fn fullscreen_scrollbar(&self) -> FullscreenScrollbar {
        enum_value(
            self.settings(),
            "fullscreenScrollbar",
            FullscreenScrollbar::parse,
            FullscreenScrollbar::Auto,
        )
    }

    /// Sets fullscreen scrollbar behavior.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_fullscreen_scrollbar(
        &mut self,
        mode: FullscreenScrollbar,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "fullscreenScrollbar",
            Some(Value::String(mode.as_str().to_owned())),
        )
    }

    /// Whether fullscreen copy-on-select is enabled.
    #[must_use]
    pub fn fullscreen_copy_on_select(&self) -> bool {
        bool_value(self.settings().get("fullscreenCopyOnSelect")).unwrap_or(true)
    }

    /// Sets fullscreen copy-on-select.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_fullscreen_copy_on_select(
        &mut self,
        enabled: bool,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value("fullscreenCopyOnSelect", Some(Value::Bool(enabled)))
    }

    /// Fullscreen wheel scroll lines.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the preceding clamp makes the conversion exact"
    )]
    pub fn fullscreen_wheel_scroll_lines(&self) -> WheelScrollLines {
        match self.settings().get("fullscreenWheelScrollLines") {
            Some(Value::Number(number)) => number
                .as_f64()
                .filter(|n| n.is_finite())
                .map_or(WheelScrollLines::Auto, |n| {
                    WheelScrollLines::Lines((n.floor().clamp(1.0, 100.0)) as u32)
                }),
            _ => WheelScrollLines::Auto,
        }
    }

    /// Sets fullscreen wheel scroll lines.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_fullscreen_wheel_scroll_lines(
        &mut self,
        lines: WheelScrollLines,
    ) -> Result<(), SettingsWriteError> {
        let value = match lines {
            WheelScrollLines::Auto => Value::String("auto".to_owned()),
            WheelScrollLines::Lines(lines) => Value::from(lines.clamp(1, 100)),
        };
        self.set_global_value("fullscreenWheelScrollLines", Some(value))
    }

    /// Whether images are auto-resized.
    #[must_use]
    pub fn image_auto_resize(&self) -> bool {
        bool_value(nested(self.settings(), "images", "autoResize")).unwrap_or(true)
    }

    /// Sets image auto-resize.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_image_auto_resize(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("images", "autoResize", Value::Bool(enabled))
    }

    /// Whether images are blocked.
    #[must_use]
    pub fn block_images(&self) -> bool {
        bool_value(nested(self.settings(), "images", "blockImages")).unwrap_or(false)
    }

    /// Sets image blocking.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_block_images(&mut self, blocked: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("images", "blockImages", Value::Bool(blocked))
    }

    /// Enabled model patterns.
    #[must_use]
    pub fn enabled_models(&self) -> Option<Vec<String>> {
        strings(self.settings().get("enabledModels"))
    }

    /// Default tool selection.
    #[must_use]
    pub fn default_tools(&self) -> Option<Vec<String>> {
        let value = self.settings().get("defaultTools")?;
        let entries = value.as_array().map_or_else(Vec::new, |items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect::<Vec<_>>()
        });
        let plain = entries
            .iter()
            .filter(|entry| !super::is_tool_modifier(entry))
            .cloned()
            .collect::<Vec<_>>();
        let base = if !plain.is_empty() || entries.is_empty() {
            plain
        } else {
            DEFAULT_TOOL_NAMES
                .iter()
                .map(|tool| (*tool).to_owned())
                .collect()
        };
        Some(apply_tool_modifiers(&base, &entries))
    }

    /// Sets or removes enabled model patterns.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_enabled_models(
        &mut self,
        patterns: Option<Vec<String>>,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value("enabledModels", patterns.map(string_array))
    }

    /// Double-escape action.
    #[must_use]
    pub fn double_escape_action(&self) -> DoubleEscapeAction {
        enum_value(
            self.settings(),
            "doubleEscapeAction",
            DoubleEscapeAction::parse,
            DoubleEscapeAction::Tree,
        )
    }

    /// Sets double-escape action.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_double_escape_action(
        &mut self,
        action: DoubleEscapeAction,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "doubleEscapeAction",
            Some(Value::String(action.as_str().to_owned())),
        )
    }

    /// Tree filter mode.
    #[must_use]
    pub fn tree_filter_mode(&self) -> TreeFilterMode {
        enum_value(
            self.settings(),
            "treeFilterMode",
            TreeFilterMode::parse,
            TreeFilterMode::Default,
        )
    }

    /// Sets tree filter mode.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_tree_filter_mode(&mut self, mode: TreeFilterMode) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "treeFilterMode",
            Some(Value::String(mode.as_str().to_owned())),
        )
    }

    /// Whether the hardware cursor is shown.
    #[must_use]
    pub fn show_hardware_cursor(&self, env: &dyn Env) -> bool {
        bool_value(self.settings().get("showHardwareCursor")).unwrap_or_else(|| {
            env.get("OVO_HARDWARE_CURSOR")
                .is_some_and(|value| value == "1")
        })
    }

    /// Sets hardware cursor visibility.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_show_hardware_cursor(&mut self, enabled: bool) -> Result<(), SettingsWriteError> {
        self.set_global_value("showHardwareCursor", Some(Value::Bool(enabled)))
    }

    /// Horizontal editor padding.
    #[must_use]
    pub fn editor_padding_x(&self) -> f64 {
        number(self.settings().get("editorPaddingX"), 0.0)
    }

    /// Sets horizontal editor padding, clamped like upstream.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_editor_padding_x(&mut self, padding: f64) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "editorPaddingX",
            Some(float_value(padding.floor().clamp(0.0, 3.0))),
        )
    }

    /// Transcript output padding.
    #[must_use]
    pub fn output_pad(&self) -> u8 {
        u8::from(number(self.settings().get("outputPad"), 1.0) != 0.0)
    }

    /// Sets transcript output padding.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_output_pad(&mut self, padding: u8) -> Result<(), SettingsWriteError> {
        self.set_global_value("outputPad", Some(Value::from(padding)))
    }

    /// Maximum visible autocomplete entries.
    #[must_use]
    pub fn autocomplete_max_visible(&self) -> f64 {
        number(self.settings().get("autocompleteMaxVisible"), 5.0)
    }

    /// Sets maximum visible autocomplete entries.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_autocomplete_max_visible(
        &mut self,
        max_visible: f64,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_value(
            "autocompleteMaxVisible",
            Some(float_value(max_visible.floor().clamp(3.0, 20.0))),
        )
    }

    /// Markdown code block indentation.
    #[must_use]
    pub fn code_block_indent(&self) -> String {
        value_string(nested(self.settings(), "markdown", "codeBlockIndent"))
            .unwrap_or_else(|| "  ".to_owned())
    }

    /// Mermaid rendering mode.
    #[must_use]
    pub fn mermaid_rendering_mode(&self) -> MermaidRenderingMode {
        match nested(self.settings(), "markdown", "mermaid").and_then(Value::as_str) {
            Some("off") => MermaidRenderingMode::Off,
            Some("final") => MermaidRenderingMode::Final,
            _ => MermaidRenderingMode::Streaming,
        }
    }

    /// Sets mermaid rendering mode.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_mermaid_rendering_mode(
        &mut self,
        mode: MermaidRenderingMode,
    ) -> Result<(), SettingsWriteError> {
        self.set_global_nested(
            "markdown",
            "mermaid",
            Value::String(mode.as_str().to_owned()),
        )
    }

    /// Warning settings, retaining unknown keys.
    #[must_use]
    pub fn warnings(&self) -> Warnings {
        Warnings {
            raw: object(self.settings(), "warnings")
                .cloned()
                .unwrap_or_default(),
        }
    }

    /// Replaces warning settings.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_warnings(&mut self, warnings: Warnings) -> Result<(), SettingsWriteError> {
        self.set_global_value("warnings", Some(Value::Object(warnings.raw)))
    }

    /// Transcript notice visibility with defaults filled in.
    #[must_use]
    pub fn notices(&self) -> Notices {
        let object = object(self.settings(), "notices");
        let get = |key| {
            object
                .and_then(|object| object.get(key))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        };
        Notices {
            cache_misses: get("cacheMisses"),
            cache_warming: get("cacheWarming"),
            compaction_costs: get("compactionCosts"),
            reasoning_drops: get("reasoningDrops"),
        }
    }

    /// Shows or hides one transcript notice.
    ///
    /// # Errors
    /// Returns an error when validation or persistence fails.
    pub fn set_notice(&mut self, key: NoticeKey, shown: bool) -> Result<(), SettingsWriteError> {
        self.set_global_nested("notices", key.as_str(), Value::Bool(shown))
    }
}
