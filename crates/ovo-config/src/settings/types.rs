// Ported from earendil-works/pi packages/coding-agent/src/core/settings-manager.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/settings-schema.ts (MIT).
//! Public typed views of settings values.

use serde_json::{Map, Value};

macro_rules! string_enum {
    ($name:ident { $($variant:ident = $text:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[non_exhaustive]
        #[doc = concat!("The `", stringify!($name), "` settings value.")]
        pub enum $name { $(#[doc = concat!("The `", stringify!($variant), "` value.")]
            $variant),+
        }
        impl $name {
            /// The upstream settings string.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text),+ }
            }
            /// Parses the upstream settings string.
            #[must_use]
            pub fn parse(text: &str) -> Option<Self> {
                match text { $($text => Some(Self::$variant),)+ _ => None }
            }
        }
    };
}

string_enum!(Transport { Auto = "auto", Sse = "sse", Websocket = "websocket", WebsocketCached = "websocket-cached" });
string_enum!(SessionShareDestination { Auto = "auto", Gist = "gist", Radius = "radius" });
string_enum!(SteeringMode { All = "all", OneAtATime = "one-at-a-time" });
string_enum!(CacheWarmingMode { Off = "off", Streaming = "streaming", Idle = "idle" });
string_enum!(DefaultProjectTrust { Ask = "ask", Always = "always", Never = "never" });
string_enum!(DoubleEscapeAction { Fork = "fork", Tree = "tree", None = "none" });
string_enum!(TreeFilterMode { Default = "default", NoTools = "no-tools", UserOnly = "user-only", LabeledOnly = "labeled-only", All = "all" });
string_enum!(TuiMode { Regular = "regular", Fullscreen = "fullscreen" });
string_enum!(FullscreenExitOutput { Transcript = "transcript", ResumeHint = "resume-hint" });
string_enum!(FullscreenScrollbar { Auto = "auto", Always = "always", Hidden = "hidden" });
string_enum!(MermaidRenderingMode { Off = "off", Streaming = "streaming", Final = "final" });
string_enum!(TerminalImageProtocol { Kitty = "kitty", Iterm2 = "iterm2" });

/// Startup output verbosity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuietStartup {
    /// Show all startup output.
    Off,
    /// Hide all startup output.
    On,
    /// Keep only the startup header.
    Header,
}

impl QuietStartup {
    /// Writes the upstream JSON value.
    #[must_use]
    pub fn as_value(self) -> Value {
        match self {
            Self::Off => Value::Bool(false),
            Self::On => Value::Bool(true),
            Self::Header => Value::String("header".to_owned()),
        }
    }
}

/// Mouse-wheel scroll distance in fullscreen mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WheelScrollLines {
    /// Use the terminal default.
    Auto,
    /// A fixed number of lines.
    Lines(u32),
}

/// Resolved compaction settings.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompactionSettings {
    /// Whether automatic compaction is enabled.
    pub enabled: bool,
    /// Tokens reserved for continuation.
    pub reserve_tokens: u64,
    /// Recent tokens kept uncompacted.
    pub keep_recent_tokens: u64,
}

/// Resolved branch-summary settings.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BranchSummarySettings {
    /// Tokens reserved for a branch summary.
    pub reserve_tokens: f64,
    /// Whether prompting is skipped.
    pub skip_prompt: bool,
}

/// Resolved agent retry settings.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RetrySettings {
    /// Whether retries are enabled.
    pub enabled: bool,
    /// Maximum retry attempts.
    pub max_retries: f64,
    /// Base retry delay in milliseconds.
    pub base_delay_ms: f64,
    /// Maximum agent retry delay in milliseconds.
    pub max_agent_delay_ms: f64,
}

/// Provider retry settings, with only the retry-delay default filled in.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ProviderRetrySettings {
    /// Optional provider timeout.
    pub timeout_ms: Option<f64>,
    /// Optional provider retry count.
    pub max_retries: Option<f64>,
    /// Maximum provider retry delay.
    pub max_retry_delay_ms: f64,
}

/// Thinking token budgets. The raw object is retained so writing it back
/// preserves fields this crate does not know.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ThinkingBudgets {
    /// Raw settings object.
    pub raw: Map<String, Value>,
}

/// Terminal capability overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::option_option,
    reason = "upstream distinguishes an absent override from images: null"
)]
#[non_exhaustive]
pub struct TerminalCapabilityOverrides {
    /// Image protocol override; `Some(None)` is upstream's `images: null`.
    pub images: Option<Option<TerminalImageProtocol>>,
    /// True-color override.
    pub true_color: Option<bool>,
    /// Hyperlink override.
    pub hyperlinks: Option<bool>,
}

/// A package source. Object forms retain their raw object so writes preserve
/// unknown fields.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PackageSource {
    /// Load all resources from this package.
    All(String),
    /// A package source with resource filters.
    Filtered(Map<String, Value>),
}

/// Warning switches, retaining unknown keys verbatim.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Warnings {
    /// Raw settings object.
    pub raw: Map<String, Value>,
}

impl Warnings {
    /// Creates a warning view from its raw object.
    #[must_use]
    pub const fn new(raw: Map<String, Value>) -> Self {
        Self { raw }
    }
}

/// Transcript notice visibility with upstream defaults filled in.
#[derive(Clone, Debug, Default, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the upstream settings object is four independent boolean switches"
)]
#[non_exhaustive]
pub struct Notices {
    /// Cache-miss notices.
    pub cache_misses: bool,
    /// Cache-warming notices.
    pub cache_warming: bool,
    /// Compaction-cost notices.
    pub compaction_costs: bool,
    /// Reasoning-drop notices.
    pub reasoning_drops: bool,
}

/// One transcript notice key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NoticeKey {
    /// Cache misses.
    CacheMisses,
    /// Cache warming.
    CacheWarming,
    /// Compaction costs.
    CompactionCosts,
    /// Reasoning drops.
    ReasoningDrops,
}

impl NoticeKey {
    /// The upstream settings key.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CacheMisses => "cacheMisses",
            Self::CacheWarming => "cacheWarming",
            Self::CompactionCosts => "compactionCosts",
            Self::ReasoningDrops => "reasoningDrops",
        }
    }
}
