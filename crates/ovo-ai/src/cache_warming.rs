// Ported from earendil-works/pi packages/ai/src/cache-warming.ts (MIT).
//! Prompt-cache warming economics: upstream `cache-warming.ts`.
//!
//! The crate owns the deterministic retention, delay, replayability and
//! warm-or-stop calculations. Hosts own timers, cancellation and whether a
//! replay is sent. On Anthropic, the replay options suppress message-thread
//! continuation so a warm request cannot continue the visible conversation.

use tokio_util::sync::CancellationToken;

use crate::api::anthropic_messages::AnthropicMessagesCompat;
use crate::cost::calculate_cost;
use crate::options::{CacheRetention, SimpleStreamOptions, resolve_cache_retention};
use crate::types::api::Api;
use crate::types::model::Model;
use crate::types::usage::Usage;

/// Oldest cache-write age eligible for warming, in milliseconds.
pub const CACHE_WARMING_MAX_AGE_MS: u64 = 60 * 60_000;
/// Oldest idle age eligible for warming, in milliseconds.
pub const CACHE_WARMING_MAX_IDLE_AGE_MS: u64 = 30 * 60_000;
/// Minimum expected savings, in USD, before a warm request is worthwhile.
pub const CACHE_WARMING_MINIMUM_EXPECTED_SAVINGS: f64 = 0.05;
/// Continuation probability used once the turn has gone idle.
pub const CACHE_WARMING_IDLE_CONTINUATION_PROBABILITY: f64 = 0.15;

const U64_RANGE_END: f64 = 18_446_744_073_709_551_616.0;

/// Conversation phase whose continuation probability is evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheWarmingPhase {
    /// The assistant turn is still streaming, so continuation is certain.
    Streaming,
    /// The turn is idle, so only some conversations continue.
    Idle,
}

/// Action selected by the warming economics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheWarmingAction {
    /// Send the one-token cache-read replay.
    Warm,
    /// Do not warm this cache entry.
    Stop,
}

/// Cost inputs and resulting action for one warming decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheWarmingDecision {
    /// Phase whose continuation probability was used.
    pub phase: CacheWarmingPhase,
    /// Cost of the one-token warming request in USD.
    pub warm_cost: f64,
    /// Additional cost of writing rather than reading the prompt cache in USD.
    pub miss_cost: f64,
    /// Probability that the conversation continues.
    pub continuation_probability: f64,
    /// Probability-weighted savings minus the warming cost in USD.
    pub expected_savings: f64,
    /// Whether the model prices cache usage and the prompt is non-empty.
    pub economics_available: bool,
    /// Action selected by the economic threshold.
    pub action: CacheWarmingAction,
}

/// Delay before refreshing a cache entry with `ttl_ms` milliseconds left.
///
/// No delay exists at or below the ten-second safety floor. Above it the
/// delay is the floor of `min(ttl * 0.9, ttl - 10_000)` milliseconds,
/// preserving JavaScript floating-point rounding.
#[must_use]
pub fn get_cache_warming_delay_ms(ttl_ms: u64) -> Option<u64> {
    if ttl_ms <= 10_000 {
        return None;
    }
    let ttl = ttl_ms as f64;
    let delay = (ttl * 0.9).min(ttl - 10_000.0).floor();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the floor is finite, positive and below the u64 range for every u64 input"
    )]
    Some(delay as u64)
}

fn seconds_to_ms(seconds: f64) -> Option<u64> {
    let milliseconds = seconds * 1000.0;
    if !milliseconds.is_finite() || milliseconds < 0.0 || milliseconds >= U64_RANGE_END {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the finite range check above makes truncation the defined conversion"
    )]
    Some(milliseconds as u64)
}

/// Effective prompt-cache TTL in milliseconds.
///
/// `cacheRetention` on the request wins; otherwise the request environment's
/// `PI_CACHE_RETENTION=long` selects the long tier and every other value the
/// short tier. Unknown, negative, non-finite or unrepresentable lifetimes
/// produce no TTL. Fractional milliseconds round down, so a scheduled
/// refresh is slightly ahead of expiry rather than behind it.
#[must_use]
pub fn get_prompt_cache_ttl_ms(
    model: &Model,
    options: Option<&SimpleStreamOptions>,
) -> Option<u64> {
    let retention = resolve_cache_retention(
        options.and_then(|options| options.base.cache_retention),
        options.and_then(|options| options.base.env.as_ref()),
    );
    let prompt_cache = model.prompt_cache.as_ref()?;
    let seconds = match retention {
        CacheRetention::None => return None,
        CacheRetention::Short => prompt_cache.short,
        CacheRetention::Long => prompt_cache.long,
    }?;
    seconds_to_ms(seconds)
}

/// Whether replaying a request cannot alter visible reasoning behavior.
#[must_use]
pub fn is_cache_warming_replayable(model: &Model, options: Option<&SimpleStreamOptions>) -> bool {
    if options.and_then(|options| options.reasoning).is_none()
        || model.api != Api::ANTHROPIC_MESSAGES
    {
        return true;
    }
    AnthropicMessagesCompat::of(model).force_adaptive_thinking
}

/// Copy request options for the one-token warming replay: one output token,
/// `disable_continuation`, no retries and the supplied cancellation signal.
#[must_use]
pub fn get_cache_warming_request_options(
    options: &SimpleStreamOptions,
    signal: CancellationToken,
) -> SimpleStreamOptions {
    let mut replay = options.clone();
    replay.base.max_tokens = Some(1);
    replay.base.disable_continuation = Some(true);
    replay.base.max_retries = Some(0);
    replay.base.signal = Some(signal);
    replay
}

fn priced_usage(model: &Model, mut usage: Usage) -> f64 {
    calculate_cost(model, &mut usage).total
}

fn cache_read_cost(model: &Model, prompt_tokens: u64, output_tokens: u64) -> f64 {
    priced_usage(
        model,
        Usage {
            cache_read: prompt_tokens,
            output: output_tokens,
            ..Usage::default()
        },
    )
}

/// Evaluate warming economics for a prompt of `prompt_tokens` tokens.
#[must_use]
#[expect(
    clippy::suboptimal_flops,
    reason = "JavaScript rounds the multiplication and subtraction separately"
)]
pub fn evaluate_cache_warming(
    model: &Model,
    prompt_tokens: u64,
    phase: CacheWarmingPhase,
) -> CacheWarmingDecision {
    let hit_cost = cache_read_cost(model, prompt_tokens, 0);
    let miss_base_cost = if model.cost.cache_write > 0.0 {
        priced_usage(
            model,
            Usage {
                cache_write: prompt_tokens,
                ..Usage::default()
            },
        )
    } else {
        priced_usage(
            model,
            Usage {
                input: prompt_tokens,
                ..Usage::default()
            },
        )
    };
    let warm_cost = cache_read_cost(model, prompt_tokens, 1);
    let miss_delta = miss_base_cost - hit_cost;
    let miss_cost = if miss_delta.is_nan() || miss_delta > 0.0 {
        miss_delta
    } else {
        0.0
    };
    let continuation_probability = match phase {
        CacheWarmingPhase::Streaming => 1.0,
        CacheWarmingPhase::Idle => CACHE_WARMING_IDLE_CONTINUATION_PROBABILITY,
    };
    let economics_available = prompt_tokens > 0 && (hit_cost > 0.0 || miss_base_cost > 0.0);
    let expected_savings = continuation_probability * miss_cost - warm_cost;
    let action = if expected_savings >= CACHE_WARMING_MINIMUM_EXPECTED_SAVINGS {
        CacheWarmingAction::Warm
    } else {
        CacheWarmingAction::Stop
    };
    CacheWarmingDecision {
        phase,
        warm_cost,
        miss_cost,
        continuation_probability,
        expected_savings,
        economics_available,
        action,
    }
}
