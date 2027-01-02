// Ported from earendil-works/pi packages/ai/src/auth/oauth/device-code.ts (MIT).
//! RFC 8628 device authorization polling loop.

use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::auth::resolve::AuthClock;
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::provider::BoxFuture;

const CANCEL_MESSAGE: &str = "Login cancelled";
const TIMEOUT_MESSAGE: &str = "Device flow timed out";
const SLOW_DOWN_TIMEOUT_MESSAGE: &str = "Device flow timed out after one or more slow_down responses. This is often caused by clock drift in WSL or VM environments. Please sync or restart the VM clock and try again.";
const MINIMUM_INTERVAL_MS: f64 = 1000.0;
const DEFAULT_POLL_INTERVAL_SECONDS: f64 = 5.0;
const SLOW_DOWN_INTERVAL_INCREMENT_MS: f64 = 5000.0;

/// Single poll outcome returned by a provider device-token endpoint.
#[derive(Debug)]
pub enum DevicePollResult<T> {
    /// User has not completed authorization yet.
    Pending,
    /// Server asked the client to slow down, optionally specifying a new interval in seconds.
    SlowDown {
        /// New minimum interval in seconds, when provided.
        interval_seconds: Option<f64>,
    },
    /// Authorization completed successfully.
    Complete(T),
    /// Terminal authorization failure.
    Failed(String),
}

/// Configuration for [`poll_device_code_flow`].
pub struct DeviceCodePollOptions<'a> {
    /// Suggested initial interval in seconds (`None` defaults to 5 s).
    pub interval_seconds: Option<f64>,
    /// Lifetime of the device code in seconds (`None` polls until cancelled).
    pub expires_in_seconds: Option<f64>,
    /// Whether to wait one interval before sending the first poll request.
    pub wait_before_first_poll: bool,
    /// Cancellation signal.
    pub signal: &'a CancellationToken,
    /// Clock used to compute deadlines (injectable for paused-clock tests).
    pub clock: &'a AuthClock,
}

impl std::fmt::Debug for DeviceCodePollOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceCodePollOptions")
            .field("interval_seconds", &self.interval_seconds)
            .field("expires_in_seconds", &self.expires_in_seconds)
            .field("wait_before_first_poll", &self.wait_before_first_poll)
            .finish_non_exhaustive()
    }
}

/// Sleep for `duration`, returning early with `CANCEL_MESSAGE` if `signal` cancels.
///
/// # Errors
/// Returns `ModelsErrorCode::Oauth` with `"Login cancelled"` on abort.
pub async fn abortable_sleep(
    duration: Duration,
    signal: &CancellationToken,
) -> Result<(), ModelsError> {
    if signal.is_cancelled() {
        return Err(ModelsError::new(ModelsErrorCode::Oauth, CANCEL_MESSAGE));
    }
    tokio::select! {
        biased;
        () = signal.cancelled() => Err(ModelsError::new(ModelsErrorCode::Oauth, CANCEL_MESSAGE)),
        () = tokio::time::sleep(duration) => Ok(()),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "ms is clamped to finite non-negative milliseconds before conversion"
)]
fn ms_to_duration(ms: f64) -> Duration {
    if !ms.is_finite() || ms <= 0.0 {
        return Duration::ZERO;
    }
    let clamped = ms.min(u64::MAX as f64);
    Duration::from_millis(clamped.floor() as u64)
}

fn next_interval_ms(current_ms: f64, server_seconds: Option<f64>) -> f64 {
    if let Some(seconds) = server_seconds
        && seconds.is_finite()
        && seconds > 0.0
    {
        return (seconds * 1000.0).floor().max(MINIMUM_INTERVAL_MS);
    }
    (current_ms + SLOW_DOWN_INTERVAL_INCREMENT_MS).max(MINIMUM_INTERVAL_MS)
}

/// Run an RFC 8628 polling loop honoring `slow_down`, expiry deadlines, and cancellation.
///
/// # Errors
/// Returns `ModelsErrorCode::Oauth` on cancellation, expiry timeout, or provider failure.
pub async fn poll_device_code_flow<T, F>(
    options: DeviceCodePollOptions<'_>,
    mut poll: F,
) -> Result<T, ModelsError>
where
    F: FnMut() -> BoxFuture<'static, Result<DevicePollResult<T>, ModelsError>>,
{
    let deadline = options
        .expires_in_seconds
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
        .map_or(f64::INFINITY, |seconds| {
            seconds.mul_add(1000.0, (options.clock)())
        });
    let mut interval_ms = (options
        .interval_seconds
        .unwrap_or(DEFAULT_POLL_INTERVAL_SECONDS)
        * 1000.0)
        .floor()
        .max(MINIMUM_INTERVAL_MS);
    let mut slow_down_responses = 0_u32;

    if options.wait_before_first_poll {
        let remaining = deadline - (options.clock)();
        if remaining > 0.0 {
            abortable_sleep(ms_to_duration(interval_ms.min(remaining)), options.signal).await?;
        }
    }

    loop {
        if (options.clock)().partial_cmp(&deadline) != Some(std::cmp::Ordering::Less) {
            break;
        }
        if options.signal.is_cancelled() {
            return Err(ModelsError::new(ModelsErrorCode::Oauth, CANCEL_MESSAGE));
        }
        match poll().await? {
            DevicePollResult::Complete(value) => return Ok(value),
            DevicePollResult::Failed(message) => {
                return Err(ModelsError::new(ModelsErrorCode::Oauth, message));
            }
            DevicePollResult::Pending => {}
            DevicePollResult::SlowDown { interval_seconds } => {
                slow_down_responses = slow_down_responses.saturating_add(1);
                interval_ms = next_interval_ms(interval_ms, interval_seconds);
            }
        }
        let remaining = deadline - (options.clock)();
        if remaining <= 0.0 {
            break;
        }
        abortable_sleep(ms_to_duration(interval_ms.min(remaining)), options.signal).await?;
    }

    let message = if slow_down_responses > 0 {
        SLOW_DOWN_TIMEOUT_MESSAGE
    } else {
        TIMEOUT_MESSAGE
    };
    Err(ModelsError::new(ModelsErrorCode::Oauth, message))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn paused_clock(base_ms: f64) -> AuthClock {
        let start = tokio::time::Instant::now();
        Arc::new(move || {
            #[expect(clippy::cast_precision_loss, reason = "test elapsed ms fits f64")]
            let elapsed = start.elapsed().as_millis() as f64;
            base_ms + elapsed
        })
    }

    type PollFuture =
        std::pin::Pin<Box<dyn Future<Output = Result<DevicePollResult<()>, ModelsError>> + Send>>;

    fn slow_down_then_pending(counter: Arc<AtomicUsize>) -> impl FnMut() -> PollFuture {
        move || {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            let result = if n == 0 {
                DevicePollResult::SlowDown {
                    interval_seconds: None,
                }
            } else {
                DevicePollResult::Pending
            };
            Box::pin(async move { Ok(result) })
        }
    }

    fn always_pending() -> PollFuture {
        Box::pin(async { Ok(DevicePollResult::Pending) })
    }

    #[tokio::test(start_paused = true)]
    async fn device_flow_honors_slow_down_and_fifteen_minute_deadline() {
        let clock = paused_clock(1_000_000.0);
        let signal = CancellationToken::new();
        let polls = Arc::new(AtomicUsize::new(0));
        let start = tokio::time::Instant::now();
        let err = poll_device_code_flow::<(), _>(
            DeviceCodePollOptions {
                interval_seconds: Some(1.0),
                expires_in_seconds: Some(15.0 * 60.0),
                wait_before_first_poll: false,
                signal: &signal,
                clock: &clock,
            },
            slow_down_then_pending(Arc::clone(&polls)),
        )
        .await
        .expect_err("must time out at 15 minutes");
        assert!(err.to_string().contains("slow_down"), "got: {err}");
        assert_eq!(start.elapsed(), Duration::from_mins(15));
        // First poll triggers slow_down (1s -> 6s), so 900s / 6s = 150 intervals (151 polls max).
        assert_eq!(polls.load(Ordering::SeqCst), 150);
    }

    #[tokio::test(start_paused = true)]
    async fn device_flow_cancels_immediately_during_sleep() {
        let clock = paused_clock(1_000_000.0);
        let signal = CancellationToken::new();
        let cancel = signal.clone();
        let task = tokio::spawn(async move {
            poll_device_code_flow::<(), _>(
                DeviceCodePollOptions {
                    interval_seconds: Some(30.0),
                    expires_in_seconds: Some(900.0),
                    wait_before_first_poll: true,
                    signal: &signal,
                    clock: &clock,
                },
                always_pending,
            )
            .await
        });
        cancel.cancel();
        let err = task.await.expect("join").expect_err("cancelled");
        assert_eq!(err.to_string(), CANCEL_MESSAGE);
    }
}
