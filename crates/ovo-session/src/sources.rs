//! Injected clock and id generators.

use std::time::{SystemTime, UNIX_EPOCH};

/// Injected clock and id generators. Production: [`SystemSources`].
pub trait Sources: Send + Sync {
    /// Milliseconds since the Unix epoch (`Date.now()` / `new Date()`).
    fn now_ms(&self) -> i64;
    /// One `crypto.randomUUID()` string; entry ids are its first 8 characters.
    fn random_uuid(&self) -> String;
    /// One `UUIDv7` session id (`uuidv7()`).
    fn uuid_v7(&self) -> String;
}

/// Wall-clock time and random UUIDs, lowercase hyphenated.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemSources;

impl Sources for SystemSources {
    fn now_ms(&self) -> i64 {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(duration) => duration.as_millis().try_into().unwrap_or(i64::MAX),
            Err(error) => -i64::try_from(error.duration().as_millis()).unwrap_or(i64::MAX),
        }
    }

    fn random_uuid(&self) -> String {
        uuid::Uuid::new_v4().to_string()
    }

    fn uuid_v7(&self) -> String {
        uuid::Uuid::now_v7().to_string()
    }
}
