//! Shared integration-test support.

pub(crate) mod faux;
pub(crate) mod replay;

pub(crate) use ovo_testkit::support::{js_value_eq, vector, vector_cases};
pub(crate) use replay::*;

#[derive(Default)]
pub(crate) struct CountWake(pub(crate) std::sync::atomic::AtomicUsize);

impl std::task::Wake for CountWake {
    fn wake(self: std::sync::Arc<Self>) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}
