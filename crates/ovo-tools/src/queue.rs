// Ported from earendil-works/pi packages/coding-agent/src/core/tools/file-mutation-queue.ts (MIT).
//! Per-file serialization of mutation operations.

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};

use tokio::sync::Mutex;

use crate::node_error;

/// Canonicalization failure while entering the mutation queue.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum QueueError {
    /// `realpath` failed for a reason other than a missing path component.
    #[error("{0}")]
    RealPath(String),
}

struct Entry {
    tail: Arc<Completion>,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Entry").finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
struct Completion {
    done: std::sync::atomic::AtomicBool,
    notify: tokio::sync::Notify,
    before: Option<Arc<Self>>,
}

impl Completion {
    async fn wait_self(&self) {
        while !self.done.load(std::sync::atomic::Ordering::Acquire) {
            self.notify.notified().await;
        }
    }

    async fn wait(self: &Arc<Self>) {
        let mut chain = Vec::new();
        let mut current = Some(Arc::clone(self));
        while let Some(completion) = current {
            current = completion.before.as_ref().map(Arc::clone);
            chain.push(completion);
        }
        for completion in chain.iter().rev() {
            completion.wait_self().await;
        }
    }

    fn complete(&self) {
        self.done.store(true, std::sync::atomic::Ordering::Release);
        self.notify.notify_one();
    }

    fn chain_done(self: &Arc<Self>) -> bool {
        let mut current = Some(Arc::clone(self));
        while let Some(completion) = current {
            if !completion.done.load(std::sync::atomic::Ordering::Acquire) {
                return false;
            }
            current = completion.before.as_ref().map(Arc::clone);
        }
        true
    }
}

struct ChainGuard {
    state: Arc<State>,
    key: String,
    previous: Arc<Completion>,
    completion: Arc<Completion>,
}

fn release_chain(state: &Arc<State>, key: &str, completion: &Arc<Completion>) {
    completion.complete();
    let mut queues = state
        .queues
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if queues.get(key).is_some_and(|entry| entry.tail.chain_done()) {
        queues.remove(key);
    }
}

impl Drop for ChainGuard {
    fn drop(&mut self) {
        // A dropped `run` future must still release successors. When the drop
        // interrupts an in-flight `tokio::fs` operation, that operation may
        // still finish on its blocking thread; ordering of the filesystem
        // operation itself is then best-effort, but queue bookkeeping is not.
        // Completion waits are transitive through `before`, so completing a
        // dropped waiter cannot let successors bypass its still-running
        // predecessor.
        release_chain(&self.state, &self.key, &self.completion);
    }
}

fn lexical_resolve(path: &Path, cwd: &Path) -> PathBuf {
    let combined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    let mut resolved = PathBuf::new();
    for component in combined.components() {
        match component {
            std::path::Component::Prefix(part) => resolved.push(part.as_os_str()),
            std::path::Component::RootDir => resolved.push(component.as_os_str()),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                let _popped = resolved.pop();
            }
            std::path::Component::Normal(part) => resolved.push(part),
        }
    }
    resolved
}

/// `getPathComparisonKey`: absolute paths compare case-folded on Windows
/// only. The boolean keeps the rule directly testable off Windows.
fn comparison_key(path: &Path, windows: bool) -> String {
    let key = path.to_string_lossy().into_owned();
    if windows { key.to_lowercase() } else { key }
}

#[derive(Debug, Default)]
struct State {
    registration: Mutex<()>,
    queues: StdMutex<HashMap<String, Entry>>,
}

/// Serialize operations targeting the same canonical file.
#[derive(Clone, Debug, Default)]
pub struct FileMutationQueue {
    state: Arc<State>,
}

impl FileMutationQueue {
    /// Construct an independent queue namespace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    async fn key(path: &Path) -> Result<String, QueueError> {
        let cwd =
            std::env::current_dir().map_err(|error| QueueError::RealPath(error.to_string()))?;
        let resolved = lexical_resolve(path, &cwd);
        let canonical = match tokio::fs::canonicalize(&resolved).await {
            Ok(canonical) => canonical,
            Err(error)
                if matches!(error.raw_os_error(), Some(2 | 20))
                    || matches!(
                        error.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
            {
                resolved
            }
            Err(error) => {
                return Err(QueueError::RealPath(node_error::fs_error_with_path(
                    &error,
                    "realpath",
                    &resolved.to_string_lossy(),
                )));
            }
        };
        Ok(comparison_key(&canonical, cfg!(windows)))
    }

    /// Run `fut` after all earlier mutations of the same file finish.
    ///
    /// Registration is serialized so same-file order is FIFO. Different keys
    /// run concurrently. The key is removed when its tail finishes. Dropping
    /// the returned future while it waits or runs still completes its chain
    /// entry; a dropped in-flight filesystem operation may nevertheless finish
    /// later in Tokio's blocking thread.
    ///
    /// # Errors
    /// Returns [`QueueError`] when canonicalization fails for a reason other
    /// than `ENOENT` or `ENOTDIR`.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the mutex guard must remain live until the queue-chain bookkeeping is finished"
    )]
    pub async fn run<F, T>(&self, path: &Path, fut: F) -> Result<T, QueueError>
    where
        F: Future<Output = T>,
    {
        let registration = self.state.registration.lock().await;
        let key = Self::key(path).await?;
        let (completion, previous) = {
            let mut queues = self
                .state
                .queues
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let predecessor = queues.get(&key).map(|entry| Arc::clone(&entry.tail));
            let completion = Arc::new(Completion {
                before: predecessor,
                ..Completion::default()
            });
            let entry = queues.entry(key.clone()).or_insert_with(|| Entry {
                tail: Arc::clone(&completion),
            });
            let previous = std::mem::replace(&mut entry.tail, Arc::clone(&completion));
            (completion, previous)
        };
        drop(registration);
        let chain = ChainGuard {
            state: Arc::clone(&self.state),
            key,
            previous,
            completion: Arc::clone(&completion),
        };
        if !Arc::ptr_eq(&chain.previous, &chain.completion) {
            chain.previous.wait().await;
        }
        let result = fut.await;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_key_case_folds_only_on_windows() {
        let path = Path::new("/tmp/MixedCase.TXT");
        assert_eq!(comparison_key(path, true), "/tmp/mixedcase.txt");
        assert_eq!(comparison_key(path, false), "/tmp/MixedCase.TXT");
    }
}
