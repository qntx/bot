//! Bounded stdout writer task shared by the print modes.

use std::io::Write;

use tokio::sync::{mpsc, watch};

/// A terminal stdout failure or a writer lifecycle failure.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StdoutWriteError {
    /// The output stream failed permanently.
    #[error("stdout write failed: {0}")]
    Write(String),
    /// The writer task ended before acknowledging every record.
    #[error("stdout writer closed before every record was written")]
    Closed,
    /// The writer task could not be joined.
    #[error("stdout writer task failed to join: {0}")]
    Join(String),
}

#[derive(Clone, Debug)]
struct Progress {
    sequence: u64,
    error: Option<String>,
}

fn write_progress(sender: &watch::Sender<Progress>, sequence: u64, error: Option<String>) {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the writer may be shutting down; the terminal state is then already unreachable"
    )]
    let _ = sender.send(Progress { sequence, error });
}

fn write_record(output: &mut Box<dyn Write + Send>, record: &str) -> std::io::Result<()> {
    output.write_all(record.as_bytes())?;
    output.flush()
}

fn write_one(
    output: &mut Box<dyn Write + Send>,
    progress: &watch::Sender<Progress>,
    sequence: u64,
    record: &str,
) -> bool {
    if let Err(error) = write_record(output, record) {
        write_progress(progress, sequence, Some(error.to_string()));
        return false;
    }
    write_progress(progress, sequence, None);
    true
}

fn progress_status(current: &Progress, target: u64) -> Result<bool, StdoutWriteError> {
    if let Some(error) = &current.error {
        return Err(StdoutWriteError::Write(error.clone()));
    }
    Ok(current.sequence >= target)
}

async fn writer_loop(
    mut output: Box<dyn Write + Send>,
    mut receiver: mpsc::Receiver<(u64, String)>,
    progress: watch::Sender<Progress>,
) {
    while let Some((sequence, record)) = receiver.recv().await {
        if !write_one(&mut output, &progress, sequence, &record) {
            return;
        }
    }
    if let Err(error) = output.flush() {
        write_progress(&progress, u64::MAX, Some(error.to_string()));
    }
}

/// A bounded asynchronous writer for stdout records.
///
/// Records stay in submission order. `drain` acknowledges every record
/// submitted so far, which gives the event loop upstream's backpressure
/// semantics without blocking the harness inside its own emit path.
pub struct StdoutWriter {
    sender: Option<mpsc::Sender<(u64, String)>>,
    progress: watch::Receiver<Progress>,
    task: Option<tokio::task::JoinHandle<()>>,
    next: u64,
}

impl std::fmt::Debug for StdoutWriter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StdoutWriter")
            .finish_non_exhaustive()
    }
}

impl StdoutWriter {
    /// Start the writer on `handle` with a bounded queue of 256 records.
    #[must_use]
    pub fn spawn(output: Box<dyn Write + Send>, handle: &tokio::runtime::Handle) -> Self {
        let (sender, receiver) = mpsc::channel::<(u64, String)>(256);
        let (progress_sender, progress) = watch::channel(Progress {
            sequence: 0,
            error: None,
        });
        let task = handle.spawn(writer_loop(output, receiver, progress_sender));
        Self {
            sender: Some(sender),
            progress,
            task: Some(task),
            next: 0,
        }
    }

    fn terminal_error(&self) -> Option<StdoutWriteError> {
        self.progress
            .borrow()
            .error
            .clone()
            .map(StdoutWriteError::Write)
    }

    /// Queue one record.
    ///
    /// # Errors
    /// Returns the terminal writer failure, or `Closed` when the writer is
    /// already shutting down.
    pub async fn write(&mut self, record: String) -> Result<(), StdoutWriteError> {
        if let Some(error) = self.terminal_error() {
            return Err(error);
        }
        let Some(sender) = &self.sender else {
            return Err(StdoutWriteError::Closed);
        };
        self.next = self.next.saturating_add(1);
        let sequence = self.next;
        if sender.send((sequence, record)).await.is_err() {
            return Err(self.terminal_error().unwrap_or(StdoutWriteError::Closed));
        }
        Ok(())
    }

    /// Wait until every record submitted so far has been written.
    ///
    /// # Errors
    /// Returns the terminal writer failure, or `Closed` when the writer
    /// ended without acknowledging the records.
    pub async fn drain(&self) -> Result<(), StdoutWriteError> {
        let mut progress = self.progress.clone();
        loop {
            if progress_status(&progress.borrow(), self.next)? {
                return Ok(());
            }
            if progress.changed().await.is_ok() {
                continue;
            }
            if progress_status(&progress.borrow(), self.next)? {
                return Ok(());
            }
            return Err(StdoutWriteError::Closed);
        }
    }

    /// Close the queue, flush the stream and join the writer task.
    ///
    /// # Errors
    /// Returns a terminal write, flush, or task failure.
    pub async fn finish(mut self) -> Result<(), StdoutWriteError> {
        drop(self.sender.take());
        let Some(task) = self.task.take() else {
            return Err(StdoutWriteError::Closed);
        };
        if let Err(error) = task.await {
            return Err(StdoutWriteError::Join(error.to_string()));
        }
        if let Some(error) = self.terminal_error() {
            return Err(error);
        }
        Ok(())
    }
}

impl Drop for StdoutWriter {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}
