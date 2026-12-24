//! `/// parity: JSON-MODE` — bounded stdout writer used by the print modes.

use std::io::Write;

use tokio::sync::{mpsc, watch};

/// A terminal stdout failure or a writer lifecycle failure.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub(crate) enum StdoutWriteError {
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

/// Records stay in submission order. The worker owns stdout until the
/// print loop drops the sender after disposal.
#[derive(Debug)]
pub(crate) struct StdoutWriter {
    sender: mpsc::Sender<String>,
    progress: watch::Receiver<Result<u64, StdoutWriteError>>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
    submitted: u64,
}

fn writer_loop(
    mut output: Box<dyn Write + Send>,
    mut receiver: mpsc::Receiver<String>,
    ack: &watch::Sender<Result<u64, StdoutWriteError>>,
) -> std::io::Result<()> {
    let mut written = 0;
    while let Some(record) = receiver.blocking_recv() {
        if let Err(error) = output
            .write_all(record.as_bytes())
            .and_then(|()| output.flush())
        {
            drop(ack.send_replace(Err(StdoutWriteError::Write(error.to_string()))));
            // Discard queued records, retaining the failed sink until disposal.
            while receiver.blocking_recv().is_some() {}
            break;
        }
        written += 1;
        drop(ack.send_replace(Ok(written)));
    }
    output.flush()
}

impl StdoutWriter {
    pub(crate) fn spawn(output: Box<dyn Write + Send>, handle: &tokio::runtime::Handle) -> Self {
        let (sender, receiver) = mpsc::channel::<String>(256);
        let (ack, progress) = watch::channel(Ok(0));
        let task = handle.spawn_blocking(move || writer_loop(output, receiver, &ack));
        Self {
            sender,
            progress,
            task,
            submitted: 0,
        }
    }

    pub(crate) async fn write(&mut self, record: String) -> Result<(), StdoutWriteError> {
        self.progress.borrow().clone()?;
        self.sender
            .send(record)
            .await
            .map_err(|_| StdoutWriteError::Closed)?;
        self.submitted += 1;
        Ok(())
    }

    pub(crate) async fn drain(&mut self) -> Result<(), StdoutWriteError> {
        while self.progress.borrow_and_update().clone()? < self.submitted {
            self.progress
                .changed()
                .await
                .map_err(|_| StdoutWriteError::Closed)?;
        }
        Ok(())
    }

    pub(crate) async fn finish(self) -> Result<(), StdoutWriteError> {
        drop(self.sender);
        let flush = self
            .task
            .await
            .map_err(|error| StdoutWriteError::Join(error.to_string()))?;
        self.progress.borrow().clone()?;
        flush.map_err(|error| StdoutWriteError::Write(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    struct SharedBuffer {
        bytes: Arc<Mutex<Vec<u8>>>,
        writes: usize,
        flushes: Arc<std::sync::atomic::AtomicUsize>,
        fail_on_write: Option<usize>,
    }

    impl SharedBuffer {
        fn new(fail_on_write: Option<usize>) -> (Self, Arc<Mutex<Vec<u8>>>) {
            let bytes = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    bytes: Arc::clone(&bytes),
                    writes: 0,
                    flushes: Arc::default(),
                    fail_on_write,
                },
                bytes,
            )
        }
    }

    impl Write for SharedBuffer {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            self.writes += 1;
            if self.fail_on_write == Some(self.writes) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken pipe",
                ));
            }
            self.bytes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_from_slice(buffer);
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    fn buffer_text(bytes: &Arc<Mutex<Vec<u8>>>) -> String {
        String::from_utf8(
            bytes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        )
        .expect("utf8")
    }

    #[test]
    fn drain_acknowledges_records_in_order_and_finish_joins() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (output, bytes) = SharedBuffer::new(None);
            let mut writer =
                StdoutWriter::spawn(Box::new(output), &tokio::runtime::Handle::current());
            writer.write("one\n".to_owned()).await.expect("write one");
            writer.write("two\n".to_owned()).await.expect("write two");
            writer.drain().await.expect("drain");
            writer.finish().await.expect("finish");
            assert_eq!(buffer_text(&bytes), "one\ntwo\n");
        });
    }

    #[test]
    fn permanent_write_failure_is_terminal() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (output, _bytes) = SharedBuffer::new(Some(1));
            let flushes = Arc::clone(&output.flushes);
            let mut writer =
                StdoutWriter::spawn(Box::new(output), &tokio::runtime::Handle::current());
            writer.write("lost\n".to_owned()).await.expect("queue");
            let error = writer.drain().await.expect_err("write must fail");
            assert!(
                matches!(error, StdoutWriteError::Write(ref text) if text.contains("broken pipe")),
                "{error}"
            );
            assert!(writer.write("later\n".to_owned()).await.is_err());
            assert_eq!(flushes.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert_eq!(writer.finish().await, Err(error));
            assert_eq!(flushes.load(std::sync::atomic::Ordering::SeqCst), 1);
        });
    }
}
