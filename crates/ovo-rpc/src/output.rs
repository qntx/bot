//! `/// parity: JSON-MODE` — bounded stdout writer shared by print and RPC.

use std::io::{self, Write};
use std::time::Duration;

use tokio::sync::{mpsc, oneshot, watch};

/// A terminal stdout failure or a writer lifecycle failure.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub(crate) enum StdoutWriteError {
    /// The output stream failed permanently.
    #[error("stdout write failed: {0}")]
    Write(String),
    /// The writer ended before acknowledging every record.
    #[error("stdout writer closed before every record was written")]
    Closed,
    /// The dedicated writer thread could not start.
    #[error("stdout writer failed to start: {0}")]
    Spawn(String),
}

#[derive(Debug)]
enum Request {
    Record(String),
    FlushAndClose,
}

/// Closing the channel without `FlushAndClose` abandons pending RPC output.
#[derive(Debug)]
pub(crate) struct StdoutWriter {
    sender: mpsc::Sender<Request>,
    progress: watch::Receiver<Result<u64, StdoutWriteError>>,
    done: oneshot::Receiver<io::Result<()>>,
    submitted: u64,
}

fn retry<T>(
    receiver: &mpsc::Receiver<Request>,
    mut operation: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    loop {
        let error = match operation() {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        if receiver.is_closed() {
            return Err(error);
        }
        if error.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        #[cfg(unix)]
        let no_buffers = error.raw_os_error() == Some(libc::ENOBUFS);
        #[cfg(not(unix))]
        let no_buffers = false;
        // WouldBlock covers both EAGAIN and EWOULDBLOCK.
        if error.kind() != io::ErrorKind::WouldBlock && !no_buffers {
            return Err(error);
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "pi's 10 ms retry runs only in the blocking writer worker"
        )]
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn write_record(
    output: &mut dyn Write,
    mut bytes: &[u8],
    receiver: &mpsc::Receiver<Request>,
) -> io::Result<()> {
    while !bytes.is_empty() {
        let count = retry(receiver, || output.write(bytes))?;
        if count == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        bytes = bytes.split_at(count).1;
    }
    retry(receiver, || output.flush())
}

fn writer_loop(
    mut output: Box<dyn Write + Send>,
    mut receiver: mpsc::Receiver<Request>,
    ack: &watch::Sender<Result<u64, StdoutWriteError>>,
) -> io::Result<()> {
    let mut written = 0;
    while let Some(request) = receiver.blocking_recv() {
        let Request::Record(record) = request else {
            return retry(&receiver, || output.flush());
        };
        if ack.borrow().is_err() {
            continue;
        }
        if let Err(error) = write_record(&mut output, record.as_bytes(), &receiver) {
            drop(ack.send_replace(Err(StdoutWriteError::Write(error.to_string()))));
            continue;
        }
        written += 1;
        drop(ack.send_replace(Ok(written)));
    }
    Ok(())
}

impl StdoutWriter {
    pub(crate) fn spawn(
        output: Box<dyn Write + Send>,
        handle: &tokio::runtime::Handle,
    ) -> Result<Self, StdoutWriteError> {
        let (sender, receiver) = mpsc::channel::<Request>(256);
        let (ack, progress) = watch::channel(Ok(0));
        let (finished, done) = oneshot::channel();
        // A lifetime-long receiver must not occupy a blocking-pool slot
        // required by the handlers whose records it is waiting for.
        let handle = handle.clone();
        std::thread::Builder::new()
            .name("ovo-stdout".into())
            .spawn(move || {
                let _guard = handle.enter();
                drop(finished.send(writer_loop(output, receiver, &ack)));
            })
            .map_err(|e| StdoutWriteError::Spawn(e.to_string()))?;
        Ok(Self {
            sender,
            progress,
            done,
            submitted: 0,
        })
    }

    pub(crate) async fn write(&mut self, record: String) -> Result<(), StdoutWriteError> {
        self.progress.borrow().clone()?;
        self.sender
            .send(Request::Record(record))
            .await
            .map_err(|_| StdoutWriteError::Closed)?;
        self.submitted += 1;
        Ok(())
    }

    /// RPC drains before taking a record. Commit it without a cancellation
    /// point between removing it from the stream and handing it to the writer.
    pub(crate) fn submit_drained(&mut self, record: String) -> Result<(), StdoutWriteError> {
        self.sender
            .try_send(Request::Record(record))
            .map_err(|_| StdoutWriteError::Closed)?;
        self.submitted += 1;
        Ok(())
    }

    pub(crate) fn has_pending(&self) -> bool {
        matches!(*self.progress.borrow(), Ok(written) if written < self.submitted)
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
        self.sender
            .send(Request::FlushAndClose)
            .await
            .map_err(|_| StdoutWriteError::Closed)?;
        let flush = self.done.await.map_err(|_| StdoutWriteError::Closed)?;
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
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            if self.fail_on_write == Some(self.writes) {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"));
            }
            self.bytes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_from_slice(buffer);
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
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
    fn drain_acknowledges_records_in_order_and_finish_waits_for_flush() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (output, bytes) = SharedBuffer::new(None);
            let mut writer =
                StdoutWriter::spawn(Box::new(output), &tokio::runtime::Handle::current())
                    .expect("writer");
            writer.write("one\n".to_owned()).await.expect("write one");
            writer.write("two\n".to_owned()).await.expect("write two");
            writer.drain().await.expect("drain");
            writer.finish().await.expect("finish");
            assert_eq!(buffer_text(&bytes), "one\ntwo\n");
        });
    }

    struct Partial {
        bytes: Arc<Mutex<Vec<u8>>>,
        errors: std::vec::IntoIter<i32>,
    }
    impl Write for Partial {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            let mut bytes = self
                .bytes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !bytes.is_empty()
                && let Some(errno) = self.errors.next()
            {
                return Err(io::Error::from_raw_os_error(errno));
            }
            bytes.extend(buffer.iter().take(2));
            drop(bytes);
            Ok(buffer.len().min(2))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn transient_writes_resume_at_first_unwritten_byte() {
        let bytes = Arc::default();
        let output = Partial {
            bytes: Arc::clone(&bytes),
            errors: vec![libc::ENOBUFS, libc::EAGAIN, libc::EWOULDBLOCK].into_iter(),
        };
        let mut writer = StdoutWriter::spawn(Box::new(output), &tokio::runtime::Handle::current())
            .expect("writer");
        writer.write("record\n".to_owned()).await.expect("submit");
        writer.finish().await.expect("finish");
        assert_eq!(buffer_text(&bytes), "record\n");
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
                StdoutWriter::spawn(Box::new(output), &tokio::runtime::Handle::current())
                    .expect("writer");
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
