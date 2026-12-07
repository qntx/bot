//! Cancel-safe asynchronous file reads.

use std::io;

/// A read-only file. FIFOs use Tokio's reactor so dropping a pending read
/// cannot strand a blocking thread the way `tokio::fs::File` can.
pub(crate) enum AsyncReadFile {
    #[cfg(unix)]
    Pipe(tokio::net::unix::pipe::Receiver, String),
    File(tokio::fs::File),
}

#[cfg(unix)]
fn open_fifo(path: String) -> rustix::io::Result<std::os::fd::OwnedFd> {
    rustix::fs::open(
        path,
        rustix::fs::OFlags::RDONLY.union(rustix::fs::OFlags::NONBLOCK),
        rustix::fs::Mode::empty(),
    )
}

#[cfg(unix)]
async fn open_pipe(path: &str) -> io::Result<Option<AsyncReadFile>> {
    use std::os::unix::fs::FileTypeExt as _;

    if !tokio::fs::metadata(path)
        .await
        .is_ok_and(|metadata| metadata.file_type().is_fifo())
    {
        return Ok(None);
    }
    let path = path.to_owned();
    // O_NONBLOCK makes open itself immediate, even for a FIFO with no writer.
    let fd = open_fifo(path.clone()).map_err(io::Error::from)?;
    tokio::net::unix::pipe::Receiver::from_owned_fd(fd)
        .map(|receiver| Some(AsyncReadFile::Pipe(receiver, path)))
}

impl AsyncReadFile {
    pub(crate) async fn open(path: &str) -> io::Result<Self> {
        #[cfg(unix)]
        if let Some(pipe) = open_pipe(path).await? {
            return Ok(pipe);
        }
        tokio::fs::File::open(path).await.map(Self::File)
    }

    pub(crate) async fn metadata(&self) -> io::Result<std::fs::Metadata> {
        match self {
            #[cfg(unix)]
            Self::Pipe(_, path) => tokio::fs::metadata(path).await,
            Self::File(file) => file.metadata().await,
        }
    }

    pub(crate) async fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        use tokio::io::AsyncReadExt as _;

        match self {
            #[cfg(unix)]
            Self::Pipe(file, _) => file.read(buffer).await,
            Self::File(file) => file.read(buffer).await,
        }
    }
}
