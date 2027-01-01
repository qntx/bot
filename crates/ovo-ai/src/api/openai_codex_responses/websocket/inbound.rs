//! Track the wire boundary hidden by `WebSocketStream`'s read-ahead and
//! reassembly. The decoder still owns validation, limits and all payloads.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

pub(crate) struct Inbound<T> {
    io: T,
    position: Position,
    message: MessageState,
}

enum MessageState {
    Final,
    Fragmented,
    Keepalive,
}

impl MessageState {
    const fn begin_frame(&mut self, first: u8) {
        *self = match first {
            0x89 | 0x8a if matches!(self, Self::Fragmented) => return,
            0x89 | 0x8a => Self::Keepalive,
            _ if first & 0x80 == 0 => Self::Fragmented,
            _ => Self::Final,
        };
    }
}

enum Position {
    Start,
    Length,
    Extended { bytes: u8, value: u64 },
    Payload(u64),
}

impl<T> Inbound<T> {
    pub(super) const fn new(io: T) -> Self {
        Self {
            io,
            position: Position::Start,
            message: MessageState::Final,
        }
    }

    /// A partial Ping or Pong cannot turn into a data message. It is safe
    /// to finish reading it unless it interrupts an unfinished message.
    pub(super) const fn idle_safe(&self) -> bool {
        match self.message {
            MessageState::Final => matches!(self.position, Position::Start),
            MessageState::Fragmented => false,
            MessageState::Keepalive => true,
        }
    }

    // RFC 6455 §5.2: server frames are unmasked. Skip payloads without
    // inspecting or copying them. Interleaved controls do not end fragments.
    fn observe(&mut self, mut input: &[u8]) {
        while let Some((&byte, rest)) = input.split_first() {
            self.position = match self.position {
                Position::Start => {
                    self.message.begin_frame(byte);
                    Position::Length
                }
                Position::Length => match byte {
                    0 => Position::Start,
                    126 => Position::Extended { bytes: 2, value: 0 },
                    127 => Position::Extended { bytes: 8, value: 0 },
                    len => Position::Payload(u64::from(len)),
                },
                Position::Extended { bytes: 1, value } => {
                    Position::Payload((value << 8) | u64::from(byte))
                }
                Position::Extended { bytes, value } => Position::Extended {
                    bytes: bytes - 1,
                    value: (value << 8) | u64::from(byte),
                },
                Position::Payload(left) => {
                    input = self.skip_payload(input, left);
                    continue;
                }
            };
            input = rest;
        }
    }

    fn skip_payload<'a>(&mut self, input: &'a [u8], left: u64) -> &'a [u8] {
        if let Some(tail) = usize::try_from(left).ok().and_then(|n| input.get(n..)) {
            self.position = Position::Start;
            tail
        } else {
            self.position = Position::Payload(left - input.len() as u64);
            &[]
        }
    }
}

impl<T: AsyncRead + Unpin> AsyncRead for Inbound<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let start = buf.filled().len();
        ready!(Pin::new(&mut self.io).poll_read(cx, buf))?;
        if let Some(bytes) = buf.filled().get(start..) {
            self.observe(bytes);
        }
        Poll::Ready(Ok(()))
    }
}

impl<T: AsyncWrite + Unpin> AsyncWrite for Inbound<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write(cx, buf)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write_vectored(cx, bufs)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use tokio_tungstenite::tungstenite::protocol::frame::Frame;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::{Data, OpCode};

    use super::Inbound;

    #[test]
    fn only_the_final_continuation_ends_a_message() {
        for size in [0, 125, 126, 65535, 65536] {
            let mut wire = Vec::new();
            for frame in [
                Frame::message(vec![0; size], OpCode::Data(Data::Binary), false),
                Frame::ping(vec![42]),
                Frame::message(vec![1; size], OpCode::Data(Data::Continue), true),
            ] {
                frame.format(&mut wire).unwrap();
            }
            for chunk in [1, 7, 8192, wire.len()] {
                check_chunks(&wire, chunk);
            }
        }
    }

    fn check_chunks(wire: &[u8], chunk: usize) {
        let mut reader = Inbound::new(());
        let mut consumed = 0;
        for bytes in wire.chunks(chunk) {
            reader.observe(bytes);
            consumed += bytes.len();
            assert_eq!(
                reader.idle_safe(),
                consumed == wire.len(),
                "byte {consumed}"
            );
        }
    }
}
