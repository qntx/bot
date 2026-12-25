//! Raw HTTP/1 request reading for socket-level tests.

use tokio::io::AsyncReadExt as _;

/// Read one request head and its `content-length` body, bounded to 64 KiB of
/// head bytes. Returns what arrived when the peer closes early.
pub(crate) async fn read_request(socket: &mut tokio::net::TcpStream) -> Vec<u8> {
    let mut received = Vec::new();
    let mut buf = [0u8; 8192];
    let needed = loop {
        let read = socket.read(&mut buf).await.unwrap_or(0);
        if read == 0 {
            return received;
        }
        received.extend_from_slice(&buf[..read]);
        if let Some(pos) = received.windows(4).position(|window| window == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&received[..pos]).to_lowercase();
            let len = head
                .lines()
                .find_map(|line| {
                    line.strip_prefix("content-length:")
                        .and_then(|value| value.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            break pos + 4 + len;
        }
        assert!(received.len() <= 65_536, "request head exceeded its bound");
    };
    while received.len() < needed {
        let read = socket.read(&mut buf).await.unwrap_or(0);
        if read == 0 {
            return received;
        }
        received.extend_from_slice(&buf[..read]);
    }
    received
}
