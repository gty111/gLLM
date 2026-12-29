//! The HTTP port, claimed before the engine starts and served once it is ready.

use std::io;

use anyhow::{Context as _, Result};
use tokio::net::{TcpListener, TcpSocket};

/// A bound socket that does not listen yet: nobody else can take the port, and
/// clients are still refused, so a health check fails until the engine is up.
pub struct Reserved(TcpSocket);

impl Reserved {
    pub async fn bind(host: &str, port: u16) -> Result<Self> {
        let mut last = io::Error::new(io::ErrorKind::NotFound, "no address found");
        for addr in tokio::net::lookup_host((host, port)).await.with_context(|| format!("resolving {host}"))? {
            // With SO_REUSEADDR two servers can both bind a port that neither
            // listens on yet. Only a port with connections left in TIME_WAIT,
            // as after a restart, needs it.
            for reuse in [false, true] {
                let socket = if addr.is_ipv4() { TcpSocket::new_v4() } else { TcpSocket::new_v6() }?;
                socket.set_reuseaddr(reuse)?;
                match socket.bind(addr) {
                    Ok(()) => return Ok(Self(socket)),
                    Err(err) => last = err,
                }
            }
        }
        Err(last).with_context(|| format!("binding {host}:{port}"))
    }

    /// Start accepting connections.
    pub fn listen(self) -> io::Result<TcpListener> {
        // Accepted connections inherit this, which lets the next server bind
        // the port while they are in TIME_WAIT.
        self.0.set_reuseaddr(true)?;
        self.0.listen(1024)
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncReadExt as _;
    use tokio::net::TcpStream;

    use super::*;

    #[tokio::test]
    async fn a_reserved_port_is_taken_but_refuses_connections_until_served() {
        let reserved = Reserved::bind("127.0.0.1", 0).await.unwrap();
        let port = reserved.0.local_addr().unwrap().port();
        assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err());

        let listener = reserved.listen().unwrap();
        assert!(Reserved::bind("127.0.0.1", port).await.is_err());
        let mut client = TcpStream::connect(("127.0.0.1", port)).await.unwrap();

        // The server closes first, which leaves its side in TIME_WAIT.
        drop(listener.accept().await.unwrap());
        assert_eq!(client.read(&mut [0; 1]).await.unwrap(), 0);
        drop((client, listener));
        let again = Reserved::bind("127.0.0.1", port).await.unwrap();
        again.listen().unwrap();
    }

    #[tokio::test]
    async fn two_starting_servers_cannot_reserve_the_same_port() {
        let first = Reserved::bind("127.0.0.1", 0).await.unwrap();
        let port = first.0.local_addr().unwrap().port();
        assert!(Reserved::bind("127.0.0.1", port).await.is_err());
        assert!(first.listen().is_ok());
    }
}
