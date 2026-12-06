//! A tiny HTTP server for hermetic tests: a fake Hugging Face (tree API and
//! `resolve/main` files with Range support) or a fake llama-server.
//!
//! Each route is a path and a body; behaviour switches let a test make the
//! server ignore Range requests or answer them at the wrong offset.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Path -> (content type, body).
pub type Routes = Arc<Mutex<HashMap<String, (String, Vec<u8>)>>>;

#[derive(Default)]
pub struct Behaviour {
    /// Answer a Range request with the whole file and 200.
    pub ignore_range: AtomicBool,
    /// Answer a Range request with 206 starting at byte 0.
    pub wrong_offset: AtomicBool,
}

pub struct Fake {
    pub base: String,
    pub routes: Routes,
    pub hits: Arc<AtomicUsize>,
    pub ranges: Arc<Mutex<Vec<String>>>,
    pub behaviour: Arc<Behaviour>,
}

impl Fake {
    pub fn start() -> Fake {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let routes: Routes = Arc::default();
        let hits = Arc::new(AtomicUsize::new(0));
        let ranges: Arc<Mutex<Vec<String>>> = Arc::default();
        let behaviour = Arc::new(Behaviour::default());
        let (r, h, g, b) = (routes.clone(), hits.clone(), ranges.clone(), behaviour.clone());
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut stream) = conn else { continue };
                let (r, h, g, b) = (r.clone(), h.clone(), g.clone(), b.clone());
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let path = line.split_whitespace().nth(1).unwrap_or("/").split('?').next().unwrap_or("/").to_string();
                    let mut range: Option<u64> = None;
                    loop {
                        let mut hdr = String::new();
                        if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr == "\r\n" {
                            break;
                        }
                        if let Some(v) = hdr.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            range = v.trim().trim_end_matches('-').parse().ok();
                            g.lock().unwrap().push(v.trim().to_string());
                        }
                    }
                    h.fetch_add(1, Ordering::SeqCst);
                    let found = r.lock().unwrap().get(&path).cloned();
                    let Some((ctype, body)) = found else {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        return;
                    };
                    let len = body.len() as u64;
                    let head = match range {
                        Some(start) if !b.ignore_range.load(Ordering::SeqCst) => {
                            if start >= len {
                                let _ = stream.write_all(
                                    format!("HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{len}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                        .as_bytes(),
                                );
                                return;
                            }
                            let start = if b.wrong_offset.load(Ordering::SeqCst) { 0 } else { start };
                            let part = &body[start as usize..];
                            let head = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{}/{len}\r\nConnection: close\r\n\r\n",
                                part.len(),
                                len - 1
                            );
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(part);
                            return;
                        }
                        _ => format!("HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"),
                    };
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                });
            }
        });
        Fake { base, routes, hits, ranges, behaviour }
    }

    pub fn route(&self, path: &str, ctype: &str, body: impl Into<Vec<u8>>) {
        self.routes.lock().unwrap().insert(path.to_string(), (ctype.to_string(), body.into()));
    }

    pub fn file(&self, path: &str, body: impl Into<Vec<u8>>) {
        self.route(path, "application/octet-stream", body);
    }
}

/// SHA-256 of bytes, hex.
pub fn sha(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
