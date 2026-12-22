//! Using flagtune from a phone (or any other device).
//!
//! The app normally listens on 127.0.0.1 only. Turning phone access on opens a
//! second listener for the local network, and every device that is not this
//! computer has to pair first: it trades a short one-time code (shown as a QR
//! code) for its own secret, kept in an HttpOnly cookie. Only the secret's
//! hash is stored, and each device can be forgotten on its own.

use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{chats, paths};

pub const COOKIE: &str = "flagtune_device";
const DEFAULT_PORT: u16 = 8190;
/// No 0/O or 1/I: the code can be typed by hand. 32 symbols, so no modulo bias.
const ALPHABET: &[u8; 32] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const CODE_LEN: usize = 8;
const CODE_LIFE: Duration = Duration::from_secs(10 * 60);
/// Wrong guesses before the code is thrown away.
const MAX_GUESSES: u32 = 8;
const MAX_DEVICES: usize = 20;

type PhoneError = (u16, String);

struct Code {
    text: String,
    born: Instant,
    /// A code printed in a terminal waits until it is used.
    lasting: bool,
    guesses: u32,
}

#[derive(Default)]
struct State {
    saved: Value,
    code: Option<Code>,
    listener: Option<(u16, Arc<AtomicBool>)>,
    /// Where the main listener answers, when it already faces the network.
    network: Option<SocketAddr>,
}

pub struct Phone {
    path: PathBuf,
    st: Mutex<State>,
}

fn random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    getrandom::fill(&mut b).expect("the system random source");
    b
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash(secret: &str) -> String {
    hex(&Sha256::digest(secret.as_bytes()))
}

fn new_code(lasting: bool) -> Code {
    let text = random::<CODE_LEN>().iter().map(|b| ALPHABET[(b % 32) as usize] as char).collect();
    Code { text, born: Instant::now(), lasting, guesses: 0 }
}

/// Drop a spent code. A terminal has no page to ask for another, so it gets
/// the next one right away.
fn next_code(st: &mut State) {
    let lasting = st.code.take().is_some_and(|c| c.lasting);
    if lasting {
        let code = new_code(true);
        println!("pair:     the next device's code is {}", code.text);
        st.code = Some(code);
    }
}

/// The address this machine would use to reach `peer`. Connecting a UDP
/// socket only picks a route; it sends nothing.
fn address_towards(peer: &str) -> Option<IpAddr> {
    let s = UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect((peer, 9)).ok()?;
    s.local_addr().ok().map(|a| a.ip()).filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
}

fn is_tailnet(ip: &IpAddr) -> bool {
    matches!(ip, IpAddr::V4(v) if v.octets()[0] == 100 && (64..128).contains(&v.octets()[1]))
}

/// (address, what it is good for): the local network, then Tailscale.
fn addresses() -> Vec<(IpAddr, &'static str)> {
    let mut out = Vec::new();
    if let Some(ip) = address_towards("192.0.2.1").filter(|ip| !is_tailnet(ip)) {
        out.push((ip, "wifi"));
    }
    if let Some(ip) = address_towards("100.100.100.100").filter(is_tailnet) {
        out.push((ip, "tailscale"));
    }
    out
}

impl Phone {
    pub fn new(path: PathBuf) -> Self {
        let saved = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).filter(Value::is_object).unwrap_or(json!({}));
        Phone { path, st: Mutex::new(State { saved, ..Default::default() }) }
    }

    fn store(&self, st: &State) -> Result<(), PhoneError> {
        let text = serde_json::to_vec_pretty(&st.saved).unwrap_or_default();
        chats::write_private(&self.path, &text).map_err(|e| (500, format!("cannot save the paired devices: {e}")))
    }

    /// Was phone access left on the last time?
    pub fn wanted(&self) -> bool {
        self.st.lock().unwrap().saved["enabled"] == true
    }

    /// The main listener already faces the network (`ui --host ...`).
    pub fn set_network(&self, addr: SocketAddr) {
        self.st.lock().unwrap().network = Some(addr);
    }

    /// Open the network listener; `serve` runs on its own thread until stopped.
    /// The port is remembered so a phone's home-screen icon keeps working.
    pub fn enable(&self, serve: impl FnOnce(TcpListener, Arc<AtomicBool>) + Send + 'static) -> Result<(), PhoneError> {
        let mut st = self.st.lock().unwrap();
        if st.listener.is_some() || st.network.is_some() {
            return Ok(());
        }
        let known = st.saved["port"].as_u64().and_then(|p| u16::try_from(p).ok()).filter(|p| *p > 0);
        let listener = known
            .into_iter()
            .chain(DEFAULT_PORT..DEFAULT_PORT + 20)
            .find_map(|p| TcpListener::bind(("0.0.0.0", p)).ok())
            .ok_or((500, "no free port to listen on for the phone".to_string()))?;
        let port = listener.local_addr().map_err(|e| (500, e.to_string()))?.port();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        std::thread::Builder::new().name("flagtune-phone".into()).spawn(move || serve(listener, flag)).map_err(|e| (500, e.to_string()))?;
        st.listener = Some((port, stop));
        st.saved["enabled"] = json!(true);
        st.saved["port"] = json!(port);
        self.store(&st)
    }

    pub fn disable(&self) -> Result<(), PhoneError> {
        let mut st = self.st.lock().unwrap();
        if let Some((port, stop)) = st.listener.take() {
            stop.store(true, Ordering::SeqCst);
            // Wake the accept loop so it sees the flag and drops the socket.
            let _ = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_secs(1));
        }
        st.code = None;
        st.saved["enabled"] = json!(false);
        self.store(&st)
    }

    /// A code for the next device. `lasting` codes are for a terminal.
    pub fn fresh_code(&self, lasting: bool) -> String {
        let code = new_code(lasting);
        let text = code.text.clone();
        self.st.lock().unwrap().code = Some(code);
        text
    }

    pub fn status(&self) -> Value {
        let mut st = self.st.lock().unwrap();
        let (on, urls) = match (&st.network, &st.listener) {
            (Some(a), _) if !a.ip().is_unspecified() => {
                (true, vec![(a.ip(), if is_tailnet(&a.ip()) { "tailscale" } else { "wifi" }, a.port())])
            }
            (Some(a), _) => (true, addresses().into_iter().map(|(ip, k)| (ip, k, a.port())).collect()),
            (None, Some((port, _))) => (true, addresses().into_iter().map(|(ip, k)| (ip, k, *port)).collect()),
            _ => (false, Vec::new()),
        };
        if on && st.code.as_ref().is_none_or(|c| !c.lasting && c.born.elapsed() > CODE_LIFE / 2) {
            st.code = Some(new_code(false));
        }
        let urls: Vec<Value> = urls
            .into_iter()
            .map(|(ip, kind, port)| json!({"kind": kind, "url": format!("http://{}", SocketAddr::new(ip, port))}))
            .collect();
        let devices: Vec<Value> = st.saved["devices"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|d| json!({"id": d["id"], "name": d["name"], "created": d["created"]}))
            .collect();
        json!({
            "enabled": on, "fixed": st.network.is_some(), "urls": urls, "devices": devices,
            "code": if on { st.code.as_ref().map(|c| c.text.clone()) } else { None },
        })
    }

    /// Trade the code for a device secret. A code works once.
    pub fn pair(&self, code: &str, name: &str) -> Result<String, PhoneError> {
        let typed: String = code.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_uppercase();
        let mut st = self.st.lock().unwrap();
        let Some(current) = st.code.as_mut().filter(|c| c.lasting || c.born.elapsed() < CODE_LIFE) else {
            return Err((403, "That code expired. Open Use on your phone in flagtune for a new one.".into()));
        };
        if !crate::web::ct_eq(typed.as_bytes(), current.text.as_bytes()) {
            current.guesses += 1;
            if current.guesses >= MAX_GUESSES {
                next_code(&mut st);
            }
            return Err((403, "That code is not right. Check it and try again.".into()));
        }
        let secret = hex(&random::<32>());
        let mut name: String = name.chars().filter(|c| !c.is_control()).take(40).collect::<String>().trim().to_string();
        if name.is_empty() {
            name = "Phone".into();
        }
        let mut devices = st.saved["devices"].as_array().cloned().unwrap_or_default();
        if devices.len() >= MAX_DEVICES {
            return Err((409, "Too many paired devices. Forget one first.".into()));
        }
        devices.push(json!({"id": hex(&random::<6>()), "name": name, "hash": hash(&secret), "created": paths::now_secs()}));
        st.saved["devices"] = Value::Array(devices);
        self.store(&st)?;
        next_code(&mut st);
        Ok(secret)
    }

    pub fn knows(&self, secret: &str) -> bool {
        if secret.len() != 64 {
            return false;
        }
        let h = hash(secret);
        let st = self.st.lock().unwrap();
        let known = st.saved["devices"].as_array().into_iter().flatten().any(|d| d["hash"] == h.as_str());
        known
    }

    pub fn forget(&self, id: &str) -> Result<(), PhoneError> {
        let mut st = self.st.lock().unwrap();
        let mut devices = st.saved["devices"].as_array().cloned().unwrap_or_default();
        let before = devices.len();
        devices.retain(|d| d["id"] != id);
        if devices.len() == before {
            return Err((404, "that device is not paired".into()));
        }
        st.saved["devices"] = Value::Array(devices);
        self.store(&st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_pairs_one_device_and_only_its_hash_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("devices.json");
        let p = Phone::new(path.clone());
        assert_eq!(p.pair("ABCDEFGH", "x").unwrap_err().0, 403, "no code is open");
        let code = p.fresh_code(false);
        assert_eq!(code.len(), CODE_LEN);
        let spaced = format!("{}-{}", code[..4].to_lowercase(), &code[4..]);
        let secret = p.pair(&spaced, " Ana's phone\n").unwrap();
        assert!(p.knows(&secret) && !p.knows("") && !p.knows(&"0".repeat(64)));
        assert_eq!(p.pair(&code, "again").unwrap_err().0, 403, "a code works once");
        assert!(!std::fs::read_to_string(&path).unwrap().contains(&secret));
        let again = Phone::new(path);
        assert!(again.knows(&secret), "pairing survives a restart");
        let st = again.status();
        assert_eq!(st["devices"][0]["name"], "Ana's phone");
        assert!(st["devices"][0].get("hash").is_none());
        again.forget(st["devices"][0]["id"].as_str().unwrap()).unwrap();
        assert!(!again.knows(&secret));
    }

    #[test]
    fn guessing_burns_the_code() {
        let dir = tempfile::tempdir().unwrap();
        let p = Phone::new(dir.path().join("devices.json"));
        let code = p.fresh_code(false);
        for _ in 0..MAX_GUESSES {
            assert_eq!(p.pair("00000000", "x").unwrap_err().0, 403);
        }
        assert_eq!(p.pair(&code, "x").unwrap_err().0, 403);
    }
}
