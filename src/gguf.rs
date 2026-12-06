//! Minimal, dependency-free GGUF metadata reader.
//!
//! Only the fields flagtune needs to budget memory are parsed. Tensor data is
//! never read, so this costs one header read per model.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use regex::Regex;

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING: u64 = 100_000_000;
const MAX_ARRAY: u64 = 10_000_000;

#[derive(Debug, Clone)]
pub struct GgufError(pub String);

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for GgufError {}

fn err<T>(msg: impl Into<String>) -> Result<T, GgufError> {
    Err(GgufError(msg.into()))
}

/// Bytes per cached element, including per-block scale overhead.
pub fn kv_elem_bytes(kv: &str) -> Option<f64> {
    Some(match kv {
        "f16" | "bf16" => 2.0,
        "f32" => 4.0,
        "q8_0" => 34.0 / 32.0,
        "q5_1" => 24.0 / 32.0,
        "q5_0" => 22.0 / 32.0,
        "q4_1" => 20.0 / 32.0,
        "q4_0" | "iq4_nl" => 18.0 / 32.0,
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    fn as_num(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::UInt(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Python's `_as_int`: arrays give their maximum, strings are parsed.
    pub fn as_int(&self, default: i64) -> i64 {
        match self {
            Value::Array(items) => {
                let vals: Vec<i64> = items
                    .iter()
                    .filter(|v| matches!(v, Value::Int(_) | Value::UInt(_) | Value::Float(_)))
                    .filter_map(|v| v.as_num())
                    .map(|f| f as i64)
                    .collect();
                vals.into_iter().max().unwrap_or(default)
            }
            Value::Str(s) => s.trim().parse().unwrap_or(default),
            other => other.as_num().map(|f| f as i64).unwrap_or(default),
        }
    }

    pub fn as_str(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::Int(v) => v.to_string(),
            Value::UInt(v) => v.to_string(),
            Value::Float(v) => v.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Array(_) => String::new(),
        }
    }
}

pub type Metadata = BTreeMap<String, Value>;

struct Reader<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, GgufError> {
        let mut buf = vec![0u8; n];
        self.r.read_exact(&mut buf).map_err(|_| GgufError("truncated GGUF header".into()))?;
        self.pos += n as u64;
        Ok(buf)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.r.read_exact(&mut buf).map_err(|_| GgufError("truncated GGUF header".into()))?;
        self.pos += N as u64;
        Ok(buf)
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.arr::<4>()?))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.arr::<8>()?))
    }
    fn string(&mut self) -> Result<String, GgufError> {
        let n = self.u64()?;
        if n > MAX_STRING {
            return err(format!("implausible string length {n}"));
        }
        Ok(String::from_utf8_lossy(&self.bytes(n as usize)?).into_owned())
    }
    /// Skip `n` bytes without allocating them.
    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        let copied =
            std::io::copy(&mut (&mut self.r).take(n), &mut std::io::sink()).map_err(|_| GgufError("truncated GGUF header".into()))?;
        if copied != n {
            return err("truncated GGUF header");
        }
        self.pos += n;
        Ok(())
    }
    fn value(&mut self, t: u32) -> Result<Value, GgufError> {
        Ok(match t {
            0 => Value::UInt(self.arr::<1>()?[0] as u64),
            1 => Value::Int(self.arr::<1>()?[0] as i8 as i64),
            2 => Value::UInt(u16::from_le_bytes(self.arr::<2>()?) as u64),
            3 => Value::Int(i16::from_le_bytes(self.arr::<2>()?) as i64),
            4 => Value::UInt(self.u32()? as u64),
            5 => Value::Int(i32::from_le_bytes(self.arr::<4>()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.arr::<4>()?) as f64),
            7 => Value::Bool(self.arr::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let at = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY {
                    return err(format!("implausible array length {n}"));
                }
                let mut out = Vec::with_capacity(n.min(4096) as usize);
                for _ in 0..n {
                    out.push(self.value(at)?);
                }
                Value::Array(out)
            }
            10 => Value::UInt(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.arr::<8>()?)),
            12 => Value::Float(f64::from_le_bytes(self.arr::<8>()?)),
            other => return err(format!("unknown metadata value type {other}")),
        })
    }
    /// Skip a value; arrays of fixed-size scalars are skipped in one seek.
    fn skip_value(&mut self, t: u32) -> Result<(), GgufError> {
        match t {
            8 => {
                let n = self.u64()?;
                if n > MAX_STRING {
                    return err(format!("implausible string length {n}"));
                }
                self.skip(n)
            }
            9 => {
                let at = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY {
                    return err(format!("implausible array length {n}"));
                }
                if let Some(size) = scalar_size(at) {
                    return self.skip(size * n);
                }
                for _ in 0..n {
                    self.skip_value(at)?;
                }
                Ok(())
            }
            other => match scalar_size(other) {
                Some(size) => self.skip(size),
                None => err(format!("unknown metadata type {other}")),
            },
        }
    }
}

fn scalar_size(t: u32) -> Option<u64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// Read the leading metadata block. Stops after `max_kv` entries: architecture
/// fields come first, tokenizer arrays later and can be very large.
pub fn read_metadata(path: &Path, max_kv: usize) -> Result<Metadata, GgufError> {
    let f = File::open(path).map_err(|e| GgufError(format!("{}: {e}", path.display())))?;
    let mut r = Reader { r: BufReader::new(f), pos: 0 };
    let magic = r.bytes(4).map_err(|_| GgufError(format!("{} is not a GGUF file", path.display())))?;
    if magic != MAGIC {
        return err(format!("{} is not a GGUF file", path.display()));
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return err(format!("unsupported GGUF version {version} (need 2 or 3)"));
    }
    r.u64()?; // tensor count
    let n_kv = r.u64()?;
    let mut kv = Metadata::new();
    for _ in 0..n_kv.min(max_kv as u64) {
        let key = r.string()?;
        let t = r.u32()?;
        kv.insert(key, r.value(t)?);
    }
    Ok(kv)
}

fn shard_re() -> Regex {
    Regex::new(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap()
}

/// Every shard of a split set (or just the file), when all exist.
pub fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let s = path.to_string_lossy();
    let Some(c) = shard_re().captures(&s) else { return vec![path.to_path_buf()] };
    let prefix = c.get(1).unwrap().as_str();
    let count: usize = c[3].parse().unwrap_or(0);
    let mut out = Vec::new();
    for i in 1..=count {
        let p = PathBuf::from(format!("{prefix}-{i:05}-of-{count:05}.gguf"));
        if !p.exists() {
            return vec![path.to_path_buf()];
        }
        out.push(p);
    }
    out
}

fn natural_size(path: &Path) -> u64 {
    shard_paths(path).iter().map(|p| crate::paths::file_size(p)).sum()
}

/// `{tensor_name: bytes}` from one shard; sizes come from adjacent offsets.
fn tensor_table(path: &Path) -> Result<BTreeMap<String, u64>, GgufError> {
    let file_size = crate::paths::file_size(path);
    let f = File::open(path).map_err(|e| GgufError(e.to_string()))?;
    let mut r = Reader { r: BufReader::with_capacity(1 << 16, f), pos: 0 };
    if r.bytes(4)? != MAGIC {
        return err(format!("{} is not a GGUF file", path.display()));
    }
    r.u32()?;
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let key = r.string()?;
        let t = r.u32()?;
        if key == "general.alignment" && t == 4 {
            alignment = r.u32()? as u64;
            continue;
        }
        r.skip_value(t)?;
    }
    if n_tensors > MAX_ARRAY {
        return err("implausible tensor count");
    }
    let mut infos: Vec<(String, u64)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()?;
        r.skip(8 * nd as u64)?;
        r.u32()?; // type
        let off = r.u64()?;
        infos.push((name, off));
    }
    let alignment = alignment.max(1);
    infos.sort_by_key(|i| i.1);
    let data_start = r.pos.div_ceil(alignment) * alignment;
    let mut sizes = BTreeMap::new();
    for i in 0..infos.len() {
        let end = if i + 1 < infos.len() { infos[i + 1].1 } else { file_size.saturating_sub(data_start) };
        sizes.insert(infos[i].0.clone(), end.saturating_sub(infos[i].1));
    }
    Ok(sizes)
}

/// Tensor sizes across every shard of a (possibly split) GGUF.
pub fn read_tensor_sizes(path: &Path) -> Result<BTreeMap<String, u64>, GgufError> {
    let mut out: BTreeMap<String, u64> = BTreeMap::new();
    for shard in shard_paths(path) {
        for (name, size) in tensor_table(&shard)? {
            *out.entry(name).or_default() += size;
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Default)]
pub struct ModelInfo {
    pub path: String,
    pub size_bytes: u64,
    pub arch: String,
    pub block_count: i64,
    pub context_length: i64,
    pub embedding_length: i64,
    pub head_count: i64,
    pub head_count_kv: Vec<i64>,
    pub key_length: i64,
    pub value_length: i64,
    pub expert_count: i64,
    pub expert_used_count: i64,
    pub metadata: Metadata,
    pub tensor_sizes: BTreeMap<String, u64>,
}

impl ModelInfo {
    pub fn weights_mib(&self) -> f64 {
        self.size_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn is_moe(&self) -> bool {
        self.expert_count > 0 && 0 < self.expert_used_count && self.expert_used_count < self.expert_count
    }

    /// Layer count the engine exposes, from the GGUF's own loop geometry:
    /// `n_layer_all = block_count + (loop.count - 1) * (loop.end - loop.start)`.
    pub fn logical_layers(&self) -> i64 {
        let kv_int = |name: &str| -> i64 { self.metadata.get(&format!("{}.{}", self.arch, name)).map(|v| v.as_int(-1)).unwrap_or(-1) };
        let count = kv_int("loop.count");
        let start = kv_int("loop.start");
        let end = kv_int("loop.end");
        if count >= 2 && 0 <= start && start < end && end <= self.block_count {
            return self.block_count + (count - 1) * (end - start);
        }
        self.block_count
    }

    /// Layer count used by -ngl / -ncmoe.
    pub fn layer_slots(&self) -> i64 {
        self.logical_layers()
    }

    /// MiB moved off the GPU by -ot patterns (`name=CPU`; regex, then substring).
    pub fn overridden_mib(&self, patterns: &[String]) -> f64 {
        if patterns.is_empty() || self.tensor_sizes.is_empty() {
            return 0.0;
        }
        let compiled: Vec<(String, Option<Regex>)> = patterns
            .iter()
            .map(|p| {
                let core = match p.rsplit_once('=') {
                    Some((c, _)) => c.to_string(),
                    None => p.clone(),
                };
                let re = Regex::new(&core).ok();
                (core, re)
            })
            .collect();
        let mut total = 0u64;
        for (name, size) in &self.tensor_sizes {
            let hit = compiled.iter().any(|(core, re)| match re {
                Some(re) => re.is_match(name),
                None => name.contains(core.as_str()),
            });
            if hit {
                total += size;
            }
        }
        total as f64 / (1024.0 * 1024.0)
    }

    /// KV cache bytes for one token, counting only layers that store KV.
    pub fn kv_bytes_per_token(&self, kv_type: &str) -> Result<f64, GgufError> {
        let Some(elem) = kv_elem_bytes(kv_type) else {
            return err(format!("unsupported cache type for estimation: {kv_type}"));
        };
        if self.block_count <= 0 {
            return Ok(0.0);
        }
        let mut total = 0.0;
        for i in 0..self.block_count as usize {
            let h = if self.head_count_kv.is_empty() {
                self.head_count
            } else {
                *self.head_count_kv.get(i).unwrap_or(self.head_count_kv.last().unwrap())
            };
            total += h as f64 * (self.key_length + self.value_length) as f64 * elem;
        }
        Ok(total)
    }

    /// Like `kv_bytes_per_token`, for the cache types that are always known.
    pub fn kv_tok(&self, kv_type: &str) -> f64 {
        self.kv_bytes_per_token(kv_type).unwrap_or(0.0)
    }

    pub fn summary(&self) -> String {
        let kind = if self.is_moe() { "MoE" } else { "dense" };
        let mut layers = format!("{} layers", self.block_count);
        if self.logical_layers() != self.block_count {
            layers += &format!(" / {} passes", self.logical_layers());
        }
        format!(
            "{} ({}, {}, {}K native ctx, {:.1} GiB)",
            self.arch,
            kind,
            layers,
            self.context_length / 1024,
            self.size_bytes as f64 / 1024f64.powi(3)
        )
    }
}

pub fn read_model(path: &Path) -> Result<ModelInfo, GgufError> {
    if !path.is_file() {
        return err(format!("model not found: {}", path.display()));
    }
    let md = read_metadata(path, 256)?;
    let arch = md.get("general.architecture").map(|v| v.as_str()).unwrap_or_default().trim().to_string();
    if arch.is_empty() {
        return err("missing general.architecture");
    }
    let key = |name: &str| md.get(&format!("{arch}.{name}"));
    let int = |name: &str, d: i64| key(name).map(|v| v.as_int(d)).unwrap_or(d);

    let block_count = int("block_count", 0);
    if block_count <= 0 {
        return err(format!("missing {arch}.block_count"));
    }
    let embd = int("embedding_length", 0);
    let heads = int("attention.head_count", 0);
    let kv_heads = match key("attention.head_count_kv") {
        Some(Value::Array(items)) => items.iter().map(|v| v.as_int(0)).collect(),
        None => vec![heads; block_count as usize],
        Some(v) => vec![v.as_int(0); block_count as usize],
    };
    let head_dim = if heads != 0 { embd / heads } else { 0 };
    let tensors = read_tensor_sizes(path).unwrap_or_default();

    Ok(ModelInfo {
        path: crate::paths::absolute(path).to_string_lossy().into_owned(),
        size_bytes: natural_size(path),
        block_count,
        context_length: int("context_length", 4096),
        embedding_length: embd,
        head_count: heads,
        head_count_kv: kv_heads,
        key_length: int("attention.key_length", head_dim),
        value_length: int("attention.value_length", head_dim),
        expert_count: int("expert_count", 0),
        expert_used_count: int("expert_used_count", 0),
        metadata: md,
        tensor_sizes: tensors,
        arch,
    })
}

#[cfg(test)]
pub mod testutil {
    //! Synthetic GGUF writers shared by the tests.
    use std::io::Write;
    use std::path::Path;

    pub enum V {
        U32(u32),
        F32(f32),
        Str(&'static str),
        ArrU32(Vec<u32>),
    }

    fn s(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    fn header(out: &mut Vec<u8>, n_tensors: u64, kv: &[(&str, V)]) {
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend(n_tensors.to_le_bytes());
        out.extend((kv.len() as u64).to_le_bytes());
        for (key, v) in kv {
            s(out, key);
            match v {
                V::U32(x) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(x.to_le_bytes());
                }
                V::F32(x) => {
                    out.extend(6u32.to_le_bytes());
                    out.extend(x.to_le_bytes());
                }
                V::Str(t) => {
                    out.extend(8u32.to_le_bytes());
                    s(out, t);
                }
                V::ArrU32(items) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(4u32.to_le_bytes());
                    out.extend((items.len() as u64).to_le_bytes());
                    for x in items {
                        out.extend(x.to_le_bytes());
                    }
                }
            }
        }
    }

    pub fn write_gguf(path: &Path, kv: &[(&str, V)]) {
        let mut out = Vec::new();
        header(&mut out, 0, kv);
        std::fs::write(path, out).unwrap();
    }

    pub fn write_gguf_tensors(path: &Path, kv: &[(&str, V)], tensors: &[(&str, u64, u64)]) {
        let mut out = Vec::new();
        header(&mut out, tensors.len() as u64, kv);
        for (name, offset, size) in tensors {
            s(&mut out, name);
            out.extend(1u32.to_le_bytes());
            out.extend((size / 4).max(1).to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(offset.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_len = tensors.iter().map(|(_, o, s)| o + s).max().unwrap_or(0);
        out.extend(std::iter::repeat_n(0u8, data_len as usize));
        std::fs::write(path, out).unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn llama_gguf(path: &Path, layers: u32, ctx: u32, embd: u32, heads: u32, kv_heads: u32, moe: bool, size: u64) {
        let hd = embd.checked_div(heads).unwrap_or(128);
        let mut kv = vec![
            ("general.architecture", V::Str("llama")),
            ("general.name", V::Str("test-model")),
            ("llama.block_count", V::U32(layers)),
            ("llama.context_length", V::U32(ctx)),
            ("llama.embedding_length", V::U32(embd)),
            ("llama.attention.head_count", V::U32(heads)),
            ("llama.attention.head_count_kv", V::U32(kv_heads)),
            ("llama.attention.key_length", V::U32(hd)),
            ("llama.attention.value_length", V::U32(hd)),
        ];
        if moe {
            kv.push(("llama.expert_count", V::U32(64)));
            kv.push(("llama.expert_used_count", V::U32(8)));
        }
        write_gguf(path, &kv);
        if size > 0 {
            let have = std::fs::metadata(path).unwrap().len();
            if size > have {
                let mut f = std::fs::OpenOptions::new().append(true).open(path).unwrap();
                f.set_len(size).unwrap();
                f.flush().unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    #[test]
    fn reads_llama_header_and_kv_math() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        llama_gguf(&p, 8, 32768, 4096, 32, 8, false, 0);
        let m = read_model(&p).unwrap();
        assert_eq!(m.arch, "llama");
        assert_eq!(m.block_count, 8);
        assert_eq!(m.context_length, 32768);
        assert_eq!(m.key_length, 128);
        assert!(!m.is_moe());
        // 8 layers * 8 heads * 256 * 2 bytes
        assert_eq!(m.kv_bytes_per_token("f16").unwrap(), 8.0 * 8.0 * 256.0 * 2.0);
        assert!(m.kv_bytes_per_token("q8_0").unwrap() < m.kv_bytes_per_token("f16").unwrap());
        assert!(m.kv_bytes_per_token("nope").is_err());
    }

    #[test]
    fn per_layer_kv_heads_and_moe() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        write_gguf(
            &p,
            &[
                ("general.architecture", V::Str("qwen")),
                ("qwen.block_count", V::U32(4)),
                ("qwen.embedding_length", V::U32(1024)),
                ("qwen.attention.head_count", V::U32(8)),
                ("qwen.attention.head_count_kv", V::ArrU32(vec![2, 0, 2, 0])),
                ("qwen.expert_count", V::U32(64)),
                ("qwen.expert_used_count", V::U32(8)),
            ],
        );
        let m = read_model(&p).unwrap();
        assert!(m.is_moe());
        assert_eq!(m.head_count_kv, vec![2, 0, 2, 0]);
        assert_eq!(m.context_length, 4096);
        assert_eq!(m.kv_bytes_per_token("f16").unwrap(), 2.0 * 2.0 * 256.0 * 2.0);
    }

    #[test]
    fn looped_layers() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        write_gguf(
            &p,
            &[
                ("general.architecture", V::Str("inkling")),
                ("inkling.block_count", V::U32(24)),
                ("inkling.loop.count", V::U32(2)),
                ("inkling.loop.start", V::U32(0)),
                ("inkling.loop.end", V::U32(24)),
            ],
        );
        let m = read_model(&p).unwrap();
        assert_eq!(m.logical_layers(), 48);
        assert!(m.summary().contains("48 passes"));
    }

    #[test]
    fn tensor_sizes_and_override() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        write_gguf_tensors(
            &p,
            &[("general.architecture", V::Str("llama")), ("llama.block_count", V::U32(2))],
            &[("blk.0.ffn_up_exps.weight", 0, 1 << 20), ("blk.0.attn_q.weight", 1 << 20, 1 << 20)],
        );
        let m = read_model(&p).unwrap();
        assert_eq!(m.tensor_sizes.len(), 2);
        assert_eq!(m.tensor_sizes["blk.0.ffn_up_exps.weight"], 1 << 20);
        let off = m.overridden_mib(&["ffn_.*_exps=CPU".to_string()]);
        assert!((off - 1.0).abs() < 1e-9);
        assert_eq!(m.overridden_mib(&[]), 0.0);
    }

    #[test]
    fn rejects_non_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.gguf");
        std::fs::write(&p, b"nope nope nope nope").unwrap();
        assert!(read_model(&p).is_err());
    }
}
