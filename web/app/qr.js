// A small QR encoder for the pairing link: byte mode, error level M,
// versions 1 to 6 (106 bytes), which is all an address and a code need.
const VERSIONS = [[16, 10, 1], [28, 16, 1], [44, 26, 1], [32, 18, 2], [43, 24, 2], [27, 16, 4]]; // data per block, ecc per block, blocks

const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
for (let i = 0, x = 1; i < 255; i++) { EXP[i] = EXP[i + 255] = x; LOG[x] = i; x = x << 1 ^ (x & 128 ? 0x11d : 0); }
const mul = (a, b) => a && b ? EXP[LOG[a] + LOG[b]] : 0;

function ecc(data, degree) {
  let gen = [1];
  for (let i = 0; i < degree; i++) {
    const next = new Array(gen.length + 1).fill(0);
    gen.forEach((c, k) => { next[k] ^= c; next[k + 1] ^= mul(c, EXP[i]); });
    gen = next;
  }
  const rest = new Array(degree).fill(0);
  for (const byte of data) {
    const lead = byte ^ rest.shift();
    rest.push(0);
    for (let k = 0; k < degree; k++) rest[k] ^= mul(gen[k + 1], lead);
  }
  return rest;
}

function codewords(bytes, [size, degree, count]) {
  const total = size * count, bits = [];
  const put = (value, n) => { for (let i = n - 1; i >= 0; i--) bits.push(value >> i & 1); };
  put(4, 4); put(bytes.length, 8); bytes.forEach(b => put(b, 8));
  put(0, Math.min(4, total * 8 - bits.length));
  while (bits.length % 8) bits.push(0);
  const data = [];
  for (let i = 0; i < bits.length; i += 8) data.push(parseInt(bits.slice(i, i + 8).join(''), 2));
  for (let pad = 0xec; data.length < total; pad ^= 0xec ^ 0x11) data.push(pad);
  const parts = Array.from({ length: count }, (_, i) => data.slice(i * size, (i + 1) * size));
  const checks = parts.map(p => ecc(p, degree));
  const out = [];
  for (let i = 0; i < size; i++) parts.forEach(p => out.push(p[i]));
  for (let i = 0; i < degree; i++) checks.forEach(c => out.push(c[i]));
  return out;
}

const MASKS = [(r, c) => (r + c) % 2, r => r % 2, (_, c) => c % 3, (r, c) => (r + c) % 3, (r, c) => ((r >> 1) + Math.floor(c / 3)) % 2,
  (r, c) => r * c % 2 + r * c % 3, (r, c) => (r * c % 2 + r * c % 3) % 2, (r, c) => ((r + c) % 2 + r * c % 3) % 2];

function draw(version, words, mask) {
  const n = 17 + 4 * version;
  const m = Array.from({ length: n }, () => new Array(n).fill(null)); // null = free for data
  const set = (r, c, v) => { if (r >= 0 && c >= 0 && r < n && c < n) m[r][c] = v ? 1 : 0; };
  for (const [r0, c0] of [[0, 0], [0, n - 7], [n - 7, 0]])
    for (let r = -1; r < 8; r++) for (let c = -1; c < 8; c++) {
      const ring = Math.max(Math.abs(r - 3), Math.abs(c - 3));
      set(r0 + r, c0 + c, ring === 3 || ring < 2);
    }
  if (version > 1) for (let r = -2; r < 3; r++) for (let c = -2; c < 3; c++) set(n - 7 + r, n - 7 + c, Math.max(Math.abs(r), Math.abs(c)) !== 1);
  for (let i = 8; i < n - 8; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
  // Format: level M is 00, then the mask, BCH protected.
  let rem = mask << 10;
  for (let i = 14; i >= 10; i--) if (rem >> i & 1) rem ^= 0x537 << (i - 10);
  const format = (mask << 10 | rem) ^ 0x5412;
  for (let i = 0; i < 15; i++) {
    const bit = format >> i & 1;
    if (i < 6) set(i, 8, bit); else if (i < 8) set(i + 1, 8, bit); else set(n - 15 + i, 8, bit);
    if (i < 8) set(8, n - 1 - i, bit); else if (i === 8) set(8, 7, bit); else set(8, 14 - i, bit);
  }
  set(n - 8, 8, 1);
  let at = 0;
  for (let right = n - 1, up = true; right > 0; right -= 2, up = !up) {
    if (right === 6) right--;
    for (let k = 0; k < n; k++) for (const c of [right, right - 1]) {
      const r = up ? n - 1 - k : k;
      if (m[r][c] !== null) continue;
      const bit = at < words.length * 8 ? words[at >> 3] >> (7 - at % 8) & 1 : 0;
      at++;
      m[r][c] = bit ^ (MASKS[mask](r, c) === 0 ? 1 : 0);
    }
  }
  return m;
}

function penalty(m) {
  const n = m.length;
  let score = 0, dark = 0;
  for (const get of [(a, b) => m[a][b], (a, b) => m[b][a]])
    for (let a = 0; a < n; a++) {
      let run = 1, line = '' + get(a, 0);
      for (let b = 1; b < n; b++) {
        line += get(a, b);
        if (get(a, b) === get(a, b - 1)) { run++; if (run === 5) score += 3; else if (run > 5) score++; } else run = 1;
      }
      score += 40 * (line.match(/(?=10111010000|00001011101)/g) || []).length;
    }
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    dark += m[r][c];
    if (r && c && m[r][c] === m[r - 1][c] && m[r][c] === m[r][c - 1] && m[r][c] === m[r - 1][c - 1]) score += 3;
  }
  return score + 10 * Math.floor(Math.abs(dark * 20 - n * n * 10) / (n * n));
}

export function qrMatrix(text) {
  const bytes = [...new TextEncoder().encode(text)];
  const version = 1 + VERSIONS.findIndex(([size, , count]) => bytes.length + 2 <= size * count);
  if (!version) throw new Error('That link is too long for a QR code.');
  const words = codewords(bytes, VERSIONS[version - 1]);
  return MASKS.map((_, mask) => draw(version, words, mask)).sort((a, b) => penalty(a) - penalty(b))[0];
}

/** An SVG with its quiet zone, always dark on white so any camera reads it. */
export function qrSvg(text) {
  const m = qrMatrix(text), n = m.length + 8;
  const path = m.map((row, r) => row.map((v, c) => v ? `M${c + 4} ${r + 4}h1v1h-1z` : '').join('')).join('');
  return `<svg class="qr" viewBox="0 0 ${n} ${n}" shape-rendering="crispEdges" role="img" aria-label="QR code"><path fill="#fff" d="M0 0h${n}v${n}H0z"/><path fill="#14111f" d="${path}"/></svg>`;
}
