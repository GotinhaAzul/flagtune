// Markdown for model answers. Text is escaped first and only the tags written
// here ever reach the page: no raw HTML, no images, http(s)/mailto links only.
// It runs on every frame while an answer streams, so a half-written table or
// code fence has to look reasonable too.
const escapeHtml = s => s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function link(url, label) {
  return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
}

function inline(text) {
  // Finished pieces are parked behind a private-use character so later rules skip them.
  const parked = [];
  const park = html => `\uE000${parked.push(html) - 1}\uE001`;
  let h = text.replace(/[\uE000\uE001]/g, '');
  h = h.replace(/(`+)(?!`)([\s\S]*?[^`])\1(?!`)/g, (_, ticks, code) => park(`<code>${escapeHtml(code.trim())}</code>`));
  h = h.replace(/\\([\\`*_{}[\]()#+\-.!|~>])/g, (_, c) => park(escapeHtml(c)));
  h = escapeHtml(h);
  h = h.replace(/!?\[([^\]\n]*)\]\(((?:https?:\/\/|mailto:)[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)(?:\s+&quot;[^\n]*?&quot;)?\)/gi,
    (_, label, url) => park(link(url, label || url)));
  h = h.replace(/(^|[\s(])(https?:\/\/(?:(?!&lt;|&gt;|&quot;)[^\s\uE000])+)/g, (_, before, url) => {
    const tail = /(?:[.,;:!?)]|&#39;)+$/.exec(url)?.[0] || '';
    const clean = url.slice(0, url.length - tail.length);
    return before + park(link(clean, clean)) + tail;
  });
  h = h.replace(/\*\*\*(?=\S)([\s\S]*?\S)\*\*\*/g, '<strong><em>$1</em></strong>')
    .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^\w])__(?=\S)([\s\S]*?\S)__(?!\w)/g, '$1<strong>$2</strong>')
    .replace(/\*(?=[^\s*])([^*\n]*[^\s*])\*/g, '<em>$1</em>')
    .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*[^\s_]|[^\s_])_(?!\w)/g, '$1<em>$2</em>')
    .replace(/~~(?=\S)([\s\S]*?\S)~~/g, '<del>$1</del>');
  // Link labels may hold parked code, so unpark until nothing is left.
  for (let i = 0; i < 3 && h.includes('\uE000'); i++) h = h.replace(/\uE000(\d+)\uE001/g, (_, n) => parked[n] ?? '');
  return h;
}

const FENCE = /^\s{0,3}(```+|~~~+)\s*([\w+#.-]*)[^`]*$/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+•]|\d{1,9}[.)])\s+(.*)$/;
const QUOTE = /^\s{0,3}>\s?/;
const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const cells = line => {
  const out = [''];
  const row = line.trim().replace(/^\|/, '').replace(/(^|[^\\])\|$/, '$1');
  for (let i = 0; i < row.length; i++) {
    if (row[i] === '\\' && row[i + 1] === '|') { out[out.length - 1] += '|'; i++; }
    else if (row[i] === '|') out.push('');
    else out[out.length - 1] += row[i];
  }
  return out.map(c => c.trim());
};

const starts = (line, next = '') => FENCE.test(line) || HEADING.test(line) || RULE.test(line) || ITEM.test(line) || QUOTE.test(line)
  || (line.includes('|') && next.includes('|') && TABLE_RULE.test(next));

function list(lines, from, depth) {
  const first = ITEM.exec(lines[from]);
  const indent = first[1].length, ordered = /\d/.test(first[2]);
  const items = [];
  let i = from, loose = false;
  while (i < lines.length) {
    const m = ITEM.exec(lines[i]);
    if (!m || m[1].length < indent || /\d/.test(m[2]) !== ordered || RULE.test(lines[i])) break;
    const inner = [m[3]], width = m[1].length + m[2].length + 1;
    i++;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        // A blank line stays in the item only when more of the item follows.
        const next = lines[i + 1];
        if (next && /^\s/.test(next) && next.search(/\S/) > indent) { inner.push(''); i++; continue; }
        break;
      }
      const at = line.search(/\S/);
      if (at > indent) { inner.push(line.slice(Math.min(at, width))); i++; continue; }
      if (starts(line, lines[i + 1])) break;
      inner.push(line); i++;
    }
    items.push(inner);
    if (i < lines.length && !lines[i].trim()) {
      const next = ITEM.exec(lines[i + 1] || '');
      if (next && next[1].length >= indent && /\d/.test(next[2]) === ordered) { i++; loose = true; } else break;
    }
  }
  const start = ordered ? parseInt(first[2], 10) : 1;
  const html = items.map(inner => {
    const task = /^\[([ xX])\]\s+/.exec(inner[0]);
    if (task) inner[0] = inner[0].slice(task[0].length);
    const box = task ? `<input type="checkbox" disabled${task[1] === ' ' ? '' : ' checked'}> ` : '';
    let body = blocks(inner, depth + 1);
    if (!loose) body = body.replace(/^<p>([\s\S]*?)<\/p>/, '$1');
    return `<li${task ? ' class="task"' : ''}>${box}${body}</li>`;
  }).join('');
  return [ordered ? `<ol${start !== 1 ? ` start="${start}"` : ''}>${html}</ol>` : `<ul>${html}</ul>`, i];
}

function blocks(lines, depth = 0) {
  if (depth > 8) return `<p>${inline(lines.join('\n'))}</p>`;
  let html = '';
  for (let i = 0; i < lines.length;) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = FENCE.exec(line))) {
      const body = [], close = new RegExp(`^\\s{0,3}${m[1][0]}{${m[1].length},}\\s*$`);
      for (i++; i < lines.length && !close.test(lines[i]); i++) body.push(lines[i]);
      i++;
      html += `<div class="code"><div class="code-h"><span>${escapeHtml(m[2] || 'text')}</span><button type="button" data-copycode>Copy</button></div><pre><code>${escapeHtml(body.join('\n'))}</code></pre></div>`;
    } else if ((m = HEADING.exec(line))) {
      // The page owns h1 and h2.
      const level = Math.min(6, m[1].length + 2);
      html += `<h${level}>${inline(m[2])}</h${level}>`; i++;
    } else if (RULE.test(line)) { html += '<hr>'; i++; }
    else if (QUOTE.test(line)) {
      const body = [];
      while (i < lines.length && (QUOTE.test(lines[i]) || (lines[i].trim() && !starts(lines[i], lines[i + 1])))) body.push(lines[i++].replace(QUOTE, ''));
      html += `<blockquote>${blocks(body, depth + 1)}</blockquote>`;
    } else if (ITEM.test(line)) { const [part, next] = list(lines, i, depth); html += part; i = next; }
    else if (line.includes('|') && i + 1 < lines.length && lines[i + 1].includes('|') && TABLE_RULE.test(lines[i + 1])) {
      const head = cells(line);
      const align = cells(lines[i + 1]).map(c => /^:-+:$/.test(c) ? 'center' : /-:$/.test(c) ? 'right' : '');
      const row = (tag, values) => `<tr>${head.map((_, k) => `<${tag}${align[k] ? ` style="text-align:${align[k]}"` : ''}>${inline(values[k] || '')}</${tag}>`).join('')}</tr>`;
      let body = '';
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes('|'); i++) body += row('td', cells(lines[i]));
      html += `<div class="table-wrap"><table><thead>${row('th', head)}</thead><tbody>${body}</tbody></table></div>`;
    } else {
      const body = [line]; i++;
      while (i < lines.length && lines[i].trim() && !starts(lines[i], lines[i + 1])) body.push(lines[i++]);
      html += `<p>${inline(body.join('\n')).replace(/ *\n/g, '<br>')}</p>`;
    }
  }
  return html;
}

export function markdown(text) {
  return blocks(String(text ?? '').replace(/\r\n?/g, '\n').replace(/\t/g, '    ').split('\n'));
}

/** What a voice should read: no code blocks, no markup. */
export function speakable(text) {
  return String(text ?? '').replace(/```[\s\S]*?(```|$)/g, ' ').replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, ' ').replace(/^\s*\|?[\s:|-]+\|?\s*$/gm, ' ').replace(/[*_`#>|~]+/g, ' ').replace(/[ \t]+/g, ' ').trim();
}
