// Prompts and clean-up tuned for small local models (around 1-2B parameters):
// one short instruction, plain text in and out, and no JSON to get wrong.
// Thinking is switched off where the server supports it; it only costs time here.
export const QUICK = {
  params: { temperature: 0.3, chat_template_kwargs: { enable_thinking: false } },
};

export const REWRITES = {
  improve: { label: 'Improve', system: 'Rewrite the text so it reads clearly and naturally. Keep the meaning, facts, names, numbers and language. Reply with only the rewritten text.' },
  shorter: { label: 'Shorter', system: 'Rewrite the text shorter. Keep the key points and the language. Reply with only the shorter text.' },
  fix: { label: 'Fix spelling', system: 'Correct the spelling, grammar and punctuation of the text. Change nothing else. Reply with only the corrected text.' },
};

export function rewriteMessages(kind, text, instruction = '') {
  if (kind === 'custom') {
    return [
      { role: 'system', content: 'Apply the instruction to the text. Keep its language unless told otherwise. Reply with only the resulting text, without quotes or explanations.' },
      { role: 'user', content: `Instruction: ${instruction}\n\nText:\n${text}` },
    ];
  }
  return [{ role: 'system', content: REWRITES[kind].system }, { role: 'user', content: text }];
}

// Small models like to announce their answer, quote it, or fence it.
export function cleanReply(reply, original = '') {
  // Drop reasoning, including a scratchpad that leaks without its opening tag.
  let text = reply.replace(/^[\s\S]*<\/think>/i, '').trim();
  text = text.replace(/^```[a-z]*\n([\s\S]*?)\n```$/i, '$1').trim();
  const lines = text.split('\n');
  if (lines.length > 1 && /^(sure|here|okay|certainly|of course|rewritten|corrected|the (rewritten|corrected|shorter))\b.*:\s*$/i.test(lines[0])) {
    text = lines.slice(1).join('\n').trim();
  }
  text = text.replace(/^(rewritten text|corrected text|shorter text|result|text)\s*:\s*/i, '');
  const quoted = /^(["“'])([\s\S]*)(["”'])$/.exec(text);
  if (quoted && !/^["“']/.test(original.trim())) text = quoted[2].trim();
  return text;
}

export function continuationMessages(before, title = '') {
  return [
    { role: 'system', content: 'You continue the user\'s document. Reply with only the next few words that follow the text, at most one sentence. Never repeat the text.' },
    { role: 'user', content: (title ? `Title: ${title}\n\n` : '') + `Text so far:\n${before}` },
  ];
}

// Trim a continuation to something worth showing as ghost text.
export function cleanContinuation(reply, before) {
  let text = cleanReply(reply).split('\n')[0].replace(/^(sure|okay|ok|here(?: is|'s)?)[!,.:]?\s+/i, '');
  // Models often restart with an ellipsis or echo the last few words.
  text = text.replace(/^\s*(\.\.\.|…)\s*/, '');
  const tail = before.slice(-120).trimEnd();
  for (let n = Math.min(tail.length, text.length); n >= 2; n--) {
    const piece = tail.slice(-n);
    const startsWord = n === tail.length || /[\s(\["“]/.test(tail[tail.length - n - 1]);
    const endsWord = text.length === n || /[\s.,;:!?)]/.test(text[n]);
    if (startsWord && endsWord && text.toLowerCase().startsWith(piece.toLowerCase())) { text = text.slice(n); break; }
  }
  const end = /[.!?](\s|$)/.exec(text);
  if (end) text = text.slice(0, end.index + 1);
  text = text.replace(/\s+/g, ' ').trimEnd();
  if (!text.trim() || text.length > 160) return '';
  const joined = /[\s(\[{"“-]$/.test(before) || !before;
  if (joined) return text.trimStart();
  return /^[\s.,;:!?)\]}'"”]/.test(text) ? text : ' ' + text;
}

// Word-level diff for a suggestion preview: [{op: '=', '-', '+', text}].
export function wordDiff(a, b) {
  const x = a.split(/(\s+)/), y = b.split(/(\s+)/);
  if (x.length * y.length > 400000) return [{ op: '-', text: a }, { op: '+', text: b }];
  const table = Array.from({ length: x.length + 1 }, () => new Uint32Array(y.length + 1));
  for (let i = x.length - 1; i >= 0; i--) {
    for (let j = y.length - 1; j >= 0; j--) {
      table[i][j] = x[i] === y[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
    }
  }
  const out = [];
  const push = (op, text) => { const last = out.at(-1); if (last?.op === op) last.text += text; else out.push({ op, text }); };
  let i = 0, j = 0;
  while (i < x.length && j < y.length) {
    if (x[i] === y[j]) { push('=', x[i]); i++; j++; }
    else if (table[i + 1][j] >= table[i][j + 1]) push('-', x[i++]);
    else push('+', y[j++]);
  }
  while (i < x.length) push('-', x[i++]);
  while (j < y.length) push('+', y[j++]);
  return groupChanges(out);
}

// "old new old new" reads badly: fold whitespace between changes into one
// deleted run followed by one inserted run.
function groupChanges(parts) {
  const out = [];
  for (let k = 0; k < parts.length; k++) {
    const part = parts[k];
    const between = part.op === '=' && !part.text.trim() && k > 0 && k < parts.length - 1 &&
      parts[k - 1].op !== '=' && parts[k + 1].op !== '=';
    if (part.op === '=' && !between) { out.push({ ...part }); continue; }
    let group = out.at(-1);
    if (!group || group.op !== 'change') out.push(group = { op: 'change', del: '', ins: '' });
    if (part.op !== '+') group.del += part.text;
    if (part.op !== '-') group.ins += part.text;
  }
  return out.flatMap(p => p.op !== 'change' ? [p] : [
    ...(p.del ? [{ op: '-', text: p.del }] : []), ...(p.ins ? [{ op: '+', text: p.ins }] : [])]);
}
