// Pure modules of the page, checked without a browser: node tests/app_modules.mjs
import assert from 'node:assert/strict';
import { markdown as md, speakable } from '../web/app/md.js';
import { qrMatrix } from '../web/app/qr.js';

assert.equal(md('Hi **there** and `a*b*`'), '<p>Hi <strong>there</strong> and <code>a*b*</code></p>');
assert.equal(md('# Plan\n- one\n- two\n  1. deep\n\nEnd'), '<h3>Plan</h3><ul><li>one</li><li>two<ol><li>deep</li></ol></li></ul><p>End</p>');
assert.equal(md('3. c\n4. d'), '<ol start="3"><li>c</li><li>d</li></ol>');
assert.match(md('| a | b |\n|---|--:|\n| 1 | 2 \\| 3 |'), /<th>a<\/th><th style="text-align:right">b<\/th>.*<td>1<\/td><td style="text-align:right">2 \| 3<\/td>/);
assert.match(md('```js\nlet a = "<b>";'), /<span>js<\/span>.*let a = &quot;&lt;b&gt;&quot;;<\/code>/s, 'an unfinished fence is code');
assert.match(md('- [x] done\n- [ ] todo'), /checked> done.*disabled> todo/);
assert.equal(md('> quoted\nlazy'), '<blockquote><p>quoted<br>lazy</p></blockquote>');
assert.equal(md('snake_case_name and 2*3*4 = 24'), '<p>snake_case_name and 2<em>3</em>4 = 24</p>');
assert.match(md('see https://example.org/a_b_c?x=1&y=2.'), /href="https:\/\/example\.org\/a_b_c\?x=1&amp;y=2" .*<\/a>\.<\/p>$/);
assert.match(md('[docs](https://example.org/a_(b))'), /href="https:\/\/example\.org\/a_\(b\)"/);

// Nothing the model writes becomes markup or a scriptable link.
for (const hostile of ['<img src=x onerror=alert(1)>', '[x](javascript:alert(1))', '![x](data:text/html,1)', '[a](https://e.org/"onclick="x)',
  '`<script>`', '```"><script>\n</code><script>', '| <b> |\n|---|\n| <i onclick=x> |', 'https://e.org/"><script>', '[`<b>`](https://e.org)', '\uE0000\uE001 **<u>**']) {
  const tags = [...md(hostile).matchAll(/<\/?([a-z0-9]+)([^>]*)>/gi)];
  for (const [tag, name, attrs] of tags) {
    assert.ok(/^(p|a|code|pre|div|span|button|table|thead|tbody|tr|th|td|strong|br)$/.test(name), `${hostile} -> ${tag}`);
    assert.ok(!/\son\w+=/i.test(attrs.replace(/"[^"]*"/g, '""')) && !/href="(?!https?:|mailto:)/i.test(attrs), `${hostile} -> ${tag}`);
  }
}
const long = 'word **bold** `code` [l](https://e.org) | x\n'.repeat(4000), t0 = performance.now();
md(long);
assert.ok(performance.now() - t0 < 1500, 'a long answer renders quickly');
assert.equal(speakable('## Hi\n**Bold** [link](https://e.org)\n```\ncode\n```'), 'Hi\n Bold link');

// The finder patterns and a stable size; the smoke test decodes real codes.
const qr = qrMatrix('http://192.168.1.20:8190/#/pair/ABCDEFGH');
assert.equal(qr.length, 29);
assert.deepEqual(qr[0].slice(0, 8), [1, 1, 1, 1, 1, 1, 1, 0]);
assert.ok(qr.flat().every(v => v === 0 || v === 1));
assert.throws(() => qrMatrix('x'.repeat(107)));
console.log('App modules passed: markdown, link safety, speech text and QR.');
