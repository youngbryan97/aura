import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = readFileSync(process.argv[2], 'utf8');
const renderer = source.slice(source.indexOf('function renderMessageMarkdown('), source.indexOf('async function appendMsg('));
const render = vm.runInNewContext(`${renderer}\nrenderMessageMarkdown`, {
    escHtml: text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'),
    URL,
});

const loose = render('1. Surface.\n\n2. Temperature.\n\n3. Energy.\n\nExamples follow.');
assert.deepEqual([...loose.matchAll(/<ol start="(\d+)">/g)].map(match => +match[1]), [1, 2, 3]);
assert.equal((loose.match(/<li>/g) || []).length, 3);
assert.ok(loose.endsWith('Examples follow.'));

const continued = render('4. Fourth step.\n5. Fifth step.');
assert.equal(continued, '<ol start="4"><li>Fourth step.</li><li>Fifth step.</li></ol>');
const separate = render('1. First list.\n\nA new section.\n\n1. Second list.');
assert.equal((separate.match(/<ol start="1">/g) || []).length, 2);
assert.equal(render('Version 3. is prose.'), 'Version 3. is prose.');
assert.ok(render('2. <script>alert(1)</script>').includes('&lt;script&gt;'));

const fenced = render('HTTP 200\n\n````text\n  first line\n```\n<script>text</script>\n````\n\nPartial preview.');
assert.ok(fenced.includes('  first line\n```\n&lt;script&gt;text&lt;/script&gt;</code>'));
assert.ok(fenced.endsWith('Partial preview.'));
const unfinished = render('````text\nfirst line\n```\nsecond line');
assert.ok(unfinished.includes('first line\n```\nsecond line</code>'));

const sections = render('## 2. Sharing a result\r\n\r\n  - A document is ready.\r\n  • The next choice is open.');
assert.equal(sections, '<h2>2. Sharing a result</h2><ul><li>A document is ready.</li><li>The next choice is open.</li></ul>');
assert.equal(render('- A step\n  2) A nested step\n  4) Another nested step\n- A sibling'),
    '<ul><li>A step<ol start="2"><li>A nested step</li><li value="4">Another nested step</li></ol></li><li>A sibling</li></ul>');
assert.equal(render('- A longer step\n  continues on another line.\n- A sibling'),
    '<ul><li>A longer step continues on another line.</li><li>A sibling</li></ul>');
assert.equal(render('Introduction\n\n### A heading\n\nNext paragraph'),
    'Introduction<h3>A heading</h3>Next paragraph');
assert.ok(render('- <img onerror=alert(1)>').includes('&lt;img onerror=alert(1)&gt;'));

const table = render('| Source | Value |\n| --- | --- |\n| [Example](https://example.com) | `7` |');
assert.ok(table.includes('class="msg-table-scroll"'));
assert.ok(table.includes('<td><a class="msg-source-link"') && table.includes('<td><code>7</code></td>'));
