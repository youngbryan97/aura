import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = readFileSync(process.argv[2], 'utf8');
const context = vm.createContext({ URL });
vm.runInContext(source, context);
const { render } = context.AuraChatReading;

const loose = render('1. Surface.\n\n2. Temperature.\n\n3. Energy.\n\nExamples follow.');
assert.deepEqual([...loose.matchAll(/<ol start="(\d+)">/g)].map(match => +match[1]), [1]);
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

const sparse = render('- First item.\n\n- Second item.\n\nSeparate note.\n\n- Another list.');
assert.equal(sparse, '<ul><li>First item.</li><li>Second item.</li></ul>Separate note.<ul><li>Another list.</li></ul>');
const reset = render('1. First section.\n2. Last part.\n\n1. New list.');
assert.equal((reset.match(/<ol start="1">/g) || []).length, 2);
const quote = render('> This is a **single**\n> wrapped quote.\n>\n> A new paragraph.\nPlain text follows.');
assert.equal(quote, '<blockquote><p>This is a <strong>single</strong> wrapped quote.</p><p>A new paragraph.</p></blockquote>Plain text follows.');
const richTable = render('  | Measurement | Result |\n  | --- | --- |\n  | Time | **Faster** |');
assert.ok(richTable.includes('<th scope="col">Measurement</th>'));
assert.ok(richTable.includes('<td><strong>Faster</strong></td>'));
assert.equal(render('A | B | C\n| --- | --- |\n| value | item |').includes('<table>'), false);

const local = '/data/generated_images/gen_tide.png';
const markup = '![Generated image](' + local + ')';
assert.ok(!render(markup).includes('<img'));
const direct = render(markup, { generatedImages: [local, local] });
assert.equal((direct.match(/<img /g) || []).length, 1);
assert.ok(direct.includes('src="' + local + '"') && !direct.includes(markup));
const work = render('The result is ready.', { generatedImages: [local] });
assert.ok(work.startsWith('The result is ready.<figure') && work.includes('<img '));
for (const bad of [null, '//host/file.png', local + '?other', local + '\n', local + '" onload="x',
                   '/data/generated_images/gen_a/../b.png', 'https://example.org/x.png']) {
    assert.ok(!render(markup, { generatedImages: [bad] }).includes('<img'));
}
