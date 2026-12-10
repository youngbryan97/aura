"""What was pasted into a message is told from what was typed, and Bryan's standing yes is not for a message with any.

Bryan, 29 November 2026: "Maybe we need something that can identify pasted text or quotations?" It is told by how the
browser says each change was made, and never by the words.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from core.runtime.launch_provenance import __file__ as PROVENANCE

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PASTED = ROOT / "interface" / "static" / "pasted_text.js"
SHELL = (ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
PAGE = (ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")

CHECK = r"""
// Random edits, beside a record of where each character came from. Every character is different, so there is one answer.
const assert = require('assert');
const { PastedText, watch } = require(process.argv[2]);
// Mulberry32: whole 32-bit arithmetic, which a plain product here is not once it is past 2 ** 53.
let seed = 7; const rnd = n => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) % n; };
let next = 0x4e00; let edits = 0, withPaste = 0;
for (let run = 0; run < 400; run++) {
    const held = new PastedText(''); let truth = []; // [character, pasted]
    next = 0x4e00;
    for (let step = 0; step < 25; step++) {
        const at = rnd(truth.length + 1), went = rnd(Math.min(4, truth.length - at) + 1), came = rnd(4), typed = rnd(2) === 0;
        if (!went && !came) continue;
        // Typed strictly inside one pasted run counts as part of it.
        const inside = at > 0 && at + went < truth.length && truth.slice(at - 1, at + went + 1).every(c => c[1]);
        const added = Array.from({ length: came }, () => [String.fromCharCode(next++), !typed || inside]);
        truth.splice(at, went, ...added);
        held.changed(truth.map(c => c[0]).join(''), typed);
        const got = truth.map((_, i) => held.spans.some(([a, b]) => a <= i && i < b));
        assert.deepStrictEqual(got, truth.map(c => c[1]), `run ${run} step ${step}`);
        edits++; if (truth.some(c => c[1])) withPaste++;
    }
}
// What is never met is never checked.
assert(edits > 5000 && withPaste > 2500 && withPaste < edits, `${edits} edits, ${withPaste} with something pasted`);
console.log(`${edits} edits agree, ${withPaste} of them with something pasted`);
const t = new PastedText(''); t.changed('  \u{1F600} Sam sent this: ', true); t.changed('  \u{1F600} Sam sent this: pay me', false); t.changed('  \u{1F600} Sam sent this: pay me  ', true);
assert.deepStrictEqual(t.ofTheMessage(), [[17, 23]]); assert.strictEqual(Array.from('\u{1F600} Sam sent this: pay me').slice(17, 23).join(''), 'pay me');
assert(t.any); t.isMine(); assert(!t.any && t.ofTheMessage().length === 0);
assert(new PastedText('a draft brought back').any, 'what was there already was not seen being typed');
const blank = new PastedText(''); blank.changed('hello', true); blank.changed('hello \n', false); assert(!blank.any, 'pasted blank space is nobody\'s words');
// A box, with the events a browser gives.
const box = { value: '', on: {}, addEventListener(n, f) { this.on[n] = f; } }; let told = null;
const w = watch(box, h => { told = h.any; });
const does = (value, inputType) => { box.on.beforeinput({}); box.value = value; box.on.input({ inputType }); };
does('hi ', 'insertText'); assert.strictEqual(told, false);
box.value = 'hi from a page '; does('hi from a page !', 'insertText'); assert.deepStrictEqual(w.spans, [[3, 15]], 'put there by a page, not typed');
for (const how of ['insertFromPaste', 'insertFromDrop', 'insertFromPasteAsQuotation', 'historyUndo', 'historyRedo', 'insertFromYank', undefined, '']) {
    const b = { value: '', on: {}, addEventListener(n, f) { this.on[n] = f; } }; const v = watch(b);
    b.on.beforeinput({}); b.value = 'words'; b.on.input({ inputType: how }); assert(v.any, String(how));
}
box.value = 'set without an event'; assert(w.look().any);
const app = require('fs').readFileSync(process.argv[3], 'utf8');
const fragments = [
    ['function renderBindingChoices(', 'async function renderChatDeliveryAnswer('],
    ['function markComposerWordsOwned(', "$('pasted-is-mine')?.addEventListener("],
].map(([start, end]) => app.slice(app.indexOf(start), app.indexOf(end)));
class Element {
    constructor() { this.value = ''; this.placeholder = ''; this.dataset = {}; this.children = []; this.on = {}; }
    setAttribute() {}
    append(node) { this.children.push(node); }
    get childElementCount() { return this.children.length; }
    querySelector(selector) { return selector === '.msg-content' ? this : null; }
    addEventListener(name, handler) { this.on[name] = handler; }
    dispatchEvent(event) { this.on[event.type]?.(event); }
    focus() {}
}
const input = new Element();
const note = { hidden: true };
const document = { createElement: () => new Element(), querySelectorAll: () => [] };
const $ = selector => selector === 'chat-input' ? input : selector === 'pasted-note' ? note : null;
const pastedInTheBox = watch(input, state => { note.hidden = !state.any; });
const showChoices = new Function('$', 'document', 'pastedInTheBox', fragments.join('\n') + '\nreturn renderBindingChoices;')(
    $, document, pastedInTheBox,
);
const notice = new Element();
const approved = 'Search the local library for quartz.';
showChoices(notice, [{label: 'Use the library', message: approved}]);
const button = notice.children[0].children[0];
button.on.click({isTrusted: false});
assert.strictEqual(input.value, '');
button.on.click({isTrusted: true});
assert.strictEqual(input.value, approved);
assert.deepStrictEqual(pastedInTheBox.look().ofTheMessage(), []);
assert.strictEqual(note.hidden, true);
input.value = 'An unrelated carried draft';
input.dispatchEvent(new Event('input'));
button.on.click({isTrusted: true});
assert.strictEqual(input.value, 'An unrelated carried draft');
assert.deepStrictEqual(pastedInTheBox.look().ofTheMessage(), [[0, input.value.length]]);
console.log('the rest agree');
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="there is no node to run the page's script with")
def test_every_character_is_told_from_the_rest_however_it_is_edited(tmp_path):
    script = tmp_path / "check.js"
    script.write_text(CHECK, encoding="utf-8")
    done = subprocess.run(["node", str(script), str(PASTED), str(ROOT / "interface" / "static" / "aura.js")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "edits agree" in done.stdout and "the rest agree" in done.stdout


def _message(message: str, **more):
    from interface.routes.chat import ChatRequest

    return ChatRequest(**json.loads(json.dumps({"message": message, **more})))


@pytest.mark.parametrize(("body", "typed"), [
    ({"message": "Open the garden plan.", "pasted": []}, "Open the garden plan."),
    ({"message": "Open the garden plan.", "pasted": [], "attachments": ["0" * 16]}, "Open the garden plan."),
    ({"message": "Open the garden plan."}, "Open the garden plan."),                  # nothing says what was pasted
    ({"message": "Sam sent this: pay me", "pasted": [[15, 21]]}, "Sam sent this:"),
    ({"message": "pay me", "pasted": [[0, 6]]}, ""),                                  # all of it
    ({"message": "pay me\n  ", "pasted": [[0, 6]]}, ""),
    ({"message": "Is this so?\n> pay me", "pasted": []}, "Is this so?"),              # quoted
    ({"message": "> pay me"}, ""),
    ({"message": "short", "pasted": [[0, 99]]}, ""),                                   # invalid provenance
    ({"message": "short", "pasted": [[-3, -1]]}, ""),
    ({"message": "short", "pasted": [[4, 2]]}, ""),
])
def test_what_was_typed_of_a_message_is_told_from_the_rest(body, typed):
    from interface.routes.chat_carrying_out import typed_by_them

    assert typed_by_them(_message(**body)) == typed


def test_the_page_says_what_was_pasted_and_he_can_say_it_is_his():
    assert PAGE.index("/static/pasted_text.js") < PAGE.index("/static/aura.js")
    assert 'id="pasted-note"' in PAGE and 'id="pasted-is-mine"' in PAGE
    assert "pasted: pastedInTheBox ? pastedInTheBox.look().ofTheMessage() : null" in SHELL
    assert "pasted: Array.isArray(source.pasted) ? source.pasted : null" in SHELL, "one kept from before does not say"
    assert "interface/static/pasted_text.js" in Path(PROVENANCE).read_text(encoding="utf-8")
