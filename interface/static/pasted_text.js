/* Which parts of what is in a text box were pasted there.
 *
 * Bryan, 29 November 2026: "Maybe we need something that can identify pasted text or quotations?" What he pastes can be
 * anybody's words, and is not him asking for what it says. Nothing about the words tells one from the other. The box
 * does: the browser names how each change was made. So each part that was not seen being typed is kept track of as the
 * text is edited, and sent with the message.
 *
 * What cannot be told counts as pasted: text a page put there, a draft brought back, and whatever undo brings back.
 */
(function (root) {
    'use strict';

    // How a change is made where what it adds was typed: a key, an input method, dictation, or a correction that was chosen.
    const TYPED = new Set([
        'insertText', 'insertCompositionText', 'insertFromComposition', 'insertLineBreak', 'insertParagraph',
        'insertReplacementText', 'insertDictationResult',
    ]);

    /** Where two texts differ: from where, how much went, and how much came. */
    function difference(before, after) {
        const shorter = Math.min(before.length, after.length);
        let start = 0;
        while (start < shorter && before[start] === after[start]) start += 1;
        let end = 0;
        while (end < shorter - start && before[before.length - 1 - end] === after[after.length - 1 - end]) end += 1;
        return { at: start, went: before.length - start - end, came: after.length - start - end };
    }

    function joined(spans) {
        const out = [];
        for (const [start, end] of spans.filter(([a, b]) => b > a).sort((a, b) => a[0] - b[0])) {
            const last = out[out.length - 1];
            if (last && start <= last[1]) last[1] = Math.max(last[1], end);
            else out.push([start, end]);
        }
        return out;
    }

    class PastedText {
        constructor(value = '') {
            this.value = '';
            this.spans = [];
            this.changed(value, false);
        }

        /** The box now holds `value`. `typed` is whether what came was seen being typed. */
        changed(value, typed) {
            const text = String(value == null ? '' : value);
            const { at, went, came } = difference(this.value, text);
            this.value = text;
            if (!went && !came) return;
            const gone = at + went;
            const spans = [];
            for (const [start, end] of this.spans) {
                if (start < at && gone < end) {
                    // Inside what was pasted, what is typed is part of it: a word put into a sentence does not make it his.
                    spans.push([start, end + came - went]);
                    continue;
                }
                if (start < at) spans.push([start, Math.min(end, at)]);
                if (end > gone) spans.push([Math.max(start, gone) + came - went, end + came - went]);
            }
            if (came && !typed) spans.push([at, at + came]);
            this.spans = joined(spans);
        }

        /** He says that all of it is his. */
        isMine() {
            this.spans = [];
        }

        get any() {
            return this.spans.some(([start, end]) => this.value.slice(start, end).trim() !== '');
        }

        /** The pasted parts of the message this box would send, which is trimmed, counted in characters as Python counts
         * them: one for an emoji, where JavaScript counts two. */
        ofTheMessage() {
            const lead = this.value.length - this.value.trimStart().length;
            const message = this.value.trim();
            const place = at => Array.from(message.slice(0, Math.max(0, Math.min(message.length, at - lead)))).length;
            return joined(this.spans.map(([start, end]) => [place(start), place(end)]));
        }
    }

    /** Keep track of a text box, calling `noticed` as what it holds changes. */
    function watch(box, noticed) {
        const held = new PastedText(box.value);
        const tell = () => { if (noticed) noticed(held); };
        // Whatever put text there without an event is found before the next change is laid to somebody's typing.
        box.addEventListener('beforeinput', () => held.changed(box.value, false));
        box.addEventListener('input', event => {
            held.changed(box.value, TYPED.has(event.inputType));
            tell();
        });
        held.look = () => {
            held.changed(box.value, false);
            tell();
            return held;
        };
        tell();
        return held;
    }

    const api = { PastedText, difference, watch, TYPED };
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    else root.AuraPastedText = api;
})(typeof window !== 'undefined' ? window : globalThis);
