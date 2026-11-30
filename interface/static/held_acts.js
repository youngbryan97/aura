/* The cards for what Aura would do and is waiting on his word for.
 *
 * An act beyond what she may do for somebody's words waits until Bryan says (core/understanding/acts_held.py). Its card
 * shows the act whole: the skill, what it does, and every input exactly as it would be used. A yes here only has the Mac
 * ask him, by Touch ID or password, for the act with the card's code (interface/routes/held_acts.py).
 *
 * An input can be somebody else's words, made to look like something they are not. So it is only ever text, and a
 * character that cannot be seen, or that changes the order of those beside it, is shown by its number.
 */
(function (root) {
    'use strict';

    const EVERY_MS = 4000;
    // What shows as nothing, or moves what is beside it: all but the line breaks and tabs that lay text out. The last
    // two are letters and marks drawn as blanks.
    const UNSEEN = /[\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}\p{Zl}\p{Zp}\p{Default_Ignorable_Code_Point}\u2800\u3164]/gu;

    /** Text as it is, with what could not be seen of it shown by its number. */
    function seen(text) {
        return String(text).replace(UNSEEN, one => (one === '\n' || one === '\t' ? one
            : `\\u{${one.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}}`));
    }

    /**
     * An input as it would be used, whole, and shown as no other would be. Text says it is text, so "5" and 5 differ, and
     * a backslash of its own is doubled, so text that looks like a character's number differs from the character.
     */
    function shown(value) {
        return seen(JSON.stringify(value, null, 2)
            .replace(/\\([nt])/g, (whole, which, at, all) => {
                // A line break is laid out as one, unless the backslash before it is itself text.
                let before = 0;
                while (all[at - 1 - before] === '\\') before += 1;
                return before % 2 ? whole : { n: '\n', t: '\t' }[which];
            }));
    }

    function make(doc, tag, name, text) {
        const made = doc.createElement(tag);
        if (name) made.className = name;
        if (text !== undefined) made.textContent = text;
        return made;
    }

    /** The card for an act. `answer` is given the act and "approve" or "deny", and says what became of it. */
    function card(doc, act, answer) {
        const out = make(doc, 'section', 'held-act');
        out.setAttribute('aria-label', `Aura is waiting for your OK to use ${seen(act.skill)}`);
        const head = make(doc, 'div', 'held-act-head');
        head.appendChild(make(doc, 'strong', '', `Use ${seen(act.skill)}?`));
        const code = make(doc, 'span', 'held-act-code', 'Code ');
        code.appendChild(make(doc, 'code', '', act.code));
        code.title = 'The window your Mac shows has the same code';
        head.appendChild(code);
        out.appendChild(head);
        out.appendChild(make(doc, 'p', 'held-act-does', `${seen(act.does)}.`));
        if (act.what_for) out.appendChild(make(doc, 'p', 'held-act-for', seen(act.what_for)));
        if (act.before === 'unknown' || act.before === 'done') {
            out.appendChild(make(doc, 'p', 'held-act-before', act.before === 'done'
                ? 'Aura has already done exactly this once. Approving does it again.'
                : 'Aura was closed while doing exactly this, so it may already have happened. Approving could do it twice.'));
        }
        for (const place of act.into || []) {
            out.appendChild(make(doc, 'p', 'held-act-into', `It would go into ${seen(place.called)}.${place.once
                ? " Once you say yes, she won't ask about it again." : ''}`));
        }
        const names = Object.keys(act.inputs || {}).sort();
        if (names.length) {
            const inputs = make(doc, 'dl', 'held-act-inputs');
            for (const name of names) {
                inputs.appendChild(make(doc, 'dt', '', seen(name)));
                const value = make(doc, 'dd');
                value.appendChild(make(doc, 'pre', '', shown(act.inputs[name])));
                inputs.appendChild(value);
            }
            out.appendChild(inputs);
        } else {
            out.appendChild(make(doc, 'p', 'held-act-for', 'It takes no inputs.'));
        }
        const foot = make(doc, 'div', 'held-act-foot');
        const says = make(doc, 'span', 'held-act-says', 'Your Mac will ask you to confirm.');
        says.setAttribute('role', 'status');
        const no = make(doc, 'button', 'held-act-no', "Don't do it");
        const yes = make(doc, 'button', 'held-act-yes', 'Approve…');
        for (const [button, which, meanwhile] of [[no, 'deny', 'Letting it go…'], [yes, 'approve', `Check your Mac for code ${act.code}…`]]) {
            button.type = 'button';
            button.addEventListener('click', async () => {
                no.disabled = yes.disabled = true;
                says.textContent = meanwhile;
                const { words, over } = await answer(act, which);
                says.textContent = words;
                if (!over) no.disabled = yes.disabled = false;
            });
            foot.appendChild(button);
        }
        foot.insertBefore(says, no);
        out.appendChild(foot);
        return out;
    }

    /** What an answer came to, in words, and whether the act is over with. */
    function became(which, ok, said) {
        if (!ok) return { words: (said && typeof said.detail === 'string' && said.detail) || "That didn't go through, so nothing was done.", over: false };
        if (which === 'deny') return { words: "She won't do it.", over: true };
        return said.confirmed === true ? { words: "She's doing it now, and will tell you what comes of it.", over: true }
            : { words: 'Not confirmed, so nothing was done.', over: false };
    }

    class HeldActs {
        constructor(box, { fetch, headers = more => more, doc }) {
            Object.assign(this, { box, fetch, headers, doc, cards: new Map() });
        }

        async answer(act, which) {
            try {
                const response = await this.fetch(`/api/held-acts/${encodeURIComponent(act.id)}/${which}`, {
                    method: 'POST', credentials: 'same-origin', cache: 'no-store',
                    headers: this.headers({ 'Content-Type': 'application/json' }), body: JSON.stringify({ digest: act.digest }),
                });
                return became(which, response.ok, await response.json().catch(() => null));
            } catch {
                return became(which, false, null);
            }
        }

        /** Show a card for each act that waits. One already shown is left as it is, so what is being read does not change. */
        show(acts) {
            const waiting = new Map(acts.map(act => [act.id, act]));
            for (const [id, held] of this.cards) {
                const act = waiting.get(id);
                if (act && act.digest === held.digest) continue;
                held.card.remove();
                this.cards.delete(id);
            }
            for (const [id, act] of waiting) {
                if (this.cards.has(id)) continue;
                const made = card(this.doc, act, (one, which) => this.answer(one, which));
                this.cards.set(id, { digest: act.digest, card: made });
                this.box.appendChild(made);
            }
            this.box.hidden = this.cards.size === 0;
        }

        async look() {
            try {
                const response = await this.fetch('/api/held-acts', { credentials: 'same-origin', cache: 'no-store', headers: this.headers({}) });
                if (response.ok) this.show((await response.json()).acts || []);
            } catch { /* She is closed or starting: what is shown stays until she can be asked. */ }
        }
    }

    root.AuraHeldActs = { HeldActs, became, card, seen, shown };
    const doc = root.document;
    const box = doc && doc.getElementById('held-acts');
    if (box) {
        const held = new HeldActs(box, {
            doc, fetch: root.fetch.bind(root),
            headers: more => (typeof root.auraDesktopHeaders === 'function' ? root.auraDesktopHeaders(more) : more),
        });
        const look = () => { if (!doc.hidden) held.look(); };
        doc.addEventListener('visibilitychange', look);
        root.setInterval(look, EVERY_MS);
        look();
    }
})(typeof window === 'undefined' ? globalThis : window);
