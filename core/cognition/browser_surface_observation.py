"""Bounded browser observation shared by native and visual trial instruments."""
from core.runtime.page_gateway import page_script

# Retain element handles across the decision. Replacing a button with a
# lookalike must not redirect a click to the replacement.
READ_SURFACE = page_script(r"""nodes => {
    const fail = reason => ({reason});
    const all = document.querySelectorAll('*');
    if (all.length > 2048) return fail('surface_too_large');
    const selector = 'button,input[type="checkbox"],input[type="radio"],select,option';
    // A null argument requests only the independently visible goal. No
    // control labels or actions are taken from this reading.
    const textOnly = nodes === null;
    const controls = textOnly ? [] : Array.from(document.querySelectorAll(selector));
    if (!textOnly && (nodes.length !== controls.length || nodes.some((n, i) => controls[i] !== n)))
        return fail('control_replaced');
    const role = e => e.matches('button') ? 'button' : e.matches('select') ? 'combobox' :
        e.matches('option') ? 'option' : e.type;
    const visible = e => e.getClientRects().length && e.checkVisibility({opacityProperty: true,
        visibilityProperty: true}) && !e.closest('[hidden],[inert],[aria-hidden="true"]');
    // A page can expose old controls and provisional results during an update.
    // Its busy state can defer observation, but never establishes a goal.
    if (Array.from(document.querySelectorAll('[aria-busy="true"]')).some(e => visible(e) ||
            (e === document.body || e === document.documentElement)))
        return fail('surface_busy');
    for (const e of all) {
        if (e.shadowRoot || e.matches('iframe,frame,object,embed')) return fail('unsupported_surface');
        if (textOnly) continue;
        if (e.matches('canvas')) return fail('unsupported_surface');
        if (!visible(e)) continue;
        if (e.matches('select') && (e.multiple || e.size > 1)) return fail('unsupported_select');
        if (e.matches(selector)) {
            if (e.hasAttribute('role') && e.getAttribute('role') !== role(e))
                return fail('unsupported_role');
            continue;
        }
        if (e.tabIndex >= 0 || e.isContentEditable || e.onclick || e.matches(
            'input,select,textarea,a[href],summary,audio[controls],video[controls],[draggable="true"],' +
            '[role]:not([role="status"],[role="alert"],[role="heading"],[role="main"],[role="group"],[role="region"])'))
            return fail('incomplete_control_inventory');
    }
    const normalized = text => (text || '').trim().replace(/\s+/g, ' ');
    const fields = [], unconfirmedFields = [];
    let phrase = '', unconfirmed = false, count = 0, characters = 0;
    const range = document.createRange();
    const finishPhrase = () => {
        const value = normalized(phrase);
        if (value) (unconfirmed ? unconfirmedFields : fields).push(value);
        phrase = '';
        unconfirmed = false;
    };
    const transparent = color => color === 'transparent'
        || /(?:^rgba\([^)]*,|\/)\s*0(?:\.0+)?%?\)$/.test(color);
    const hasEffect = (value, neutral = 'none') => !!value && value !== neutral;
    const hasGeneratedContent = (element, pseudo) => {
        const content = getComputedStyle(element, pseudo).content;
        return !!content && !['none', 'normal', '""', "''"].includes(content);
    };
    const clipsOverflow = /^(?:auto|scroll|hidden|clip)$/;
    const clipped = (rect, clips) => clips.some(({x, y, left, top, right, bottom}) =>
        (x && (rect.left < left - 0.5 || rect.right > right + 0.5))
        || (y && (rect.top < top - 0.5 || rect.bottom > bottom + 0.5)));
    // A layout box alone can sit outside the viewport or behind another
    // surface. Sample its interior, treating uncertain paint as unconfirmed.
    const ignoredPaint = Array.from(all).filter(e => e.getClientRects().length
        && getComputedStyle(e).pointerEvents === 'none' && e.checkVisibility({opacityProperty:true, visibilityProperty:true}))
        .map(e => ({node:e, box:e.getBoundingClientRect()}));
    const exposed = (rect, parent) => {
        if (rect.left < 0 || rect.top < 0 || rect.right > innerWidth || rect.bottom > innerHeight) return false;
        if (ignoredPaint.some(({node,box}) => !node.contains(parent)
            && rect.left < box.right && rect.top < box.bottom && rect.right > box.left && rect.bottom > box.top))
            return false;
        return [0.1, 0.5, 0.9].every(part =>
            document.elementFromPoint(rect.left + part * rect.width, rect.top + rect.height / 2) === parent);
    };
    const readText = (node, inherited, depth = 0) => {
        if (++count > 4096 || depth > 96) return false;
        if (node.nodeType === Node.TEXT_NODE) {
            const value = node.data;
            let unsupported = false;
            if (value.trim()) {
                range.selectNodeContents(node);
                const boxes = Array.from(range.getClientRects()).filter(rect => rect.width > 0 && rect.height > 0);
                if (!boxes.length) return true;
                unsupported = inherited.unsupported || inherited.unconfirmedColor
                    || boxes.some(rect => clipped(rect, inherited.clips) || !exposed(rect, node.parentElement));
            }
            characters += value.length;
            if (characters > 8192) return false;
            const lines = inherited.keepLines ? value.split(/\r\n|\n|\r/) : [value];
            lines.forEach((line, index) => {
                if (index) finishPhrase();
                unconfirmed ||= unsupported && !!line.trim();
                phrase += line;
            });
            return true;
        }
        if (!(node instanceof Element)) return true;
        if (node.matches('script,style,template,noscript,title,desc,defs'))
            return true;
        const style = getComputedStyle(node);
        if (style.display === 'none' || style.visibility !== 'visible' || Number(style.opacity) === 0
            || style.contentVisibility === 'hidden') return true;
        if (node.matches('br,hr,button,input,select,canvas')) {
            finishPhrase();
            return true;
        }
        // Formatting a word does not create another field. Block boundaries,
        // controls and explicit line breaks cannot create text by adjacency.
        const separate = node.matches('svg,math') || (style.display !== 'inline' && style.display !== 'contents');
        if (separate) finishPhrase();
        const before = hasGeneratedContent(node, '::before')
            || (style.display === 'list-item' && hasGeneratedContent(node, '::marker'));
        const after = hasGeneratedContent(node, '::after');
        const unsupportedPaint = hasEffect(style.clip, 'auto') || [
            style.clipPath, style.webkitClipPath, style.maskImage, style.webkitMaskImage,
            style.filter, style.webkitFilter, style.textTransform,
        ].some(value => hasEffect(value));
        // Accessibility and interaction flags alone cannot make painted
        // words disappear. Never join a phrase around an ignored qualifier.
        const unsupported = inherited.unsupported || before || after || unsupportedPaint
            || node.matches('[hidden],[inert],[aria-hidden="true"]');
        const x = separate && clipsOverflow.test(style.overflowX);
        const y = separate && clipsOverflow.test(style.overflowY);
        let clips = inherited.clips;
        if (x || y) {
            const bounds = node.getBoundingClientRect();
            const left = bounds.left + node.clientLeft, top = bounds.top + node.clientTop;
            clips = [...clips, {x, y, left, top, right: left + node.clientWidth, bottom: top + node.clientHeight}];
        }
        const ink = style.webkitTextFillColor || style.color;
        const background = transparent(style.backgroundColor) ? inherited.background : style.backgroundColor;
        const textStyle = {
            background,
            unsupported, clips, keepLines: /^(?:pre|break-spaces)/.test(style.whiteSpace),
            unconfirmedColor: transparent(ink) || ink === background,
        };
        // Generated inline content affects its neighbors, even without DOM text.
        unconfirmed ||= before;
        for (const child of node.childNodes) {
            if (!readText(child, textStyle, depth + 1)) return false;
        }
        unconfirmed ||= after;
        if (separate) finishPhrase();
        return true;
    };
    const rootColor = getComputedStyle(document.documentElement).backgroundColor;
    const background = transparent(rootColor) ? 'rgb(255, 255, 255)' : rootColor;
    if (!readText(document.body, {clips: [], unsupported: false, background})) return fail('surface_too_large');
    finishPhrase();
    if ([...fields, ...unconfirmedFields].join(' ').length > 4096) return fail('surface_too_large');
    if (textOnly) return {fields, unconfirmedFields};
    const ids = new Map();
    for (const e of all) {
        if (e.id) ids.set(e.id, ids.has(e.id) ? null : e);
    }
    let invalidReference = false;
    const referencedName = element => {
        if (!element.hasAttribute('aria-labelledby')) return null;
        const names = normalized(element.getAttribute('aria-labelledby')).split(' ');
        const targets = names.map(id => ids.get(id));
        if (names.length > 8 || new Set(names).size !== names.length || targets.some(node =>
            !node || node === element || !visible(node) || node.hasAttribute('aria-labelledby'))) {
            invalidReference = true;
            return '';
        }
        const terms = targets.map(node => labelText(node, true));
        if (terms.some(text => !text)) invalidReference = true;
        return normalized(terms.join(' '));
    };
    const context = element => {
        const path = [];
        for (let group = element.parentElement; group && group !== document.body; group = group.parentElement) {
            if (!group.matches('fieldset,section,[role="group"],[role="region"]')) continue;
            const legend = group.matches('fieldset') && group.querySelector(':scope > legend');
            const name = referencedName(group) ??
                normalized(group.getAttribute('aria-label') || (legend && visible(legend) && legend.innerText));
            if (name) path.unshift(name);
        }
        return path;
    };
    const labelText = (label, insideControl = false) => {
        const words = [];
        const walk = document.createTreeWalker(label, NodeFilter.SHOW_TEXT);
        while (walk.nextNode()) {
            const parent = walk.currentNode.parentElement;
            if (visible(parent) && !parent.closest('input,select,script,style')
                    && (insideControl || !parent.closest('button')))
                words.push(walk.currentNode.textContent);
        }
        return normalized(words.join(' '));
    };
    const controlName = e => referencedName(e) ?? normalized(e.getAttribute('aria-label') || (
        e.matches('input,select') ? Array.from(e.labels).map(labelText).join(' ') : e.innerText));
    const disabled = e => e.matches(':disabled') || !!e.closest('[aria-disabled="true"]');
    const controlState = e => {
        if (!e.matches('input')) return e.getAttribute('aria-pressed');
        // Native checkboxes can paint a partial selection with either
        // underlying checked bit. Keep the observed state distinct.
        if (e.type === 'checkbox' && e.indeterminate) return 'mixed';
        return e.checked;
    };
    const rows = nodes.map(e => {
        if (e.matches('option')) {
            const select = e.closest('select');
            if (!select || !visible(select) || e.closest('[hidden],[inert],[aria-hidden="true"]')
                    || getComputedStyle(e).display === 'none' || getComputedStyle(e).visibility === 'hidden') return null;
            const group = e.closest('optgroup');
            const path = [...context(select), controlName(select)];
            if (group) path.push(normalized(group.label));
            return [role(e), referencedName(e) ?? normalized(e.label), disabled(select) || disabled(e),
                    e.selected, path, nodes.indexOf(select)];
        }
        if (!visible(e)) return null;
        return [role(e), controlName(e), disabled(e), controlState(e), context(e)];
    });
    return invalidReference ? fail('unresolved_control_label') : {fields, unconfirmedFields, rows};
}""")
