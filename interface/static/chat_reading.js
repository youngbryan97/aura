// Render the transcript as escaped HTML with a small set of reading structures.
(function () {
    'use strict';

    function escapeHtml(text) {
        return text.replace(/&/g, '&amp;').replace(/</g, '&lt;')
            .replace(/>/g, '&gt;').replace(/\u00a0/g, '&nbsp;');
    }

    function render(t, { desktopControls = false, generatedImages = [] } = {}) {
        let h = escapeHtml(String(t ?? '').replace(/\r\n?/g, '\n'));
        const blocks = [];
        const structuralBlocks = new Set();
        const prefix = '\uE000' + Math.random().toString(36).slice(2) + ':';
        const protect = html => {
            const token = prefix + blocks.length + '\uE001';
            blocks.push([token, html]);
            return token;
        };
        const protectBlock = html => {
            const token = protect(html);
            structuralBlocks.add(token);
            return token;
        };

        h = protectMessageCodeBlocks(h, protectBlock, desktopControls);

        // Text (including a model's draft or a pasted URL) cannot create an
        // attachment. Only the saved image list for this delivery can do so.
        if (Array.isArray(generatedImages)) {
            for (const url of new Set(generatedImages)) {
                if (typeof url !== 'string' || !/^\/data\/generated_images\/gen_[A-Za-z0-9_-]{1,180}\.png$/.test(url)) continue;
                const figure = protectBlock('<figure class="msg-generated-image">'
                    + '<a href="' + url + '" target="_blank" rel="noopener noreferrer">'
                    + '<img decoding="async" src="' + url + '" alt="Generated image">'
                    + '<span>Open full image</span></a></figure>');
                const rows = h.split('\n');
                const row = rows.indexOf('![Generated image](' + url + ')');
                if (row === -1) rows.push(figure);
                else rows[row] = figure;
                h = rows.join('\n');
            }
        }

        // Keep a source's address in the link rather than in the reading flow.
        h = h.replace(/(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)|\[([^\[\]\n]+)\]\((https?:\/\/(?:[^\s()<>]|\([^\s()<>]*\))+)\)/gi,
            (markup, _delimiter, code, label, address) => {
                if (code !== undefined) return protect(`<code>${code}</code>`);
                try {
                    const url = new URL(address.replace(/&amp;/g, '&'));
                    if (!['http:', 'https:'].includes(url.protocol) || !url.hostname || url.username || url.password) return markup;
                    const href = escapeHtml(url.href).replace(/"/g, '&quot;');
                    return protect(`<a class="msg-source-link" href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`);
                } catch (_) {
                    return markup;
                }
            });

        // Maths, after code so a dollar in code stays code, and before emphasis so a * in TeX stays TeX.
        h = typesetMath(h, protect, protectBlock);
        // An answer marked \\boxed{...} outside maths reads as the answer; the reply's own text keeps the mark.
        h = h.replace(/\\boxed\{([^{}]*)\}/g, '<strong>$1</strong>');

        h = h.replace(/^ {0,3}(#{1,6})(?:[ \t]|&nbsp;)+(.+?)(?:[ \t]+#+[ \t]*)?$/gm,
            (_, marks, title) => `<h${marks.length}>${title}</h${marks.length}>`);

        h = h.replace(/^(?: {0,3}&gt;(?:[ \t][^\n]*)?(?:\n|$))+/gm, quote => {
            const quoted = quote.trimEnd().split('\n').map(line => line.replace(/^ {0,3}&gt;[ \t]?/, ''));
            const text = quoted.join('\n').split(/\n{2,}/).filter(Boolean)
                .map(paragraph => `<p>${formatMessageEmphasis(paragraph.replace(/\n/g, ' '))}</p>`)
                .join('');
            return text ? protectBlock(`<blockquote>${text}</blockquote>`) + (quote.endsWith('\n') ? '\n' : '') : quote;
        });

        // Horizontal rules
        h = h.replace(/^---$/gm, '<hr>');

        // Tables (simple pipe-delimited)
        h = h.replace(/^(?: {0,3}\|[^\n]+\|[ \t]*(?:\n|$))+/gm, (tableBlock) => {
            const rows = tableBlock.split('\n').map(row => row.trim()).filter(Boolean);
            if (rows.length < 2) return tableBlock;
            const isSep = /^\|[\s\-:|]+\|$/.test(rows[1]);
            if (!isSep) return tableBlock;
            const headerCells = rows[0].split('|').slice(1, -1);
            const thead = '<thead><tr>' + headerCells.map(c => `<th scope="col">${formatMessageEmphasis(c.trim())}</th>`).join('') + '</tr></thead>';
            const tbody = rows.slice(2).map(row => {
                const cells = row.split('|').slice(1, -1);
                return '<tr>' + cells.map(c => `<td>${formatMessageEmphasis(c.trim())}</td>`).join('') + '</tr>';
            }).join('');
            return protectBlock(`<div class="msg-table-scroll" tabindex="0" role="region" aria-label="Table data"><table>${thead}<tbody>${tbody}</tbody></table></div>`);
        });

        h = renderMessageLists(h);

        // Inline formatting (bold, italic, code, links)
        h = formatMessageEmphasis(h);
        if (desktopControls) {
            h = h.replace(/\[MAX_TOKENS_REACHED\]/g, '<button class="regenerate-btn" style="display:block;margin-top:10px" onclick="sendMessage(\'Please continue exactly where you left off.\')">Continue Generating</button>');
        }
        const lines = [];
        let afterBlock = true;
        let paragraphBreak = false;
        for (const line of h.split('\n')) {
            if (!line.trim()) {
                paragraphBreak = true;
                continue;
            }
            const block = structuralBlocks.has(line) || /^<(?:h[1-6]|ul|ol|blockquote|hr)(?:[ >])/.test(line);
            if (!block && !afterBlock) lines.push(paragraphBreak ? '<br><br>' : '<br>');
            lines.push(line);
            afterBlock = block;
            paragraphBreak = false;
        }
        h = lines.join('');
        // A block such as a table can contain previously protected links or code.
        for (const [token, html] of blocks.reverse()) h = h.replace(token, () => html);
        return h;
    }

    function formatMessageEmphasis(text) {
        return text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>');
    }

    function renderMessageLists(text) {
        const lines = text.split('\n');
        const indentWidth = whitespace => whitespace.replace(/&nbsp;/g, ' ').replace(/\t/g, '    ').length;
        const indentation = lines.map(line => indentWidth(line.match(/^(?:[ \t]|&nbsp;)*/)[0]));
        const items = lines.map(line => {
            const match = /^((?:[ \t]|&nbsp;)*)(?:[-*+•–—]|(\d{1,9})[.)])(?:[ \t]|&nbsp;)+(.+)$/.exec(line);
            return match && {
                indent: indentWidth(match[1]),
                number: match[2] === undefined ? null : Number(match[2]),
                text: match[3],
            };
        });
        const readList = (start, depth) => {
            const first = items[start];
            const kind = first.number === null ? 'ul' : 'ol';
            const list = [kind === 'ul' ? '<ul>' : `<ol start="${first.number}">`];
            let index = start;
            let expected = first.number;
            while (items[index]?.indent === first.indent && (items[index].number === null) === (kind === 'ul')) {
                const item = items[index++];
                const value = kind === 'ol' && item.number !== expected ? ` value="${item.number}"` : '';
                if (kind === 'ol') expected = item.number + 1;
                list.push(`<li${value}>${item.text}`);
                while (indentation[index] > first.indent && lines[index].trim()) {
                    if (items[index] && depth < 6) {
                        const nested = readList(index, depth + 1);
                        list.push(nested.html);
                        index = nested.end;
                    } else if (!/^\s*</.test(lines[index])) {
                        list.push(' ', lines[index++].trim());
                    } else {
                        break;
                    }
                }
                list.push('</li>');
                let next = index;
                while (next < lines.length && !lines[next].trim()) next++;
                const following = items[next];
                if (following?.indent === first.indent &&
                    (kind === 'ul' ? following.number === null : following.number !== null && following.number >= expected)) {
                    index = next;
                }
            }
            list.push(`</${kind}>`);
            return { html: list.join(''), end: index };
        };
        const rendered = [];
        for (let index = 0; index < lines.length;) {
            if (items[index] && items[index].indent <= 3) {
                const list = readList(index, 0);
                rendered.push(list.html);
                index = list.end;
            } else {
                rendered.push(lines[index++]);
            }
        }
        return rendered.join('\n');
    }

    /**
     * Typeset the TeX she writes: $$…$$ and \[…\] set apart, $…$ and \(…\) in the line. Her replies on maths
     * are full of it, and her chat showed every dollar sign (13 November 2026: "the speed of light ($c$)"). KaTeX
     * renders each span; one it cannot read stays as she wrote it, and so does all of it where KaTeX did not load.
     * A price is not maths: an opening $ is followed by a non-space, and a closing $ follows one and is not followed
     * by a digit, the rule Pandoc reads TeX by, so "$5 and $10" stays text.
     */
    function protectMessageCodeBlocks(text, protect, desktopControls) {
        const rendered = [];
        let block = null;
        const emitBlock = () => {
            const langLabel = block.lang ? `<span class="code-lang-label">${block.lang}</span>` : '';
            const code = block.lines.join('\n');
            let content = `<pre><code>${code}</code></pre>`;
            if (desktopControls) {
                const id = 'code-' + Math.random().toString(36).slice(2, 8);
                content = `<button type="button" class="code-copy-btn" onclick="copyCodeBlock('${id}')">Copy</button>`
                    + `<pre><code id="${id}">${code}</code></pre>`;
            }
            rendered.push(protect(`<div class="code-block-wrap">${langLabel}${content}</div>`));
            block = null;
        };
        for (const line of text.split('\n')) {
            if (block) {
                const closing = /^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$/.exec(line);
                if (closing && closing[1][0] === block.marker && closing[1].length >= block.length) emitBlock();
                else block.lines.push(line);
            } else {
                const opening = /^[ \t]{0,3}(`{3,}|~{3,})(.*)$/.exec(line);
                if (opening) {
                    const lang = /^\s*([\w+-]+)(?:\s|$)/.exec(opening[2]);
                    block = { marker: opening[1][0], length: opening[1].length, lang: lang?.[1], lines: [] };
                } else rendered.push(line);
            }
        }
        if (block) emitBlock();
        return rendered.join('\n');
    }

    function typesetMath(h, protect, protectBlock) {
        const katex = globalThis.katex;
        if (!katex) return h;
        const tex = body => body.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&');
        const render = (source, body, displayMode) => {
            try {
                const math = katex.renderToString(tex(body), { displayMode, throwOnError: true, trust: false, output: 'htmlAndMathml' });
                return displayMode
                    ? protectBlock(`<div class="msg-equation-scroll" role="region" aria-label="Equation" tabindex="0">${math}</div>`)
                    : protect(math);
            } catch (_) {
                return source;
            }
        };
        h = h.replace(/\$\$([\s\S]+?)\$\$/g, (m, body) => render(m, body, true));
        h = h.replace(/\\\[([\s\S]+?)\\\]/g, (m, body) => render(m, body, true));
        h = h.replace(/\\\(([\s\S]+?)\\\)/g, (m, body) => render(m, body, false));
        h = h.replace(/\$(?=\S)([^$\n]*?\S)\$(?!\d)/g, (m, body) => render(m, body, false));
        return h;
    }

    function scrollRegion(event) {
        if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
        const region = event.target;
        if (!region.matches?.('.msg-equation-scroll, .msg-table-scroll, .conversation-flow-canvas')) return;
        if (region.scrollWidth <= region.clientWidth) return;
        if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
            region.scrollLeft += event.key === 'ArrowLeft' ? -40 : 40;
            event.preventDefault();
        }
    }

    function watchImages(node, resized) {
        for (const img of node.querySelectorAll('.msg-generated-image img')) {
            const ready = () => {
                if (!img.naturalWidth) {
                    img.hidden = true;
                    img.nextElementSibling.textContent = 'Image unavailable. Retry opening the saved file.';
                }
                resized();
            };
            if (img.complete) ready();
            else {
                img.addEventListener('load', ready, { once: true });
                img.addEventListener('error', ready, { once: true });
            }
        }
    }

    globalThis.AuraChatReading = Object.freeze({ render, scrollRegion, watchImages });
})();
