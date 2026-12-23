/* workbench.js — her work as it goes, as a session: what she says and does in order, the program running beside it, its
 * code, and what holds of it.
 *
 * What happens is streamed (/api/work/{id}/stream) and drawn as it comes: a few letters at a time while she writes, a
 * card for each thing she does, with what changed in it. What is said here reaches the work at its next step. */
(function () {
  const ICON = {
    step: '<circle cx="8" cy="8" r="5.5"/>', done: '<path d="m4 8.500 2.800 2.800L12.500 5"/>', code: '<path d="M6 5 3 8l3 3M10 5l3 3-3 3"/>', tried: '<path d="M6 2.500h4M7 2.500v4L3.500 13h9L9 6.500v-4"/>',
    trouble: '<path d="M8 3 2.500 13h11zM8 7v3M8 11.600v.1"/>', made: '<path d="M3 5.500 8 3l5 2.500v5L8 13l-5-2.500zM3 5.500 8 8l5-2.500M8 8v5"/>', said: '<circle cx="8" cy="5.500" r="2.400"/><path d="M3.500 13c.6-2.600 2.300-4 4.500-4s3.900 1.400 4.500 4"/>',
    design: '<path d="M3 13V3h10v10zM3 6.500h10M6.500 6.500V13"/>', layer: '<path d="m8 3 5.500 3L8 9 2.500 6zM2.500 9.500 8 12.500l5.500-3"/>', asks: '<path d="M6 6.200a2 2 0 1 1 2.700 1.900c-.5.200-.7.500-.7 1.100M8 11.500v.1"/><circle cx="8" cy="8" r="6"/>', painted: '<path d="M2.500 3.500h11v9h-11zM2.500 10.500l3-3 3 3 2-2 3 3M10.500 6h.1"/>',
    ok: '<path d="m3.500 8.500 3 3 6-7"/>', no: '<path d="m4.500 4.500 7 7M11.500 4.500l-7 7"/>', open: '<path d="M7 4H3.500v8.500H12V9M9.500 3H13v3.500M13 3 8 8"/>', chevron: '<path d="m6 4 4 4-4 4"/>', down: '<path d="M8 3.500v9M4.500 9 8 12.500 11.500 9"/>',
    hold: '<path d="M6 4v8M10 4v8"/>', go: '<path d="M5.500 4v8l7-4z"/>', stop: '<rect x="4.500" y="4.500" width="7" height="7" rx="1"/>', send: '<path d="M8 13V3M4 7l4-4 4 4"/>', wide: '<path d="M9.500 3H13v3.500M13 3 9 7M6.500 13H3V9.500M3 13l4-4"/>', again: '<path d="M13 8a5 5 0 1 1-1.600-3.700M11.800 2.500v2.300H9.500"/>', other: '<circle cx="8" cy="8" r="1.500"/>', eye: '<path d="M1.800 8S4 3.800 8 3.800 14.200 8 14.200 8 12 12.200 8 12.200 1.800 8 1.800 8z"/><circle cx="8" cy="8" r="2"/>', edit: '<path d="m3 13 .500-2.500L10.500 3.500l2 2-7 7zM9 5l2 2"/>', search: '<circle cx="7" cy="7" r="4"/><path d="m10 10 3.500 3.500"/>',
  };
  ICON.investigated = ICON.search;
  const icon = (k) => `<svg class="wb-icon" viewBox="0 0 16 16" aria-hidden="true">${ICON[k] || ICON.other}</svg>`;
  const esc = (t) => String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const clock = (at) => new Date(at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const lasted = (s) => (s < 60 ? `${Math.max(0, Math.round(s))}s` : s < 3600 ? `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, '0')}s` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`);
  const count = (n) => (n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n || 0));
  const WORDS = { javascript: 'const let var function return if else for while of in new class extends async await true false null undefined this switch case break continue throw try catch finally typeof delete default import export yield', python: 'def class return if elif else for while in not and or is None True False import from as with try except finally raise lambda yield pass break continue global nonlocal assert async await', swift: 'let var func struct class enum return if else guard for while in import init self nil true false switch case break continue throws try catch extension protocol', rust: 'fn let mut struct enum impl trait return if else match for while loop in use mod pub self Self true false where as ref move', sql: 'select from where group by order insert into values create table update delete join left right on as and or not null limit having' };
  WORDS['c'] = WORDS['c++'] = WORDS.javascript + ' int char double float void struct unsigned long short static include define using namespace auto bool template';
  const KEYS = {};
  const keysOf = (l) => (KEYS[l] = KEYS[l] || new Set((WORDS[l] || WORDS.javascript).split(' ')));

  function lit(code, language) {
    const keys = keysOf(language), hash = /^(python|bash|ruby|perl)$/.test(language);
    const rx = new RegExp((hash ? '(#[^\\n]*)' : '(\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/|<!--[\\s\\S]*?-->)') + '|("(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\'|`(?:\\\\.|[^`\\\\])*`)|\\b(\\d+(?:\\.\\d+)?)\\b|([A-Za-z_$][\\w$]*)(?=(\\s*\\()?)', 'g');
    let out = '', last = 0, m;
    while ((m = rx.exec(code))) {
      out += esc(code.slice(last, m.index));
      if (m[1]) out += `<span class="wb-c">${esc(m[1])}</span>`;
      else if (m[2]) out += `<span class="wb-s">${esc(m[2])}</span>`;
      else if (m[3]) out += `<span class="wb-n">${esc(m[3])}</span>`;
      else if (m[4]) out += keys.has(m[4]) ? `<span class="wb-k">${m[4]}</span>` : m[5] !== undefined ? `<span class="wb-f">${esc(m[4])}</span>` : esc(m[4]);
      last = m.index + (m[4] ? m[4].length : m[0].length);
      rx.lastIndex = last;
    }
    return out + esc(code.slice(last));
  }
  // Her words, with the marks people write with: code, weight, and lists.
  function prose(text) {
    const inline = (t) => esc(t).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    const out = []; let list = null;
    for (const line of String(text || '').split('\n')) {
      const m = /^\s*(?:[-*]|\d+\.)\s+(.*)/.exec(line);
      if (m) { if (!list) out.push(list = []); list.push(`<li>${inline(m[1])}</li>`); continue; }
      list = null; if (line.trim()) out.push(`<p>${inline(line)}</p>`);
    }
    return out.map((x) => (Array.isArray(x) ? `<ul>${x.join('')}</ul>` : x)).join('');
  }
  // What changed between two pieces of text, line by line, with a few lines of what stands about it.
  function diff(a, b) {
    const x = a.split('\n'), y = b.split('\n'); let s = 0, e = 0;
    while (s < x.length && s < y.length && x[s] === y[s]) s++;
    while (e < x.length - s && e < y.length - s && x[x.length - 1 - e] === y[y.length - 1 - e]) e++;
    const p = x.slice(s, x.length - e), q = y.slice(s, y.length - e);
    let mid = [];
    if (p.length * q.length < 160000) {
      const t = Array.from({ length: p.length + 1 }, () => new Uint16Array(q.length + 1));
      for (let i = p.length - 1; i >= 0; i--) for (let j = q.length - 1; j >= 0; j--) t[i][j] = p[i] === q[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
      let i = 0, j = 0;
      while (i < p.length && j < q.length) { if (p[i] === q[j]) { mid.push([' ', p[i]]); i++; j++; } else if (t[i + 1][j] >= t[i][j + 1]) mid.push(['-', p[i++]]); else mid.push(['+', q[j++]]); }
      while (i < p.length) mid.push(['-', p[i++]]); while (j < q.length) mid.push(['+', q[j++]]);
    } else mid = [...p.map((l) => ['-', l]), ...q.map((l) => ['+', l])];
    const rows = [...x.slice(Math.max(0, s - 3), s).map((l) => [' ', l]), ...mid, ...y.slice(y.length - e, y.length - e + 3).map((l) => [' ', l])];
    const out = []; let same = [];
    for (const r of rows) { if (r[0] === ' ') { same.push(r); continue; } if (same.length > 7) out.push(...same.slice(0, 3), ['…', `${same.length - 6} lines as they were`], ...same.slice(-3)); else out.push(...same); same = []; out.push(r); }
    out.push(...same.slice(0, 3));
    return { rows: out, added: mid.filter((r) => r[0] === '+').length, gone: mid.filter((r) => r[0] === '-').length };
  }
  const drawnDiff = (d, language) => `<pre class="wb-diff">${d.rows.slice(0, 400).map(([k, l]) => `<div class="${k === '+' ? 'in' : k === '-' ? 'out' : k === '…' ? 'gap' : ''}"><i>${k === '…' ? '' : k}</i><span>${k === '…' ? esc(l) : lit(l, language)}</span></div>`).join('')}</pre>`;
  const codeIn = (text) => { const at = text.indexOf('```'); if (at < 0) return /^\s*[{(]/.test(text) ? { code: text, said: '' } : { code: '', said: text }; const rest = text.slice(at + 3).replace(/^[\w+-]*\n/, ''); const end = rest.indexOf('```'); return { said: text.slice(0, at).trim(), code: end < 0 ? rest : rest.slice(0, end), after: end < 0 ? '' : rest.slice(end + 3).trim() }; };
  /* Her own time is in the list beside her works: what she does with nobody asking, and what came of it. */
  const OWN = 'her-own-time';
  const SORTS = { carry_on: 'Going on with what was asked', find_out: 'Finding things out', look_up: 'Looking into what she set herself', goal: 'Working on what she set herself', tell: 'Telling what she found', make: 'Making something' };
  const signed = (v) => (v == null ? '' : `<span class="${v < 0 ? 'minus' : 'plus'}">${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(2)}</span>`);
  const site = (url) => { try { return new URL(url).hostname.replace(/^www\./, ''); } catch (e) { return ''; } };
  function sourceStepLabel(title) {
    const prefix = 'Reading ';
    if (typeof title !== 'string' || !title.startsWith(prefix)) return title;
    try {
      const address = new URL(title.slice(prefix.length));
      const host = address.hostname.replace(/^www\./, '');
      if (!['https:', 'http:'].includes(address.protocol) || !host) return title;
      return prefix + host + (address.pathname === '/' ? '' : address.pathname);
    } catch (_) {
      return title;
    }
  }
  const asked = (q) => `<li class="${{ answered: 'ok', partly: 'ok part' }[q.stands] || (q.stands === 'let go' ? 'no' : 'open')}">${icon({ answered: 'ok', partly: 'ok', 'let go': 'no' }[q.stands] || 'asks')}<span>${esc(q.question)}${q.answer ? `<div class="wb-answer">${esc(q.answer)}${/^https?:/.test(q.where || '') ? ` <a href="${esc(q.where)}" target="_blank" rel="noopener noreferrer">${esc(site(q.where))}</a>` : ''}</div>` : q.stands === 'let go' ? '<div class="wb-why">She did not establish an answer.</div>' : ''}</span></li>`;
  // What she does is said as she would begin a sentence of it.
  const up = (t) => { t = String(t || ''); return t ? t[0].toUpperCase() + t.slice(1) : t; };
  function ownPriorities(priorities) {
    const label = (name) => esc(up(name.replace(/_/g, ' ')));
    const values = (priorities.values || []).map(({ name, level }) => `<li>${label(name)} <span class="wb-why">${esc(level)}</span></li>`);
    const preferences = Object.entries(priorities.preferences || {}).sort((a, b) => b[1] - a[1]).map(([name]) => label(name));
    const budgets = Object.entries(priorities.drive_budgets || {}).map(([name, level]) => `<li>${label(name)} <span class="wb-why">${Math.round(level * 100)}% remaining</span></li>`);
    if (!values.length && !preferences.length && !budgets.length) return '';
    const list = (title, items) => items.length ? `<h4>${title}</h4><ul class="wb-plain">${items.join('')}</ul>` : '';
    return `<details class="wb-card" data-of="own-priorities"><summary>${icon('layer')}<span class="wb-card-name">Values and motivations</span><span class="wb-chev">${icon('chevron')}</span></summary><div class="wb-card-in">
      ${list('Values', values)}${preferences.length ? `<h4>Preferences</h4><p>${preferences.join(', ')}</p>` : ''}${list('Drive budgets', budgets)}</div></details>`;
  }
  function ownTime(h) {
    const b = h.before || {}, now = h.doing && h.doing.what ? `<div class="wb-own-now"><span class="wb-spin"></span><div><strong>${esc(up(h.doing.what))}</strong></div></div>`
      : `<div class="wb-own-now">${icon('hold')}<div><strong>At rest</strong>${b.what ? `<div class="wb-why">Last: ${esc(up(b.what))}${b.came ? `. ${esc(b.came)}` : ''}</div>` : ''}</div></div>`;
    const part = (title, inner) => (inner ? `<h3>${title}</h3>${inner}` : '');
    const finding = (h.finding_out || []).filter((f) => (f.questions || []).length).map((f) => `<details class="wb-card" data-of="${esc(f.of)}"><summary>${icon('search')}<span class="wb-card-name">${esc(f.about)}</span><span class="wb-about">${f.questions.filter((q) => q.stands === 'answered').length} of ${f.questions.length} answered</span><span class="wb-chev">${icon('chevron')}</span><span class="wb-meter"><i style="width:${Math.round(100 * (f.met || 0))}%"></i></span></summary><div class="wb-card-in"><ul class="wb-checks">${f.questions.map(asked).join('')}</ul></div></details>`).join('');
    const did = (h.choices || []).slice(0, 12).map((c) => `<details class="wb-card" data-of="${esc(c.at)}"><summary>${icon(c.reward == null ? 'hold' : c.reward < 0 ? 'no' : 'ok')}<span class="wb-card-name">${esc(up(c.what))}</span><span class="wb-about">${clock(c.at)} ${signed(c.reward)}</span><span class="wb-chev">${icon('chevron')}</span></summary><div class="wb-card-in">${c.came ? `<p>${esc(c.came)}</p>` : ''}<p class="wb-why whole">${esc(c.why)}</p></div></details>`).join('');
    const kinds = Object.entries((h.learned || {}).kinds || {}).filter(([, k]) => k.done).sort((x, y) => y[1].expected - x[1].expected).map(([k, v]) => `<tr><td>${esc(SORTS[k] || k.replace(/_/g, ' '))}</td><td>${v.done} done</td><td>${signed(v.expected)}</td></tr>`).join('');
    const l = h.learned || {}, better = l.before != null && l.lately != null ? `<p class="wb-why">What came of it lately ${signed(l.lately)}, and before ${signed(l.before)}.</p>` : '';
    const thought = (h.thoughts || []).slice(0, 6).map((t) => {
      const account = t.account ? `<details class="wb-why"><summary>What happened</summary><p>${esc(t.account)}</p></details>` : '';
      return `<div class="wb-her-view"><div class="wb-her-head">${icon('eye')}<span class="wb-card-name">${esc(up(t.of))}</span><span class="wb-about">${clock(t.at)}${t.worth == null ? '' : ' ' + signed(t.worth)}</span></div><div class="wb-says">${prose(t.thinks)}</div>${account}</div>`;
    }).join('');
    return now + part('Finding out', finding) + ownPriorities(h.priorities || {}) + part('Reflections', thought) + part('What she did', did) + part('What she expects of each', kinds ? `<table class="wb-learned">${kinds}</table>${better}` : '');
  }
  const STATE = { going: 'Working', held: 'Held', done: 'Done', stopped: 'Stopped' };
  const PROGRESS = { met: 'Verified', partly: 'Partially complete', unmet: 'Incomplete', unverified: 'Unverified', deferred: 'Deferred', asked: 'Waiting for your answer' };
  const stateOf = (w) => (w.state === 'done' && PROGRESS[w.progress]) || STATE[w.state] || w.state;
  // A work is named by what it makes once that has a name, and by what was asked until then.
  const nameOf = (w) => (w && (w.name || w.title)) || '';
  const thumbOf = (w) => `<span class="wb-thumb">${w.id === OWN ? icon('search') : w.icon ? `<img alt="" src="/api/work/${esc(w.id)}/picture/icon">` : icon('made')}</span>`;
  const subOf = (w) => (w.id === OWN ? 'With nobody asking' : `${w.hers ? '<b class="wb-tag">Her own</b>' : ''}${esc(stateOf(w))} · ${clock(w.ended || w.began)}`);
  const item = (w, on) => `<button type="button" role="option" aria-selected="${!!on}" data-work="${esc(w.id)}" class="wb-item${on ? ' on' : ''}" title="${esc(w.title || '')}">${thumbOf(w)}<span class="wb-item-text"><span class="wb-item-name">${esc(nameOf(w))}</span><span class="wb-item-sub">${subOf(w)}</span></span>${w.id === OWN ? '' : `<i class="wb-dot ${esc(w.state)}"></i>`}</button>`;
  const blank = (k, title, hint) => `<div class="wb-blank">${icon(k)}<strong>${title}</strong>${hint ? `<p>${hint}</p>` : ''}</div>`;
  const el = (tag, cls, html) => { const x = document.createElement(tag); if (cls) x.className = cls; if (html != null) x.innerHTML = html; return x; };

  window.mountWorkbench = function (root, options) {
    const wide = !!(options && options.wide);
    let chosen = '', list = [], last = null, after = 0, files = new Map(), checks = [], design = null, source = null, program = null, kept = 0, stopped = false, pinned = true, group = null, timer = null, tab = wide ? 'preview' : 'session', target = '', shownN = 0, liveKey = '', raf = 0, part = '', asking = [], live = null, writing = '';
    const drafts = new Map(), retentionPending = new Set(), sending = new Set(), commandNotices = new Map();
    let catalogueRequest = 0, catalogueRead = 0;
    root.classList.toggle('wb-wide', wide);
    root.innerHTML = `
      ${wide ? '<nav class="wb-rail" aria-label="Her works"><h2>Work</h2><div class="wb-works"></div></nav>' : ''}
      <section class="wb-main">
        <header class="wb-top"><button type="button" class="wb-switch" aria-haspopup="listbox" aria-expanded="false"${wide ? ' disabled' : ''}><span class="wb-head-thumb"></span><span class="wb-head-text"><span class="wb-title"></span><span class="wb-sub"></span></span>${wide ? '' : `<span class="wb-switch-chev">${icon('chevron')}</span>`}</button><span class="wb-state"><i></i><span></span></span>
          <button data-do="hold" class="wb-quiet" title="Hold it where it is">${icon('hold')}</button><button data-do="open" class="wb-quiet" title="Open what it made">${icon('open')}</button><button data-do="again" class="wb-quiet" title="Go on with it until every check holds" hidden>${icon('again')}</button>${wide ? '' : `<button data-do="wide" class="wb-quiet" title="Open in a window of its own">${icon('wide')}</button>`}</header>
        <div class="wb-retention" hidden>
          <div class="wb-project-detail"><span class="wb-storage"></span>
            <details class="wb-purpose" hidden><summary>Project details</summary>
              <p class="wb-project-description"></p><p class="wb-project-objective"></p><p class="wb-project-purpose"></p>
            </details>
            <span class="wb-budget" hidden></span></div>
          <button type="button" data-do="keep-project" class="wb-quiet" hidden>Keep</button>
          <button type="button" data-do="delete-project" class="wb-quiet">Delete</button>
        </div>
        <div class="wb-retention-message" role="status" hidden></div>
        ${wide ? '' : '<div class="wb-menu" role="listbox" aria-label="Her works" hidden></div><div class="wb-tabs" role="tablist"></div>'}
        <div class="wb-session" data-view="session"><div class="wb-log" role="log" aria-live="off"></div></div>
        <button class="wb-latest" hidden>${icon('down')}Latest</button>
        ${wide ? '' : '<div class="wb-view" hidden></div>'}
        <footer class="wb-foot"><div class="wb-status" aria-live="polite"></div>
          <div class="wb-command-notice" role="status" hidden></div>
          <form class="wb-say"><textarea rows="1" placeholder="Say something to her about this work" aria-label="Say something to this work"></textarea><button type="button" data-do="stop" class="wb-round wb-stop" title="Stop">${icon('stop')}</button><button type="submit" class="wb-round" title="Say it">${icon('send')}</button></form></footer>
      </section>
      ${wide ? '<aside class="wb-canvas"><div class="wb-tabs" role="tablist"></div><div class="wb-view"></div></aside>' : ''}`;
    const $ = (q) => root.querySelector(q);
    const log = $('.wb-log'), scroller = $('.wb-session'), say = $('.wb-say textarea'), view = $('.wb-view'), latest = $('.wb-latest'), menu = $('.wb-menu'), switcher = $('.wb-switch');
    const HERS = { id: OWN, title: 'Her own time' };
    let latestTrial = null;
    // The head: the work's name, what was asked of it under that, and its picture.
    const space = (bytes) => `${(bytes / (1024 ** 2)).toLocaleString(undefined, { maximumFractionDigits: 2 })} MiB`;
    function named(w) {
      const at = w.id === OWN ? HERS : { ...(list.find((x) => x.id === w.id) || {}), ...w, name: (list.find((x) => x.id === w.id) || {}).name || (design && design.name) || w.name };
      const project = at.project, retention = $('.wb-retention');
      retention.hidden = !project;
      $('[data-do=open]').disabled = !!(project && (project.sandboxed || project.deletion_pending));
      if (project) {
        const temporary = project.temporary && project.expires_at;
        const expiry = temporary ? `Expires ${new Date(project.expires_at * 1000).toLocaleDateString()}` : '';
        const bytes = project.bytes == null ? '' : space(project.bytes);
        const busy = (at.retention_busy ?? at.state === 'going') || retentionPending.has(at.id);
        const keep = $('[data-do=keep-project]'), remove = $('[data-do=delete-project]');
        keep.hidden = !temporary || project.deletion_pending;
        keep.disabled = remove.disabled = busy;
        remove.textContent = project.deletion_pending ? 'Retry deletion' : 'Delete';
        $('.wb-storage').textContent = [project.sandboxed && temporary ? 'Experiment' : '', bytes, expiry].filter(Boolean).join(' · ');
        const purpose = $('.wb-purpose');
        const description = $('.wb-project-description'), objective = $('.wb-project-objective'), motive = $('.wb-project-purpose');
        const about = project.description || '';
        const asked = project.objective || '';
        const why = project.purpose || '';
        if (description.textContent !== about || objective.textContent !== asked || motive.textContent !== why) {
          purpose.open = false;
          description.textContent = about;
          objective.textContent = asked;
          motive.textContent = why;
        }
        description.hidden = !about;
        objective.hidden = !asked || about === asked;
        motive.hidden = !why || why === about || why === asked;
        purpose.hidden = !about && !asked && !why;
      }
      const t = $('.wb-title'), sub = $('.wb-sub'), name = nameOf(at), asked = at.id === OWN ? 'What she does with nobody asking' : at.name && at.title !== at.name ? at.title : '';
      if (t.textContent !== name) t.textContent = name; if (sub.textContent !== asked) { sub.textContent = asked; sub.title = asked; }
      const thumb = thumbOf(at); const box = $('.wb-head-thumb'); if (box.__h !== thumb) { box.__h = thumb; box.innerHTML = thumb; }
    }
    // What she changed in her own source, by day (interface/routes/what_she_changed.py): a page of its own, opened from here.
    const CHANGES = `<button type="button" role="option" aria-selected="false" data-open-page="/static/what_she_changed.html" class="wb-item" title="What she changed in her own source">${thumbOf({ id: 'changes' })}<span class="wb-item-text"><span class="wb-item-name">Her own source</span><span class="wb-item-sub">What she changed in it, by day</span></span></button>`;
    function drawMenu() { if (!menu) return; const html = list.map((w) => item(w, w.id === chosen)).join('') + '<div class="wb-sep" role="separator"></div>' + item(HERS, chosen === OWN) + CHANGES; if (menu.__h !== html) { menu.__h = html; menu.innerHTML = html; } }
    function menuOpen(on) {
      if (!menu) return; menu.hidden = !on; switcher.setAttribute('aria-expanded', String(on));
      if (on) { drawMenu(); (menu.querySelector('.on') || menu.querySelector('.wb-item')).focus(); }
    }
    const get = async (url) => { const r = await fetch(url, { credentials: 'same-origin' }); if (!r.ok) throw new Error(String(r.status)); return r.json(); };
    const post = (url, body) => fetch(url, { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : '{}' });
    const visible = () => root.isConnected && root.offsetParent !== null && !document.hidden;

    function drawCommandNotice() {
      const box = $('.wb-command-notice');
      const message = commandNotices.get(chosen) || '';
      box.textContent = message;
      box.hidden = !message;
      $('.wb-say [type="submit"]').disabled = sending.has(chosen);
    }
    function reportCommand(id, message = '') {
      if (message) commandNotices.set(id, message);
      else commandNotices.delete(id);
      if (id === chosen) drawCommandNotice();
    }
    async function workCommand(id, command, body) {
      const response = await post(`/api/work/${id}/${command}`, body);
      if (!response.ok) throw new Error('The work command could not be confirmed.');
      const result = await response.json();
      if (!result.what || result.what === 'no such request') throw new Error('The work command could not be confirmed.');
      return result.what;
    }
    const down = (smooth) => { scroller.scrollTo({ top: scroller.scrollHeight, behavior: smooth ? 'smooth' : 'auto' }); };

    // ── the session ────────────────────────────────────────────────
    function choose(id) {
      if (id === chosen) return;
      clearTimeout(timer); cancelAnimationFrame(raf); raf = 0; live = null; writing = ''; if (chosen) drafts.set(chosen, say.value);
      chosen = id; last = null; after = 0; files = new Map(); checks = []; latestTrial = null; design = null; program = null; kept = 0; group = null; target = ''; shownN = 0; liveKey = ''; part = ''; pinned = true; asking = [];
      log.innerHTML = ''; view.innerHTML = ''; say.value = drafts.get(id) || ''; named(id === OWN ? HERS : list.find((x) => x.id === id) || { id, title: '' }); $('.wb-status').textContent = ''; root.classList.toggle('wb-own', id === OWN);
      drawCommandNotice();
      if (!id) {
        const state = $('.wb-state');
        state.className = 'wb-state';
        state.lastElementChild.textContent = '';
        drawAgain();
      }
      if (id === OWN) { if (source) { source.close(); source = null; } own(); return; }
      stream(); drawTabs(); drawView();
    }
    async function own() {
      let h; try { h = await get('/api/her_own_time'); } catch (e) { return; }
      if (chosen !== OWN) return;
      const busy = !!(h.doing && h.doing.what), s = $('.wb-state'); s.className = 'wb-state ' + (busy ? 'going' : ''); s.lastElementChild.textContent = busy ? 'Doing something' : 'At rest'; named(HERS);
      const html = ownTime(h) || blank('hold', 'Nothing yet', 'What she chooses to do with nobody asking shows here, and what came of it.'); if (log.__own === html && log.firstChild) return;
      const open = new Set([...log.querySelectorAll('details[open]')].map((d) => d.dataset.of)), at = scroller.scrollTop;
      log.__own = html; log.innerHTML = `<div class="wb-own-time">${html}</div>`; for (const d of log.querySelectorAll('details')) if (open.has(d.dataset.of)) d.open = true; scroller.scrollTop = at;
    }
    scroller.addEventListener('scroll', () => { pinned = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 60; latest.hidden = pinned; });
    latest.addEventListener('click', () => { pinned = true; down(true); });

    function begun(title, at) {
      if (group) { group.el.classList.remove('now'); group.el.classList.add('was'); group.icon.innerHTML = icon('done'); group.time.textContent = lasted(at - group.at); }
      const box = el('div', 'wb-step now'); const head = el('button', 'wb-step-head'); head.type = 'button';
      const mark = el('span', 'wb-mark', '<span class="wb-spin"></span>'), name = el('span', 'wb-step-name'), time = el('span', 'wb-when');
      const label = sourceStepLabel(title);
      name.textContent = label;
      if (label !== title) {
        name.classList.add('wb-step-source');
        name.title = label;
      }
      const inner = el('div', 'wb-step-in'); head.append(mark, name, time); box.append(head, inner); log.appendChild(box);
      head.onclick = () => box.classList.toggle('shut');
      group = { el: box, icon: mark, time, in: inner, at, title };
    }
    const into = () => { if (!group) begun('Beginning', Date.now() / 1000); return group.in; };
    function card(kind, title, about, body, open) {
      const d = el('details', `wb-card ${kind}`); d.open = !!open;
      d.innerHTML = `<summary>${icon(kind)}<span class="wb-card-name">${title}</span><span class="wb-about">${about || ''}</span>${body ? `<span class="wb-chev">${icon('chevron')}</span>` : ''}</summary>`;
      if (body) { const b = el('div', 'wb-card-in'); d.appendChild(b); let drawn = false; const draw = () => { if (!drawn) { drawn = true; b.innerHTML = typeof body === 'function' ? body() : body; } }; if (open) draw(); d.addEventListener('toggle', () => { if (d.open) draw(); }); } else d.classList.add('bare');
      return d;
    }
    const uncheckedLabel = (value) => value?.unchecked > 0 ? ` · ${Number(value.unchecked)} unchecked` : '';
    const checkRow = (r) => {
      const unchecked = r.measured === false;
      const state = unchecked ? 'unchecked' : r.ok ? 'ok' : 'no';
      const detail = r.why && state !== 'ok' ? `<div class="wb-why">${esc(r.why)}</div>` : '';
      const trace = r.trace?.length && state === 'no' ? `<details class="wb-trace"><summary>What it ran</summary><pre class="wb-code">${esc(r.trace.join('\n'))}</pre></details>` : '';
      return `<li class="${state}">${icon(unchecked ? 'trouble' : state)}<span>${esc(r.name)}${unchecked ? ' · Unchecked' : ''}${detail}${trace}</span></li>`;
    };
    const TELLS = {
      completion(h) {
        const result = el('div', 'wb-her-view wb-outcome', '');
        const label = PROGRESS[h.progress] || PROGRESS.unverified;
        result.appendChild(el('div', 'wb-her-head', esc(label)));
        if (h.words) result.appendChild(el('div', 'wb-says', prose(h.words)));
        into().appendChild(result);
      },
      step(h) { begun(h.title, h.at); },
      says(h) { const p = el('div', 'wb-says', prose(h.words)); if (/^Kept\b/.test(h.words)) p.classList.add('good'); into().appendChild(p); },
      said(h) { const p = el('div', 'wb-said'); p.textContent = h.words; log.appendChild(p); group = null; },
      trouble(h) { into().appendChild(el('div', 'wb-trouble', icon('trouble') + `<span>${esc(h.why)}</span>`)); },
      // What she found out about what fails: the question, what was tried to answer it, and what that showed.
      investigated(h) { into().appendChild(card('investigated', esc(h.asked), 'Found out', `<p class="wb-why">Tried: ${esc(h.tried)}</p><p>${esc(h.found)}</p>`, true)); },
      made(h) { const c = el('div', 'wb-made', `<div class="wb-made-pic">${icon('made')}</div><div><strong>${esc(h.title)}</strong><div class="wb-why">${esc(h.where)}</div></div><button data-do="open">${icon('open')}Open it</button>`); log.appendChild(c); const img = new Image(); img.alt = ''; img.onload = () => c.querySelector('.wb-made-pic').replaceChildren(img); img.src = `/api/work/${chosen}/picture/icon`; },
      layer(h) { into().appendChild(card('layer', `Part ${h.part ?? h.n} of ${h.of}`, `${(h.rules || []).length} rules`, `<ul class="wb-plain">${(h.rules || []).map((r) => `<li>${esc(r)}</li>`).join('')}</ul>`)); },
      design(h) { design = h.design || {}; if (last) named(last); into().appendChild(card('design', `${esc(design.name)}`, `${(design.rules || []).length} rules`, `<p>${esc(design.about)}</p><ul class="wb-plain">${(design.rules || []).map((r) => `<li>${esc(r.says)}${r.of ? `<span class="wb-why"> “${esc(r.of)}”</span>` : ''}</li>`).join('')}</ul>`)); drawTabs(); },
      code(h) {
        const was = files.get(h.name); files.set(h.name, { ...h, was: was ? was.code : '' });
        const d = diff(was ? was.code : '', h.code || '');
        into().appendChild(card('code', `${was ? 'Changed' : 'Wrote'} <b>${esc(h.name)}</b>`, `<span class="plus">+${d.added}</span>${d.gone ? ` <span class="minus">−${d.gone}</span>` : ''}`, () => (was ? drawnDiff(d, h.language) : `<pre class="wb-code">${lit(h.code || '', h.language)}</pre>`)));
      },
      tried(h) {
        const before = new Map(checks.filter((r) => r.measured !== false).map((r) => [r.name, r.ok]));
        checks = (h.results || []).slice();
        const bad = checks.filter((r) => !r.ok || r.measured === false);
        latestTrial = { passing: h.good, total: h.of, unchecked: h.unchecked };
        drawAgain();
        const measured = checks.filter((r) => r.measured !== false);
        const gained = measured.filter((r) => r.ok && before.get(r.name) === false).length;
        const lost = measured.filter((r) => !r.ok && before.get(r.name) === true).length;
        const c = card('tried', esc(h.title), `${gained ? `<span class="plus">+${gained}</span> ` : ''}${lost ? `<span class="minus">−${lost}</span> ` : ''}<b>${h.good}</b> of ${h.of} hold${uncheckedLabel(latestTrial)}`, () => `<ul class="wb-checks">${bad.slice(0, 40).map(checkRow).join('')}${bad.length ? '' : '<li class="ok">' + icon('ok') + '<span>Everything it was tried for holds</span></li>'}</ul>`, bad.length > 0 && bad.length < 4);
        c.classList.toggle('all', h.good === h.of && h.of > 0); c.querySelector('summary').insertAdjacentHTML('beforeend', `<span class="wb-meter"><i style="width:${h.of ? (100 * h.good) / h.of : 0}%"></i></span>`); into().appendChild(c); drawTabs();
      },
      consulted(h) { const said = h.said || [], by = (k) => said.filter((x) => x.source === k).length, link = (w) => { const m = /<(https?:[^>]+)>/.exec(w || ''); return m ? `${esc(w.replace(m[0], ''))}<a href="${esc(m[1])}" target="_blank" rel="noopener noreferrer">${esc(site(m[1]))}</a>` : esc(w); };
        into().appendChild(card('search', 'What her sources say', [by('library') ? `${by('library')} from her library` : '', by('web') ? `${by('web')} from the web` : '', by('her model') ? 'her own model' : ''].filter(Boolean).join(' · '), () => (h.asked || []).map((q) => `<p><b>${esc(q)}</b></p><ul class="wb-plain">${said.filter((x) => x.question === q).map((x) => `<li><span class="wb-why">${esc(x.source)}, ${link(x.where)}</span><div>${esc(x.text)}</div></li>`).join('')}</ul>`).join('') + said.filter((x) => x.source === 'her model').map((x) => `<p><b>Her own model would advise</b></p><div class="wb-says">${prose(x.text)}</div>`).join(''))); },
      painted(h) { const c = el('figure', 'wb-painted'); c.innerHTML = `<img alt="${esc(h.shows || h.name)}" src="/api/work/${chosen}/picture/${encodeURIComponent(h.name)}"><figcaption>${esc(h.name)}${h.shows ? `<div class="wb-why">${esc(h.shows)}</div>` : ''}</figcaption>`; let strip = into().lastElementChild; if (!strip || !strip.classList.contains('wb-strip')) { strip = el('div', 'wb-strip'); into().appendChild(strip); } strip.appendChild(c); },
      asks(h) {
        asking.push(h.words);
        const c = el('div', 'wb-ask');
        c.innerHTML = `<div class="wb-ask-q">${icon('asks')}<div>${prose(h.words)}${h.goes_with ? `<div class="wb-why">Until you say, she goes on with ${esc(h.goes_with)}.</div>` : ''}</div></div><form><input aria-label="Your answer" placeholder="Answer her"><button>Answer</button></form><div class="wb-why" role="status"></div>`;
        const id = chosen, form = c.querySelector('form'), input = form.querySelector('input');
        const button = form.querySelector('button'), status = c.querySelector('[role=status]');
        form.onsubmit = async (e) => {
          e.preventDefault();
          const words = input.value.trim();
          if (!words || button.disabled) return;
          button.disabled = true;
          status.textContent = '';
          try {
            const reply = await post(`/api/work/${id}/say`, { words });
            if (!reply.ok) throw new Error('work answer was rejected');
            const result = await reply.json();
            if (result.what === 'program_type_required') {
              status.textContent = 'Choose one of the listed program types.';
              input.focus();
              return;
            }
            c.classList.add('answered');
            form.remove();
          } catch (e) {
            status.textContent = 'The answer could not be saved. Try again.';
          } finally {
            button.disabled = false;
          }
        };
        log.appendChild(c);
        group = null;
      },
      kept() { kept++; program = null; drawTabs(); if (tab === 'preview' || tab === 'code') drawView(); },
      // Her own view of what she made: what she thinks of it, what works, what she would change; and, looked at again, whether she kept it.
      her_view(h) {
        if (h.verdict) { into().appendChild(el('div', `wb-her-view ${h.verdict === 'kept' ? 'kept' : 'back'}`, `<div class="wb-her-head">${icon(h.verdict === 'kept' ? 'ok' : 'again')}<span>${h.verdict === 'kept' ? 'Looked at again, and kept' : 'Looked at again: better as it was, so it is as it was'}</span></div>${h.thinks ? `<div class="wb-says">${prose(h.thinks)}</div>` : ''}`)); return; }
        const works = (h.works || []).map((w) => `<li class="ok">${icon('ok')}<span>${esc(w)}</span></li>`).join(''), change = (h.would_change || []).map((c) => `<li class="to">${icon('edit')}<span>${esc(c.change)}${c.why ? `<div class="wb-why">${esc(c.why)}</div>` : ''}</span></li>`).join('');
        const saw = (h.saw || []).map((x) => `<li><span class="wb-why">${esc(up(x.caption))}</span><div>${esc(x.seen)}</div></li>`).join('');
        into().appendChild(el('div', 'wb-her-view', `<div class="wb-her-head">${icon('eye')}<span>What she thinks of it</span><span class="wb-about">${(h.looked_at || []).length} screens looked at</span></div><div class="wb-says">${prose(h.thinks)}</div>${works ? `<ul class="wb-checks">${works}</ul>` : ''}${change ? `<div class="wb-her-sub">What she would change</div><ul class="wb-checks">${change}</ul>` : ''}${saw ? `<details class="wb-her-saw"><summary>What she saw</summary><ul class="wb-plain">${saw}</ul></details>` : ''}`));
      },
    };
    const MARKED = { held: 'Held', 'goes on': 'Going on', 'told to stop': 'Told to stop', 'taken up again': 'Taken up again', 'left off': 'Left off' };
    function happened(h) {
      if (h.n <= after) return;
      after = h.n;
      if (TELLS[h.what]) TELLS[h.what](h);
      else if (MARKED[h.what]) { log.appendChild(el('div', 'wb-line', `<span>${MARKED[h.what]}${h.why ? `: ${esc(h.why)}` : ''} · ${clock(h.at)}</span>`)); group = null; }
      while (log.children.length > 500) log.removeChild(log.firstChild);
    }

    // ── what she is writing, a few letters at a time ───────────────
    function liveBox() {
      if (live && live.isConnected) return live;
      live = el('div', 'wb-live', '<div class="wb-says"></div><div class="wb-live-code" hidden><header><span class="wb-dots"><i></i><i></i><i></i></span><span class="wb-live-n"></span></header><pre class="wb-code"><code></code></pre></div>');
      live.lines = []; into().appendChild(live); return live;
    }
    function drawLive() {
      raf = 0; if (!target) return;
      if (shownN < target.length) shownN = Math.min(target.length, shownN + Math.max(2, Math.ceil((target.length - shownN) / 9)));
      const box = liveBox(); if (box !== box.parentNode.lastElementChild) box.parentNode.appendChild(box);
      const c = codeIn(target.slice(0, shownN)), words = box.firstElementChild, holder = box.children[1], code = holder.querySelector('code');
      if (words.__t !== c.said) { words.__t = c.said; words.innerHTML = prose(c.said) + (c.code ? '' : '<span class="wb-caret"></span>'); }
      holder.hidden = !c.code;
      if (c.code) {
        // Whole lines are drawn once; the line she is on is drawn as it grows.
        const lines = c.code.split('\n'); const language = (last && last.kind === 'tool' && 'python') || 'javascript';
        if (box.lines.length > lines.length) { code.innerHTML = ''; box.lines = []; }
        while (box.lines.length < lines.length) { const l = el('div', 'wb-l'); code.appendChild(l); box.lines.push(l); const i = box.lines.length - 2; if (i >= 0) box.lines[i].innerHTML = lit(lines[i], language) || '&#8203;'; }
        box.lines[lines.length - 1].innerHTML = lit(lines[lines.length - 1], language) + '<span class="wb-caret"></span>';
        holder.querySelector('.wb-live-n').textContent = `${lines.length} lines`;
        const pre = holder.querySelector('pre'); if (pre.scrollHeight - pre.scrollTop - pre.clientHeight < 80) pre.scrollTop = pre.scrollHeight;
      }
      if (pinned) down(false);
      if (shownN < target.length) raf = requestAnimationFrame(drawLive);
    }
    function wrote(text) {
      if (!text) { cancelAnimationFrame(raf); raf = 0; if (live) { live.remove(); live = null; } target = ''; shownN = 0; return; }
      if (!text.startsWith(target.slice(0, 40)) || text.length < shownN - 200) { shownN = 0; if (live) { live.remove(); live = null; } }
      target = text; if (!raf) raf = requestAnimationFrame(drawLive);
    }

    // ── what stands beside it: the program, its code, what holds ───
    const checkCount = () => last?.saved_checks ?? latestTrial;
    const TABS = () => {
      const score = checkCount();
      return [...(wide ? [] : [['session', 'Session']]), ['preview', 'Running'], ['code', 'Code'],
        ['checks', score?.total ? `Checks ${score.passing}/${score.total}` : 'Checks']];
    };
    function drawTabs() { const bar = $('.wb-tabs'); if (!bar) return; bar.innerHTML = TABS().map(([k, t]) => `<button role="tab" aria-selected="${k === tab}" class="${k === tab ? 'on' : ''}" data-tab="${k}">${t}</button>`).join('') + (tab === 'preview' && kept ? `<button class="wb-quiet wb-reload" data-again title="Begin it again">${icon('again')}</button>` : ''); if (tab === 'checks') drawView(); }
    async function drawView() {
      if (!chosen) return;
      if (!wide) { scroller.hidden = tab !== 'session'; view.hidden = tab === 'session'; if (tab === 'session') return; }
      const id = chosen;
      if (tab === 'preview') {
        const at = view.querySelector('iframe'); const src = `/api/work/${id}/preview?v=${kept}`;
        if (at && at.dataset.src === src) return;
        view.className = 'wb-view wb-preview'; view.innerHTML = kept || (last && last.made) ? `<iframe title="What she has made, running" sandbox="allow-scripts" data-src="${src}" src="${src}"></iframe>` : blank('go', 'Nothing to run yet', 'What she makes runs here as soon as there is something to run.');
      } else if (tab === 'code') {
        if (!program || program.of !== id) { let its; try { its = await get(`/api/work/${id}/program`); } catch (e) { its = { parts: {} }; } if (id !== chosen || tab !== 'code') return; program = { ...its, of: id }; }
        const names = Object.keys(program.parts || {});
        if (!names.length) { view.className = 'wb-view'; view.innerHTML = blank('code', 'Nothing written yet', 'Its code shows here, part by part, as she writes it.'); return; }
        if (!names.includes(part)) part = names[0];
        const text = program.parts[part] || '', language = program.language || 'javascript';
        view.className = 'wb-view wb-files'; view.innerHTML = `<nav>${names.map((n) => `<button data-part="${esc(n)}" class="${n === part ? 'on' : ''}">${esc(n.replace(/^.*:/, ''))}</button>`).join('')}</nav><pre class="wb-code wb-numbered">${text.split('\n').map((l) => `<div class="wb-l">${lit(l, language) || '&#8203;'}</div>`).join('')}</pre>`;
      } else if (tab === 'checks') {
        view.className = 'wb-view';
        const score = checkCount();
        const trialLabel = last?.saved_checks && latestTrial?.total
          ? `<h3>Latest trial · ${latestTrial.passing} of ${latestTrial.total} passing${uncheckedLabel(latestTrial)}</h3>` : '';
        const details = checks.length ? `<ul class="wb-checks">${[...checks].sort((a, b) => a.ok - b.ok).map(checkRow).join('')}</ul>` : '';
        view.innerHTML = score?.total
          ? `<div class="wb-score">${last?.saved_checks ? 'Saved program' : 'Latest trial'} · <strong>${score.passing}</strong> of ${score.total} passing${uncheckedLabel(score)}<span class="wb-meter"><i style="width:${(100 * score.passing) / score.total}%"></i></span></div>${trialLabel}${details}`
          : blank('tried', design ? 'Its tests are being written' : 'Nothing tried yet', 'What has to hold of it shows here, and whether it does.');
      }
    }

    // ── what is going on now ───────────────────────────────────────
    function drawHead() {
      const w = last; if (!w) return;
      const listed = list.find((item) => item.id === w.id);
      const label = stateOf({ ...w, progress: w.progress ?? listed?.progress }), going = w.state === 'going' || w.state === 'held';
      const s = $('.wb-state'); s.className = 'wb-state ' + w.state; s.lastElementChild.textContent = label; named(w);
      const hold = $('[data-do=hold]'); hold.innerHTML = icon(w.state === 'held' ? 'go' : 'hold'); hold.title = w.state === 'held' ? 'Let it go on' : 'Hold it where it is'; hold.hidden = !going; $('.wb-stop').hidden = !going;
      drawAgain();
      if (!going && group && group.el.classList.contains('now')) { group.el.classList.remove('now'); group.el.classList.add('was'); group.icon.innerHTML = icon(w.state === 'done' ? 'done' : 'stop'); group.time.textContent = ''; }
      drawStatus();
    }
    function drawAgain() {
      const button = $('[data-do=again]'), work = last, score = checkCount();
      if (!button) return;
      const deferred = work?.progress === 'deferred';
      const canResume = deferred ? work.can_resume : score && score.passing < score.total;
      button.hidden = !work || work.state === 'going' || work.state === 'held' || chosen === OWN || !canResume;
      button.title = deferred ? 'Resume work' : 'Go on with it until every check holds';
    }
    function drawStatus() {
      const w = last, box = $('.wb-status'); if (!w) { box.textContent = ''; return; }
      const n = w.now || {}, now = Date.now() / 1000;
      if (w.waiting_for_answer) {
        const html = '<span class="wb-doing">Waiting for your answer in Session.</span>';
        if (box.__h !== html) { box.__h = html; box.innerHTML = html; }
      } else if (w.state === 'going' || w.state === 'held') {
        const bits = []; if (w.began) bits.push(lasted(now - w.began)); if (n.tokens) bits.push(`${count(n.tokens)} tokens`); if (n.a_second) bits.push(`${n.a_second}/s`);
        const doing = w.state === 'held' ? 'Held' : n.reading ? `Reading what it has so far, ${Math.round((100 * n.reading[0]) / Math.max(1, n.reading[1]))}%` : w.stalled ? w.stalled[0].toUpperCase() + w.stalled.slice(1) : n.what || 'Working';
        const html = `${w.state === 'held' ? '' : '<span class="wb-spin"></span>'}<span class="wb-doing">${esc(doing)}</span><span class="wb-bits">${bits.join(' · ')}</span>`;
        if (box.__h !== html) { box.__h = html; box.innerHTML = html; }
        if (group && group.el.classList.contains('now')) group.time.textContent = lasted(now - group.at);
      } else {
        const ended = w.state === 'stopped' ? 'Stopped' : 'Session ended';
        const html = `<span class="wb-doing">${ended}${w.ended ? ' at ' + clock(w.ended) : ''}${w.ended && w.began ? ', after ' + lasted(w.ended - w.began) : ''}.</span>`;
        if (box.__h !== html) { box.__h = html; box.innerHTML = html; }
      }
    }
    function came(w) {
      if (w.id !== chosen) return;
      if (w.event_sequence_restarted) after = 0;
      const saved = last?.saved_checks;
      last = { ...(last || {}), ...w, happened: undefined };
      const n = w.now || {};
      for (const h of w.happened || []) { if (h.n > after && (h.what === 'code' || h.what === 'investigated' || h.what === 'tried' || h.what === 'step' || h.what === 'says')) wrote(''); happened(h); }
      if (typeof n.writing === 'string') wrote(n.writing); else if (!('writing' in n)) wrote('');
      if (saved?.passing !== last.saved_checks?.passing || saved?.total !== last.saved_checks?.total
          || saved?.unchecked !== last.saved_checks?.unchecked) drawTabs();
      drawHead(); if ((w.happened || []).length && pinned) requestAnimationFrame(() => down(false));
    }

    // ── streaming, with polling where there is none ────────────────
    function stream() {
      if (source) { source.close(); source = null; }
      if (!chosen || chosen === OWN || !visible() || stopped) return;
      writing = '';
      const id = chosen, s = new EventSource(`/api/work/${id}/stream?after=${after}`); source = s;
      s.addEventListener('seen', (e) => { if (id !== chosen) return; const w = JSON.parse(e.data); if (w.event_sequence_restarted) writing = ''; const more = w.now && w.now.more; if (w.now) { if (more) writing = writing.slice(0, more[0]) + more[1]; else if (!w.now.is_writing) writing = ''; if (w.now.is_writing) w.now.writing = writing; delete w.now.more; } came(w); });
      s.onerror = () => { s.close(); if (source === s) { source = null; clearTimeout(timer); timer = setTimeout(() => { if (id === chosen) { poll(); stream(); } }, 1500); } };
    }
    async function poll() { if (chosen === OWN) return own(); if (!chosen) return; try { came(await get(`/api/work/${chosen}?after=${after}`)); } catch (e) { /* asked again */ } }
    function railed() {
      const rail = $('.wb-works'); if (!rail) return;
      const html = list.map((w) => item(w, w.id === chosen)).join('') + '<div class="wb-sep" role="separator"></div>' + item(HERS, chosen === OWN);
      if (rail.__h !== html) { rail.__h = html; rail.innerHTML = html; }
    }
    async function works() {
      const request = ++catalogueRequest;
      try {
        const snapshot = await get('/api/work');
        if (request <= catalogueRead || stopped) return;
        catalogueRead = request;
        list = snapshot.works || [];
        const budget = snapshot.experiments;
        const storage = Number.isFinite(budget?.bytes) ? `${space(budget.bytes)} of ${space(budget.byte_limit)}` : 'storage usage unavailable';
        const free = Number.isFinite(budget?.volume_free_bytes) ? `${space(budget.volume_free_bytes)} free on disk` : 'free disk space unavailable';
        const limits = budget ? `Experiments: ${budget.slots}/${budget.slot_limit} slots, ${storage}, ${free}` : '';
        const summary = $('.wb-budget');
        summary.textContent = limits;
        summary.hidden = !limits;
      } catch (e) { return; }
      const button = document.querySelector('.tab-btn[data-tab="work"]');
      if (button) {
        const going = list.some((w) => w.state === 'going');
        const held = list.some((w) => w.state === 'held');
        button.classList.toggle('wb-going', going);
        button.title = going ? 'She is working on something' : held ? 'Work is paused' : 'Her work';
      }
      if (!visible()) { if (source) { source.close(); source = null; } return; }
      if (menu && !menu.hidden) drawMenu();
      if (chosen === OWN) own();
      if (!list.length && chosen !== OWN) {
        const missing = chosen;
        choose('');
        drafts.delete(missing);
        railed();
        named({ id: '', title: 'Work' });
        if (!log.children.length) log.innerHTML = blank('made', 'Nothing made yet', 'Ask her to make something and it shows here as she does it: what she decides, the code as she writes it, what trying it shows, and the program running. You can speak to it while it goes.');
        return;
      }
      railed(); if (last && chosen !== OWN) drawHead();
      const going = list.find((w) => w.state === 'going');
      if (!chosen || (chosen !== OWN && !list.some((w) => w.id === chosen))) choose((going || list[0]).id);
      if (!source) stream();
    }

    root.addEventListener('click', async (e) => {
      if (switcher && switcher.contains(e.target) && !wide) { menuOpen(menu.hidden); return; }
      const page = e.target.closest('[data-open-page]'); if (page) { menuOpen(false); window.open(page.dataset.openPage, 'aura-her-changes', 'width=1100,height=860'); return; }
      const w = e.target.closest('[data-work]'); if (w) { menuOpen(false); choose(w.dataset.work); works(); if (!wide) switcher.focus(); return; }
      const t = e.target.closest('[data-tab]'); if (t && root.contains(t)) { tab = t.dataset.tab; drawTabs(); drawView(); return; }
      if (e.target.closest('[data-again]')) { const f = view.querySelector('iframe'); if (f) f.src = f.dataset.src + '&again=' + Date.now(); return; }
      const y = e.target.closest('.wb-why'); if (y) { y.classList.toggle('whole'); return; }
      const p = e.target.closest('[data-part]'); if (p) { part = p.dataset.part; drawView(); return; }
      const b = e.target.closest('[data-do]'); if (!b) return; const what = b.dataset.do;
      if (!chosen || chosen === OWN) { if (what === 'wide') window.open('/api/workbench', 'aura-workbench', 'width=1360,height=880'); return; }
      if (what === 'keep-project' || what === 'delete-project') {
        const id = chosen, project = list.find((item) => item.id === id);
        const remove = what === 'delete-project';
        if (retentionPending.has(id)) return;
        if (remove) {
          const message = `Permanently delete “${nameOf(project || last)}” and its related build revisions and managed files?`;
          const confirmed = window.auraConfirm ? await window.auraConfirm(message, { confirmLabel: 'Delete' }) : window.confirm(message);
          if (!confirmed) return;
        }
        if (retentionPending.has(id)) return;
        retentionPending.add(id);
        if (chosen === id) named(last || project);
        const result = $('.wb-retention-message');
        result.hidden = false;
        try {
          const response = await post(`/api/work/${id}/retention/${remove ? 'delete' : 'keep'}`);
          const data = await response.json();
          if (!response.ok) throw new Error(data.detail || 'The project could not be updated.');
          result.textContent = data.installed_copy_left ? 'Project deleted. Aura could not verify ownership of a separate installed copy.'
            : remove ? 'Project deleted.' : 'Experiment kept.';
          if (remove) {
            catalogueRead = catalogueRequest;
            list = list.filter((item) => item.id !== id);
            if (chosen === id) choose('');
            drafts.delete(id);
            commandNotices.delete(id);
          }
          await works();
        } catch (error) {
          result.textContent = error.message;
          await works();
        } finally {
          retentionPending.delete(id);
          if (chosen === id) named(last || list.find((item) => item.id === id) || project);
        }
        return;
      }
      if (what === 'again') {
        const id = chosen;
        b.disabled = true;
        reportCommand(id);
        try {
          const result = await workCommand(id, 'again');
          if (result !== 'taken up again' && result !== 'under way') {
            const message = {
              'not begun': 'Work did not start.',
              'held': 'This work is held.',
              'waiting for the runtime': 'This work is waiting for the runtime.',
            }[result] || result;
            reportCommand(id, message);
          }
        } catch (error) {
          reportCommand(id, 'The request to resume could not be confirmed.');
        } finally {
          b.disabled = false;
          if (id === chosen && !source) poll();
        }
        return;
      }
      if (what === 'wide') return void window.open('/api/workbench', 'aura-workbench', 'width=1360,height=880');
      await post(`/api/work/${chosen}/${what === 'hold' && last && last.state === 'held' ? 'go_on' : what}`); if (!source) poll();
    });
    if (menu) {
      menu.addEventListener('keydown', (e) => {
        const items = [...menu.querySelectorAll('.wb-item')], at = items.indexOf(document.activeElement);
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { items[(at + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length].focus(); e.preventDefault(); }
        else if (e.key === 'Home' || e.key === 'End') { items[e.key === 'Home' ? 0 : items.length - 1].focus(); e.preventDefault(); }
        else if (e.key === 'Escape' || e.key === 'Tab') { menuOpen(false); switcher.focus(); if (e.key === 'Escape') e.preventDefault(); }
      });
      switcher.addEventListener('keydown', (e) => { if (e.key === 'ArrowDown' && menu.hidden) { menuOpen(true); e.preventDefault(); } });
      document.addEventListener('pointerdown', (e) => { if (!menu.hidden && !menu.contains(e.target) && !switcher.contains(e.target)) menuOpen(false); });
    }
    const grow = () => { say.style.height = 'auto'; say.style.height = Math.min(160, say.scrollHeight) + 'px'; };
    const send = async () => {
      const id = chosen, draft = say.value, words = draft.trim();
      if (!words || !id || id === OWN || sending.has(id)) return;
      sending.add(id);
      reportCommand(id);
      try {
        const result = await workCommand(id, 'say', { words });
        if (result === 'program_type_required') {
          reportCommand(id, 'Choose one of the listed program types.');
          return;
        }
        if (id === chosen && say.value === draft) { say.value = ''; grow(); }
        if (drafts.get(id) === draft) drafts.delete(id);
        if (result === 'not begun') reportCommand(id, 'Message saved. Work did not start.');
        if (result === 'kept while held') reportCommand(id, 'Message saved. This work is held.');
        if (id === chosen) {
          pinned = true;
          if (!source) { poll(); stream(); }
        }
      } catch (error) {
        reportCommand(id, 'Could not confirm the message was saved.');
      } finally {
        sending.delete(id);
        if (id === chosen) drawCommandNotice();
      }
    };
    $('.wb-say').addEventListener('submit', (e) => { e.preventDefault(); send(); });
    say.addEventListener('input', grow);
    say.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } if (e.key === 'Escape' && last && last.state === 'going') post(`/api/work/${chosen}/stop`); });
    const every = setInterval(() => { if (!stopped) works(); }, 3000), beat = setInterval(() => { if (visible()) drawStatus(); }, 500);
    const seen = () => { if (document.hidden) { if (source) { source.close(); source = null; } } else works(); };
    document.addEventListener('visibilitychange', seen); drawTabs(); works();
    return { stop() { stopped = true; clearInterval(every); clearInterval(beat); clearTimeout(timer); if (source) source.close(); document.removeEventListener('visibilitychange', seen); }, show: works };
  };
})();
