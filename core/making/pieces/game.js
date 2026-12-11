//# game: a whole game of pieces on a board of squares, played in turns: where each side's pieces start, how each kind may move (a step, a slide, a leap, a hop over another), what may be put on the board, what a move takes or turns over, and how it ends. Draughts, noughts and crosses, four in a row, reversi, chess and pegs hopped off a board are each only what the program says of these; how it is laid out, pressed, answered by a rival who looks ahead, ended and drawn is this piece's
//  needs: scene, particles, ease, floor
//  The program's own functions, each a line: initial() { return game.begin(this.course()); }  update(s, e) { game.step(s, e, this); }  draw(s, g) { game.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return game.over(s); }  hud(s) { return game.hud(s); }  targets(s) { return game.targets(s); }
//  course() returns { columns, rows, sides: 1 (played alone) or 2 (against a rival), depth (how many moves the rival looks ahead; where not said, as many as still lets the player win), checkered, kinds: [{ name, picture, worth, royal (never left where it can be taken), moves: [{ how: "step|slide|leap|hop", dirs: "orthogonal|diagonal|all|forward|backward|sideways|forward diagonal|backward diagonal" or a list of them, by: [a, b] (a leap, turned every way), n (how far a step goes), to: "empty|rival|either", first (a piece's first move only), over: "rival|any" (what a hop goes over), takes (false where a hop takes nothing), again (a hop may go on) }], becomes (what it is on reaching the far row) }], start: [{ kind, side: 0|1|"both", at: [[column, row counted from that side's own back row]], rows (that many rows nearest the side filled), squares: "all|dark|light" }], adds: [{ kind, drop (it falls to the lowest free square of its column), flank (only where it closes a line of the rival's pieces, which turn to its side) }], must_take, ends: [{ when: "line|no moves|taken|left|reach|full|holds|count|repeats", term and said (for holds: a floor term, given the board as each side sees it now and as it began, game.reading), n (for reach, how many of a side's pieces, or "all"; for count, how many moves in a row, either side's, that could each be undone; for repeats, how many times the same position), kind, at (for reach: "far row", "rival's start", { rows: n } nearest the rival, or squares counted from the rival's back row), then: "wins|loses|draws|most", safe (for no moves: what it is where no royal piece can be taken) }], faces: [each side's picture], table: "#rrggbb" }
//  Side 0 is whoever plays, at the bottom, and forward is up for it; the rival is side 1. Where the side to play can do nothing and no end says what that is, its turn passes.
//  game.moves(s) -> every move the side to play may make: { from: [c, r] or null, to: [c, r], takes: [[c, r]], flips: [[c, r]] }; game.play(s, m) -> the state after it, the one given unchanged; game.result(s) -> null while it goes on, or { winner: 0|1|null, say }
const game = {
  DIRS: { orthogonal: [[0, -1], [0, 1], [-1, 0], [1, 0]], diagonal: [[-1, -1], [1, -1], [-1, 1], [1, 1]], all: [[0, -1], [0, 1], [-1, 0], [1, 0], [-1, -1], [1, -1], [-1, 1], [1, 1]],
    forward: [[0, -1]], backward: [[0, 1]], sideways: [[-1, 0], [1, 0]], "forward diagonal": [[-1, -1], [1, -1]], "backward diagonal": [[-1, 1], [1, 1]] },
  // The ways a move goes for a side: forward is up for side 0 and down for side 1.
  dirs(m, side) {
    const out = [], seen = new Set();
    for (const name of [].concat(m.dirs || "all")) for (const [dc, dr] of game.DIRS[String(name).toLowerCase()] || []) { const d = [dc, side === 1 ? -dr : dr], k = d.join(); if (!seen.has(k)) { seen.add(k); out.push(d); } }
    return out;
  },
  // A leap, turned every way it can be.
  leaps([a, b]) { const out = [], seen = new Set(); for (const [x, y] of [[a, b], [b, a]]) for (const sx of [1, -1]) for (const sy of [1, -1]) { const k = `${x * sx},${y * sy}`; if (!seen.has(k)) { seen.add(k); out.push([x * sx, y * sy]); } } return out; },
  kindOf: (s, name) => s.course.kinds.findIndex((k) => String(k.name).toLowerCase() === String(name).toLowerCase()),
  inside: (s, c, r) => c >= 0 && r >= 0 && c < s.cols && r < s.rows,
  at: (s, c, r) => (game.inside(s, c, r) ? s.cells[r][c] : null),
  far: (s, side) => (side === 0 ? 0 : s.rows - 1),
  other: (s, side) => (s.course.sides === 1 ? side : 1 - side),
  begin(o) {
    const cols = Math.max(2, Math.min(19, Math.round(o.columns || 3))), rows = Math.max(2, Math.min(19, Math.round(o.rows || cols)));
    const course = { sides: 2, kinds: [], start: [], adds: [], ends: [], ...o };
    course.sides = course.sides === 1 ? 1 : 2;
    // What a kind is worth, where the program does not say: how many moves it has, on average, alone on the board.
    course.kinds = course.kinds.map((k) => (k.worth != null ? k : { ...k, worth: game.reach(k, cols, rows) }));
    const s = { course, cols, rows, cells: Array.from({ length: rows }, () => Array(cols).fill(null)), turn: 0, chain: null, ids: 0, ended: null, score: 0, moves: 0, taken: [0, 0], t: 0, pick: null, last: null, sparks: [], think: 0, passed: "", unplaced: [] };
    for (const p of course.start || []) {
      const k = game.kindOf(s, p.kind); if (k < 0) continue;
      for (const side of p.side === "both" ? (course.sides === 1 ? [0] : [0, 1]) : [Number(p.side) || 0]) {
        const own = (r) => (side === 0 ? rows - 1 - r : r), put = (c, r) => { if (game.inside(s, c, r) && !s.cells[r][c]) s.cells[r][c] = { k, side, id: s.ids++, moved: false }; else s.unplaced.push({ kind: p.kind, side, at: [c, r], why: game.inside(s, c, r) ? "a piece is there already" : "it is off the board" }); };
        for (const [c, r] of p.at || []) put(c, own(r));
        for (let i = 0; i < (p.rows || 0); i++) for (let c = 0; c < cols; c++) { const r = own(i), dark = (c + r) % 2 === 1; if (!p.squares || p.squares === "all" || (p.squares === "dark") === dark) put(c, r); }
      }
    }
    s.board = game.letters(s.cells);
    // Each kind each side began with, so that one taken is known.
    s.had = [0, 1].map((side) => [...new Set(s.cells.flat().filter((p) => p && p.side === side).map((p) => p.k))]);
    // Where each side's pieces began: the place a side may be told to reach is where the other began.
    s.peak = game.count(s); s.first = s.cells.map((row) => row.slice());
    s.began = [0, 1].map((side) => s.cells.flatMap((row, r) => row.flatMap((p, c) => (p && p.side === side ? [[c, r]] : []))));
    // An end that already holds as it begins ends it as it begins, as any other: the course says so, and it is not hidden
    // until the first move. LIVE 10 December 2026 a game of Halma put the rival's pieces on the player's far row, and the
    // rival won as the player made the first move.
    const r = game.held(s); if (r) s.ended = game.outcome(s, r);
    return s;
  },
  reach(kind, cols, rows) {
    if (!(kind.moves || []).length) return 1;
    const s = { course: { kinds: [kind] }, cols, rows, cells: Array.from({ length: rows }, () => Array(cols).fill(null)) };
    let n = 0;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { s.cells[r][c] = { k: 0, side: 0, moved: false }; n += game.movesFrom(s, c, r).length; s.cells[r][c] = null; }
    return Math.max(1, Math.round((10 * n) / (cols * rows)) / 10);
  },
  move(s, p, from, to, takes, m) {
    const kind = s.course.kinds[p.k], becomes = kind.becomes && to[1] === game.far(s, p.side) ? kind.becomes : "";
    return { from, to, takes, flips: [], kind: p.k, side: p.side, add: false, again: !!(m.again && m.how === "hop" && takes.length && !becomes), becomes };
  },
  // Every move a piece may make from where it stands, before any is ruled out for leaving a royal piece where it can be taken.
  movesFrom(s, c, r) {
    const p = s.cells[r][c], kind = s.course.kinds[p.k], out = [];
    const may = (q, to) => (!q ? to !== "rival" : q.side !== p.side && to !== "empty");
    for (const m of kind.moves || []) {
      if (m.first && p.moved) continue;
      const to = m.to || (m.how === "hop" ? "empty" : "either");
      if (m.how === "leap") {
        for (const [dc, dr] of game.leaps(m.by || [1, 2])) { const C = c + dc, R = r + dr; if (!game.inside(s, C, R)) continue; const q = s.cells[R][C]; if (may(q, to)) out.push(game.move(s, p, [c, r], [C, R], q ? [[C, R]] : [], m)); }
        continue;
      }
      for (const [dc, dr] of game.dirs(m, p.side)) {
        if (m.how === "hop") {
          const q = game.at(s, c + dc, r + dr), C = c + 2 * dc, R = r + 2 * dr;
          if (!q || (m.over !== "any" && q.side === p.side) || !game.inside(s, C, R) || s.cells[R][C]) continue;
          out.push(game.move(s, p, [c, r], [C, R], m.takes === false ? [] : [[c + dc, r + dr]], m));
          continue;
        }
        const most = m.how === "slide" ? Math.max(s.cols, s.rows) : Math.max(1, m.n || 1);
        for (let i = 1; i <= most; i++) {
          const C = c + dc * i, R = r + dr * i; if (!game.inside(s, C, R)) break;
          const q = s.cells[R][C];
          if ((m.how === "slide" || i === most) && may(q, to)) out.push(game.move(s, p, [c, r], [C, R], q ? [[C, R]] : [], m));
          if (q) break;
        }
      }
    }
    return out;
  },
  // The rival's pieces a piece put at (c, r) would close in a line with one of the side's own, each way.
  flanked(s, c, r, side) {
    const out = [];
    for (const [dc, dr] of game.DIRS.all) { const line = []; let C = c + dc, R = r + dr; while (game.inside(s, C, R) && s.cells[R][C] && s.cells[R][C].side !== side) { line.push([C, R]); C += dc; R += dr; } if (line.length && game.inside(s, C, R) && s.cells[R][C] && s.cells[R][C].side === side) out.push(...line); }
    return out;
  },
  addsOf(s, side) {
    const out = [];
    for (const a of s.course.adds || []) {
      const k = game.kindOf(s, a.kind); if (k < 0) continue;
      for (let c = 0; c < s.cols; c++) for (let r = s.rows - 1; r >= 0; r--) {
        if (s.cells[r][c]) continue;
        const flips = a.flank ? game.flanked(s, c, r, side) : [];
        if (!a.flank || flips.length) out.push({ from: null, to: [c, r], takes: [], flips, kind: k, side, add: true, again: false, becomes: "" });
        if (a.drop) break;
      }
    }
    return out;
  },
  // Every move of a side's, as though it were its turn, before any is ruled out.
  every(s, side) {
    const out = [];
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) { const p = s.cells[r][c]; if (p && p.side === side) out.push(...game.movesFrom(s, c, r)); }
    return out.concat(game.addsOf(s, side));
  },
  royals: (s) => s.course.kinds.some((k) => k.royal),
  // Whether a royal piece of the side's can be taken by the other side's next move.
  exposed(s, side) {
    const at = new Set(); for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) { const p = s.cells[r][c]; if (p && p.side === side && s.course.kinds[p.k].royal) at.add(`${c},${r}`); }
    if (!at.size || s.course.sides === 1) return false;
    return game.every(s, 1 - side).some((m) => m.takes.some(([c, r]) => at.has(`${c},${r}`)));
  },
  moves(s) {
    if (s.ended) return [];
    const side = s.turn;
    const seen = new Set();
    let out = (s.chain ? game.movesFrom(s, s.chain[0], s.chain[1]).filter((m) => m.again) : game.every(s, side))
      .filter((m) => { const k = `${m.from}|${m.to}|${m.takes.join(";")}|${m.becomes}|${m.again}`; if (seen.has(k)) return false; seen.add(k); return true; });
    if (s.course.must_take && out.some((m) => m.takes.length)) out = out.filter((m) => m.takes.length);
    if (game.royals(s)) out = out.filter((m) => !game.exposed(game.play(s, m), side));
    return out;
  },
  play(s, m) {
    const before = game.count(s), t = { ...s, cells: s.cells.map((row) => row.slice()), taken: s.taken.slice(), chain: null, last: { from: m.from, to: m.to, born: 0 }, passed: "",
      peak: [0, 1].map((i) => Math.max((s.peak || [0, 0])[i], before[i])) };
    const p = m.add ? { k: m.kind, side: m.side, id: t.ids++, moved: true } : { ...t.cells[m.from[1]][m.from[0]], moved: true };
    if (!m.add) t.cells[m.from[1]][m.from[0]] = null;
    for (const [c, r] of m.takes) { const q = t.cells[r][c]; if (q) t.taken[q.side] += 1; t.cells[r][c] = null; }
    if (m.becomes) { const k = game.kindOf(t, m.becomes); if (k >= 0) p.k = k; }
    t.cells[m.to[1]][m.to[0]] = p;
    for (const [c, r] of m.flips || []) t.cells[r][c] = { ...t.cells[r][c], side: m.side };
    t.moves = (s.moves || 0) + (m.side === 0 ? 1 : 0); t.board = game.letters(t.cells);
    // How many moves in a row could each be undone, and where the pieces stood after each: a move that takes, puts a piece
    // down, changes a piece's kind or moves one of a kind that only goes forward cannot be, and nothing before it can stand
    // again. What "count" and "repeats" ends read.
    const once = m.takes.length || m.add || m.becomes || (m.flips || []).length || game.onlyForward(s.course.kinds[p.k]);
    t.quiet = once ? 0 : (s.quiet || 0) + 1;
    t.back = once ? null : { at: game.where(s), prev: s.back || null };
    // A hop that may go on keeps the turn while the piece has another to make.
    if (m.again && game.movesFrom(t, m.to[0], m.to[1]).some((x) => x.again)) { t.chain = m.to; return t; }
    t.turn = game.other(t, s.turn);
    return t;
  },
  // Where the pieces stand, which have not moved yet and whose turn it is, as one string: the same string is the same position.
  where(s) {
    const still = [];
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) if (s.cells[r][c] && !s.cells[r][c].moved) still.push(`${c},${r}`);
    return `${s.turn}:${s.board || game.letters(s.cells)}:${still.join(";")}`;
  },
  // How many times the pieces have stood as they stand now, this time too, since the last move that cannot be undone.
  times(s) { let n = 1; const now = game.where(s); for (let b = s.back; b; b = b.prev) if (b.at === now) n++; return n; },
  // Whether every way a kind moves takes it further forward, so that none of its moves can be undone.
  onlyForward(kind) {
    const ms = (kind && kind.moves) || [];
    return ms.length > 0 && ms.every((m) => m.how !== "leap" && [].concat(m.dirs || "all").every((d) => game.DIRS[String(d).toLowerCase()]
      && game.DIRS[String(d).toLowerCase()].every(([, dr]) => dr < 0)));
  },
  // What is on the board as plain words, a row each: a letter for each piece, by its kind, a capital for the player's, and a dot
  // for an empty square. Nothing is played from it; it is there so that what is on the board can be seen at a glance, and told
  // apart from another board, by whatever reads the state.
  letters: (cells) => cells.map((row) => row.map((p) => (p ? String.fromCharCode((p.side === 0 ? 65 : 97) + (p.k % 26)) : ".")).join("")),
  count(s) { const n = [0, 0]; for (const row of s.cells) for (const p of row) if (p) n[p.side] += 1; return n; },
  // A line of n of one side's pieces, along a row, a column or a slant: that side, or null.
  line(s, n) {
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) {
      const p = s.cells[r][c]; if (!p) continue;
      for (const [dc, dr] of [[1, 0], [0, 1], [1, 1], [1, -1]]) { let k = 1; while (k < n && game.at(s, c + dc * k, r + dr * k) && game.at(s, c + dc * k, r + dr * k).side === p.side) k++; if (k >= n) return p.side; }
    }
    return null;
  },
  // How the game stands now: null while it goes on, or { winner: 0|1|null, say }. ``ms``, where given, is every move the side to play may make.
  result(s, ms) {
    const o = s.course, n = game.count(s), held = game.held(s, n);
    if (held) return held;
    const most = (say) => (n[0] === n[1] || o.sides === 1 ? { winner: null, say: say || `${n[0]} each` } : { winner: n[0] > n[1] ? 0 : 1, say: `${Math.max(...n)} to ${Math.min(...n)}` });
    const of = (e, side, say) => (e.then === "most" ? most(say) : e.then === "draws" || side == null ? { winner: null, say } : { winner: e.then === "loses" ? (o.sides === 1 ? null : 1 - side) : side, say, lost: e.then === "loses" });
    if (s.chain) return null;
    const mine = ms || game.moves(s);
    if (mine.length) return null;
    const stuck = (o.ends || []).find((e) => e.when === "no moves");
    if (stuck) return of(game.royals(s) && stuck.safe && !game.exposed(s, s.turn) ? { ...stuck, then: stuck.safe } : stuck, s.turn, "no move left");
    // Where neither side can move, it is over; where only this one cannot, its turn passes.
    if (o.sides === 1 || !game.moves({ ...s, turn: 1 - s.turn }).length) { const m = (o.ends || []).find((e) => e.then === "most"); return m ? most("neither can move") : { winner: null, say: "neither can move" }; }
    return null;
  },
  // Which of the ends the course says holds of where the pieces stand, as { winner, say }, or null: each but the side to play
  // having no move, which is the engine's to tell. "left" holds of a side once it has had more than so many on the board,
  // so that a side that has put nothing down yet has lost nothing.
  held(s, n = game.count(s)) {
    for (const e of s.course.ends || []) { const r = game.holds(s, e, n); if (r) return r; }
    return null;
  },
  // Whether one end the course says holds of where the pieces stand, as { winner, say }, or null. "no moves" is the engine's
  // to tell after a move, and is not held here. An end the course writes as a floor term ({ when: "holds", term, said }) is
  // given the board as each side sees it now and as it began (game.reading), and holds for that side where the term says so.
  holds(s, e, n = game.count(s)) {
    const o = s.course, sides = o.sides === 1 ? [0] : [0, 1];
    const peak = [0, 1].map((i) => Math.max((s.peak || [0, 0])[i], n[i]));
    const most = (say) => (n[0] === n[1] || o.sides === 1 ? { winner: null, say: say || `${n[0]} each` } : { winner: n[0] > n[1] ? 0 : 1, say: `${Math.max(...n)} to ${Math.min(...n)}` });
    const of = (side, say) => (e.then === "most" ? most(say) : e.then === "draws" || side == null ? { winner: null, say } : { winner: e.then === "loses" ? (o.sides === 1 ? null : 1 - side) : side, say, lost: e.then === "loses" });
    if (e.when === "line") { const side = game.line(s, e.n || 3); if (side != null) return of(side, `${e.n || 3} in a row`); }
    if (e.when === "taken") { const k = game.kindOf(s, e.kind); for (const side of sides) if (k >= 0 && s.had[side].includes(k) && !s.cells.flat().some((p) => p && p.side === side && p.k === k)) return of(side, `the ${e.kind} taken`); }
    if (e.when === "left") for (const side of sides) if (n[side] <= (e.n || 0) && peak[side] > (e.n || 0)) return of(side, `${n[side]} left`);
    if (e.when === "reach") for (const side of sides) { const got = game.reached(s, e, side); if (got) return of(side, got); }
    if (e.when === "full" && s.cells.every((row) => row.every(Boolean))) return of(null, "no square left");
    if (e.when === "count" && e.n > 0 && (s.quiet || 0) >= e.n) return of(null, `${s.quiet} moves that could each be undone`);
    if (e.when === "repeats" && e.n > 1 && s.back && game.times(s) >= e.n) return of(null, `the same position ${game.times(s)} times`);
    if (e.when === "holds" && e.term) for (const side of sides) {
      try { if (floor.holds(e.term, [floor.value(game.reading(s, side)), floor.value(game.reading(s, side, s.first || s.cells))], e.fuel || 100000)) return of(side, e.said || "it holds"); }
      catch (err) { s.stuck = `${e.said || "an end"}: ${err && err.message ? err.message : err}`; }
    }
    return null;
  },
  // The board as the floor is given it, as ``side`` sees it: a row each from its own back row, each square 0 where it is
  // empty, the number of its kind from 1 where a piece of ``side``'s stands, and that number below nothing for the other's.
  reading(s, side, cells = s.cells) { const rows = side === 0 ? cells.slice().reverse() : cells; return rows.map((row) => row.map((p) => (!p ? 0 : (p.side === side ? 1 : -1) * (p.k + 1)))); },
  // Each way the course says it ends, as the board stands: what it is, whether it holds now, and how it ends where it does.
  conditions(s) {
    // The moves are worked out only where an end asks whether there are any: the frame asks this of every position it comes to.
    const n = game.count(s); let ms;
    const stuck = () => { if (ms === undefined) ms = s.chain ? null : game.moves(s.ended ? { ...s, ended: null } : s); return !!ms && !ms.length; };
    return (s.course.ends || []).map((e) => {
      const r = e.when === "no moves" ? (stuck() ? { say: "no move left" } : null) : game.holds(s, e, n);
      return { said: game.said(e), holds: !!r, then: e.then || "wins" };
    });
  },
  // What the course told it that it could not do, in words: a piece put where one stands already or off the board, and an end
  // written as a floor term that was stuck.
  untold(s) {
    const whose = (side) => (side === 0 ? "the player's" : "the rival's");
    return [...(s.unplaced || []).map((u) => `${whose(u.side)} ${u.kind} at column ${u.at[0] + 1}, row ${s.rows - u.at[1]} could not be put there: ${u.why}`),
      ...(s.stuck ? [`an end could not be read: ${s.stuck}`] : [])];
  },
  // An end in words.
  said(e) {
    const n = e.n, at = e.at == null || e.at === "far row" ? "the far side" : e.at === "rival's start" ? "the squares the rival began on" : e.at.rows ? `the ${e.at.rows} rows nearest the rival` : "the squares to be reached";
    const what = { line: `${n || 3} in a row`, "no moves": "the side to play cannot move", taken: `the ${e.kind} taken`, left: `${n || 0} or fewer pieces left`, full: "no square left",
      reach: `${n === "all" ? "every piece" : Number(n) > 1 ? `${n} pieces` : "a piece"}${e.kind ? ` (${e.kind})` : ""} on ${at}`, holds: e.said || "what it is told holds",
      count: `${n} moves in a row with nothing taken and no move that cannot be undone`, repeats: `the same position ${n} times` }[e.when] || String(e.when);
    return `${what}: ${e.then === "most" ? "most pieces win" : e.then || "wins"}`;
  },
  // The squares an end tells a side to reach: its far row; the rows nearest the rival ({ rows: n }); where the rival began
  // ("rival's start"); or squares counted as the rival counts its own, from its back row. Each as "c,r".
  places(s, e, side) {
    const at = e.at == null ? "far row" : e.at, rival = side === 0 ? 1 : 0, theirs = (r) => (rival === 0 ? s.rows - 1 - r : r), out = new Set();
    if (at === "far row") for (let c = 0; c < s.cols; c++) out.add(`${c},${game.far(s, side)}`);
    else if (at === "rival's start") for (const [c, r] of (s.began || [[], []])[s.course.sides === 1 ? side : rival]) out.add(`${c},${r}`);
    else if (at && at.rows) for (let i = 0; i < at.rows; i++) for (let c = 0; c < s.cols; c++) out.add(`${c},${theirs(i)}`);
    else if (Array.isArray(at)) for (const [c, r] of at) out.add(`${c},${theirs(r)}`);
    return out;
  },
  // Whether a side has reached what an end tells it to: n of its pieces (of the kind it names), or "all" of them, on the
  // squares it names. What is said of it where so, else null.
  reached(s, e, side) {
    const k = e.kind ? game.kindOf(s, e.kind) : -1, where = game.places(s, e, side), n = e.n == null ? 1 : e.n;
    if (!where.size) return null;
    let there = 0, mine = 0;
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) { const p = s.cells[r][c]; if (!p || p.side !== side || (k >= 0 && p.k !== k)) continue; mine++; if (where.has(`${c},${r}`)) there++; }
    if (!(n === "all" ? mine > 0 && there === mine : there >= Math.max(1, Number(n) || 1))) return null;
    const far = e.at == null || e.at === "far row", whose = n === "all" ? "every piece" : Number(n) > 1 ? `${n} pieces` : "a piece";
    if (far && whose === "a piece") return "the far side reached";
    return `${whose} on ${far ? "the far side" : e.at === "rival's start" ? "the squares the rival began on" : "the squares to be reached"}`;
  },
  // What a side has, by what its pieces are worth, beside the other's; and where a line wins, how near each is to one.
  worth(s, side) {
    const kinds = s.course.kinds; let v = 0;
    for (const row of s.cells) for (const p of row) if (p) v += (p.side === side ? 1 : -1) * (kinds[p.k].worth ?? 1);
    for (const e of s.course.ends || []) if (e.when === "line") {
      const n = e.n || 3;
      for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) for (const [dc, dr] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
        if (!game.inside(s, c + dc * (n - 1), r + dr * (n - 1))) continue;
        const own = [0, 0]; for (let k = 0; k < n; k++) { const p = s.cells[r + dr * k][c + dc * k]; if (p) own[p.side] += 1; }
        if (!own[0] || !own[1]) { const mine = own[side], theirs = own[1 - side]; v += (mine * mine - theirs * theirs) * 0.1; }
      }
    }
    return v;
  },
  // The rival's move: looked further ahead each time, as far as ``ms`` milliseconds allow and no further than ``deepest`` moves,
  // the best of the last look kept. Where ``work`` is given, each position looked at takes its number of squares from
  // ``work.left``, and the look stops where none is left.
  think(s, ms = 250, deepest = game.depth(s), work = null) {
    const began = performance.now(), me = s.turn, first = game.moves(s);
    if (!first.length) return null;
    let best = first[0], out = false;
    const look = (t, depth, a, b) => {
      if (performance.now() - began > ms || (work && (work.left -= t.cols * t.rows) < 0)) { out = true; return 0; }
      const list = game.moves(t), r = game.result(t, list);
      if (r) return r.winner == null ? 0 : (r.winner === t.turn ? 1e6 + depth : -1e6 - depth);
      if (depth === 0) return game.worth(t, t.turn);
      if (!list.length) { const u = { ...t, turn: game.other(t, t.turn) }; return u.turn === t.turn ? game.worth(t, t.turn) : -look(u, depth - 1, -b, -a); }
      let top = -Infinity;
      for (const m of list) { const u = game.play(t, m), v = u.turn === t.turn ? look(u, depth - 1, a, b) : -look(u, depth - 1, -b, -a); if (v > top) top = v; if (top > a) a = top; if (a >= b || out) break; }
      return top;
    };
    for (let depth = 1; depth <= deepest && !out; depth++) {
      let top = -Infinity, chosen = null; const order = [best, ...first.filter((m) => m !== best)];
      for (const m of order) { const u = game.play(s, m), v = u.turn === me ? look(u, depth - 1, -Infinity, Infinity) : -look(u, depth - 1, -Infinity, Infinity); if (out) break; if (v > top) { top = v; chosen = m; } }
      if (!out && chosen) best = chosen;
      if (top >= 1e6) break;
    }
    return best;
  },
  // How far the rival looks ahead: as the course says, or as far as it can while the player can still win, and while a move of
  // its takes no longer than a frame (a longer one holds the picture still while it is thought). Worked out once for each course.
  depth(s) {
    if (s.course.depth) return s.course.depth;
    const key = JSON.stringify(s.course);
    if (!game.depths.has(key)) game.depths.set(key, game.strongest(game.begin(s.course)));
    return game.depths.get(key);
  },
  depths: new Map(),
  // Whether the player, to move in ``s``, has a way of playing that wins against the rival looking ``depth`` moves ahead: every
  // move of the player's tried, the rival's replies its own, worked out exactly. A position worked out is kept by what is on the
  // board and whose turn it is, so another way to it is not worked out again. Null where it and the rival's looks would come to
  // more squares looked at than ``work.left``: it is bounded by the work and not by time, so what it finds is the same on any
  // machine. 300,000 squares took 0.4 s on a 15 by 15 board, the dearest to look at of those it was tried on (9 December 2026).
  beatable(s, depth, work = { left: 3e5 }) {
    const known = new Map();
    const key = (x) => `${x.turn}${x.chain}|` + x.cells.map((row) => row.map((p) => (p ? `${p.side}${p.k}${p.moved ? 1 : 0}` : ".")).join("")).join("/");
    const won = (x) => { const r = game.result(x); return r ? r.winner === 0 && !r.lost : null; };
    const win = (x) => {
      const k = key(x); if (known.has(k)) return known.get(k); if ((work.left -= x.cols * x.rows) < 0) throw new Error("too much");
      known.set(k, false); let found = false;
      for (const m of game.moves(x)) {
        let y = game.play(x, m), end = won(y);
        while (end === null && y.turn === 1) { const reply = game.think(y, Infinity, depth, work); if (work.left < 0) throw new Error("too much"); if (!reply) break; y = game.play(y, reply); end = won(y); }
        if (end === true) { found = true; break; }
        if (end === null && y.turn === 0 && win(y)) { found = true; break; }
      }
      known.set(k, found); return found;
    };
    try { return win({ ...s, turn: 0 }); } catch (e) { return null; }
  },
  // The most the rival looks ahead while the player can still be shown to win against it, and while a move takes no longer than
  // a frame. One that cannot be beaten looking one move ahead looks one. Where not even that can be worked out, it looks two: the
  // least look that sees a win of its own and a win of the player's coming.
  strongest(s) {
    if (s.course.sides !== 2) return 1;
    let best = null; const work = { left: 3e5 };
    for (let d = 1; d <= 8; d++) {
      const at = performance.now(), frame = 1000 / 60; game.think({ ...s, turn: 1 }, frame * 2, d);
      if (d > 1 && performance.now() - at > frame) break;
      const can = game.beatable(s, d, work);
      if (can === true) best = d;
      else { if (can === false && best === null) best = 1; break; }
    }
    return best ?? 2;
  },
  layout: (s) => { const cell = Math.floor(Math.min((W - 80) / s.cols, (H - 90) / s.rows)); return { cell, x0: (W - cell * s.cols) / 2, y0: (H - cell * s.rows) / 2 + 12 }; },
  square: (s, x, y) => { const L = game.layout(s), c = Math.floor((x - L.x0) / L.cell), r = Math.floor((y - L.y0) / L.cell); return game.inside(s, c, r) ? [c, r] : null; },
  centre: (s, c, r) => { const L = game.layout(s); return { x: L.x0 + (c + 0.5) * L.cell, y: L.y0 + (r + 0.5) * L.cell }; },
  same: (a, b) => !!a && !!b && a[0] === b[0] && a[1] === b[1],
  put(s, m, program) {
    const gained = m.takes.reduce((a, [c, r]) => a + (s.course.kinds[s.cells[r][c].k].worth ?? 1), 0) + m.flips.length, t = game.play(s, m);
    Object.assign(s, { cells: t.cells, board: t.board, taken: t.taken, chain: t.chain, turn: t.turn, ids: t.ids, moves: t.moves, last: t.last, pick: t.chain ? t.chain : null, passed: "" });
    if (m.takes.length || m.flips.length) {
      if (m.side === 0) s.score += gained;
      for (const [c, r] of [...m.takes, ...m.flips]) { const at = game.centre(s, c, r); particles.burst(s.sparks, at.x, at.y, { n: 8, speed: 140, life: 0.45, color: m.side === 0 ? "#ffe08a" : "#ff9a8a", size: 3, gravity: 200 }); }
      play("chime", 1 + 0.05 * Math.min(m.takes.length + m.flips.length, 10));
      if (program && program.collected) program.collected(s, { name: "taken", n: m.takes.length + m.flips.length });
    } else play("step");
    game.ends(s);
  },
  // How it ended, as the player is told: won or not, by whom, and why.
  outcome(s, r) {
    const won = (r.winner === 0 && !r.lost) || (s.course.sides === 1 && r.winner === 0);
    return { won, winner: r.winner, say: r.winner == null ? (s.course.sides === 1 ? r.say : `a draw: ${r.say}`) : `${r.winner === 0 ? "you won" : "the rival won"}: ${r.say}` };
  },
  // Where the side to play can do nothing and the game goes on, its turn passes, and it is said.
  passes(s) { if (s.ended || s.chain || s.course.sides === 1 || game.moves(s).length) return; s.passed = s.turn === 0 ? "You cannot move: your turn passes" : "The rival cannot move: its turn passes"; s.turn = 1 - s.turn; },
  ends(s) {
    if (s.ended) return;
    const r = game.result(s); if (!r) { game.passes(s); return; }
    s.ended = game.outcome(s, r); const won = s.ended.won;
    if (won) { s.score += 100; for (let i = 0; i < 3; i++) particles.burst(s.sparks, W * (0.3 + 0.2 * i), H * 0.4, { n: 30, speed: 260, life: 1, color: ["#ffe08a", "#ff8fb1", "#8fe3ff"][i], size: 4, gravity: 300 }); }
    play(won ? "win" : "lose");
  },
  step(s, e, program) {
    if (e.type === "tick") {
      s.t += e.dt; s.sparks = particles.step(s.sparks, e.dt); if (s.last) s.last.born = Math.min(1, (s.last.born || 0) + e.dt * 5);
      if (!s.ended && s.course.sides === 2 && s.turn === 1 && (s.think += e.dt) > 0.4) { s.think = 0; const m = game.think(s, s.course.think || 250); if (m) game.put(s, m, program); else game.ends(s); }
      return;
    }
    if (s.ended || s.turn !== 0 || !(e.type === "pointer" && e.down)) return;
    const at = game.square(s, e.x, e.y); if (!at) return;
    const all = game.moves(s), [c, r] = at;
    const chosen = s.pick && all.find((m) => game.same(m.from, s.pick) && game.same(m.to, at));
    const added = all.find((m) => m.add && (game.same(m.to, at) || (s.course.adds.some((a) => a.drop) && m.to[0] === c)));
    if (chosen) return game.put(s, chosen, program);
    const p = s.cells[r][c];
    if (p && p.side === 0 && !s.chain && all.some((m) => game.same(m.from, at))) { s.pick = at; play("blip"); return; }
    if (added && !s.pick) return game.put(s, added, program);
    if (added && !p) return game.put(s, added, program);
    if (!s.chain) s.pick = null;
  },
  over: (s) => s.ended,
  // Where pressing does something now: a piece that can move, the squares the piece chosen can go to, and where a piece can be put.
  targets(s) {
    if (s.ended || s.turn !== 0) return [];
    const all = game.moves(s), out = new Map(), add = ([c, r]) => out.set(`${c},${r}`, game.centre(s, c, r));
    for (const m of all) { if (m.add) add(m.to); else if (s.pick && game.same(m.from, s.pick)) add(m.to); else if (!s.pick) add(m.from); }
    return [...out.values()];
  },
  hud: (s) => { const n = game.count(s); return [{ label: "Turn", value: s.ended ? "Over" : s.course.sides === 1 ? "Yours" : s.turn === 0 ? "Yours" : "Rival's" }, { label: "Yours", value: n[0] }, ...(s.course.sides === 2 ? [{ label: "Rival's", value: n[1] }] : []), { label: "Moves", value: s.moves }]; },
  // A piece: a counter of its side's colour, with its kind's picture, or the first letter of its kind's name, on it.
  piece(g, s, p, x, y, size) {
    const kind = s.course.kinds[p.k], face = kind.picture || (s.course.faces || [])[p.side] || "";
    g.circle(0 + x, y + 3, size * 0.42, "rgba(0,0,0,0.3)"); g.circle(x, y, size * 0.42, p.side === 0 ? "#f4ead2" : "#3a3550"); g.circle(x - size * 0.12, y - size * 0.12, size * 0.1, "rgba(255,255,255,0.35)");
    if (face) g.picture(face, x, y, { size: size * 0.6, t: 0 });
    else if (s.course.kinds.length > 1) g.text(String(kind.name || "?").slice(0, 1).toUpperCase(), x, y + 1, { size: size * 0.4, weight: 800, color: p.side === 0 ? "#3a3550" : "#f4ead2", align: "center" });
  },
  draw(s, g) {
    const o = s.course, L = game.layout(s), table = o.table || "#2f6f5e";
    const f = g.ctx.createRadialGradient(W / 2, H * 0.45, 40, W / 2, H / 2, W * 0.7); f.addColorStop(0, scene.shade(table, 0.18)); f.addColorStop(1, scene.shade(table, -0.35)); g.ctx.fillStyle = f; g.ctx.fillRect(0, 0, W, H);
    g.ctx.save(); g.ctx.shadowColor = "rgba(0,0,0,0.45)"; g.ctx.shadowBlur = 24; g.ctx.shadowOffsetY = 8; g.rect(L.x0 - 12, L.y0 - 12, L.cell * s.cols + 24, L.cell * s.rows + 24, scene.shade(table, -0.5), { r: 14 }); g.ctx.restore();
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) g.rect(L.x0 + c * L.cell + 2, L.y0 + r * L.cell + 2, L.cell - 4, L.cell - 4, o.checkered && (c + r) % 2 === 1 ? "rgba(0,0,0,0.28)" : "rgba(255,255,255,0.12)", { r: 6 });
    const glow = (c, r, color) => g.rect(L.x0 + c * L.cell + 2, L.y0 + r * L.cell + 2, L.cell - 4, L.cell - 4, color, { r: 6 });
    if (s.last) { if (s.last.from) glow(s.last.from[0], s.last.from[1], "rgba(255,230,140,0.18)"); glow(s.last.to[0], s.last.to[1], "rgba(255,230,140,0.3)"); }
    if (s.pick) glow(s.pick[0], s.pick[1], "rgba(140,220,255,0.45)");
    // On the player's turn, with nothing chosen, the pieces that can move glow and fade, so a person sees what can be played.
    else if (!s.ended && s.turn === 0) { const seen = new Set(), a = 0.1 + 0.08 * Math.sin(s.t * 4); for (const m of game.moves(s)) if (m.from && !seen.has(`${m.from}`)) { seen.add(`${m.from}`); glow(m.from[0], m.from[1], `rgba(140,220,255,${a.toFixed(3)})`); } }
    if (!s.ended && s.turn === 0 && s.pick) for (const m of game.moves(s)) if (game.same(m.from, s.pick)) { const at = game.centre(s, m.to[0], m.to[1]); g.circle(at.x, at.y, L.cell * 0.12, "rgba(140,220,255,0.7)"); }
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) {
      const p = s.cells[r][c]; if (!p) continue;
      const at = game.centre(s, c, r), fresh = s.last && game.same(s.last.to, [c, r]), pop = fresh ? 0.6 + 0.4 * ease.bounce(Math.min(1, s.last.born || 0)) : 1;
      g.at(at.x, at.y, 0, (d) => { d.ctx.scale(pop, pop); game.piece(d, s, p, 0, 0, L.cell); });
    }
    particles.draw(s.sparks, g);
    const say = s.ended ? "" : s.passed || (o.sides === 2 && s.turn === 1 ? "The rival is thinking…" : "");
    if (say) g.text(say, W / 2, H - 18, { size: 16, weight: 600, color: "rgba(255,255,255,0.85)", align: "center" });
  },
};
//? (() => { const s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "counter" }], adds: [{ kind: "counter" }], ends: [{ when: "line", n: 3, then: "wins" }, { when: "full", then: "draws" }] }); return game.moves(s).length === 9 && s.turn === 0 && game.play(s, game.moves(s)[0]).turn === 1 && s.cells.flat().every((x) => !x); })()
//? (() => { const s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "counter" }], adds: [{ kind: "counter" }], ends: [{ when: "line", n: 3, then: "wins" }, { when: "full", then: "draws" }] }); const put = (c, r, side) => { s.cells[r][c] = { k: 0, side, id: s.ids++, moved: true }; }; put(0, 0, 0); put(1, 0, 0); put(0, 1, 1); put(1, 1, 1); s.turn = 0; const m = game.think(s, 200, 2); const t = game.play(s, m); return game.same(m.to, [2, 0]) && game.result(t).winner === 0; })()
//? (() => { const s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "counter" }], adds: [{ kind: "counter" }], ends: [{ when: "line", n: 3, then: "wins" }, { when: "full", then: "draws" }] }); s.cells[0][0] = { k: 0, side: 0, id: 1 }; s.cells[0][1] = { k: 0, side: 0, id: 2 }; s.cells[2][2] = { k: 0, side: 1, id: 3 }; s.turn = 1; return game.same(game.think(s, 200, 2).to, [2, 0]); })()
//? (() => { const s = game.begin({ columns: 7, rows: 6, kinds: [{ name: "counter" }], adds: [{ kind: "counter", drop: true }], ends: [{ when: "line", n: 4, then: "wins" }, { when: "full", then: "draws" }] }); const ms = game.moves(s); return ms.length === 7 && ms.every((m) => m.to[1] === 5) && game.moves(game.play(s, ms[3])).find((m) => m.to[0] === 3).to[1] === 4; })()
//? (() => { const s = game.begin({ columns: 8, rows: 8, checkered: true, kinds: [{ name: "man", moves: [{ how: "step", dirs: "forward diagonal", to: "empty" }, { how: "hop", dirs: "forward diagonal", again: true }], becomes: "king" }, { name: "king", worth: 2, moves: [{ how: "step", dirs: "diagonal", to: "empty" }, { how: "hop", dirs: "diagonal", again: true }] }], start: [{ kind: "man", side: "both", rows: 3, squares: "dark" }], must_take: true, ends: [{ when: "left", n: 0, then: "loses" }, { when: "no moves", then: "loses" }] }); const n = game.count(s); return n[0] === 12 && n[1] === 12 && game.moves(s).length === 7 && s.cells[7][0] && s.cells[7][0].side === 0 && !s.cells[7][1]; })()
//? (() => { const s = game.begin({ columns: 8, rows: 8, kinds: [{ name: "man", moves: [{ how: "step", dirs: "forward diagonal", to: "empty" }, { how: "hop", dirs: "forward diagonal", again: true }] }], must_take: true, ends: [{ when: "left", n: 0, then: "loses" }] }); const put = (c, r, side) => { s.cells[r][c] = { k: 0, side, id: s.ids++, moved: true }; }; put(2, 6, 0); put(3, 5, 1); put(3, 3, 1); put(6, 6, 0); s.had = [[0], [0]]; const ms = game.moves(s); if (ms.length !== 1 || !game.same(ms[0].to, [4, 4])) return false; const t = game.play(s, ms[0]); if (t.turn !== 0 || !game.same(t.chain, [4, 4])) return false; const u = game.play(t, game.moves(t)[0]); return u.turn === 1 && game.count(u)[1] === 0 && game.result(u).winner === 0; })()
//? (() => { const s = game.begin({ columns: 8, rows: 8, kinds: [{ name: "disc" }], adds: [{ kind: "disc", flank: true }], start: [{ kind: "disc", side: "both", at: [[3, 4], [4, 3]] }], ends: [{ when: "full", then: "most" }] }); const ms = game.moves(s); const t = game.play(s, ms[0]); return ms.length === 4 && game.count(t)[0] === 4 && game.count(t)[1] === 1; })()
//? (() => { const K = [{ name: "king", royal: true, worth: 100, moves: [{ how: "step", dirs: "all" }] }, { name: "rook", worth: 5, moves: [{ how: "slide", dirs: "orthogonal" }] }]; const s = game.begin({ columns: 8, rows: 8, kinds: K, start: [{ kind: "king", side: 0, at: [[4, 0]] }, { kind: "rook", side: 0, at: [[0, 0]] }, { kind: "king", side: 1, at: [[4, 0]] }], ends: [{ when: "no moves", then: "loses", safe: "draws" }] }); return game.moves(s).filter((m) => m.from[0] === 0).length === 10 && game.moves(s).filter((m) => m.from[0] === 4).length === 5; })()
//? (() => { const K = [{ name: "king", royal: true, worth: 100, moves: [{ how: "step", dirs: "all" }] }, { name: "queen", worth: 9, moves: [{ how: "slide", dirs: "all" }] }], o = { columns: 8, rows: 8, kinds: K, ends: [{ when: "no moves", then: "loses", safe: "draws" }] }; const at = (cells) => { const s = game.begin(o); for (const [k, side, c, r] of cells) s.cells[r][c] = { k, side, id: s.ids++, moved: true }; s.turn = 1; return s; }; const mate = game.result(at([[0, 1, 0, 0], [1, 0, 1, 1], [0, 0, 2, 2]])), stale = game.result(at([[0, 1, 0, 0], [1, 0, 1, 2], [0, 0, 2, 2]])), free = game.result(at([[0, 1, 0, 0], [1, 0, 5, 5], [0, 0, 7, 7]])); return mate && mate.winner === 0 && stale && stale.winner === null && free === null; })()
//? (() => { const s = game.begin({ columns: 8, rows: 8, kinds: [{ name: "knight", moves: [{ how: "leap", by: [1, 2] }] }], start: [{ kind: "knight", side: 0, at: [[1, 0]] }], ends: [] }); return game.moves(s).length === 3; })()
//? (() => { const s = game.begin({ columns: 8, rows: 8, kinds: [{ name: "pawn", moves: [{ how: "step", dirs: "forward", to: "empty" }, { how: "step", dirs: "forward", n: 2, to: "empty", first: true }, { how: "step", dirs: "forward diagonal", to: "rival" }], becomes: "queen" }, { name: "queen", moves: [{ how: "slide", dirs: "all" }] }] }); s.cells[6][3] = { k: 0, side: 0, id: 1, moved: false }; s.cells[5][4] = { k: 0, side: 1, id: 2, moved: true }; s.cells[1][0] = { k: 0, side: 0, id: 3, moved: true }; const ms = game.moves(s).filter((m) => m.from[0] === 3), up = game.moves(s).find((m) => m.from[0] === 0); return ms.length === 3 && ms.some((m) => m.takes.length === 1) && up.becomes === "queen" && game.play(s, up).cells[0][0].k === 1; })()
//? (() => { const s = game.begin({ columns: 7, rows: 7, sides: 1, kinds: [{ name: "peg", moves: [{ how: "hop", dirs: "orthogonal", over: "any" }] }], start: [{ kind: "peg", side: 0, at: [[3, 3], [3, 4]] }], ends: [{ when: "left", n: 1, then: "wins" }, { when: "no moves", then: "loses" }] }); const ms = game.moves(s); const t = game.play(s, ms[0]); return ms.length === 2 && game.count(t)[0] === 1 && game.result(t).winner === 0 && t.turn === 0; })()
//? (() => { const o = { columns: 4, rows: 4, kinds: [{ name: "king", moves: [{ how: "step", dirs: "orthogonal", to: "empty" }] }], start: [{ kind: "king", side: 0, at: [[0, 0]] }, { kind: "king", side: 1, at: [[0, 0]] }] }; const back = (s, m) => game.moves(s).find((x) => x.from && x.from.join() === m.to.join() && x.to.join() === m.from.join()); const round = (s0) => { const a = game.moves(s0)[0], s1 = game.play(s0, a), b = game.moves(s1)[0], s2 = game.play(s1, b), s3 = game.play(s2, back(s2, a)); return game.play(s3, back(s3, b)); }; const four = round(game.begin({ ...o, ends: [{ when: "count", n: 4, then: "draws" }] })), once = round(game.begin({ ...o, ends: [{ when: "repeats", n: 2, then: "draws" }] })), twice = round(once), five = round(game.begin({ ...o, ends: [{ when: "count", n: 5, then: "draws" }] })); return four.quiet === 4 && game.result(four).winner === null && /4 moves/.test(game.result(four).say) && game.result(once) === null && /same position 2 times/.test(game.result(twice).say) && game.result(five) === null && game.onlyForward({ moves: [{ how: "step", dirs: "forward" }] }) && !game.onlyForward(o.kinds[0]); })()
//? (() => { const s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "counter" }], adds: [{ kind: "counter" }], ends: [{ when: "line", n: 3, then: "wins" }, { when: "full", then: "draws" }] }); return game.beatable(s, 1) === true && game.beatable(s, 2) === false && game.depth(s) === 1 && game.depth({ ...s, course: { ...s.course, depth: 3 } }) === 3; })()
//? (() => { seed = 4; const s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "counter" }], adds: [{ kind: "counter" }], ends: [{ when: "line", n: 3, then: "wins" }, { when: "full", then: "draws" }] }); for (let i = 0; i < 9 && !s.ended; i++) { if (s.turn === 0) { const m = pick(game.moves(s)); const at = game.centre(s, m.to[0], m.to[1]); game.step(s, { type: "pointer", down: true, x: at.x, y: at.y }); } else for (let k = 0; k < 10 && s.turn === 1; k++) game.step(s, { type: "tick", dt: 0.1 }); } return !!s.ended && game.result(s) !== null; })()
//? painted((g) => game.draw(game.begin({ columns: 8, rows: 8, checkered: true, kinds: [{ name: "man" }], start: [{ kind: "man", side: "both", rows: 3, squares: "dark" }] }), g)).colours > 6
//? (() => { const o = { columns: 4, rows: 4, kinds: [{ name: "man", moves: [{ how: "step", dirs: "all", to: "empty" }] }], start: [{ kind: "man", side: "both", at: [[0, 0], [1, 0]] }], ends: [{ when: "reach", n: "all", at: "rival's start", then: "wins" }] }; const s = game.begin(o); const a = game.held(s); s.cells[3][0] = null; s.cells[3][1] = null; s.cells[0][0] = null; s.cells[0][1] = { k: 0, side: 0, id: 9, moved: true }; s.cells[2][2] = { k: 0, side: 0, id: 10, moved: true }; const b = game.held(s); s.cells[2][2] = null; s.cells[0][0] = { k: 0, side: 0, id: 10, moved: true }; const c = game.held(s); return a === null && b === null && c && c.winner === 0 && /every piece/.test(c.say); })()
//? (() => { const s = game.begin({ columns: 4, rows: 4, kinds: [{ name: "man", moves: [{ how: "step", dirs: "all", to: "empty" }] }], start: [{ kind: "man", side: 1, at: [[0, 3]] }, { kind: "man", side: 0, at: [[1, 0]] }], ends: [{ when: "reach", then: "wins" }] }); return !!s.ended && s.ended.winner === 1 && game.moves(s).length === 0; })()
//? (() => { const s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "stone" }], adds: [{ kind: "stone" }], ends: [{ when: "left", n: 0, then: "loses" }, { when: "full", then: "draws" }] }); const t = game.play(s, game.moves(s)[0]); return !s.ended && game.result(t) === null; })()
//? game.begin({ columns: 3, rows: 3, kinds: [{ name: "man", moves: [{ how: "step" }] }], start: [{ kind: "man", side: 0, at: [[0, 0], [0, 0], [5, 0]] }], ends: [{ when: "reach", then: "wins" }] }).unplaced.length === 2
//? (() => { let s = game.begin({ columns: 3, rows: 3, kinds: [{ name: "counter" }], adds: [{ kind: "counter" }], ends: [{ when: "line", n: 3, then: "wins" }, { when: "no moves", then: "loses" }] }); for (const at of [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]]) { s = game.play(s, game.moves(s).find((m) => game.same(m.to, at))); game.ends(s); } const c = game.conditions(s); return !!s.ended && s.ended.won && c[0].holds && !c[1].holds && /3 in a row/.test(c[0].said); })()
