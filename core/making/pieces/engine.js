//# rules: what is worked out from what is kept, written as text: sums and counts, the things of a kind where something is so of each, what two lists share, days and words
//  rules.value(text, scope) -> its value. scope: { names: {name: value} (lists of things by the key of their many name, values and what is worked out), item: one thing whose own fields are names first, outer: the scope around it, dt, linked(item, key) -> what a field that points at other things points at, or undefined, worked(item, key) -> what is worked out of each such thing, or undefined, called(item) -> what a thing is called }
//  Names are keys: lower case, words joined by _ ("Cannot eat" is cannot_eat). "list where test" keeps the things the test holds of; a.b is b of a thing, or of each thing of a list. Inside where, and inside the second argument of sum, avg, count, min, max, any, all, each, names, first, last and sort, each thing's own fields are names first, then whatever is outside it.
//  functions: if(test,a,b) round(x,places) abs sqrt floor ceil fixed(x,places) money(x,sign) min max sum avg count any all each names first last sort(list,by,"down") at(list,i) has(list,x) shares(a,b) common(a,b) without(a,b) unique join(list,between) lower upper contains(text,part) text number today() now() days(from,to) add_days(day,n) weekday(day) within(day,"today"|"this week"|"last week"|"this month"|"last month") clock(seconds) settle(list,who,amount) -> [{from,to,amount}] (the fewest payments that leave every amount at nothing)
//  It is the formula piece's language grown to things: formula works out numbers and a sheet's cells; rules works out what is so of things kept, each with its fields and what they point at.
//  rules.say(words, scope) -> the words with each {text} in them worked out; rules.check(text) -> "" where it reads, or what is wrong with it
const rules = {
  key: (name) => String(name ?? "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "it",
  WORDS: new Set(["and", "or", "not", "where", "true", "false"]),
  _parsed: new Map(),
  tokens(src) {
    const out = [], s = String(src);
    let i = 0;
    while (i < s.length) {
      const c = s[i];
      if (/\s/.test(c)) { i++; continue; }
      if (/[0-9]/.test(c) || (c === "." && /[0-9]/.test(s[i + 1] || ""))) { const m = /^[0-9]*\.?[0-9]+(e[+-]?[0-9]+)?/i.exec(s.slice(i)); out.push({ t: "num", v: Number(m[0]) }); i += m[0].length; continue; }
      if (c === "'" || c === '"') { let j = i + 1, v = ""; while (j < s.length && s[j] !== c) { if (s[j] === "\\" && j + 1 < s.length) j++; v += s[j]; j++; } if (j >= s.length) throw new Error(`the words begun at ${i + 1} are never closed`); out.push({ t: "str", v }); i = j + 1; continue; }
      if (/[A-Za-z_]/.test(c)) { const m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(s.slice(i)); const w = m[0].toLowerCase(); out.push(rules.WORDS.has(w) ? { t: "op", v: w } : { t: "name", v: w }); i += m[0].length; continue; }
      const two = s.slice(i, i + 2);
      if (["<=", ">=", "<>", "!=", "==", "&&", "||"].includes(two)) { out.push({ t: "op", v: { "!=": "<>", "==": "=", "&&": "and", "||": "or" }[two] || two }); i += 2; continue; }
      if ("+-*/%^()[],.<>=!".includes(c)) { out.push({ t: "op", v: c === "!" ? "not" : c }); i++; continue; }
      throw new Error(`“${c}” at ${i + 1} is not part of a rule`);
    }
    return out;
  },
  parse(src) {
    const key = String(src);
    if (rules._parsed.has(key)) return rules._parsed.get(key);
    const ts = rules.tokens(key);
    let i = 0;
    const peek = (v) => ts[i] && ts[i].t === "op" && ts[i].v === v, take = (v) => { if (!peek(v)) throw new Error(`“${v}” was looked for ${ts[i] ? `where “${ts[i].v}” is` : "at the end"}`); i++; };
    const expr = () => { let a = or(); while (peek("where")) { i++; a = { t: "where", a, test: or() }; } return a; };
    const or = () => { let a = and(); while (peek("or")) { i++; a = { t: "bin", op: "or", a, b: and() }; } return a; };
    const and = () => { let a = not(); while (peek("and")) { i++; a = { t: "bin", op: "and", a, b: not() }; } return a; };
    const not = () => { if (peek("not")) { i++; return { t: "not", a: not() }; } return cmp(); };
    const cmp = () => { const a = add(); for (const op of ["<=", ">=", "<>", "=", "<", ">"]) if (peek(op)) { i++; return { t: "bin", op, a, b: add() }; } return a; };
    const add = () => { let a = mul(); while (peek("+") || peek("-")) { const op = ts[i++].v; a = { t: "bin", op, a, b: mul() }; } return a; };
    const mul = () => { let a = pow(); while (peek("*") || peek("/") || peek("%")) { const op = ts[i++].v; a = { t: "bin", op, a, b: pow() }; } return a; };
    const pow = () => { const a = unary(); if (peek("^")) { i++; return { t: "bin", op: "^", a, b: pow() }; } return a; };
    const unary = () => { if (peek("-")) { i++; return { t: "neg", a: unary() }; } if (peek("+")) { i++; return unary(); } return post(); };
    const post = () => { let a = atom(); for (;;) { if (peek(".")) { i++; const n = ts[i++]; if (!n || n.t !== "name") throw new Error("a name was looked for after “.”"); a = { t: "get", a, n: n.v }; } else if (peek("[")) { i++; const at = expr(); take("]"); a = { t: "idx", a, at }; } else return a; } };
    const atom = () => {
      const x = ts[i++];
      if (!x) throw new Error("the rule ends too soon");
      if (x.t === "num" || x.t === "str") return { t: "lit", v: x.v };
      if (x.t === "op" && (x.v === "true" || x.v === "false")) return { t: "lit", v: x.v === "true" };
      if (x.t === "op" && x.v === "(") { const a = expr(); take(")"); return a; }
      if (x.t === "op" && x.v === "[") { const items = []; if (!peek("]")) { items.push(expr()); while (peek(",")) { i++; items.push(expr()); } } take("]"); return { t: "list", items }; }
      if (x.t === "name") {
        if (peek("(")) { i++; const args = []; if (!peek(")")) { args.push(expr()); while (peek(",")) { i++; args.push(expr()); } } take(")"); return { t: "call", f: x.v, args }; }
        return { t: "name", n: x.v };
      }
      throw new Error(`“${x.v}” cannot begin a part of a rule`);
    };
    const tree = expr();
    if (i < ts.length) throw new Error(`“${ts[i].v}” is left over at the end`);
    rules._parsed.set(key, tree);
    return tree;
  },
  check(src) { try { rules.parse(src); return ""; } catch (e) { return String(e.message || e); } },
  names(src) { return [...rules.namesOf(rules.parse(src))]; },
  namesOf(tree) { const out = new Set(), walk = (n) => { if (!n || typeof n !== "object") return; if (n.t === "name") out.add(n.n); for (const v of Object.values(n)) if (Array.isArray(v)) v.forEach(walk); else if (v && typeof v === "object") walk(v); }; walk(tree); return out; },
  // A name, from the thing in hand outward: its own field (what it points at, where it points), what is worked out of it, then outside.
  lookup(n, scope) {
    for (let at = scope; at; at = at.outer) {
      if (at.item && typeof at.item === "object" && !Array.isArray(at.item)) {
        if (n === "it" && !at.inner) return at.item;
        if (Object.prototype.hasOwnProperty.call(at.item, n)) { const l = scope.linked ? scope.linked(at.item, n) : undefined; return l !== undefined ? l : at.item[n]; }
        const w = scope.worked ? scope.worked(at.item, n) : undefined;
        if (w !== undefined) return w;
      }
      if (n === "dt" && at.dt !== undefined) return at.dt;
      if (at.names && Object.prototype.hasOwnProperty.call(at.names, n)) return at.names[n];
    }
    if (n === "it") for (let at = scope; at; at = at.outer) if (at.item && typeof at.item === "object") return at.item;
    throw new Error(`there is nothing called ${n}`);
  },
  field(x, n, scope) {
    // Nothing has nothing of anything: the field of what first(), last() or at() found none of is nothing too.
    if (x === "" || x == null) return "";
    if (Array.isArray(x)) return x.map((y) => rules.field(y, n, scope));
    if (x && typeof x === "object") { if (Object.prototype.hasOwnProperty.call(x, n)) { const l = scope.linked ? scope.linked(x, n) : undefined; return l !== undefined ? l : x[n]; } const w = scope.worked ? scope.worked(x, n) : undefined; if (w !== undefined) return w; }
    throw new Error(`${rules.text(x, scope)} has nothing called ${n}`);
  },
  within: (item, scope) => ({ item, outer: scope, linked: scope.linked, worked: scope.worked, hasWorked: scope.hasWorked, called: scope.called, index: scope.index }),
  // A thing of a list a rule reads one by one: its fields are names first, and "it" is still the thing the rule is of.
  among: (item, scope) => ({ item, outer: scope, linked: scope.linked, worked: scope.worked, hasWorked: scope.hasWorked, called: scope.called, index: scope.index, inner: true }),
  // The things of a list whose field is one given thing kept, or has it ("payments where paid_by = it", "payments where
  // has(for, it)"), found from an index of the list by that field. The index is made once for what the rules read of one
  // state (scope.index), as a database indexes a join, and each thing it finds is tested as the rule says. Only a thing with
  // an id is looked up so, for nothing else can be the same as it; null where the test is of any other shape, or what it is
  // given depends on the thing tested, and the list is then read one by one.
  indexed(n, list, scope) {
    const R = rules, t = n.test, cache = scope.index;
    if (!cache || !list.length || !list.every((x) => x && typeof x === "object" && !Array.isArray(x))) return null;
    const own = (f) => list.every((x) => Object.prototype.hasOwnProperty.call(x, f));
    let field = "", given = null, many = false;
    if (t.t === "bin" && t.op === "=") {
      if (t.a.t === "name" && t.a.n !== "it" && own(t.a.n)) { field = t.a.n; given = t.b; } else if (t.b.t === "name" && t.b.n !== "it" && own(t.b.n)) { field = t.b.n; given = t.a; }
    } else if (t.t === "call" && t.f === "has" && t.args.length === 2 && t.args[0].t === "name" && t.args[0].n !== "it" && own(t.args[0].n)) { field = t.args[0].n; given = t.args[1]; many = true; }
    if (!field) return null;
    let of = cache.get(list); if (!of) cache.set(list, (of = new Map()));
    if (!of.has(given)) {
      // What it is given is the same for every thing tested where it reads nothing of them: no field, and nothing worked out of them.
      const names = [...R.namesOf(given)].filter((m) => m !== "it" && m !== "dt");
      of.set(given, (!scope.worked || scope.hasWorked) && names.every((m) => list.every((x) => !Object.prototype.hasOwnProperty.call(x, m) && !(scope.hasWorked && scope.hasWorked(x, m)))));
    }
    if (!of.get(given)) return null;
    const g = R.run(given, R.among(list[0], scope));
    if (!g || typeof g !== "object" || Array.isArray(g) || !("id" in g)) return null;
    const by = `${many ? "has" : "is"}:${field}`;
    if (!of.has(by)) {
      const ids = new Map(), loose = [];
      list.forEach((x, i) => {
        const seen = new Set();
        for (const v of many ? R.list(R.lookup(field, R.among(x, scope))) : [R.lookup(field, R.among(x, scope))]) {
          if (v && typeof v === "object" && !Array.isArray(v) && "id" in v) { const id = String(v.id); if (!seen.has(id)) { seen.add(id); if (!ids.has(id)) ids.set(id, []); ids.get(id).push(i); } }
          else if (v && typeof v === "object") { if (!seen.has(loose)) { seen.add(loose); loose.push(i); } }
        }
      });
      of.set(by, { ids, loose });
    }
    const { ids, loose } = of.get(by), at = [...new Set([...(ids.get(String(g.id)) || []), ...loose])].sort((a, b) => a - b);
    return at.map((i) => list[i]).filter((x) => R.truth(R.run(t, R.among(x, scope))));
  },
  num(v) { if (typeof v === "boolean") return v ? 1 : 0; if (v === "" || v == null) return 0; const n = Number(v); return Number.isFinite(n) ? n : NaN; },
  truth: (v) => (Array.isArray(v) ? v.length > 0 : !!v && v !== "0"),
  same(a, b) { if (typeof a === "number" || typeof b === "number") return rules.num(a) === rules.num(b); if (typeof a === "string" && typeof b === "string") return a.trim().toLowerCase() === b.trim().toLowerCase(); if (a && b && typeof a === "object" && typeof b === "object") { if (a === b) return true; if ("id" in a && "id" in b && String(a.id) !== String(b.id)) return false; return JSON.stringify(a) === JSON.stringify(b); } return a === b || (a == null && b === "") || (a === "" && b == null); },
  text(v, scope) {
    if (v == null) return "";
    if (Array.isArray(v)) return v.map((x) => rules.text(x, scope)).filter((x) => x !== "").join(", ");
    if (typeof v === "object") return scope && scope.called ? String(scope.called(v) ?? "") : String(v.name ?? v.id ?? "");
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (typeof v === "number") return String(Math.round(v * 100) / 100);
    return String(v);
  },
  list(v) { if (Array.isArray(v)) return v; if (v == null || v === "") return []; return [v]; },
  value(src, scope = {}) { return rules.run(rules.parse(src), scope); },
  run(n, scope) {
    const R = rules, go = (x) => R.run(x, scope);
    switch (n.t) {
      case "lit": return n.v;
      case "list": return n.items.map(go);
      case "name": return R.lookup(n.n, scope);
      case "get": return R.field(go(n.a), n.n, scope);
      case "idx": { const a = go(n.a), at = go(n.at); return Array.isArray(a) ? a[Math.floor(R.num(at))] : a && typeof a === "object" ? a[R.key(at)] : undefined; }
      case "where": { const a = R.list(go(n.a)); return R.indexed(n, a, scope) || a.filter((x) => R.truth(R.run(n.test, R.among(x, scope)))); }
      case "not": return !R.truth(go(n.a));
      case "neg": return -R.num(go(n.a));
      case "bin": {
        if (n.op === "and") return R.truth(go(n.a)) && R.truth(go(n.b));
        if (n.op === "or") return R.truth(go(n.a)) || R.truth(go(n.b));
        const a = go(n.a), b = go(n.b);
        if (n.op === "=") return R.same(a, b);
        if (n.op === "<>") return !R.same(a, b);
        if (["<", ">", "<=", ">="].includes(n.op)) { const both = typeof a === "string" && typeof b === "string" && !(Number.isFinite(Number(a)) && Number.isFinite(Number(b))); const x = both ? a : R.num(a), y = both ? b : R.num(b); return n.op === "<" ? x < y : n.op === ">" ? x > y : n.op === "<=" ? x <= y : x >= y; }
        if (n.op === "+" && (typeof a === "string" || typeof b === "string")) return R.text(a, scope) + R.text(b, scope);
        if (n.op === "+" && Array.isArray(a)) return a.concat(R.list(b));
        const x = R.num(a), y = R.num(b);
        return n.op === "+" ? x + y : n.op === "-" ? x - y : n.op === "*" ? x * y : n.op === "/" ? (y === 0 ? 0 : x / y) : n.op === "%" ? (y === 0 ? 0 : ((x % y) + y) % y) : x ** y;
      }
      case "call": return R.call(n.f, n.args, scope);
    }
    throw new Error("a part of a rule could not be read");
  },
  // Functions that read each thing of a list by what is given after it, or only one side of a test, take what they are given unread.
  call(f, args, scope) {
    const R = rules, go = (x) => R.run(x, scope), each = (list, by) => (by ? list.map((x) => R.run(by, R.among(x, scope))) : list);
    const nums = (v) => R.list(v).flat().map(R.num).filter(Number.isFinite);
    switch (f) {
      case "if": return R.truth(go(args[0])) ? (args[1] ? go(args[1]) : "") : (args[2] ? go(args[2]) : "");
      case "sum": return nums(each(R.list(go(args[0])), args[1])).reduce((a, b) => a + b, 0);
      case "avg": { const v = nums(each(R.list(go(args[0])), args[1])); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0; }
      case "count": { const l = R.list(go(args[0])); return args[1] ? l.filter((x) => R.truth(R.run(args[1], R.among(x, scope)))).length : l.length; }
      case "min": case "max": {
        const first = go(args[0]), v = args.length > 1 && !Array.isArray(first) ? nums(args.map(go)) : nums(each(R.list(first), args[1]));
        return v.length ? (f === "min" ? Math.min(...v) : Math.max(...v)) : 0;
      }
      case "any": { const l = R.list(go(args[0])); return args[1] ? l.some((x) => R.truth(R.run(args[1], R.among(x, scope)))) : l.some(R.truth); }
      case "all": { const l = R.list(go(args[0])); return args[1] ? l.every((x) => R.truth(R.run(args[1], R.among(x, scope)))) : l.every(R.truth); }
      case "each": return each(R.list(go(args[0])), args[1]);
      case "names": return each(R.list(go(args[0])), args[1]).map((x) => R.text(x, scope)).filter((x) => x !== "").join(", ");
      case "first": case "last": { let l = R.list(go(args[0])); if (args[1]) l = l.filter((x) => R.truth(R.run(args[1], R.among(x, scope)))); return (f === "first" ? l[0] : l[l.length - 1]) ?? ""; }
      case "sort": {
        const l = R.list(go(args[0])).slice(), by = l.map((x) => (args[1] ? R.run(args[1], R.among(x, scope)) : x)), down = args[2] ? /^down|^most|^high/i.test(R.text(go(args[2]))) : false;
        const order = l.map((x, i) => i).sort((i, j) => { const a = by[i], b = by[j], d = typeof a === "number" && typeof b === "number" ? a - b : String(a ?? "").localeCompare(String(b ?? ""), undefined, { numeric: true }); return down ? -d : d; });
        return order.map((i) => l[i]);
      }
      case "settle": {
        const l = R.list(go(args[0])), owed = new Map();
        for (const x of l) { const at = R.among(x, scope), who = R.text(args[1] ? R.run(args[1], at) : x, scope), amount = R.num(args[2] ? R.run(args[2], at) : 0); owed.set(who, (owed.get(who) || 0) + amount); }
        const cents = [...owed].map(([who, a]) => [who, Math.round(a * 100)]), up = cents.filter(([, a]) => a > 0), down = cents.filter(([, a]) => a < 0).map(([w, a]) => [w, -a]), out = [];
        while (up.length && down.length) {
          up.sort((a, b) => b[1] - a[1]); down.sort((a, b) => b[1] - a[1]);
          const give = Math.min(up[0][1], down[0][1]);
          out.push({ from: down[0][0], to: up[0][0], amount: give / 100 });
          up[0][1] -= give; down[0][1] -= give;
          if (!up[0][1]) up.shift(); if (down.length && !down[0][1]) down.shift();
        }
        return out;
      }
    }
    const v = args.map(go);
    switch (f) {
      case "round": { const k = 10 ** Math.floor(R.num(v[1] ?? 0)); return Math.round(R.num(v[0]) * k) / k; }
      case "fixed": return R.num(v[0]).toFixed(Math.max(0, Math.min(6, Math.floor(R.num(v[1] ?? 2)))));
      case "money": { const x = R.num(v[0]); return `${x < 0 ? "-" : ""}${v[1] == null ? "$" : R.text(v[1])}${Math.abs(x).toFixed(2)}`; }
      case "abs": return Math.abs(R.num(v[0]));
      case "sqrt": return Math.sqrt(Math.max(0, R.num(v[0])));
      case "floor": return Math.floor(R.num(v[0]));
      case "ceil": return Math.ceil(R.num(v[0]));
      case "at": { const l = R.list(v[0]); const i = Math.floor(R.num(v[1])); return l[((i % l.length) + l.length) % l.length] ?? ""; }
      case "has": return R.list(v[0]).some((x) => R.same(x, v[1]));
      case "shares": return R.list(v[0]).some((x) => R.list(v[1]).some((y) => R.same(x, y)));
      case "common": return R.list(v[0]).filter((x) => R.list(v[1]).some((y) => R.same(x, y)));
      case "without": return R.list(v[0]).filter((x) => !R.list(v[1]).some((y) => R.same(x, y)));
      case "unique": { const out = []; for (const x of R.list(v[0]).flat()) if (!out.some((y) => R.same(x, y))) out.push(x); return out; }
      case "join": return R.list(v[0]).map((x) => R.text(x, scope)).filter((x) => x !== "").join(v[1] == null ? ", " : R.text(v[1]));
      case "lower": return R.text(v[0], scope).toLowerCase();
      case "upper": return R.text(v[0], scope).toUpperCase();
      case "contains": return R.text(v[0], scope).toLowerCase().includes(R.text(v[1], scope).toLowerCase());
      case "text": return R.text(v[0], scope);
      case "number": return R.num(v[0]);
      case "today": return dates.today();
      case "now": { const d = new Date(); return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; }
      case "days": return dates.valid(String(v[0])) && dates.valid(String(v[1])) ? dates.between(String(v[0]), String(v[1])) : 0;
      case "add_days": return dates.valid(String(v[0])) ? dates.add(String(v[0]), Math.round(R.num(v[1]))) : "";
      case "weekday": return dates.valid(String(v[0])) ? dates.weekday(String(v[0])) : -1;
      case "within": {
        const d = String(v[0] ?? ""), span = R.text(v[1]).toLowerCase(), today = dates.today();
        if (!dates.valid(d)) return false;
        const monday = dates.add(today, -((dates.weekday(today) + 6) % 7));
        if (span === "today") return d === today;
        if (span === "this week") return d >= monday && d <= dates.add(monday, 6);
        if (span === "last week") return d >= dates.add(monday, -7) && d < monday;
        if (span === "this month") return d.slice(0, 7) === today.slice(0, 7);
        if (span === "last month") return d.slice(0, 7) === dates.add(today.slice(0, 7) + "-01", -1).slice(0, 7);
        throw new Error(`“${span}” is no span of days a rule knows`);
      }
      case "clock": return clock.show(R.num(v[0]));
    }
    throw new Error(`there is no ${f}() for a rule`);
  },
  say(words, scope) { return String(words ?? "").replace(/\{([^{}]+)\}/g, (_, src) => rules.text(rules.value(src, scope), scope)); },
};
//? rules.value("2 * (3 + x) ^ 2", { names: { x: 1 } }) === 32 && rules.value("if(people > 0, bill / people, 0)", { names: { people: 0, bill: 9 } }) === 0
//? rules.value("count(guests where shares(cannot_eat, ingredients))", { names: { guests: [{ cannot_eat: ["nuts"] }, { cannot_eat: ["fish"] }] }, item: { ingredients: ["Fish", "rice"] } }) === 1
//? rules.value("sum(runs where distance > 5, distance)", { names: { runs: [{ distance: 3 }, { distance: 6 }, { distance: 10 }] } }) === 16 && rules.value("runs.distance", { names: { runs: [{ distance: 3 }] } })[0] === 3
//? JSON.stringify(rules.value("settle(paid, who, amount)", { names: { paid: [{ who: "Ann", amount: 20 }, { who: "Bo", amount: -15 }, { who: "Cy", amount: -5 }] } })) === JSON.stringify([{ from: "Bo", to: "Ann", amount: 15 }, { from: "Cy", to: "Ann", amount: 5 }])
//? rules.say("You turned this off at {off_at}.", { names: { off_at: "09:14" } }) === "You turned this off at 09:14." && rules.check("1 +") !== "" && rules.check("a where b = 'x'") === ""
//? (() => { try { rules.value("nothing_here", {}); return false; } catch (e) { return /nothing called nothing_here/.test(e.message); } })()

//# engine: one engine for any app made of things kept, values put in, what is worked out from them, what doing something changes, time passing, and the words they choose: a settings page, a planner, a tally, a stepped walk through something, a piece that answers what is done to it. What is kept, and how each thing is added, changed, found and shown, is the records piece's; the rest is this one's
//  needs: records, rules, dates, clock
//  The program's own functions, each a line: initial() { return engine.begin(this.made()); }  kept() { return this.made(); }  update(s, e) { engine.step(s, e, this); }  view(s, ui) { return engine.view(s, ui, this); }  derived(s) { return engine.derived(s, this); }  and ticks: 10 where any rule is every
//  made() returns { values: [{ name, kind: "number|money|percent|whole number|words|long words|choice|yes or no|date", start, least, most, step, choices: [...], unit, shown: "input|slider|toggle|choice|kept" (kept is not shown), shown_if: rule, says }], kinds: [as records keeps them; a field may also be "one <Name>", "many <Many name>" or "many words"], figures: [as records counts them], worked: [{ name, of: "" or the many name of a kind (then it is worked out of each of them), sum: rule, kind, unit, tone: "good|bad|warm", shown }], when: [{ done: "the words on a button" | changed: "the name of a value" | every: true (each moment, with dt), if: rule, set: { name: rule }, in: "the many name of a kind", where: rule (then set is of each of them it holds of), add: { kind: many name, values: { field: rule } }, says: "words with {rule} in them" }], words: [{ if: rule, says: "words with {rule}", under: "a heading" }] }
//  Rules are the rules piece's: names are keys, a value by its name, each kind's things by its many name, what is worked out by its name. engine.value(s, program, rule, item) works one out; engine.buttons(made) the words of every button.
const engine = {
  key: (name) => rules.key(name),
  made: (program) => (program.made ? program.made() : program.kept()),
  begin(c) {
    const s = (c.kinds || []).length ? records.begin(c) : { next: 1, open: null, said: "" };
    s.values = {};
    for (const v of c.values || []) s.values[engine.key(v.name)] = engine.start(v);
    return s;
  },
  start: (v) => (v.start !== undefined && v.start !== null ? v.start : v.kind === "yes or no" ? false : ["number", "money", "percent", "whole number"].includes(v.kind) ? 0 : v.kind === "choice" ? ((v.choices || [])[0] ?? "") : ""),
  // The kind each thing kept is of, and the field of it a key names.
  kindOf(s, c, item) { for (const k of c.kinds || []) if ((s[engine.key(k.many)] || []).includes(item)) return k; return null; },
  // What the rules read of one state. Each thing's kind and each id are found once, and what a field points at and what is
  // worked out of a thing are worked out once: the state does not change while it is read.
  scope(s, c, more) {
    const names = { ...(s.values || {}) }, kindOfThing = new Map(), byId = new Map();
    for (const k of c.kinds || []) {
      const list = s[engine.key(k.many)] || [], ids = new Map();
      names[engine.key(k.many)] = list;
      for (const item of list) { if (!kindOfThing.has(item)) kindOfThing.set(item, k); if (!ids.has(String(item.id))) ids.set(String(item.id), item); }
      byId.set(engine.key(k.many), ids);
    }
    const kindOf = (item) => kindOfThing.get(item) || null, busy = new Set(), had = new Map();
    const workedOf = new Map((c.kinds || []).map((k) => [k, new Set((c.worked || []).filter((w) => w.of && (w.of === k.many || w.of === k.name)).map((w) => engine.key(w.name)))]));
    const remembered = (item, key, work) => {
      let of = had.get(item); if (!of) had.set(item, (of = new Map()));
      if (!of.has(key)) { const v = work(); if (v === undefined) return v; of.set(key, v); }
      return of.get(key);
    };
    const scope = {
      names, ...more, index: new Map(),
      hasWorked: (item, key) => { const k = kindOf(item); return !!k && workedOf.get(k).has(key); },
      called: (item) => { const k = kindOf(item); return k ? item[engine.key(records.title(k).name)] : item.name ?? item.from ?? ""; },
      linked: (item, key) => {
        const k = kindOf(item); if (!k) return undefined;
        return remembered(item, `>${key}`, () => {
          const f = (k.fields || []).find((x) => engine.key(x.name) === key), p = f && records.points(c, f); if (!p) return undefined;
          const ids = byId.get(engine.key(p.k.many)) || new Map(), found = [].concat(item[key] ?? []).map((id) => ids.get(String(id))).filter(Boolean);
          return p.many ? found : found[0] || "";
        });
      },
      worked: (item, key) => {
        const k = kindOf(item); if (!k) return undefined;
        const w = (c.worked || []).find((x) => engine.key(x.name) === key && x.of && (x.of === k.many || x.of === k.name)); if (!w) return undefined;
        return remembered(item, `=${key}`, () => {
          const mark = `${k.many}:${item.id}:${key}`; if (busy.has(mark)) throw new Error(`${w.name} is worked out from itself`);
          busy.add(mark); try { return rules.value(w.sum, rules.within(item, scope)); } finally { busy.delete(mark); }
        });
      },
    };
    // What is worked out of the whole, each in turn, so that one may use those before it.
    for (const w of (c.worked || []).filter((x) => !x.of)) { try { names[engine.key(w.name)] = rules.value(w.sum, scope); } catch (e) { names[engine.key(w.name)] = ""; scope.wrong = scope.wrong || `${w.name}: ${e.message}`; } }
    return scope;
  },
  value(s, program, rule, item) { const c = engine.made(program), scope = engine.scope(s, c); return rules.value(rule, item ? rules.within(item, scope) : scope); },
  derived(s, program) {
    const c = engine.made(program), out = (c.kinds || []).length ? records.derived(s, { ...program, kept: () => c }) : {}, scope = engine.scope(s, c);
    for (const w of (c.worked || []).filter((x) => !x.of)) out[w.name] = scope.names[engine.key(w.name)];
    return out;
  },
  buttons: (c) => [...new Set((c.when || []).filter((w) => w.done).map((w) => String(w.done)))],
  // What a value put in holds, as its kind has it.
  held(v, x) {
    if (v.kind === "yes or no") return x === true || x === "true" || x === 1;
    if (["number", "money", "percent", "whole number"].includes(v.kind)) { if (x === "" || x == null) return ""; let n = Number(x); if (!Number.isFinite(n)) return ""; if (v.kind === "whole number") n = Math.round(n); if (v.least != null) n = Math.max(v.least, n); if (v.most != null) n = Math.min(v.most, n); return n; }
    return x == null ? "" : String(x);
  },
  // Each rule that what was done calls for, all of it worked out from the state as it was, and then put in.
  apply(s, c, these, more) {
    for (const w of these) {
      const scope = engine.scope(s, c, more);
      if (w.if && !rules.truth(rules.value(w.if, scope))) continue;
      if (w.in) {
        const k = records.kind(c, w.in), list = s[engine.key(k.many)] || [];
        const hit = list.filter((r) => !w.where || rules.truth(rules.value(w.where, rules.within(r, scope))));
        const sets = hit.map((r) => [r, Object.entries(w.set || {}).map(([n, rule]) => [engine.key(n), rules.value(rule, rules.within(r, scope))])]);
        for (const [r, pairs] of sets) for (const [n, v] of pairs) r[n] = v;
      } else {
        const pairs = Object.entries(w.set || {}).map(([n, rule]) => [engine.key(n), rules.value(rule, scope)]);
        for (const [n, v] of pairs) { const def = (c.values || []).find((x) => engine.key(x.name) === n); s.values[n] = def ? engine.held(def, v) : v; }
      }
      if (w.add && w.add.kind) {
        const k = records.kind(c, w.add.kind), list = s[engine.key(k.many)] || (s[engine.key(k.many)] = []), row = { id: s.next || 1 };
        for (const f of k.fields || []) row[engine.key(f.name)] = Object.prototype.hasOwnProperty.call(w.add.values || {}, f.name) ? rules.value(w.add.values[f.name], scope) : f.kind === "yes or no" ? false : "";
        list.push(row); s.next = (s.next || 1) + 1;
      }
      if (w.says) s.said = rules.say(w.says, engine.scope(s, c, more));
    }
  },
  step(s, e, program) {
    const c = engine.made(program);
    if (e.type === "input" && String(e.name || "").startsWith("value:")) {
      const n = String(e.name).slice(6), def = (c.values || []).find((x) => engine.key(x.name) === n);
      if (!def) return;
      s.values[n] = engine.held(def, e.value); s.said = "";
      engine.apply(s, c, (c.when || []).filter((w) => w.changed && engine.key(w.changed) === n));
      return;
    }
    if (e.type === "do" && e.name === "when") { s.said = ""; engine.apply(s, c, (c.when || []).filter((w) => w.done && String(w.done) === String(e.value))); return; }
    if (e.type === "tick") { engine.apply(s, c, (c.when || []).filter((w) => w.every), { dt: Number(e.dt) || 0 }); return; }
    if ((c.kinds || []).length) records.step(s, e, { ...program, kept: () => c });
  },
  // What a value is, as it is shown.
  shown(w, v, scope) {
    if (Array.isArray(v)) return v.map((x) => rules.text(x, scope)).filter(Boolean).join(", ");
    if (v === "" || v == null) return "";
    if (w.kind === "money") return `${Number(v) < 0 ? "-" : ""}${w.unit || "$"}${Math.abs(Number(v)).toFixed(2)}`;
    if (w.kind === "percent") return `${Math.round(Number(v) * 10) / 10}%`;
    if (typeof v === "number") return `${Math.round(v * 100) / 100}${w.unit ? " " + w.unit : ""}`;
    return rules.text(v, scope);
  },
  control(ui, v, x) {
    const n = `value:${engine.key(v.name)}`, how = v.shown || (v.kind === "yes or no" ? "toggle" : v.kind === "choice" ? "choice" : v.least != null && v.most != null ? "slider" : "input");
    if (how === "toggle") return ui.check(v.name, n, !!x);
    if (how === "choice") return ui.select(v.name, n, x, v.choices || []);
    if (how === "slider") return ui.slider(`${v.name}${v.unit ? `, in ${v.unit}` : ""}`, n, x === "" ? v.least : x, { min: v.least, max: v.most, step: v.step ?? (v.kind === "whole number" ? 1 : "any") });
    if (["number", "money", "percent", "whole number"].includes(v.kind)) return ui.number(`${v.name}${v.unit ? `, in ${v.unit}` : ""}`, n, x, { min: v.least ?? undefined, max: v.most ?? undefined, step: v.step ?? (v.kind === "whole number" ? 1 : "any") });
    if (v.kind === "long words") return ui.area(v.name, n, x, { rows: 3 });
    if (v.kind === "date") return ui.date(v.name, n, x);
    return ui.input(v.name, n, x);
  },
  // What the engine shows beside what is kept: what is worked out of the whole, the words the rules choose, what is put in, and what can be done.
  parts(s, ui, c, scope = engine.scope(s, c)) {
    const out = [];
    const stats = (c.worked || []).filter((w) => !w.of && w.shown !== false).map((w) => ui.stat(w.name, engine.shown(w, scope.names[engine.key(w.name)], scope)));
    if (stats.length) out.push(ui.grid(...stats));
    const lines = new Map();
    for (const w of c.words || []) { let on = true; try { on = !w.if || rules.truth(rules.value(w.if, scope)); } catch (e) { on = false; } if (!on) continue; let said; try { said = rules.say(w.says, scope); } catch (e) { said = ""; } if (said) { const under = w.under || ""; if (!lines.has(under)) lines.set(under, []); lines.get(under).push(said); } }
    for (const [under, said] of lines) out.push(ui.card(...(under ? [ui.heading(under)] : []), ...said.map((x) => ui.text(x))));
    const put = (c.values || []).filter((v) => v.shown !== "kept").filter((v) => { try { return !v.shown_if || rules.truth(rules.value(v.shown_if, scope)); } catch (e) { return true; } });
    if (put.length) out.push(ui.card(...put.flatMap((v) => [engine.control(ui, v, s.values[engine.key(v.name)]), ...(v.says ? [ui.note(rules.say(v.says, scope))] : [])])));
    const buttons = engine.buttons(c).map((label) => { const these = (c.when || []).filter((w) => String(w.done) === label); let can = true; try { can = these.some((w) => !w.if || rules.truth(rules.value(w.if, scope))); } catch (e) { can = true; } return ui.button(label, "when", label, { tone: "primary", disabled: !can }); });
    if (buttons.length) out.push(ui.row(...buttons));
    if (scope.wrong) out.push(ui.badge(scope.wrong, "bad"));
    return out;
  },
  view(s, ui, program) {
    const c = engine.made(program), scope = engine.scope(s, c);
    const noted = (st, many, r) => (c.worked || []).filter((w) => w.of && (w.of === many || records.kind(c, w.of).many === many) && w.shown !== false).map((w) => {
      let v; try { v = st === s ? scope.worked(r, engine.key(w.name)) : rules.value(w.sum, rules.within(r, engine.scope(st, c))); } catch (e) { return null; }
      if (v === undefined) return null;
      if (w.kind === "yes or no") return v ? [w.name, w.tone || "warm"] : null;
      const said = engine.shown(w, v, scope); return said ? [`${w.name}: ${said}`, w.tone || ""] : null;
    }).filter(Boolean).concat(program.noted ? program.noted(st, many, r) || [] : []);
    if ((c.kinds || []).length) return records.view(s, ui, { ...program, kept: () => c, noted, more: (st, u) => [...engine.parts(st, u, c, st === s ? scope : undefined), ...(program.more ? [].concat(program.more(st, u) || []) : [])] });
    return ui.column(...engine.parts(s, ui, c, scope), ui.toast(s.said, "good"));
  },
};
//? (() => { const c = { values: [{ name: "Retry", kind: "yes or no", start: true, shown_if: "off_at = ''" }, { name: "Off at", kind: "words", shown: "kept" }], when: [{ changed: "Retry", if: "not retry and off_at = ''", set: { off_at: "'09:14'" } }], words: [{ if: "off_at <> ''", says: "You turned this off at {off_at}." }] }, P = { made: () => c }, s = engine.begin(c); engine.step(s, { type: "input", name: "value:retry", value: false }, P); engine.step(s, { type: "input", name: "value:retry", value: true }, P); return s.values.off_at === "09:14" && s.values.retry === true; })()
//? (() => { const c = { kinds: [{ name: "Guest", many: "Guests", fields: [{ name: "Name", kind: "words" }, { name: "Cannot eat", kind: "many words" }] }, { name: "Dish", many: "Dishes", fields: [{ name: "Name", kind: "words" }, { name: "Ingredients", kind: "many words" }] }], worked: [{ name: "Not for", of: "Dishes", sum: "names(guests where shares(cannot_eat, ingredients))", tone: "bad" }] }, P = { made: () => c }, s = engine.begin(c); s.guests.push({ id: 1, name: "Ann", cannot_eat: ["nuts"] }); s.dishes.push({ id: 2, name: "Satay", ingredients: ["chicken", "Nuts"] }); return engine.value(s, P, "not_for", s.dishes[0]) === "Ann"; })()
//? (() => { const c = { values: [{ name: "Step", kind: "whole number", shown: "kept" }], kinds: [{ name: "Stage", many: "Stages", fields: [{ name: "Name", kind: "words" }] }], when: [{ done: "Next", set: { step: "(step + 1) % count(stages)" } }], words: [{ says: "Now: {at(stages, step).name}" }] }, P = { made: () => c }, s = engine.begin(c); s.stages.push({ id: 1, name: "Fetch" }, { id: 2, name: "Decode" }); engine.step(s, { type: "do", name: "when", value: "Next" }, P); engine.step(s, { type: "do", name: "when", value: "Next" }, P); return s.values.step === 0 && engine.value(s, P, "at(stages, step + 1).name") === "Decode"; })()
//? (() => { const c = { values: [{ name: "Held", kind: "number", shown: "kept" }], when: [{ every: true, set: { held: "held + dt" } }] }, P = { made: () => c }, s = engine.begin(c); for (let i = 0; i < 5; i++) engine.step(s, { type: "tick", dt: 0.1 }, P); return Math.abs(s.values.held - 0.5) < 1e-9; })()
//? (() => { const c = { kinds: [{ name: "Cell", many: "Cells", fields: [{ name: "Address", kind: "number" }, { name: "Value", kind: "number" }] }], values: [{ name: "Acc", kind: "number", start: 7 }, { name: "At", kind: "number", start: 1 }], when: [{ done: "Store", in: "Cells", where: "address = at", set: { value: "acc" } }] }, P = { made: () => c }, s = engine.begin(c); s.cells.push({ id: 1, address: 0, value: 0 }, { id: 2, address: 1, value: 0 }); engine.step(s, { type: "do", name: "when", value: "Store" }, P); return s.cells[1].value === 7 && s.cells[0].value === 0; })()
//? (() => { const c = { kinds: [{ name: "Person", many: "People", fields: [{ name: "Name", kind: "words" }] }, { name: "Payment", many: "Payments", fields: [{ name: "Paid by", kind: "one Person" }, { name: "Amount", kind: "money" }, { name: "For", kind: "many People" }] }], worked: [{ name: "Owed", of: "People", sum: "sum(payments where paid_by = it, amount) - sum(payments where has(for, it), amount / count(for))" }] }, s = engine.begin(c); s.people.push({ id: 1, name: "Ann" }, { id: "b", name: "Bo" }); s.payments.push({ id: 1, paid_by: 1, amount: 30, for: [1, "b", 9] }, { id: 2, paid_by: "b", amount: 10, for: ["b"] }, { id: 3, paid_by: 7, amount: 5, for: [] }); const fast = engine.scope(s, c), keep = rules.indexed; rules.indexed = () => null; const plain = engine.scope(s, c), want = s.people.map((p) => plain.worked(p, "owed")); rules.indexed = keep; return want.join() === s.people.map((p) => fast.worked(p, "owed")).join() && want[0] === 15 && want[1] === -15 && fast.index.size > 0 && engine.value(s, { made: () => c }, "first(payments where amount > 99).paid_by") === ""; })()
