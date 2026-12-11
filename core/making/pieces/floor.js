//# floor: the floor her mind computes on (core/cognition/the_floor_she_stands_on.py), run in the page, so a rule, a condition or a sum written as a floor term means the same in what she made as in her mind
//  floor.run(term, given = [], fuel = 200000) -> its value: a number, floor.NOTHING, a pair, or a function; a term is as her mind writes it down, { head, value, parts }, its heads floor.SIGNATURE. Throws where it is stuck, where it takes more than ``fuel`` steps, or where a number goes past what the page holds exactly.
//  floor.value(x) -> what plain data is on the floor: a number as it is, true 1 and false 0, null nothing, an array a list.  floor.plain(v) -> back: a list an array, nothing null, any other pair [first, second], a function "a function".
//  floor.holds(term, given, fuel) -> whether a term that says yes or no says yes (anything but 0 and nothing).  floor.t(head, ...parts), floor.n(k), floor.v(i): terms written by hand.
//  It is her mind's machine, step for step: the same heads in the same order, arguments taken before a function is applied, division and what is left over rounded down as her mind rounds them. tests/test_the_floor_is_the_same_in_a_page.py runs every term up to a size in both and compares.
const floor = (() => {
  const SIGNATURE = ["a number", "nothing", "a pair", "the first of", "the second of", "is it a pair", "the one it was given", "given a thing", "of", "if", "plus", "minus", "times", "over", "left over", "below", "same as", "as it is written"];
  const PARTS = { "a number": 0, nothing: 0, "a pair": 2, "the first of": 1, "the second of": 1, "is it a pair": 1, "the one it was given": 0, "given a thing": 1, of: 2, if: 3, "as it is written": 1, plus: 2, minus: 2, times: 2, over: 2, "left over": 2, below: 2, "same as": 2 };
  const NOTHING = Object.freeze({ nothing: true });
  class Pair { constructor(first, second) { this.first = first; this.second = second; } }
  class Closure { constructor(body, env) { this.body = body; this.env = env; } }
  const stuck = (why) => { const e = new Error(why); e.floor = "stuck"; return e; };
  const exact = (v) => { if (!Number.isSafeInteger(v)) { const e = new Error("a number went past what the page holds exactly"); e.floor = "too large"; throw e; } return v === 0 ? 0 : v; };
  const int = (v, what) => { if (typeof v !== "number") throw stuck(`${what} wanted a number`); return v; };
  const pairOf = (v, what) => { if (!(v instanceof Pair)) throw stuck(`${what} wanted a pair`); return v; };
  // Division and what is left over rounded down, as her mind's are, exactly for every number the page holds.
  const divmod = (a, b, what) => { if (b === 0) throw stuck(what === "over" ? "nothing goes into nothing" : "nothing is left over from nothing"); let r = a % b, q = (a - r) / b; if (r !== 0 && (r < 0) !== (b < 0)) { q -= 1; r += b; } return [q, r]; };
  const ARITH = { plus: (a, b) => a + b, minus: (a, b) => a - b, times: (a, b) => a * b, over: (a, b) => divmod(a, b, "over")[0], "left over": (a, b) => divmod(a, b, "left over")[1], below: (a, b) => (a < b ? 1 : 0), "same as": (a, b) => (a === b ? 1 : 0) };
  const list = (values) => { let made = NOTHING; for (let i = values.length - 1; i >= 0; i--) made = new Pair(values[i], made); return made; };
  function encode(code) {
    const pending = [[code, false]], out = [];
    while (pending.length) {
      const [term, back] = pending.pop(), parts = term.parts || [];
      if (back) { const got = parts.length ? out.splice(out.length - parts.length) : []; out.push(new Pair(SIGNATURE.indexOf(term.head), new Pair(exact(Math.trunc(Number(term.value || 0))), list(got)))); continue; }
      if (!(term.head in PARTS)) throw stuck(`nothing on the floor called ${term.head}`);
      pending.push([term, true]); for (let i = parts.length - 1; i >= 0; i--) pending.push([parts[i], false]);
    }
    return out[0];
  }
  function run(code, given = [], fuel = 200000) {
    let here = code, scope = given.slice(), value = null, back = false, used = 0;
    const stack = [];
    for (;;) {
      if (++used > fuel) { const e = new Error(`more than ${fuel} steps`); e.floor = "out of fuel"; throw e; }
      if (!back) {
        const head = here.head, parts = here.parts || [];
        if (head === "a number") { value = exact(Math.trunc(Number(here.value || 0))); back = true; }
        else if (head === "nothing") { value = NOTHING; back = true; }
        else if (head === "the one it was given") { const k = Math.trunc(Number(here.value || 0)); if (!(k >= 0 && k < scope.length)) throw stuck(`nothing was given at #${k}`); value = scope[k]; back = true; }
        else if (head === "given a thing") { value = new Closure(parts[0], scope); back = true; }
        else if (head === "as it is written") { value = encode(parts[0]); back = true; }
        else if (head === "of") { stack.push(["call", parts[1], scope]); here = parts[0]; }
        else if (head === "if") { stack.push(["branch", parts[1], parts[2], scope]); here = parts[0]; }
        else if (head === "a pair") { stack.push(["left", parts[1], scope]); here = parts[0]; }
        else if (head === "the first of" || head === "the second of" || head === "is it a pair") { stack.push([head]); here = parts[0]; }
        else if (head in ARITH) { stack.push(["arith", head, parts[1], scope]); here = parts[0]; }
        else throw stuck(`nothing on the floor called ${head}`);
        continue;
      }
      if (!stack.length) return value;
      const f = stack.pop();
      if (f[0] === "call") { stack.push(["apply", value]); here = f[1]; scope = f[2]; back = false; }
      else if (f[0] === "apply") { if (!(f[1] instanceof Closure)) throw stuck("asked something that is not a function to be one"); here = f[1].body; scope = [value, ...f[1].env]; back = false; }
      else if (f[0] === "branch") { here = int(value, "a branch") ? f[1] : f[2]; scope = f[3]; back = false; }
      else if (f[0] === "left") { stack.push(["right", value]); here = f[1]; scope = f[2]; back = false; }
      else if (f[0] === "right") value = new Pair(f[1], value);
      else if (f[0] === "the first of") value = pairOf(value, "the first of").first;
      else if (f[0] === "the second of") value = pairOf(value, "the second of").second;
      else if (f[0] === "is it a pair") value = value instanceof Pair ? 1 : 0;
      else if (f[0] === "arith") { stack.push(["arith2", f[1], value]); here = f[2]; scope = f[3]; back = false; }
      else if (f[0] === "arith2") value = exact(ARITH[f[1]](int(f[2], f[1]), int(value, f[1])));
    }
  }
  const value = (x) => (x == null ? NOTHING : typeof x === "boolean" ? (x ? 1 : 0) : typeof x === "number" ? exact(Math.trunc(x)) : Array.isArray(x) ? list(x.map(value)) : x instanceof Pair || x instanceof Closure || x === NOTHING ? x : (() => { throw stuck("only numbers, yes or no, nothing and lists are put on the floor"); })());
  function plain(v) {
    if (v === NOTHING) return null;
    if (v instanceof Closure) return "a function";
    if (!(v instanceof Pair)) return v;
    const out = []; let at = v; while (at instanceof Pair) { out.push(plain(at.first)); at = at.second; }
    return at === NOTHING ? out : [plain(v.first), plain(v.second)];
  }
  const holds = (term, given = [], fuel) => { const v = run(term, given, fuel); return v !== NOTHING && v !== 0; };
  const t = (head, ...parts) => ({ head, parts }), n = (k) => ({ head: "a number", value: k }), v = (i) => ({ head: "the one it was given", value: i });
  return { SIGNATURE, PARTS, NOTHING, Pair, run, value, plain, holds, encode, list, t, n, v };
})();
//? floor.run(floor.t("plus", floor.n(2), floor.n(3))) === 5 && floor.run(floor.t("over", floor.n(-7), floor.n(2))) === -4 && floor.run(floor.t("left over", floor.n(-7), floor.n(2))) === 1 && floor.run(floor.t("left over", floor.n(7), floor.n(-2))) === -1
//? floor.run(floor.t("of", floor.t("given a thing", floor.t("times", floor.v(0), floor.v(1))), floor.n(6)), [7]) === 42 && floor.holds(floor.t("below", floor.v(0), floor.n(3)), [2]) && !floor.holds(floor.t("nothing"))
//? JSON.stringify(floor.plain(floor.run(floor.t("the second of", floor.v(0)), [floor.value([1, [2, 3], true, null])]))) === "[[2,3],1,null]" && JSON.stringify(floor.plain(floor.run(floor.t("as it is written", floor.n(4))))) === "[0,4]"
//? (() => { try { floor.run(floor.t("of", floor.t("given a thing", floor.t("of", floor.v(0), floor.v(0))), floor.t("given a thing", floor.t("of", floor.v(0), floor.v(0)))), [], 1000); return false; } catch (e) { return e.floor === "out of fuel"; } })()
