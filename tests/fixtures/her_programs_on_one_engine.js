// Eight programs she was asked for that none of her kits could hold, each written by hand as the engine takes it, to measure
// what the engine can say. They are fixtures, and nothing learns from them. Each is run with a ui that only records what is
// shown, and what was done to it is checked in what is shown. tests/test_one_engine_holds_her_programs.py runs them.
const ui = new Proxy({}, { get: (_t, tag) => (...args) => ({ tag, args: tag === "list" && typeof args[1] === "function" ? [args[0].map(args[1])] : args }) });
const words = (n) => { const out = []; const walk = (x) => { if (x == null) return; if (typeof x === "string" || typeof x === "number") out.push(String(x)); else if (Array.isArray(x)) x.forEach(walk); else if (typeof x === "object") Object.values(x).forEach(walk); }; walk(n); return out.join(" | "); };
const out = [];
const run = (name, c, acts, want) => {
  const P = { made: () => c };
  let s;
  try {
    s = engine.begin(c);
    for (const a of acts) (typeof a === "function" ? a(s) : engine.step(s, a, P));
    const seen = words(engine.view(s, ui, P));
    const missing = want.filter((w) => !seen.toLowerCase().includes(w.toLowerCase()));
    out.push([name, missing.length ? `not shown ${JSON.stringify(missing)}; shown ${seen.slice(0, 300)}` : ""]);
  } catch (e) { out.push([name, `broke: ${e.message}`]); }
};
const add = (kind, values) => (s) => { const list = s[rules.key(kind)]; list.push({ id: s.next++, ...values }); };
const press = (label) => ({ type: "do", name: "when", value: label });
const put = (name, value) => ({ type: "input", name: `value:${rules.key(name)}`, value });

// 37: a settings menu whose settings are personal.
run("settings that are personal", {
  values: [{ name: "Show your uncertainty to others", kind: "yes or no", start: false },
           { name: "How much of your attention do you owe the room", kind: "percent", least: 0, most: 100, start: 50 },
           { name: "When you fail, the sound is", kind: "choice", choices: ["silence", "a low bell", "laughter"] }],
  words: [{ if: "show_your_uncertainty_to_others", says: "Others can see when you are not sure." },
          { if: "how_much_of_your_attention_do_you_owe_the_room > 70", says: "You give the room most of you." },
          { says: "When you fail: {when_you_fail_the_sound_is}." }],
}, [put("Show your uncertainty to others", true), put("How much of your attention do you owe the room", 80), put("When you fail, the sound is", "a low bell")],
["Others can see when you are not sure.", "You give the room most of you.", "When you fail: a low bell."]);

// 38-40: the failure companion: Retry turned off becomes a record of when it was.
run("the failure companion", {
  values: [{ name: "Retry", kind: "yes or no", start: true, shown_if: "off_at = ''" }, { name: "Off at", kind: "words", shown: "kept" }],
  when: [{ changed: "Retry", if: "not retry and off_at = ''", set: { off_at: "now()" } }],
  words: [{ if: "off_at <> ''", says: "Retry. You turned this off at {off_at}." }],
}, [put("Retry", false)], ["You turned this off at"]);

// 32/34: one instruction cycle, each step lighting the part that does it.
run("an instruction cycle", {
  values: [{ name: "Step", kind: "whole number", shown: "kept" }],
  kinds: [{ name: "Part", many: "Parts", fields: [{ name: "Name", kind: "words" }] },
          { name: "Stage", many: "Stages", fields: [{ name: "Name", kind: "words" }, { name: "Done by", kind: "one Part" }, { name: "Says", kind: "long words" }] }],
  worked: [{ name: "Now", of: "Parts", kind: "yes or no", sum: "at(stages, step).done_by = it", tone: "good" }],
  when: [{ done: "Next step", set: { step: "(step + 1) % count(stages)" } }, { done: "Back", if: "step > 0", set: { step: "step - 1" } }],
  words: [{ says: "{at(stages, step).name}: {at(stages, step).says}", under: "What happens now" }],
}, [add("Parts", { name: "Memory" }), add("Parts", { name: "Control unit" }), add("Parts", { name: "ALU" }),
    add("Stages", { name: "Fetch", done_by: 1, says: "The next instruction is read from memory." }),
    add("Stages", { name: "Decode", done_by: 2, says: "The control unit reads what it asks." }),
    add("Stages", { name: "Execute", done_by: 3, says: "The ALU does the sum." }), press("Next step")],
["Decode: The control unit reads what it asks.", "Now"]);

// 36: a coin in the air, the words lingering until it lands.
run("a coin in the air", {
  values: [{ name: "Up for", kind: "number", shown: "kept" }],
  when: [{ every: true, if: "up_for < 4", set: { up_for: "up_for + dt" } }],
  words: [{ if: "up_for < 3", says: "It has not decided yet." }, { if: "up_for >= 3", says: "It lands, almost as an afterthought." }],
}, [...Array.from({ length: 35 }, () => ({ type: "tick", dt: 0.1 }))], ["It lands, almost as an afterthought."]);

// 8/9: who owes what in a shared flat, and the fewest payments that settle it.
run("a shared flat's payments", {
  kinds: [{ name: "Person", many: "People", fields: [{ name: "Name", kind: "words" }] },
          { name: "Payment", many: "Payments", fields: [{ name: "What", kind: "words" }, { name: "Paid by", kind: "one Person" }, { name: "Amount", kind: "money" }, { name: "For", kind: "many People" }] }],
  worked: [{ name: "Balance", of: "People", kind: "money", sum: "sum(payments where paid_by = it, amount) - sum(payments where has(for, it), amount / count(for))" },
           { name: "Settle up", sum: "join(each(settle(people, name, balance), from + ' pays ' + to + ' ' + money(amount)), '; ')" }],
}, [add("People", { name: "Ann" }), add("People", { name: "Bo" }), add("People", { name: "Cy" }),
    add("Payments", { what: "Rent", paid_by: 1, amount: 900, for: [1, 2, 3] }), add("Payments", { what: "Food", paid_by: 2, amount: 60, for: [1, 2, 3] })],
["Bo pays Ann $260.00", "Cy pays Ann $320.00", "Balance: $580.00", "Balance: -$260.00"]);

// 15/24: a dinner planner: which dish does not suit whom, and the shopping list.
run("a dinner planner", {
  kinds: [{ name: "Guest", many: "Guests", fields: [{ name: "Name", kind: "words" }, { name: "Cannot eat", kind: "many words" }] },
          { name: "Dish", many: "Dishes", fields: [{ name: "Name", kind: "words" }, { name: "Ingredients", kind: "many words" }] }],
  worked: [{ name: "Not for", of: "Dishes", sum: "names(guests where shares(cannot_eat, ingredients))", tone: "bad" },
           { name: "Shopping list", sum: "join(unique(dishes.ingredients))" }],
}, [add("Guests", { name: "Ann", cannot_eat: ["nuts"] }), add("Guests", { name: "Bo", cannot_eat: ["fish"] }),
    add("Dishes", { name: "Satay", ingredients: ["chicken", "nuts"] }), add("Dishes", { name: "Salad", ingredients: ["lettuce", "lemon"] }), { type: "do", name: "tab", value: "Dishes" }],
["Not for: Ann", "chicken, nuts, lettuce, lemon"]);

// 26: runs with their pace, and this week beside last.
run("a run tracker", {
  kinds: [{ name: "Run", many: "Runs", fields: [{ name: "Day", kind: "date" }, { name: "Distance", kind: "number", unit: "km" }, { name: "Minutes", kind: "number" }] }],
  worked: [{ name: "Pace", of: "Runs", unit: "min/km", sum: "minutes / distance" },
           { name: "This week", unit: "km", sum: "sum(runs where within(day, 'this week'), distance)" },
           { name: "Last week", unit: "km", sum: "sum(runs where within(day, 'last week'), distance)" }],
}, [add("Runs", { day: dates.today(), distance: 5, minutes: 30 }), add("Runs", { day: dates.add(dates.today(), -7), distance: 8, minutes: 44 })],
["Pace: 6 min/km", "This week", "5 km", "8 km"]);

// 43: a little virtual computer: memory cells, an accumulator, and a step that does what the cell it is at says.
run("a little virtual computer", {
  values: [{ name: "At", kind: "whole number", shown: "kept" }, { name: "Acc", kind: "number", shown: "kept" }, { name: "Halted", kind: "yes or no", shown: "kept" }],
  kinds: [{ name: "Cell", many: "Cells", fields: [{ name: "Address", kind: "number" }, { name: "Op", kind: "choice", choices: ["LOAD", "ADD", "STORE", "HALT", "DATA"] }, { name: "Arg", kind: "number" }, { name: "Value", kind: "number" }] }],
  worked: [{ name: "Here", of: "Cells", kind: "yes or no", sum: "address = at", tone: "good" }, { name: "Cell", sum: "first(cells where address = at)" }],
  when: [{ done: "Step", if: "not halted and cell.op = 'STORE'", in: "Cells", where: "address = cell.arg", set: { value: "acc" } },
         { done: "Step", if: "not halted", set: { acc: "if(cell.op = 'LOAD', first(cells where address = cell.arg).value, if(cell.op = 'ADD', acc + first(cells where address = cell.arg).value, acc))", halted: "cell.op = 'HALT'", at: "if(cell.op = 'HALT', at, at + 1)" } }],
  words: [{ says: "At {at}: {cell.op} {cell.arg}. The accumulator holds {acc}." }],
}, [add("Cells", { address: 0, op: "LOAD", arg: 4, value: 0 }), add("Cells", { address: 1, op: "ADD", arg: 5, value: 0 }), add("Cells", { address: 2, op: "STORE", arg: 6, value: 0 }),
    add("Cells", { address: 3, op: "HALT", arg: 0, value: 0 }), add("Cells", { address: 4, op: "DATA", arg: 0, value: 2 }), add("Cells", { address: 5, op: "DATA", arg: 0, value: 3 }),
    add("Cells", { address: 6, op: "DATA", arg: 0, value: 0 }), press("Step"), press("Step"), press("Step"), press("Step"),
    (s) => { if (s.cells[6].value !== 5) throw new Error(`STORE put ${s.cells[6].value} in cell 6, not 5`); }],
["The accumulator holds 5", "HALT"]);

return out;
