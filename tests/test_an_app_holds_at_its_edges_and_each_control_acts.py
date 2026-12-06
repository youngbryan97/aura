"""The checks of any app at the edges of what can be put in, of what is added being shown, and of each control, one by one,
doing something (core/making/frame.js); and the records kit holding to the least its own form gives a number
(core/making/pieces/kits.js ``records.least``).

Bryan, 6 December 2026: "boundaries. and things actually showing up/acting reliably and not breaking in app". LIVE that day
her finished cycling log could not add a ride: the Add ride of its form sent "Save", which nothing looked at, and every check
held, for another control called Add ride did something.
"""
from __future__ import annotations

from core.making.design import Design, Rule
from core.making.trying import page_of
from tests.test_making_programs import _tried

_BOOKS = """({
  initial() { return { books: [], title: "", pages: 0, next: 1 }; },
  update(s, e) {
    if (e.type === "input" && e.name === "title") s.title = e.value;
    if (e.type === "input" && e.name === "pages") s.pages = e.value;
    if (e.type === "do" && e.name === "add" && String(s.title).trim()) { s.books.push({ id: s.next, title: s.title.trim(), pages: s.pages }); s.next += 1; s.title = ""; s.pages = 0; }
  },
  view(s, ui) { return ui.column(ui.title("Books"), ui.input("Title", "title", s.title), ui.number("Pages", "pages", s.pages, { min: 0 }),
    ui.button("Add book", "add"), ...s.books.map((b) => ui.text(b.title + ", " + b.pages + " pages"))); },
})"""


def _design() -> Design:
    return Design(name="Books", kind="app", about="Books read.", rules=[Rule(says="books are kept", of="books")],
                  state={"books": [], "title": "", "pages": 0, "next": 1})


def _checks(code: str, tmp_path) -> dict[str, tuple[bool, str]]:
    trial = _tried(page_of(_design(), code, tests=""), tmp_path)
    return {r.name: (r.ok, r.why) for r in trial.generic}


def test_an_app_that_holds_at_its_edges_and_shows_what_is_added_is_seen_to(tmp_path):
    guarded = _BOOKS.replace('String(s.title).trim()) {', 'String(s.title).trim() && Number(s.pages) >= 0) {')
    got = _checks(guarded, tmp_path)
    for name in ("it holds at the edges of what can be put in", "what is added is shown", "every control does something"):
        assert got[name][0], (name, got[name][1])


def test_a_number_kept_outside_what_its_own_field_allows_is_told(tmp_path):
    ok, why = _checks(_BOOKS, tmp_path)["it holds at the edges of what can be put in"]
    assert not ok
    assert "Pages takes 0 to any, and Add book kept -1 in books" in why, why


def test_what_breaks_at_an_edge_is_told_with_the_edge(tmp_path):
    """Only spaces in a name, and its initials read the first letter of each word."""
    breaks = _BOOKS.replace('if (e.type === "input" && e.name === "title") s.title = e.value;',
                            'if (e.type === "input" && e.name === "title") { s.title = e.value; s.initials = e.value.split(" ").map((w) => w[0].toUpperCase()).join(""); }')
    ok, why = _checks(breaks.replace('title: "", pages', 'title: "", initials: "", pages'), tmp_path)["it holds at the edges of what can be put in"]
    assert not ok
    assert "with only spaces put in Title" in why or "with nothing put in Title" in why, why


def test_what_is_added_and_never_shown_is_told(tmp_path):
    unseen = _BOOKS.replace('...s.books.map((b) => ui.text(b.title + ", " + b.pages + " pages"))', 'ui.text(s.books.length + " books")')
    ok, why = _checks(unseen, tmp_path)["what is added is shown"]
    assert not ok
    assert "“Add book” adds to books what was given as" in why and "shown nowhere" in why, why


def test_two_controls_that_say_the_same_are_each_to_do_something(tmp_path):
    twice = _BOOKS.replace('ui.button("Add book", "add"),', 'ui.button("Add book", "add"), ui.button("Add book", "add_book"),')
    ok, why = _checks(twice, tmp_path)["every control does something"]
    assert not ok
    assert "Add book (sends “add_book”, which update never looks at)" in why, why


def test_a_control_that_does_something_once_a_field_is_filled_in_is_not_dead(tmp_path):
    """A tag's Add does nothing while its field is empty."""
    tag = _BOOKS.replace('ui.button("Add book", "add"),', 'ui.input("Tag", "tag", s.tag || ""), ui.button("Add", "tag_add"),').replace(
        'if (e.type === "do" && e.name === "add"', 'if (e.type === "input" && e.name === "tag") s.tag = e.value;\n'
        '    if (e.type === "do" && e.name === "tag_add" && String(s.tag || "").trim()) { s.tags = [...(s.tags || []), s.tag.trim()]; s.tag = ""; }\n'
        '    if (e.type === "do" && e.name === "add"')
    ok, why = _checks(tag.replace('ui.input("Tag"', 'ui.button("Add book", "add"), ui.input("Tag"'), tmp_path)["every control does something"]
    assert ok, why


def test_a_press_that_changes_only_what_any_press_changes_does_nothing(tmp_path):
    """LIVE 6 December 2026 a reading log's Add book sent "addBook", which nothing looked at; the records kit clears what it said at
    any press, and so it was held to do something."""
    clears = _BOOKS.replace('update(s, e) {', 'update(s, e) {\n    if (e.type === "do") s.said = "";').replace(
        's.title = ""; s.pages = 0; }', 's.title = ""; s.pages = 0; s.said = "Added"; }').replace(
        'ui.button("Add book", "add"),', 'ui.button("Add book", "add"), ui.button("Add a book", "addBook"), ui.text(s.said || ""),')
    ok, why = _checks(clears.replace('title: "", pages: 0, next: 1 }; }', 'title: "", pages: 0, next: 1, said: "" }; }'), tmp_path)["every control does something"]
    assert not ok
    assert "Add a book (sends “addBook”, which update never looks at)" in why, why


def test_the_records_kit_keeps_no_number_below_the_least_its_own_form_gives_it(tmp_path):
    from core.making import maker
    from core.making.kits import KEEPING, KITS, RecordField, RecordKind, Records, records_taken
    from core.understanding.workbench import Work
    from tests.test_making_programs import _in_a_browser

    async def ask(*_a, **_k):
        raise AssertionError("nothing here is asked of her model")

    data = records_taken(Records(kinds=[RecordKind(name="Book", many="Books", fields=[RecordField(name="Title", kind="words"),
                                                                                     RecordField(name="Pages", kind="number")])]))
    design = Design(name="Reading Log", kind="app", about="books read", used=KEEPING, rules=[Rule(says="books are kept", of="books")], state={})

    async def run(browser):
        made = maker._Maker("books", ask=ask, write=ask, work=Work("w", "books"), folder=tmp_path, browser=browser)
        made.design = await made._begun_on(design, KITS[KEEPING], data)
        await made.coded([r.says for r in made.design.rules])
        return await made.tried(quiet=True)

    got = {r.name: (r.ok, r.why) for r in _in_a_browser(run).generic}
    assert got["it holds at the edges of what can be put in"][0], got["it holds at the edges of what can be put in"][1]
    assert got["what is added is shown"][0], got["what is added is shown"][1]
    assert got["every control does something"][0], got["every control does something"][1]


def test_a_box_is_used_by_ticking_it_and_one_nothing_reads_is_told(tmp_path):
    """LIVE 6 December 2026 a box for each flatmate a payment was for was set at random to what it already was, and called dead.
    A box is dead where neither ticking it nor taking the tick away changes anything."""
    def boxes(read: bool) -> str:
        return _BOOKS.replace('ui.button("Add book", "add"),', 'ui.button("Add book", "add"), ...s.books.map((b) => ui.check(b.title, "read:" + b.id, b.read)),').replace(
            'update(s, e) {', 'update(s, e) {\n    if (e.type === "input" && String(e.name).startsWith("read:")) { const b = s.books.find((x) => "read:" + x.id === e.name); '
            + ('if (b) b.read = e.value; }' if read else '}'))

    (tmp_path / "read").mkdir()
    (tmp_path / "unread").mkdir()
    ok, why = _checks(boxes(True), tmp_path / "read")["every control does something"]
    assert ok, why
    ok, why = _checks(boxes(False), tmp_path / "unread")["every control does something"]
    assert not ok and "change nothing" in why, why


_WALKER = """({
  initial() { return { x: 100 }; },
  update(s, e) { if (e.type === "tick" && e.held && e.held.ArrowRight) s.x = STEPPED; },
  draw(s, g) { g.clear("#203040"); g.circle(s.x, H / 2, 20, "#ffd977"); },
})"""


def test_a_game_held_at_the_edges_of_where_play_goes_still_shows_what_it_plays_with(tmp_path):
    """Held to the right for as long as a person might, a figure with no edge to its world walks out of the picture."""
    from core.making.design import Control

    design = Design(name="Walker", kind="game", about="A walk.", rules=[Rule(says="it walks")], state={},
                    controls=[Control(input="ArrowRight", does="walks right")])

    def held(stepped: str, where) -> tuple[bool, str]:
        where.mkdir()
        trial = _tried(page_of(design, _WALKER.replace("STEPPED", stepped), tests=""), where)
        return {r.name: (r.ok, r.why) for r in trial.generic}["it holds at the edges of where play goes"]

    ok, why = held("s.x + 300 * e.dt", tmp_path / "open")
    assert not ok and "holding ArrowRight for 30 seconds, nothing is drawn but its ground" in why, why
    ok, why = held("Math.min(W - 20, s.x + 300 * e.dt)", tmp_path / "walled")
    assert ok, why
