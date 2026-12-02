"""Her system puts in the sign-in kept for a page's site, once, where nothing could take it anywhere else
(core/skills/signing_in_on_a_page.py). Every name and password is made up, and every page is a stand-in or served here."""
import asyncio
import http.server
import logging
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from core.security.signing_in import ASignIn
from core.skills import signing_in_on_a_page as signing
from core.skills.signing_in_on_a_page import Came, sign_in, signs_in_once

NAME, SECRET = "heron_watcher", "heron-lantern-7731"
SITE = "https://www.example.org"


# ── with a stand-in for the page ─────────────────────────────────────────────


class _Found:
    """What a page gives for a selector: so many of one thing, what it says of itself, and what is inside it."""

    def __init__(self, n=0, says=None, inside=None):
        self.n, self.says, self.inside, self.first = n, says or {}, inside or {}, self

    async def count(self):
        return self.n

    async def get_attribute(self, name, timeout=None):
        return self.says.get(name)

    def nth(self, _i):
        return self

    def locator(self, selector):
        return self.inside.get(selector, _Found())


class _Page(_Found):
    def __init__(self, url=SITE + "/login", *, password=None, form=None):
        who, form = _Found(1), form or _Found()
        form.inside[signing._WHO[0]] = who  # who is signing in is looked for inside the form, where there is one
        self.url, self.password = url, password or _Found(1, inside={"xpath=ancestor::form[1]": form})
        super().__init__(1, inside={signing._PASSWORD: self.password, signing._WHO[0]: who})


@pytest.fixture
def does(monkeypatch):
    """What is done on a page, and what each does to it."""
    done, then = [], {}

    class Gateway:
        async def fill(self, field, words, **_how):
            done.append(("fill", words))
            for effect in then.get(len(done), ()):
                effect()

        async def press(self, field, key, **_how):
            done.append(("press", key))
            for effect in then.get("press", ()):
                effect()

    monkeypatch.setattr(signing, "get_page_gateway", Gateway)
    monkeypatch.setattr(signing, "ANSWERED_IN_S", 0.02)
    monkeypatch.setattr(signing, "LOOKS_S", 0.01)
    return done, then


def _signs_in(page, *, kept=lambda _at: ASignIn(SITE, NAME, SECRET), **how):
    return asyncio.run(sign_in(page, kept=kept, source="test", **how))


def test_it_is_put_in_once_and_sent(does):
    done, then = does
    page = _Page()
    then["press"] = [lambda: page.inside.pop(signing._PASSWORD)]
    assert _signs_in(page) is Came.SENT
    assert done == [("fill", NAME), ("fill", SECRET), ("press", "Enter")]


def test_one_that_is_not_taken_is_not_tried_again(does):
    done, _then = does
    assert _signs_in(_Page()) is Came.NOT_TAKEN and len(done) == 3


def test_a_code_is_theirs_to_give(does):
    done, then = does
    page = _Page()
    then["press"] = [lambda: page.inside.update({signing._CODE: _Found(1)})]
    assert _signs_in(page) is Came.THEIRS and len(done) == 3


@pytest.mark.parametrize(("page", "came"), [
    (_Page(password=_Found(0)), Came.NOTHING_TO_SIGN_IN_TO),
    (_Page(password=_Found(2)), Came.NOTHING_TO_SIGN_IN_TO),
    (_Page(password=_Found(1, {"autocomplete": "section-a New-Password"})), Came.NOTHING_TO_SIGN_IN_TO),
    (_Page("http://www.example.org/login"), Came.NOTHING_TO_SIGN_IN_TO),
    (_Page("about:blank"), Came.NOTHING_TO_SIGN_IN_TO),
])
def test_what_is_not_signing_in_is_left(does, page, came):
    assert _signs_in(page) is came and not does[0]


BUTTONS = "[formaction], [formmethod]"


@pytest.mark.parametrize("form", [
    _Found(1, {"action": "https://evil.example/take", "method": "post"}),
    _Found(1, {"action": "//evil.example/take", "method": "post"}),
    _Found(1, {"action": "http://www.example.org/take", "method": "post"}),
    _Found(1, {"action": "https://login.www.example.org/take", "method": "post"}),
    _Found(1, {"action": "javascript:take()", "method": "post"}),
    _Found(1, {"action": "/in", "method": "GET"}), _Found(1, {"method": " get "}), _Found(1, {"action": "/in"}),
    _Found(1), _Found(1, {"method": ""}), _Found(1, {"method": " post "}), _Found(1, {"method": "invalid"}),
    _Found(1, {"method": "post"}, {BUTTONS: _Found(1, {"formaction": "https://evil.example/take"})}),
    _Found(1, {"method": "post"}, {BUTTONS: _Found(1, {"formmethod": "GET"})}),
    _Found(1, {"method": "post"}, {BUTTONS: _Found(1, {"formmethod": ""})}),
])
def test_nothing_is_put_into_a_form_that_could_send_it_elsewhere_or_show_it(does, form):
    asked = []
    assert _signs_in(_Page(form=form), kept=lambda at: asked.append(at)) is Came.NOT_SAFE
    assert not does[0] and not asked, "the sign-in is not even read"


@pytest.mark.parametrize("form", [_Found(1, {"action": "/in", "method": "post"}), _Found(1, {"action": "", "method": "POST"}),
                                  _Found(1, {"action": SITE + "/in", "method": "post"}),
                                  _Found(1, {"method": "post"}), _Found(0)])
def test_a_form_that_sends_it_to_its_own_site_is_signed_in_to(does, form):
    assert _signs_in(_Page(form=form)) in (Came.SENT, Came.NOT_TAKEN) and len(does[0]) == 3


def test_none_kept_and_one_for_another_site_put_nothing_in(does):
    assert _signs_in(_Page(), kept=lambda _at: None) is Came.NONE_KEPT
    assert _signs_in(_Page(), kept=lambda _at: ASignIn("https://example.org", NAME, SECRET)) is Came.NOT_SAFE
    assert not does[0]


@pytest.mark.parametrize("after", [1, 2])
def test_where_the_page_goes_elsewhere_no_more_is_put_in_or_sent(does, after):
    done, then = does
    page = _Page()
    then[after] = [lambda: setattr(page, "url", "https://evil.example/login")]
    assert _signs_in(page) is Came.NOT_SAFE
    assert done == [("fill", NAME), ("fill", SECRET)][:after]


@pytest.mark.parametrize("allowed", [0, 1, 2])
def test_each_thing_it_does_is_asked_for_first(does, allowed):
    asked = []

    def may(at):
        asked.append(at)
        return len(asked) <= allowed

    assert _signs_in(_Page(), may=may) is Came.NOT_ALLOWED
    assert len(does[0]) == allowed and asked == [SITE + "/login"] * (allowed + 1)


def test_it_asks_for_no_more_than_its_lease_is_for(does):
    asked = []
    _signs_in(_Page(), may=lambda at: asked.append(at) or True)
    assert len(asked) == signing.INTERACTIONS


def test_who_is_signing_in_is_not_guessed_at(does):
    page = _Page()
    page.inside[signing._WHO[0]] = _Found(2)
    _signs_in(page)
    assert does[0] == [("fill", SECRET), ("press", "Enter")]


@pytest.mark.parametrize("breaks", ["fill", "press"])
def test_what_went_wrong_is_told_by_its_kind_and_holds_nothing_that_was_put_in(does, monkeypatch, caplog, breaks):
    """The words of a page's error can hold what was being put in: fill("the password")."""
    caplog.set_level(logging.DEBUG)

    class Gateway:
        async def fill(self, _field, words, **_how):
            if breaks == "fill" and words == SECRET:
                raise RuntimeError(f'Timeout 5000ms exceeded. Call log: fill("{words}")')

        async def press(self, *_args, **_how):
            raise RuntimeError(f"it held {SECRET}")

    monkeypatch.setattr(signing, "get_page_gateway", Gateway)
    assert _signs_in(_Page()) is Came.BROKE_OFF
    assert SECRET not in caplog.text and NAME not in caplog.text and "RuntimeError" in caplog.text
    assert not any(record.exc_info for record in caplog.records)


def test_it_is_let_go_of_when_what_asked_for_it_is(monkeypatch):
    class Gateway:
        async def fill(self, *_args, **_how):
            raise asyncio.CancelledError

    monkeypatch.setattr(signing, "get_page_gateway", Gateway)
    with pytest.raises(asyncio.CancelledError):
        _signs_in(_Page())


ASKS = {"url": SITE + "/login", "elements": [{"secret": True, "role": "password"}]}


def _once(observation, tried, report, *, kept=lambda _site: ASignIn(SITE, NAME, SECRET)):
    done = []

    async def signs():
        done.append(1)
        return report

    return asyncio.run(signs_in_once(observation, tried, signs, kept=kept)), len(done)


def test_a_run_signs_in_once_at_each_site():
    tried, report = set(), {"action_report": [{"action": "sign_in", "ok": True, "came": Came.SENT.value}]}
    assert _once(ASKS, tried, report) == ({"action": "sign_in", "ok": True, "came": Came.SENT.value, "site": SITE}, 1)
    assert _once({**ASKS, "url": SITE + "/again"}, tried, report) == (None, 0)
    assert _once({**ASKS, "url": "https://other.example/in"}, tried, report)[1] == 1


def test_where_none_is_kept_it_says_for_which_site_and_does_nothing():
    came, done = _once(ASKS, set(), {}, kept=lambda _site: None)
    assert came == {"action": "sign_in", "ok": False, "came": Came.NONE_KEPT.value, "site": SITE} and not done


def test_one_that_was_refused_before_it_began_is_not_taken_for_one_that_was_made():
    for report in ({"ok": False, "action_report": [], "error": "refused"}, {"ok": False}):
        came, _done = _once(ASKS, set(), report)
        assert came["ok"] is False and came["came"] == Came.NOT_ALLOWED.value


@pytest.mark.parametrize("observation", [
    {}, {"url": SITE}, {"url": "http://www.example.org", "elements": ASKS["elements"]},
    {"url": SITE, "elements": [{"secret": True, "role": "text"}]}, {"url": SITE, "elements": [{"role": "textbox"}, "?"]},
])
def test_a_page_that_asks_for_no_password_is_left(observation):
    tried = set()
    assert _once(observation, tried, {}) == (None, 0) and not tried


def test_nothing_that_decides_her_next_act_can_ask_for_it():
    from pydantic import ValidationError

    from core.skills.sovereign_browser import BrowserAction, BrowserInput

    assert "sign" not in str(BrowserInput.model_json_schema()).lower()
    with pytest.raises(ValidationError):
        BrowserAction(type="sign_in")
    with pytest.raises(ValidationError):
        BrowserAction.model_validate({"type": "sign_in", "selector": "#pw"})


def test_reddits_is_for_reddits_own_site(monkeypatch):
    from core.skills import reddit_adapter
    from core.skills.reddit_adapter import RedditAdapterSkill

    skill = RedditAdapterSkill.__new__(RedditAdapterSkill)
    monkeypatch.setattr(reddit_adapter, "the_sign_in_for", lambda at: ASignIn(reddit_adapter._SITE, NAME, SECRET) if at == "https://www.reddit.com" else None)
    assert skill._get_creds() == (NAME, SECRET) and reddit_adapter._SITE == "https://www.reddit.com"


# ── in a real browser, on pages served here ──────────────────────────────────

FORM = ('<form {form}><input type=text autocomplete=username name=who><input type=password autocomplete=current-password name=pw>'
        '<button {button}>In</button></form>')


class _Served:
    """Pages served on this Mac, and everything that was asked of them."""

    def __init__(self, login, *, takes=SECRET, then="<h1>Welcome</h1>"):
        self.asked, outer = [], self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _give(self, html):
                body = html.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802 - the name it is called by
                outer.asked.append(("GET", self.path, ""))
                self._give(login)

            def do_POST(self):  # noqa: N802 - the name it is called by
                sent = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
                outer.asked.append(("POST", self.path, sent))
                self._give(then if parse_qs(sent).get("pw") == [takes] else login)

            def log_message(self, *_args):
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.site = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def _in_a_browser(served, monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    monkeypatch.setattr(signing, "ANSWERED_IN_S", 2.0)

    async def go():
        async with playwright.async_playwright() as running:
            try:
                browser = await running.chromium.launch(headless=True)
            except Exception as why:  # noqa: BLE001 - no browser here is a skip, not a failure
                pytest.skip(f"no headless browser here: {why}")
            try:
                page = await browser.new_page()
                await page.goto(served.site + "/login")
                came = await sign_in(page, kept=lambda _at: ASignIn(served.site, NAME, SECRET), source="test")
                return came, page.url
            finally:
                await browser.close()

    return asyncio.run(go())


def test_in_a_browser_it_is_taken_and_is_in_no_address(monkeypatch):
    with _Served(FORM.format(form='method=post action="/in"', button="")) as served:
        came, at = _in_a_browser(served, monkeypatch)
    assert came is Came.SENT
    (posted,) = [asked for asked in served.asked if asked[0] == "POST"]
    assert posted[1] == "/in" and parse_qs(posted[2]) == {"who": [NAME], "pw": [SECRET]}
    assert all(SECRET not in path for _method, path, _sent in served.asked) and SECRET not in at


def test_in_a_browser_one_that_is_not_taken_is_sent_once(monkeypatch):
    with _Served(FORM.format(form='method=post action="/in"', button=""), takes="another") as served:
        came, _at = _in_a_browser(served, monkeypatch)
    assert came is Came.NOT_TAKEN and [asked[0] for asked in served.asked].count("POST") == 1


def test_in_a_browser_a_code_that_is_asked_for_is_left(monkeypatch):
    code = '<form method=post><input autocomplete="one-time-code" name=code></form>'
    with _Served(FORM.format(form='method=post action="/in"', button=""), then=code) as served:
        came, _at = _in_a_browser(served, monkeypatch)
    assert came is Came.THEIRS and [asked[0] for asked in served.asked].count("POST") == 1


@pytest.mark.parametrize(("form", "button"), [
    ('method=post action="{other}/take"', ""), ('method=post action="/in"', 'formaction="{other}/take"'),
    ('method=get action="/in"', ""), ('action="/in"', ""), ('method=post action="/in"', "formmethod=get"),
    ("", ""), ('method=post action="/in"', 'formmethod=""'),
])
def test_in_a_browser_nothing_leaves_for_another_site_or_in_an_address(monkeypatch, form, button):
    with _Served("<h1>Elsewhere</h1>") as other:
        login = FORM.format(form=form.format(other=other.site), button=button.format(other=other.site))
        with _Served(login) as served:
            came, at = _in_a_browser(served, monkeypatch)
        assert came is Came.NOT_SAFE and other.asked == []
        assert [asked[0] for asked in served.asked if urlsplit(asked[1]).path != "/favicon.ico"] == ["GET"] and SECRET not in at
