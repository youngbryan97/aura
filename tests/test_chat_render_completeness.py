"""A delivered reply must reach the screen whole, whatever the animation does.

Observed live on the desktop surface 2026-07-26: the server returned
"Yes, I am okay and steady enough to stay with you. My distress is bounded and
my continuity is holding. My attention is on body_pressure." with HTTP 200 and
`delivery_state: completed`, and the chat displayed **"Yes,"** — permanently.

The chat renders Aura's replies with a word-at-a-time typewriter driven by
`requestAnimationFrame`. `requestAnimationFrame` does not run while the document
is hidden, so a reply that arrives while the user is looking at another window
animates one word and then freezes on that fragment for good. Nothing else ever
writes the remaining text, so the message is not merely delayed — it is lost.

Every backend contract passed on that turn. The defect lives entirely between a
correct response and the user's eyes, which is exactly the class of failure the
server-side suites cannot see. These contracts pin the invariant: the animation
is decoration, and the full text has a path to the DOM that does not depend on
it.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AURA_JS = PROJECT_ROOT / "interface" / "static" / "aura.js"


def _aura_js() -> str:
    return AURA_JS.read_text(encoding="utf-8")


def _append_msg_body(source: str) -> str:
    """The body of appendMsg, where a reply becomes DOM."""
    start = source.index("async function appendMsg(")
    # The next top-level `function ` declaration ends it; appendMsg is followed
    # by the streaming helpers.
    end = source.index("\nlet activeStreamDiv", start)
    return source[start:end]


def test_typewriter_is_skipped_while_the_document_is_hidden() -> None:
    """A hidden document cannot animate, so it must not try."""
    body = _append_msg_body(_aura_js())
    guard = body[body.index("const canTypewriterRender") : body.index("if (canTypewriterRender)")]
    assert "!document.hidden" in guard, (
        "the typewriter must not be chosen while the document is hidden — "
        "requestAnimationFrame will not run and the reply freezes mid-word"
    )


def test_a_durable_reply_is_rendered_in_full_when_it_arrives() -> None:
    body = _append_msg_body(_aura_js())
    guard = body[body.index("const canTypewriterRender") : body.index("if (canTypewriterRender)")]
    assert "!metadata.deliveryTurnId" in guard


def test_full_text_render_exists_and_is_the_non_animated_path() -> None:
    """One helper renders the complete text, and the else branch uses it."""
    body = _append_msg_body(_aura_js())
    assert "const renderFinal" in body, "a whole-message render path must exist"
    tail = body[body.rindex("} else {") :]
    assert "renderFinal()" in tail, (
        "the non-typewriter branch must render the complete text through renderFinal"
    )


def test_animation_has_a_stall_guard_that_completes_the_message() -> None:
    """If frames stop arriving, a timer still finishes the message.

    setTimeout keeps firing when requestAnimationFrame does not, so it is the
    backstop that turns a frozen animation into a complete message.
    """
    body = _append_msg_body(_aura_js())
    assert "setTimeout(finish" in body, (
        "a stall guard must finish the message when frames stop arriving"
    )
    assert "visibilitychange" in body, (
        "going hidden mid-animation must finalize the message"
    )
    finish = body[body.index("function finish()") : body.index("function typeChunk")]
    assert "renderFinal()" in finish, "finishing must render the complete text"


def test_typewriter_cannot_leave_a_message_marked_typing_forever() -> None:
    """Every exit from the animation clears the in-progress marker."""
    body = _append_msg_body(_aura_js())
    # The only place `typing` is removed is renderFinal, which every terminal
    # path routes through — so there is no exit that leaves a half-message.
    assert body.count("classList.remove('typing')") == 1, (
        "exactly one place should clear the typing marker: the whole-text render"
    )
    loop_tail = body[body.index("if (i < words.length)") :]
    assert re.search(r"else\s*\{\s*finish\(\);", loop_tail), (
        "the animation's completion branch must go through finish()"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_numbered_answers_keep_their_ordinals_across_paragraphs() -> None:
    result = subprocess.run(
        [
            shutil.which("node"),
            str(PROJECT_ROOT / "tests/js/chat_numbered_answers.mjs"),
            str(AURA_JS.parent / "chat_reading.js"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
async def test_chat_preserves_typed_text_and_opens_shortcuts_only_by_request(engine: str) -> None:
    playwright = pytest.importorskip("playwright.async_api")
    page_source = (AURA_JS.parent / "index.html").read_text(encoding="utf-8")
    source = _aura_js()
    hint_start = page_source.index('<div class="input-hint">')
    hint = page_source[hint_start:page_source.index("</div>", hint_start) + len("</div>")]
    dialog_start = page_source.index('<dialog id="shortcuts-overlay"')
    dialog = page_source[dialog_start:page_source.index("</dialog>", dialog_start) + len("</dialog>")]
    controls = source[source.index("(function initTextareaAndShortcuts()"):]
    controls = controls[:controls.index("\n})();") + len("\n})();")]
    rendering = _append_msg_body(source)
    pruning = source[source.index("const VISIBLE_CHAT_EXCHANGES"):source.index("function renderRetryPanel")]
    escaping = source[source.index("function escHtml("):]
    escaping = escaping[:escaping.index("\n}\n") + len("\n}\n")]

    async with playwright.async_playwright() as browser_api:
        try:
            browser = await getattr(browser_api, engine).launch()
        except playwright.Error as unavailable:
            if "Executable doesn't exist" in str(unavailable):
                pytest.skip(f"{engine} browser is unavailable")
            raise
        page = await browser.new_page()
        await page.set_content('<div id="messages"></div><form id="chat-form">'
                               '<textarea id="chat-input"></textarea></form>' + hint + dialog)
        await page.add_script_tag(content="""
            const $ = id => document.getElementById(id);
            const DOM = {messages: $('messages')};
            const state = {userScrolledUp: false};
            const messageBadgeHtml = () => '';
            const narrationPartsOf = () => null;
            const renderMessageMarkdown = text => escHtml(text);
            const noteTypingSignalKey = () => {};
            const noteTypingSignalInput = () => {};
            const resizeChatComposer = () => {};
            let submissions = 0;
            $('chat-form').addEventListener('submit', event => {
                event.preventDefault();
                submissions++;
            });
        """ + escaping + pruning + controls + rendering)
        composer = page.locator("#chat-input")
        await composer.fill("What is x*y + 20 - x*x")
        await composer.press("?")
        assert await composer.input_value() == "What is x*y + 20 - x*x?"
        assert not await page.locator("#shortcuts-overlay").is_visible()

        await page.get_by_role("button", name="Shortcuts", exact=True).click()
        await playwright.expect(page.get_by_role("dialog", name="Keyboard shortcuts")).to_be_visible()
        await page.keyboard.press("Escape")
        await playwright.expect(page.get_by_role("dialog", name="Keyboard shortcuts")).not_to_be_visible()
        assert await composer.input_value() == "What is x*y + 20 - x*x?"

        await composer.dispatch_event("keydown", {"key": "Enter", "isComposing": True})
        assert await page.evaluate("submissions") == 0
        await composer.press("Enter")
        assert await page.evaluate("submissions") == 1

        original = "x*y + 20 - x*x\n  <term> & 2"
        await page.evaluate("text => appendMsg('user', text)", original)
        await page.evaluate("text => appendMsg('user', text, false, {historyTurnId: 'reloaded'})", original)
        assert await page.locator(".msg.user .msg-literal").all_text_contents() == [original, original]
        assert await page.locator(".msg.user em, .msg.user term").count() == 0

        await page.evaluate("""async () => {
            DOM.messages.replaceChildren();
            for (let i = 0; i < VISIBLE_CHAT_EXCHANGES; i++) {
                const historyTurnId = `exchange-${i}`;
                await appendMsg('user', `Question ${i}`, false, {historyTurnId});
                await appendMsg('aura', `Reply ${i}`, false, {historyTurnId});
            }
            for (let i = 0; i < 20; i++) {
                await appendMsg('aura', `Work result ${i}`, false, {
                    historyTurnId: `exchange-99:after:${i}`, transcript_remark_id: String(i),
                    transcriptEvent: true,
                });
            }
        }""")
        assert await page.locator(".msg.user").count() == 100
        assert await page.locator("[data-history-turn-id='exchange-0'] .msg-content").all_text_contents() == [
            "Question 0", "Reply 0",
        ]
        await page.evaluate("() => appendMsg('user', 'Next question', false, {chatRequestKey: 'next'})")
        assert await page.locator("[data-history-turn-id='exchange-0']").count() == 0
        assert await page.locator("[data-history-turn-id='exchange-1']").count() == 2
        assert await page.locator(".msg.user").count() == 100
        assert await page.locator("[data-transcript-event='true']").count() == 20
        await browser.close()
