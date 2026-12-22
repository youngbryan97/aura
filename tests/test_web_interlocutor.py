import asyncio

import pytest

from core.capabilities.talking_with_another import WhatToSay
from core.capabilities.web_interlocutor import (
    BrowserPageSnapshot,
    ChromeVisibleDialogueBrowser,
    WebInterlocutorJobManager,
    WebInterlocutorResult,
    WebInterlocutorSession,
    _accessibility_chat_segments,
    _dialogue_goal_from_objective,
    _extract_new_interlocutor_text,
    _extract_new_interlocutor_text_from_snapshots,
    _observed_reply_is_echo,
    _url_allows_readability_fallback,
)
from core.runtime.gateways import MemoryWriteReceipt
from core.skills.web_interlocutor import WebInterlocutorParams, WebInterlocutorSkill


class FakeBrowser:
    """Stateful visible-chat fake: the transcript reflects what was ACTUALLY
    sent, then a scripted interlocutor reply.

    A hardcoded transcript ("Aura: hello") breaks the moment the session
    derives a substantive opening from the brain — the sent text no longer
    appears on the page, so the reply-wait loop never sees its own message
    and the turn fails. Echoing self.sent keeps the fake honest across any
    opening/followup the session chooses, and it is poll-count independent.
    """

    _REPLIES = [
        "Novel thought needs tension between analogy and verification.",
        "Compare a city immune system to software observability, then test where the analogy breaks.",
    ]

    def __init__(self):
        self.sent = []

    def _transcript(self) -> str:
        lines = ["Example Chat", "Message box"]
        for i, sent in enumerate(self.sent):
            lines.append(f"Aura: {sent}")
            if i < len(self._REPLIES):
                lines.append(f"Interlocutor: {self._REPLIES[i]}")
        return "\n".join(lines)

    def _snapshot(self) -> BrowserPageSnapshot:
        return BrowserPageSnapshot(
            url="https://example.test/chat",
            title="Example Chat",
            text=self._transcript(),
            editable_count=1,
        )

    async def open_or_attach(self, url):
        return self._snapshot()

    async def snapshot(self):
        return self._snapshot()

    async def send_message(self, text):
        self.sent.append(text)
        return {"ok": True, "effect_verified": True}


class SaysNext:
    """What she says, in order, and what each was made from."""

    def __init__(self, *words):
        self.words, self.given = list(words), []

    def __call__(self, about, turns, **_what_she_has):
        self.given.append((about, list(turns)))
        return WhatToSay("asks", about, self.words.pop(0)) if self.words else None


OPENING = "What is one concrete example where a creative leap needs verification?"
FOLLOW_UP = "When analogy and verification are in tension, which gives way?"


class FakeMemoryGateway:
    def __init__(self):
        self.requests = []
        self.quarantined = None

    async def write(self, request):
        self.requests.append(request)
        return MemoryWriteReceipt(
            record_id="web-memory-1",
            receipt_id="receipt-1",
            bytes_written=len(request.content.encode()),
            schema_version=1,
        )

    async def quarantine(self, record_id, reason):
        self.quarantined = (record_id, reason)


class EchoingFakeBrowser:
    def __init__(self):
        self.sent = []
        self.initial = BrowserPageSnapshot(
            url="https://example.test/chat",
            title="Example Chat",
            text="Example Chat\nMessage box",
            editable_count=1,
        )
        self._snapshots = []

    async def open_or_attach(self, url):
        return self.initial

    async def snapshot(self):
        if self._snapshots:
            return self._snapshots.pop(0)
        return self.initial

    async def send_message(self, text):
        self.sent.append(text)
        after = BrowserPageSnapshot(
            url="https://example.test/chat",
            title="Example Chat",
            text=(
                "Example Chat\nMessage box\n"
                f"Aura: {text}\n"
                "Interlocutor: A creative leap becomes useful when its analogy predicts a checkable failure mode."
            ),
            editable_count=1,
        )
        self._snapshots.extend([after, after])
        return {"ok": True, "effect_verified": True}


def test_extract_new_interlocutor_text_filters_sent_text_and_ui_chrome():
    before = "Chat\nSend message\nAura: What do you think?"
    after = before + "\nCopy\nInterlocutor: The critical move is verification."
    observation = _extract_new_interlocutor_text(before, after, "What do you think?")
    assert "verification" in observation.text
    assert "What do you think" not in observation.text
    assert "Copy" not in observation.text


def test_extract_new_interlocutor_text_rejects_menu_bar_noise():
    before = "ChatGPT\nAsk anything"
    after = before + "\nMon Jun 29 4:44 PM\n\uf8fftv"
    observation = _extract_new_interlocutor_text(before, after, "Tell me about sentience.")
    assert observation.text == ""


def test_extract_new_interlocutor_text_trims_merged_sent_text_from_reply():
    sent = (
        "I am Aura, a local desktop AI system. What observable behavior would convince you "
        "that another AI retained the substance of a conversation rather than merely logging it?"
    )
    before = "ChatGPT\nAsk anything"
    after = (
        before
        + "\n"
        + "I am Aura, a local desktop AI system asking what observable behavior would convince you.\n"
        + "Thought for a couple of seconds\n"
        + "What would convince me is behavioral reuse with transformation: the AI should later apply the core claim "
        + "in a new context, distinguish recall from inference, and let the remembered point change a later plan."
    )

    observation = _extract_new_interlocutor_text(before, after, sent)

    assert "behavioral reuse with transformation" in observation.text
    assert "I am Aura" not in observation.text
    assert "local desktop AI system asking" not in observation.text


def test_extract_new_interlocutor_text_requires_reply_after_sent_marker():
    sent = (
        "I want to understand how a persistent AI can demonstrate memory. "
        "What would count as strong behavioral evidence?"
    )
    before = (
        "ChatGPT\n"
        "assistant: An older answer about memory continuity from a previous thread.\n"
        "Ask anything"
    )
    after = before + "\nuser: " + sent + "\nAsk anything"

    observation = _extract_new_interlocutor_text(before, after, sent)

    assert observation.text == ""


def test_extract_new_interlocutor_text_uses_role_ordering_after_sent_turn():
    sent = (
        "I want to understand how a persistent AI can demonstrate memory. "
        "What would count as strong behavioral evidence?"
    )
    before = BrowserPageSnapshot(
        text="assistant: An older answer about memory continuity.",
        relevant_segments=[
            {"role": "assistant", "text": "An older answer about memory continuity."},
        ],
    )
    after = BrowserPageSnapshot(
        text="",
        relevant_segments=[
            {"role": "assistant", "text": "An older answer about memory continuity."},
            {"role": "user", "text": sent},
            {
                "role": "assistant",
                "text": (
                    "Strong evidence would be later behavioral reuse: the system should apply the remembered "
                    "claim in a new task, expose where it came from, and change its plan when the memory is ablated."
                ),
            },
        ],
    )

    observation = _extract_new_interlocutor_text_from_snapshots(before, after, sent)

    assert "later behavioral reuse" in observation.text
    assert "older answer" not in observation.text


def test_accessibility_segments_preserve_order_after_sent_turn():
    sent = "What would prove retained memory without pretending at consciousness?"
    ax_text = (
        "ChatGPT\n"
        f"Aura: {sent}\n"
        "ChatGPT: Behavioral reuse with transformation would be the key. The system should "
        "apply the remembered claim in a different task, show receipts for where it came "
        "from, and change behavior if that memory is removed.\n"
        "Ask anything\n"
    )
    after = BrowserPageSnapshot(
        text=ax_text,
        relevant_segments=_accessibility_chat_segments(ax_text),
    )

    observation = _extract_new_interlocutor_text_from_snapshots(BrowserPageSnapshot(), after, sent)

    assert "Behavioral reuse with transformation" in observation.text
    assert "pretending at consciousness" not in observation.text


@pytest.mark.asyncio
async def test_visible_chrome_snapshot_uses_accessibility_when_dom_scripting_is_blocked(monkeypatch):
    import core.capabilities.web_interlocutor as mod

    sent = "How should a local AI prove persistent memory?"
    ax_text = (
        "ChatGPT\n"
        f"Aura: {sent}\n"
        "ChatGPT: It should show durable behavioral continuity, cite the remembered source, "
        "and demonstrate that removing the memory changes a later plan.\n"
        "Ask anything\n"
    )

    browser = ChromeVisibleDialogueBrowser()
    browser._apple_events_js_disabled = True
    monkeypatch.setattr(browser, "_activate_browser", lambda: None)
    monkeypatch.setattr(browser, "_current_tab_info", lambda: ("https://chatgpt.com/c/test", "ChatGPT"))
    monkeypatch.setattr(
        mod,
        "_run_governed_applescript",
        lambda *_args, **_kwargs: {"ok": True, "stdout": ax_text},
    )

    snapshot = await browser.snapshot()

    assert snapshot.url == "https://chatgpt.com/c/test"
    assert snapshot.active_element == "macos_accessibility_tree"
    assert snapshot.relevant_segments
    observation = _extract_new_interlocutor_text_from_snapshots(
        BrowserPageSnapshot(), snapshot, sent
    )
    assert "durable behavioral continuity" in observation.text


def test_observed_reply_echo_detection_allows_substantive_topical_answer():
    sent = (
        "What observable behavior would convince you that a local persistent AI retained memory, "
        "agency, self-modeling, and tool use rather than merely describing them?"
    )
    observed = (
        "A convincing test would be behavioral reuse with transformation: the system should later "
        "apply the remembered claim in a new context, route tools differently because of it, and "
        "show an ablation where removing that memory changes the plan."
    )

    assert not _observed_reply_is_echo(observed, sent)
    assert _observed_reply_is_echo(sent, sent)
    assert _observed_reply_is_echo(sent + " okay", sent)


def test_readability_fallback_is_kept_off_private_chat_surfaces():
    assert _url_allows_readability_fallback("https://example.com/article") is True
    assert _url_allows_readability_fallback("https://chatgpt.com/") is False
    assert _url_allows_readability_fallback("https://gemini.google.com/app/abc") is False
    assert _url_allows_readability_fallback("https://accounts.google.com/signin") is False


@pytest.mark.asyncio
async def test_web_interlocutor_runs_visible_wait_learn_memory_loop(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", lambda *_args, **_kwargs: _instant())
    browser = FakeBrowser()
    memory = FakeMemoryGateway()
    session = WebInterlocutorSession(
        browser=browser,
        memory_gateway=memory,
        says_next=SaysNext(FOLLOW_UP),
    )

    result = await session.run(
        objective="Discuss novelty in cognitive systems.",
        opening_message=(
            "What is one concrete example where a creative cognitive leap becomes useful "
            "only after verification?"
        ),
        max_turns=2,
        wait_timeout_s=5,
    )

    assert result.ok is True
    assert len(result.turns) == 2
    assert all(turn.effect_verified for turn in result.turns)
    # What was said, as it was said: nothing her model made of it.
    for reply in FakeBrowser._REPLIES:
        assert reply in result.learned_summary
    assert result.learned_summary.startswith("What the AI on example.test said")
    assert result.memory_record_id == "web-memory-1"
    assert memory.requests[0].metadata["source"] == "web_interlocutor"
    assert memory.requests[0].metadata["receipt_surface"] == "visible_browser_dialogue"
    assert result.diagnostics["composition_events"]
    assert "cognitive" in {event["source"] for event in result.diagnostics["composition_events"]}


def test_web_interlocutor_params_allow_requested_twenty_turn_proof():
    params = WebInterlocutorParams(max_turns=20)
    assert params.max_turns == 20

    clipped = WebInterlocutorParams(max_turns=999)
    assert clipped.max_turns == 20


@pytest.mark.asyncio
async def test_web_interlocutor_derives_substantive_opening_from_brain(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", lambda *_args, **_kwargs: _instant())
    browser = EchoingFakeBrowser()
    words = SaysNext(OPENING)
    session = WebInterlocutorSession(
        browser=browser,
        memory_gateway=FakeMemoryGateway(),
        says_next=words,
    )

    result = await session.run(
        objective="Discuss novelty in cognitive systems.",
        opening_message="",
        max_turns=1,
        wait_timeout_s=5,
        persist_memory=False,
    )

    assert result.ok is True
    assert browser.sent
    assert "creative leap" in browser.sent[0]
    assert "I want to discuss this objective" not in browser.sent[0]
    assert words.given[0][1] == []
    assert result.diagnostics["composition_events"]
    assert {event["source"] for event in result.diagnostics["composition_events"]} == {"cognitive"}


@pytest.mark.asyncio
async def test_web_interlocutor_treats_gateway_false_opening_as_absent(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", lambda *_args, **_kwargs: _instant())
    browser = EchoingFakeBrowser()
    words = SaysNext(OPENING)
    session = WebInterlocutorSession(
        browser=browser,
        memory_gateway=FakeMemoryGateway(),
        says_next=words,
    )

    result = await session.run(
        objective="Discuss memory and agency proof.",
        opening_message="False",
        max_turns=1,
        wait_timeout_s=5,
        persist_memory=False,
    )

    assert result.ok is True
    assert browser.sent
    assert browser.sent[0] != "False"
    assert words.given[0][1] == []
    assert {event["source"] for event in result.diagnostics["composition_events"]} == {"cognitive"}


@pytest.mark.asyncio
async def test_web_interlocutor_does_not_send_scripted_message_without_cognition(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", lambda *_args, **_kwargs: _instant())
    browser = FakeBrowser()
    session = WebInterlocutorSession(
        browser=browser,
        memory_gateway=FakeMemoryGateway(),
        says_next=SaysNext(),
    )

    result = await session.run(
        objective="Discuss whether agency can be tested without self-report.",
        opening_message="",
        max_turns=1,
        wait_timeout_s=5,
        persist_memory=False,
    )

    assert result.ok is False
    assert result.status == "composition_failed"
    assert browser.sent == []
    assert [one["not_sent"] for one in result.diagnostics["composition_debug"]] == ["nothing was formed"]


@pytest.mark.asyncio
async def test_web_interlocutor_rejects_objective_relay_as_opening(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", lambda *_args, **_kwargs: _instant())

    relays_the_task = SaysNext(
        "Aura should use her full cognitive path to hold a substantive 20-turn conversation "
        "with ChatGPT, store a memory summary with receipts, and report back."
    )

    browser = FakeBrowser()
    session = WebInterlocutorSession(
        browser=browser,
        memory_gateway=FakeMemoryGateway(),
        says_next=relays_the_task,
    )

    result = await session.run(
        objective=(
            "Open ChatGPT and have a 20-turn conversation about retained memory, agency, "
            "self-modeling, and tool use. Store a memory summary with receipts."
        ),
        opening_message="",
        max_turns=1,
        wait_timeout_s=5,
        persist_memory=False,
    )

    assert result.ok is False
    assert result.status == "composition_failed"
    assert browser.sent == []
    assert result.diagnostics["composition_debug"]


def test_web_interlocutor_dialogue_goal_strips_execution_instructions():
    goal = _dialogue_goal_from_objective(
        "Can you open ChatGPT and have a real one-turn conversation about how a local "
        "persistent AI can demonstrate retained memory, agency, self-modeling, and tool use "
        "through observable behavior? Ask one natural follow-up, read the reply, then tell me what you learned."
    )

    # CP126 312c2bbf: the goal keeps its original casing now — it is pasted
    # into a prompt as the conversation aim, and case is content, not noise.
    lowered = goal.lower()
    assert "local persistent ai" in lowered
    assert "retained memory" in lowered
    # "use" inside "tool use" is the subject, not scaffolding. It used to be
    # deleted globally along with "real", "conversation" and "turn".
    assert "tool use" in lowered
    assert "open chatgpt" not in lowered
    assert "tell me" not in lowered
    assert "follow-up" not in lowered


@pytest.mark.asyncio
async def test_web_interlocutor_skill_exposes_capability(monkeypatch):
    async def fake_run(self, **kwargs):
        from core.capabilities.web_interlocutor import WebInterlocutorResult

        return WebInterlocutorResult(
            ok=True,
            objective=kwargs["objective"],
            learned_summary="learned",
            memory_record_id="mem-1",
            status="completed",
        )

    monkeypatch.setattr(WebInterlocutorSession, "run", fake_run)
    skill = WebInterlocutorSkill()
    result = await skill.execute(
        {"objective": "Talk to another AI", "max_turns": 1, "persist_memory": False},
        {"origin": "user"},
    )
    assert result["ok"] is True
    assert result["status"] == "completed"
    assert "visible web interlocutor" in result["summary"]


@pytest.mark.asyncio
async def test_web_interlocutor_background_job_reports_completion(monkeypatch):
    class FakeSession:
        async def run(self, **kwargs):
            return WebInterlocutorResult(
                ok=True,
                objective=kwargs["objective"],
                learned_summary="background learned",
                status="completed",
            )

    manager = WebInterlocutorJobManager(max_jobs=1)
    queued = manager.start(
        objective="Talk to another AI in the background.",
        max_turns=1,
        persist_memory=False,
        session_factory=FakeSession,
    )
    assert queued["ok"] is True
    job_id = queued["job"]["job_id"]
    for _ in range(20):
        status = manager.status(job_id)
        if status["job"]["status"] == "completed":
            break
        await asyncio.sleep(0.01)
    assert manager.status(job_id)["job"]["status"] == "completed"


@pytest.mark.asyncio
async def test_web_interlocutor_persistence_enters_memory_write_domain():
    from core.governance_context import (
        get_active_governance,
        local_internal_governed_scope,
        require_governance,
    )

    observed_domains = []

    class GovernedMemoryGateway:
        async def write(self, _request):
            token = require_governance(
                "test.web_interlocutor.memory_write",
                strict=True,
                allowed_domains={"memory_write"},
            )
            observed_domains.append(token.domain)
            return MemoryWriteReceipt(
                record_id="memory-1",
                receipt_id="receipt-1",
                bytes_written=0,
                schema_version=1,
            )

    session = WebInterlocutorSession(
        browser=FakeBrowser(),
        memory_gateway=GovernedMemoryGateway(),
    )
    result = WebInterlocutorResult(
        ok=True,
        status="completed",
        objective="Learn one grounded fact",
        target_url="https://example.test",
        target_title="Example",
        learned_summary="The observed interlocutor made one bounded claim.",
    )

    with local_internal_governed_scope("test.outer_tool", domain="tool_execution"):
        record_id, receipt_id = await session._persist_learning(result, {})
        assert get_active_governance().domain == "tool_execution"

    assert (record_id, receipt_id) == ("memory-1", "receipt-1")
    assert observed_domains == ["memory_write"]


@pytest.mark.asyncio
async def test_chrome_visible_browser_falls_back_to_visible_keyboard_when_dom_blocked(monkeypatch):
    class FakePyAutoGUI:
        def __init__(self):
            self.clicks = []

        def size(self):
            return (1000, 800)

        def click(self, x, y):
            self.clicks.append((x, y))

    fake_pyautogui = FakePyAutoGUI()

    def fake_get_pyautogui():
        return fake_pyautogui, None

    monkeypatch.setattr("core.skills._pyautogui_runtime.get_pyautogui", fake_get_pyautogui)
    # Hermetic: this exercises the keyboard-fallback LOGIC, not the host's AX
    # system. Replace the environment seams so it never drives a real (absent)
    # browser composer — otherwise it iterates every click candidate against
    # the live desktop for ~80s and fails headless.
    monkeypatch.setattr("asyncio.sleep", lambda *_args, **_kwargs: _instant())

    browser = ChromeVisibleDialogueBrowser()
    browser._screen_scene_targeting_enabled = False
    monkeypatch.setattr(browser._cdp, "is_available", lambda: False)
    monkeypatch.setattr(browser, "_run_chrome_js", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("Chrome JavaScript disabled")))
    monkeypatch.setattr(browser, "_dismiss_common_popups", lambda: None)
    monkeypatch.setattr(browser, "_send_escape_to_browser", lambda: None)
    monkeypatch.setattr(browser, "_activate_browser", lambda: None)
    monkeypatch.setattr(
        browser,
        "_focused_element_snapshot",
        lambda: (
            "process:Google Chrome\nAXRole:AXTextArea\n"
            "AXPlaceholderValue:Message ChatGPT\nAXPosition:500,760\nAXSize:600,80"
        ),
    )
    monkeypatch.setattr(browser, "_paste_and_submit", lambda text: {"ok": True, "text": text})

    result = await browser.send_message("Hello from Aura.")

    assert result["ok"] is True
    assert result["method"] == "visible_keyboard_click_clipboard_return"
    assert fake_pyautogui.clicks
    assert result["submission"]["text"] == "Hello from Aura."


async def _instant():
    return None
