"""What she says in the bubble stays: in her conversation, in the companion panel, and in her window.

Reported live 16 November 2026: "also the messages dont stick in the panel". The panel showed only the remark queued
when it opened, cleared it, and read nothing else; after a restart her keeper had nothing in memory to keep a remark
with ("said unasked, and no conversation kept it"); and the history both windows read dropped what she said after an
exchange.
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPANION_JS = (ROOT / "interface/static/companion_chat.js").read_text(encoding="utf-8")
AURA_JS = (ROOT / "interface/static/aura.js").read_text(encoding="utf-8")


def test_the_panel_opens_on_the_conversation_so_far():
    restore = COMPANION_JS[COMPANION_JS.index("async function restoreConversation"):]
    restore = restore[:restore.index("\n  }\n")]

    assert "await readCompanionHistory()" in restore
    assert "entry.said_after" in restore and 'bubble(entry.user, "me")' in restore
    opened = COMPANION_JS[COMPANION_JS.index("await restoreConversation()"):]
    assert opened.index("await restoreConversation()") < opened.index("await restoreAmbientRemark()"), (
        "the conversation comes before the remark that opened the panel")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed for the browser contract test")
def test_the_companion_retries_a_partial_history_before_rendering():
    start = COMPANION_JS.index("async function readCompanionHistory")
    end = COMPANION_JS.index("\n  (async ()", start)
    id_start = COMPANION_JS.index("function occurrenceId(")
    id_end = COMPANION_JS.index("\n  }", id_start) + len("\n  }")
    program = COMPANION_JS[id_start:id_end] + COMPANION_JS[start:end] + """
    const assert = require('node:assert/strict');
    const window = {setTimeout: resolve => resolve()};
    const historyStatus = {};
    const shownRemarks = new Map();
    const rendered = [];
    const bubble = (text, kind) => rendered.push([text, kind]);
    const recent = {id: 'new', user: 'A new question', aura: 'A new answer'};
    const earlier = {id: 'old', user: 'An earlier question', aura: 'An earlier answer'};
    const calls = [];
    async function jsonFetch(path) {
        calls.push(path);
        if (calls.length === 2) throw Error('temporarily unreachable');
        const conversation = calls.length === 1
            ? {recent: [recent], history_status: 'loading'}
            : {recent: [earlier, recent], history_status: 'ready'};
        return {response: {ok: true}, payload: {conversation}};
    }
    restoreConversation().then(() => {
        assert.deepEqual(calls, Array(3).fill('/api/ui/bootstrap'));
        assert.deepEqual(rendered, [[earlier.user, 'me'], [earlier.aura, 'her'], [recent.user, 'me'], [recent.aura, 'her']]);
        assert.equal(historyStatus.hidden, true);
    }).catch(error => {
        process.exitCode = 1;
        console.error(error);
    });
    """
    result = subprocess.run(["node", "-e", program], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed for the browser contract test")
def test_socket_and_restored_remarks_have_one_ui_identity():
    a = AURA_JS.index("function withEntryTimestamp")
    b = AURA_JS.index("// The lane-status text", a)
    start = AURA_JS.index("async function appendMsg(")
    end = AURA_JS.index("    const div = document.createElement(", start)
    program = AURA_JS[a:b] + AURA_JS[start:end] + '    throw Error("duplicate reached the renderer");\n}\n'
    program += """
    const assert = require('node:assert/strict');
    const [first, second] = conversationEntriesToMessages([
        {id: 'e1', timestamp: 150, said_after: ['Same words.', 'Same words.'],
         said_after_ids: ['one', 'two'], said_after_at: [159, 175]},
    ]);
    assert.equal(first.metadata.transcript_remark_id, 'one');
    assert.equal(second.metadata.transcript_remark_id, 'two');
    assert.notEqual(first.metadata.historyTurnId, second.metadata.historyTurnId);
    assert.equal(first.metadata.timestamp, 159);
    assert.equal(second.metadata.timestamp, 175);
    const [live] = conversationEntriesToMessages([
        {id: 'e1', timestamp: 150, said_after: [{words: 'Same words.', at: 159, id: 'one'}]},
    ]);
    assert.deepEqual(live, first);
    const [question, answer] = conversationEntriesToMessages([
        {id: 'e2', user: 'How much remains?', aura: 'Five metres at minimum.',
         metadata: {response_confidence: 'checked_findings'}},
    ]);
    assert.equal(question.metadata.responseConfidence, undefined);
    assert.equal(answer.metadata.responseConfidence, 'checked_findings');
    const DOM = {messages: {children: [{dataset: {transcriptRemarkId: 'one'}}]}};
    appendMsg('aura', 'Same words.', false, first.metadata).catch(error => {
        process.exitCode = 1;
        console.error(error);
    });
    """
    result = subprocess.run(["node", "-e", program], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_the_history_both_windows_read_carries_her_remarks(monkeypatch):
    from interface.routes import chat_history, chat_memory_state

    async def durable(**_kwargs):
        return chat_memory_state.ConversationHistorySnapshot(
            [{"exchange_id": "e1", "user": "Hi.", "aura": "Hello.", "timestamp": "1", "session_id": "s",
              "said_after": ["That form wants one thing you built, five levels down."], "said_after_at": [5.0]}], "ready",
        )

    monkeypatch.setattr(chat_memory_state, "_read_durable_conversation_history", durable)
    async with chat_memory_state._get_convo_lock():
        chat_memory_state._conversation_log.clear()

    recent = await chat_history.recent_ui_conversation(None)

    assert recent[-1]["said_after"] == ["That form wants one thing you built, five levels down."]
    assert recent[-1]["said_after_at"] == [5.0]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed for the browser contract test")
def test_recovered_history_and_delivery_share_the_same_reply_identity():
    start = AURA_JS.index("function withEntryTimestamp")
    end = AURA_JS.index("// The lane-status text", start)
    rendered = AURA_JS.index("function successorOfExchange")
    rendered_end = AURA_JS.index("\n}\n", AURA_JS.index("function hydrateRecentConversation", rendered)) + 3
    delivery = AURA_JS.index("function linesThatAreTheReply")
    delivery_end = AURA_JS.index("function showTerminalFile", delivery)
    program = AURA_JS[start:end] + AURA_JS[rendered:rendered_end] + AURA_JS[delivery:delivery_end]
    program += """
    const assert = require('node:assert/strict');
    const VISIBLE_CHAT_EXCHANGES = 100;
    const messages = {children: [], set innerHTML(value) { this.children.length = 0; }};
    const DOM = {messages};
    const state = {chatSendQueue: []};
    const input = {dataset: {bindingReplyTo: 'pending'}};
    const $ = () => input;
    const setChatBindingReply = key => {input.dataset.bindingReplyTo = key;};
    const transcriptIsEmpty = messages => !messages.children.length;
    const updateLanePlaceholder = () => {};
    const chatFormingBubble = () => null;
    const markReplyConfidence = () => {};
    const discardChatDraft = () => {};
    const oldId = 'a'.repeat(32);
    const nextId = 'b'.repeat(32);
    const chatUserBubble = () => null; // The transient send bubble was lost during reload.
    function appendMsg(role, text, isHtml, metadata = {}, before = null) {
        const node = {
            text,
            dataset: {historyRole: role, historyTurnId: metadata.historyTurnId,
                      deliveryTurnId: metadata.deliveryTurnId},
            get nextSibling() { return messages.children[messages.children.indexOf(this) + 1] || null; },
            querySelector: () => metadata.bindingReplyTo ? {dataset: {bindingReplyKey: metadata.bindingReplyTo}} : null,
            remove() {messages.children.splice(messages.children.indexOf(this), 1);},
        };
        messages.children.splice(before ? messages.children.indexOf(before) : messages.children.length, 0, node);
        return node;
    }
    const failed = {id: oldId, user: 'What changed?', unanswered: true, notice: 'No reply yet', binding_reply_to: 'pending'};
    const answered = {id: oldId, user: failed.user, aura: 'I recovered the result'};
    const following = {id: nextId, user: failed.user, aura: answered.aura};
    const item = {idempotencyKey: 'delivery', turnId: 'turn'};
    const delivered = {history_exchange_id: oldId, turn_id: item.turnId, response: answered.aura};
    const entries = () => messages.children.map(node => [node.dataset.historyRole, node.dataset.historyTurnId, node.text]);
    (async () => {
        hydrateRecentConversation([failed]);
        appendMsg('system', 'Another connection rejoined', false);
        await renderChatDeliveryAnswer(item, delivered);
        assert.equal(input.dataset.bindingReplyTo, '');
        assert.deepEqual(entries(), [
            ['user', oldId, failed.user], ['aura', oldId, answered.aura],
            ['system', undefined, 'Another connection rejoined'],
        ]);
        // An older response can arrive after a verified reply.
        await renderChatDeliveryAnswer(item, {history_exchange_id: oldId, turn_id: item.turnId, notice: failed.notice});
        hydrateRecentConversation([failed]);
        assert.equal(messages.children.length, 3);
        // A loose diagnostic cannot hold back later committed exchanges.
        hydrateRecentConversation([answered, following]);
        hydrateRecentConversation([answered, following]);
        assert.deepEqual(entries().slice(3), [['user', nextId, following.user], ['aura', nextId, following.aura]]);
        assert.equal(conversationEntriesToMessages([{role: 'aura', content: 'Retained'}])[0].role, 'aura');
        messages.children.length = 0;
        hydrateRecentConversation([failed, following]);
        const lostUser = messages.children[0];
        lostUser.remove();
        hydrateRecentConversation([answered, following]);
        assert.equal(messages.children[0].text, failed.notice);
        messages.children.unshift(lostUser);
        hydrateRecentConversation([answered, following]);
        assert.deepEqual(entries().slice(0, 2),
            [['user', oldId, answered.user], ['aura', oldId, answered.aura]]);

    })().catch(error => {
        console.error(error);
        process.exitCode = 1;
    });
    """
    result = subprocess.run(["node", "-e", program], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed for the browser contract test")
def test_a_reply_made_of_what_she_said_as_it_happened_is_not_shown_again():
    """LIVE 21 December 2026, asked for a game, she said which button she had pressed, and the turn that asked ended a
    few seconds later with that line as its reply: it stood in the conversation twice."""
    rendered = AURA_JS.index("function successorOfExchange")
    rendered_end = AURA_JS.index("\n}\n", AURA_JS.index("function dismissSupersededChatNotice", rendered)) + 3
    delivery = AURA_JS.index("function linesThatAreTheReply")
    program = AURA_JS[rendered:rendered_end] + AURA_JS[delivery:AURA_JS.index("function showTerminalFile", delivery)]
    program += """
    const assert = require('node:assert/strict');
    const messages = {children: []};
    const DOM = {messages};
    const $ = () => null;
    const chatFormingBubble = () => null;
    const markReplyConfidence = () => {};
    const discardChatDraft = () => {};
    const chatUserBubble = item => messages.children.find(node => node.dataset.chatRequestKey === item.idempotencyKey);
    function appendMsg(role, text, isHtml, metadata = {}, before = null) {
        const node = {text, dataset: {historyRole: role}, querySelector: () => null, remove() {},
            get nextSibling() { return messages.children[messages.children.indexOf(this) + 1] || null; }};
        if (metadata.chatRequestKey) node.dataset.chatRequestKey = metadata.chatRequestKey;
        if (metadata.historyTurnId) node.dataset.historyTurnId = metadata.historyTurnId;
        if (metadata.narration) Object.assign(node.dataset, {saidAsItHappened: text, transcriptEvent: 'true'});
        messages.children.splice(before ? messages.children.indexOf(before) : messages.children.length, 0, node);
        return node;
    }
    const shown = () => messages.children.map(node => node.text);
    const exchange = 'c'.repeat(32);
    (async () => {
        appendMsg('user', 'An earlier game', false, {chatRequestKey: 'before'});
        appendMsg('aura', 'I pressed Play.', false, {narration: true});
        appendMsg('user', 'A game', false, {chatRequestKey: 'one'});
        appendMsg('aura', 'Opening it.', false, {narration: true});
        appendMsg('aura', 'I pressed Play.', false, {narration: true});
        appendMsg('aura', 'I go  first.', false, {narration: true});
        const before = shown();
        await renderChatDeliveryAnswer({idempotencyKey: 'one', turnId: 't1'},
            {turn_id: 't1', history_exchange_id: exchange, response: 'I pressed Play. I go first.'});
        assert.deepEqual(shown(), before);
        const reply = messages.children.at(-1);
        assert.equal(reply.dataset.historyTurnId, exchange);
        assert.equal(reply.dataset.transcriptEvent, undefined);
        assert.equal(messages.children[1].dataset.historyTurnId, undefined, 'another message had the same line');
        assert.equal(successorOfExchange(messages, exchange), null);
        // Words she had not said are a reply of their own, and so is a line said under another message.
        appendMsg('user', 'And then?', false, {chatRequestKey: 'two'});
        await renderChatDeliveryAnswer({idempotencyKey: 'two', turnId: 't2'}, {turn_id: 't2', response: 'I go first.'});
        assert.equal(shown().at(-1), 'I go first.');
        assert.equal(messages.children.length, before.length + 2);
        // A reply stands after what she said at her work while they waited for it, and before what they wrote next.
        appendMsg('user', 'Stop.', false, {chatRequestKey: 'three'});
        appendMsg('aura', 'They took my pawn.', false, {narration: true});
        appendMsg('aura', 'I moved my rook.', false, {narration: true});
        appendMsg('user', 'Thanks.', false, {chatRequestKey: 'four'});
        await renderChatDeliveryAnswer({idempotencyKey: 'three', turnId: 't3'}, {turn_id: 't3', response: 'Stopped.'});
        await renderChatDeliveryAnswer({idempotencyKey: 'four', turnId: 't4'}, {turn_id: 't4', response: 'Any time.'});
        assert.deepEqual(shown().slice(-6),
            ['Stop.', 'They took my pawn.', 'I moved my rook.', 'Stopped.', 'Thanks.', 'Any time.']);
    })().catch(error => {
        console.error(error);
        process.exitCode = 1;
    });
    """
    result = subprocess.run(["node", "-e", program], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_after_a_restart_a_remark_is_kept_with_the_last_exchange_on_disk(monkeypatch):
    from interface.routes import chat_memory_state

    recorded: list[dict] = []

    class Persistence:
        def record_turn(self, role, content, **kwargs):
            recorded.append({"role": role, "content": content, **kwargs})

    async def durable(**_kwargs):
        assert chat_memory_state._CHAT_REQUEST_SURFACE.get() == "owner", "read as the owner, whose desk it is"
        return [{"exchange_id": "0d62b5bc", "session_id": "s1", "said_after": ["an earlier remark"]}]

    monkeypatch.setattr(chat_memory_state, "_load_durable_conversation_exchanges", durable)
    monkeypatch.setattr(chat_memory_state.ServiceContainer, "get",
                        lambda name, default=None: Persistence() if name == "persistence" else default)

    async def keep():
        async with chat_memory_state._get_convo_lock():
            chat_memory_state._conversation_log.clear()
        return await chat_memory_state._keep_what_she_said_unasked("That page is the submit form.", "ambient_remark",
                                                                    1.0)

    assert asyncio.run(keep()) is True
    assert recorded and recorded[0]["cid"] == "0d62b5bc:after:2" and recorded[0]["role"] == "aura"
    assert recorded[0]["origin"] == "ambient_remark" and recorded[0]["metadata"] == {"unasked": True}


@pytest.mark.asyncio
async def test_a_remark_is_only_reported_kept_if_it_reaches_an_exchange(monkeypatch):
    from interface.routes import chat_memory_state

    class FailingStore:
        def record_turn(self, *args, **kwargs):
            raise OSError("disk unavailable")

    async def durable(**kwargs):
        return [{"exchange_id": "old", "session_id": "127.0.0.1:0000abcd:0000ef00"}]

    log = []
    monkeypatch.setattr(chat_memory_state, "_conversation_log", log)
    monkeypatch.setattr(chat_memory_state, "_load_durable_conversation_exchanges", durable)
    monkeypatch.setattr(chat_memory_state.ServiceContainer, "get",
                        lambda name, default=None: FailingStore() if name == "persistence" else default)

    assert not await chat_memory_state._keep_what_she_said_unasked("First.", "ambient_remark", 1.0)
    log.append({"id": "current", "session_id": "127.0.0.1:0000abcd:0000ef00", "status": "complete"})
    assert await chat_memory_state._keep_what_she_said_unasked("Second.", "ambient_remark", 2.0)
    assert log[-1]["said_after"][0]["words"] == "Second."


def test_an_open_obligation_does_not_hold_what_she_does_at_the_desk():
    """LIVE 16 November 2026, 08:32: her pointing was deferred by "A quiet moment with nothing asked of you"."""
    from core.executive.executive_core import ActionType, ExecutiveCore, Intent
    from core.executive.standing_authority import DESK_COMPANY_ORIGIN

    def held(origin):
        intent = Intent(goal="execute_tool:point_at_on_screen", action_type=ActionType.TOOL_CALL,
                        payload={"tool_name": "point_at_on_screen", "args": {"words": "Back"}, "origin": origin})
        return ExecutiveCore._temporal_safe_autonomous_tool_constraints(intent) is None

    assert not held(DESK_COMPANY_ORIGIN)
    assert held("autonomous_initiative_loop")


@pytest.mark.asyncio
async def test_desk_reads_and_stores_only_its_delivered_owner_conversation(monkeypatch, tmp_path):
    from core.brain.her_unprompted_turn import her_conversation_now_with
    from core.conversation import persistence, sitting
    from interface.routes import chat_memory_state

    store = persistence.ConversationPersistence(tmp_path / "desk-history.db")
    monkeypatch.setattr(persistence, "get_persistence", lambda: store)
    monkeypatch.setattr(chat_memory_state.ServiceContainer, "get",
                        lambda name, default=None: store if name == "persistence" else default)
    for exchange, session, principal, surface in (
        ("at-desk", "owner-desk", "bryan", "owner"),
        ("away", "paired-chat", "someone-else", "paired"),
        ("different", "owner-other", "bryan", "owner"),
    ):
        store.record_turn(
            "user", exchange, cid=f"{exchange}:user", session_id=session,
            principal_id=principal, principal_surface=surface,
        )
        store.record_turn(
            "aura", f"Replied to {exchange}.", cid=f"{exchange}:aura", session_id=session,
            principal_id=principal, principal_surface=surface,
        )
    now = time.time()
    active = sitting.DeskConversation("owner-desk", "bryan", "at-desk", now)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", active)
    async with chat_memory_state._get_convo_lock():
        chat_memory_state._conversation_log.clear()

    read = her_conversation_now_with("SCREEN", "Observed text", runtime_evidence=True)
    content = [item["content"] for item in read[:-1]]
    assert content == ["at-desk", "Replied to at-desk."]

    with sitting.bind_desk_conversation(active):
        assert await chat_memory_state._keep_what_she_said_unasked("A remark.", "ambient_remark", now)
    assert store.get_session_history("owner-desk")[-1]["cid"] == "at-desk:after:1"
    assert store.get_session_history("owner-other")[-1]["cid"] == "different:aura"

    with sitting.bind_desk_conversation(None):
        assert not await chat_memory_state._keep_what_she_said_unasked("Screen-only remark.", "ambient_remark", now)
