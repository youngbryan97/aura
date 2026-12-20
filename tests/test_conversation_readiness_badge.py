"""A thinner heartbeat must not read as "the conversation is not ready".

The websocket heartbeat is a lighter payload than /api/health and often omits
the conversation lane entirely. Treating that silence as not-ready appended the
blocker ``conversation_ready`` and flipped the header badge from ONLINE to the
literal string CONVERSATION_READY — measured live against an /api/health that
simultaneously reported ``conversation_ready: true``, ``lane.state: "ready"``
and ``blockers: []``.

Same defect class as the runtime-revision badge: absence of a reading is not a
failed reading. These tests run the production functions under node so the
behaviour is pinned, not just the source text.
"""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

AURA_JS = Path(__file__).resolve().parents[1] / "interface" / "static" / "aura.js"


def _extract(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    return source[start:end].strip()


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required")
def test_thin_heartbeat_keeps_the_last_known_conversation_readiness():
    source = AURA_JS.read_text(encoding="utf-8")
    production = _extract(source, "function bootSnapshotFromPayload(", "function runtimeRevisionPolicySatisfied(") + "\n" + _extract(
        source,
        "function blockerIsConversationReadiness(",
        "function conversationPayloadBusy(",
    )
    assert "payloadCarriesConversationReadiness" in production

    script = textwrap.dedent(
        f"""
        'use strict';
        const assert = require('node:assert/strict');
        const state = {{ conversationReady: false }};

        {production}

        const readyPoll = {{
            conversation_ready: true,
            conversation_lane: {{ state: 'ready', conversation_ready: true, readiness_blockers: [] }},
        }};
        const thinHeartbeat = {{ status: 'ok', healthy: true }};

        // A payload that speaks to readiness is judged on its own contents.
        assert.equal(payloadCarriesConversationReadiness(readyPoll), true);
        assert.equal(conversationPayloadReady(readyPoll, []), true);

        // A payload that does NOT speak to readiness must not claim not-ready.
        assert.equal(payloadCarriesConversationReadiness(thinHeartbeat), false);
        state.conversationReady = true;
        assert.equal(
            conversationPayloadReady(thinHeartbeat, []),
            true,
            'a thin heartbeat must inherit the last known readiness, not contradict it'
        );

        // And it must not invent readiness the client never observed.
        state.conversationReady = false;
        assert.equal(conversationPayloadReady(thinHeartbeat, []), false);

        // A payload that DOES carry the lane and says not-ready is still not ready.
        const warmingPoll = {{
            conversation_ready: false,
            conversation_lane: {{ state: 'warming', conversation_ready: false, readiness_blockers: [] }},
        }};
        state.conversationReady = true;
        assert.equal(
            conversationPayloadReady(warmingPoll, []),
            false,
            'an explicit not-ready reading must win over the remembered one'
        );

        // A real readiness blocker still suppresses readiness.
        state.conversationReady = true;
        assert.equal(conversationPayloadReady(readyPoll, ['conversation_ready']), false);
        assert.equal(conversationPayloadReady(readyPoll, ['conversation_lane:failed']), false);

        console.log('OK');
        """
    )
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "OK" in result.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required")
def test_background_work_is_operational_and_never_labelled_startup_or_replying():
    source = AURA_JS.read_text(encoding="utf-8")
    parts = [
        _extract(source, "const LANE_INITIALIZING_PLACEHOLDER", "function hydrateRecentConversation("),
        _extract(source, "function laneIsStandby(", "function surfaceWorkloadMode("),
        _extract(source, "function laneFailureClass(", "const REQUIRED_RUNTIME_PROBES"),
        _extract(source, "function conversationPayloadBusy(", "function runtimeHealthBlockers("),
        _extract(source, "const LANE_STATES =", "function applyConversationLane("),
    ]
    script = """
    const assert = require('node:assert/strict');
    const label = {};
    const placeholder = { querySelector: () => label };
    const DOM = { messages: { children: [] } };
    const $ = () => placeholder;
    const state = { conversationReady: false, runtimeHealthy: true };
    const chatHandoffScope = () => 'current-conversation';
    const conversationLaneFromPayload = payload => payload.conversation_lane;
    """ + "\n".join(parts) + """
    state.conversationLane = { state: 'ready', conversation_ready: false,
                               foreground_owned: false, active_generations: 1 };
    assert.equal(conversationLaneStatusText(state.conversationLane), 'Working');
    assert.equal(laneHealthIsOperational(state.conversationLane, 'working'), true);
    updateLanePlaceholder();
    assert.equal(label.textContent, 'Aura is working on another task.');
    state.conversationLane.foreground_owned = true;
    updateLanePlaceholder();
    assert.equal(label.textContent, 'Aura is working on another task.');
    state.isSubmitting = true;
    state.activeChatRequest = { handoffScope: 'previous-conversation' };
    updateLanePlaceholder();
    assert.equal(label.textContent, 'Aura is working on another task.');
    state.activeChatRequest.handoffScope = 'current-conversation';
    state.conversationLane.foreground_user_waiting = false;
    assert.equal(conversationPayloadBusy({ conversation_lane: state.conversationLane }), false);
    updateLanePlaceholder();
    assert.equal(label.textContent, 'Aura is working on another task.');
    state.conversationLane.foreground_user_waiting = true;
    assert.equal(conversationPayloadBusy({ conversation_busy: false, conversation_lane: state.conversationLane }), false);
    assert.equal(conversationPayloadBusy({ conversation_lane: state.conversationLane }), true);
    updateLanePlaceholder();
    assert.equal(label.textContent, 'Aura is replying.');
    state.conversationReady = true;
    updateLanePlaceholder();
    assert.equal(placeholder.hidden, true);
    """
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
