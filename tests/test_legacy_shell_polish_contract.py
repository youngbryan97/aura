import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _code_only(js: str) -> str:
    """Strip comments so a "we used to do X" note explaining a fix cannot
    satisfy — or trip — an assertion about what the code still does."""
    js = re.sub(r"/\*.*?\*/", "", js, flags=re.S)
    js = re.sub(r"^\s*//.*$", "", js, flags=re.M)
    return js


def test_legacy_shell_keeps_constitutional_health_slots():
    html = (PROJECT_ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")

    required_ids = [
        "brand-status-dot",
        "hud-status",
        "c-policy-mode",
        "c-fragmentation",
        "c-contradictions",
        "c-contested",
        "c-commitments",
        "c-tools-available",
        "health-flags",
        "rolling-summary",
        "phenomenal-summary",
        "tool-available-count",
        "tool-degraded-count",
        "tool-voice-state",
        "tool-last-stage",
        "tool-last-detail",
    ]

    for item in required_ids:
        assert f'id="{item}"' in html, f"legacy shell missing {item}"


def test_legacy_shell_frontend_uses_bootstrap_and_tool_catalog():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "/api/ui/bootstrap" in js
    assert "/api/tools/catalog" in js
    assert "tool_event" in js
    assert "hydrateBootstrap" in js
    assert "renderToolCatalog" in js


def test_legacy_shell_keeps_policy_deferral_neutral():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function toolEventIsDeferred(event)" in js
    assert "resultStatus === 'deferred'" in js
    assert "typeof rawResult === 'string'" in js
    assert "deferralSignals.some(" in js
    assert "const deferred = toolEventIsDeferred(event);" in js
    assert "if (!deferred && event && ['failed', 'rejected', 'degraded']" in js


def test_legacy_shell_presents_cold_standby_as_not_ready_shell_state():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function laneIsStandby" in js
    assert "if (laneIsStandby(lane)) return 'preparing';" in js
    assert "CORTEX PREPARING" in js
    assert "Aura is ready. Cortex will warm on first turn." not in js
    assert "syncSplashState(payload);" in js
    assert "Live shell is still syncing. Aura is stabilizing background channels..." in js
    assert "setTimeout(() => dismissSplash(), 8000)" not in js


def test_legacy_shell_placeholder_is_system_status_not_aura_speech():
    html = (PROJECT_ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "Conversation lane initializing. Waiting for verified Aura reply path..." in html
    assert "Conversation lane initializing. Waiting for verified Aura reply path..." in js
    assert "Aura: Infinity online. Synchronizing cognitive drives" not in html
    assert "Aura: Infinity online. Synchronizing cognitive drives" not in js


def test_legacy_shell_presents_active_generation_as_working_not_unavailable():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function laneHasActiveGeneration" in js
    assert "active_generation_in_flight" in js
    assert "Number(lane.active_generations || 0) > 0" in js
    # "Thinking" is a FOREGROUND generation. A background pass of her own
    # holds the lane without owning the foreground and is not her thinking
    # about the message in the composer.
    assert "function laneHasForegroundGeneration" in js
    assert "(lane.foreground_user_waiting ?? lane.foreground_owned) === false" in js
    assert "if (laneHasForegroundGeneration(lane)) return 'thinking';" in js
    assert "CORTEX THINKING" in js
    assert "lane.conversation_ready === false && !laneHasActiveGeneration(lane)" in js
    assert "lane.conversation_ready === false && !laneHasActiveGeneration(lane)" in js


def test_legacy_shell_does_not_hide_lane_failures_as_generic_warming():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function laneFailureClass" in js
    assert "memory_pressure_refused_worker_spawn" in js
    assert "projected_process_tree_rss" in js
    assert "model_load_headroom" in js
    assert "visible_conversation_probe_missing" in js
    assert "endpoint_timeout" in js
    assert "if (failureClass === 'memory_guard') return 'memory_guard';" in js
    assert "if (failureClass === 'cognitive_engine') return 'route_blocked';" in js
    assert "if (failureClass === 'timeout') return 'timeout';" in js
    assert "CORTEX MEMORY GUARD" in js
    assert "CORTEX ROUTE BLOCKED" in js
    assert "CORTEX TIMEOUT" in js


def test_legacy_shell_matches_conversation_lane_timeout_budget():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function conversationLaneRequestTimeoutMs" in js
    assert "CHAT_REQUEST_TIMEOUT_READY_MS = 335000" in js
    assert "CHAT_REQUEST_TIMEOUT_RECOVERING_MS = 395000" in js
    assert "const requestTimeoutMs = conversationLaneRequestTimeoutMs(state.conversationLane);" in js
    assert "const requestTimeoutMs = 90000;" not in js


def test_legacy_shell_has_neural_feed_backpressure_controls():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "THOUGHT_QUEUE_MAX = 160" in js
    assert "function normalizeThoughtEvent" in js
    assert "function buildThoughtFingerprint" in js
    assert "function coalesceThoughtQueueItem" in js
    assert "state.thoughtQueue.splice(0, state.thoughtQueue.length - THOUGHT_QUEUE_MAX + 1);" in js


def test_legacy_shell_has_dark_boot_recovery_guard_before_external_assets():
    html = (PROJECT_ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")

    critical_style = html.index('id="aura-critical-boot-style"')
    first_external_script = html.index('<script src="/static/error_banner.js">')
    assert critical_style < first_external_script
    assert "window.__auraLegacyShellGuardInstalled" in html
    assert "window.__auraShowHardRecovery" in html
    assert "legacy_shell_load_timeout" in html
    assert "/api/ui/shell-error" in html
    assert "/api/dashboard/snapshot" in html
    assert 'href="/logs"' not in html


def test_legacy_shell_marks_ready_only_after_full_script_install():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function markLegacyShellReady()" in js
    assert "window.__auraLegacyShellReady = true;" in js
    assert "document.body.dataset.auraShell = 'ready';" in js
    assert js.rfind("markLegacyShellReady();") > js.rfind("$('regen-btn')?.addEventListener('click', regenerateResponse);")


def test_legacy_shell_neural_feed_receives_health_liveness_pulses():
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "lastNeuralPulseAt" in js
    assert "lastSemanticThoughtAt" in js
    assert "lastHealthWarningPulseAt" in js
    assert "NEURAL_LIVENESS_PULSE_MS = 30000" in js
    assert "HEALTH_POLL_REMINDER_MS = 5 * 60 * 1000" in js
    assert "function queueNeuralLivenessCard" in js
    assert "function publishHealthNeuralPulse" in js
    assert "const interval = warning ? HEALTH_POLL_REMINDER_MS : NEURAL_LIVENESS_PULSE_MS;" in js
    assert "warningReminderDue = warning" in js
    assert "if (warning) state.lastHealthWarningPulseAt = now;" in js
    assert "function conversationPayloadReady" in js
    assert "conversationPayloadReady(payload, blockers)" in js
    assert "lane.conversation_ready === true || payload.conversation_ready === true" not in js
    assert "publishHealthNeuralPulse(payload, 'websocket_heartbeat');" in js
    assert "publishHealthNeuralPulse(d, 'health_poll');" in js
    assert "function recordHealthPollFailure" in js
    assert "health endpoint unavailable; retaining last known state" in js
    assert "endpoint recovered after" in js


def test_lane_state_is_a_key_not_the_words_shown_to_the_user():
    """The tier badge used to recover the lane state by string-comparing the
    text already rendered in the header (`laneText === 'cortex thinking'`).
    Any rewording silently collapsed every state into CORTEX WARMING, so the
    words could not be improved without breaking the badge. State and
    presentation are separate now, and must stay that way."""
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    assert "function conversationLaneStateKey" in js
    assert "const LANE_STATES = {" in js
    assert "tierEl.textContent = laneWords.tier;" in js
    # No consumer may branch on the rendered label.
    assert "laneText ===" not in _code_only(js)



def test_global_generation_labels_replying_only_for_the_current_delivery():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to exercise the live shell logic")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    functions = "\n".join(
        re.search(r"^function " + name + r"\(.*?^}", js, re.M | re.S).group()
        for name in ("laneHasActiveGeneration", "laneHasForegroundGeneration", "chatHandoffScope",
                     "conversationLaneStateKey")
    )
    script = functions + """
    const state = { accessProfile: { surface: "desktop", handoff_scope: "a".repeat(64) } };
    const lane = { state: "ready", conversation_ready: false, active_generations: 1, foreground_owned: true };
    const values = [conversationLaneStateKey(lane)];
    state.isSubmitting = true;
    state.activeChatRequest = { handoffScope: "desktop:" + "b".repeat(64) };
    values.push(conversationLaneStateKey(lane));
    state.activeChatRequest.handoffScope = chatHandoffScope();
    values.push(conversationLaneStateKey(lane));
    lane.foreground_owned = false;
    values.push(conversationLaneStateKey(lane));
    function laneFailureClass() { return ""; }
    console.log(JSON.stringify(values));
    """
    result = subprocess.run([node], input=script, text=True, capture_output=True, check=True, timeout=10)
    assert json.loads(result.stdout) == ["working", "working", "thinking", "working"]


def test_shell_never_prints_raw_runtime_blocker_tokens_as_status():
    """`runtimeHealthStatusText` returned `blockers.slice(0, 2).join(', ')`,
    so the first line a newcomer read could be
    `RUNTIME_REQUIRED_PROBES, PROBE:KERNEL`. The tokens are still carried —
    tooltip and data-raw — but the visible line is a sentence."""
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")

    assert "blockers.slice(0, 2).join(', ')" not in _code_only(js)
    assert "window.AuraShellLexicon" in js
    assert "statusEl.dataset.raw = rawText" in js
    assert "function statusExplanation" in js
    assert '<script src="/static/shell_lexicon.js"></script>' in html
    # The lexicon must load before the shell that consumes it.
    assert html.index("shell_lexicon.js") < html.index("/static/aura.js")


def test_hard_recovery_panel_leads_with_a_sentence_not_a_token():
    """The recovery panel is what a person sees when the window has already
    failed — the worst moment to hand them `legacy_shell_load_timeout` as the
    first line. It gets a sentence first and keeps the reason verbatim in the
    <pre> below.

    The table is inline on purpose: this guard has to work when aura.js and
    shell_lexicon.js never loaded, so it cannot depend on either."""
    html = (PROJECT_ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")

    guard = _code_only(
        html[html.index("window.__auraLegacyShellGuardInstalled") : html.index("</script>")]
    )
    assert "SAID_PLAINLY" in guard
    assert "shell_lexicon" not in guard, "the boot guard must not depend on a later script"
    assert "AuraShellLexicon" not in guard

    # Every reason showRecovery can raise needs an entry.
    for reason in (
        "legacy_shell_load_timeout",
        "legacy_shell_runtime_error",
        "legacy_shell_unhandled_rejection",
        "legacy_shell_fault",
    ):
        assert f'showRecovery("{reason}"' in html or f"{reason}:" in html, reason
        assert f"{reason}:" in html, f"SAID_PLAINLY missing {reason}"

    # The raw reason and detail still reach the panel unchanged.
    assert 'root.querySelector("pre").textContent = safeReason + "\\n" + safeDetail;' in html
    assert 'root.querySelector(".aura-hard-recovery-said").textContent = plainly;' in html


def test_shell_lexicon_translates_every_blocker_the_shell_can_raise():
    """A blocker the shell can push must have an entry, or the lexicon is
    decorative and the raw token reaches the user anyway."""
    lex = (PROJECT_ROOT / "interface" / "static" / "shell_lexicon.js").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")

    for token in (
        "runtime_required_probes",
        "runtime_health_unavailable",
        "runtime_transport_only",
        "conversation_transport",
    ):
        assert f"blockers.push('{token}')" in js or f"['{token}']" in js, token
        assert token in lex, f"lexicon missing {token}"

    # Added whenever a reading does not show the reply path ready; it reached
    # the header as 'Aura reported "conversation_ready", which this window does
    # not have a description for' on 4 December 2026.
    assert "blockers.concat('conversation_ready')" in js
    assert "conversation_ready: {" in lex, "lexicon missing conversation_ready"
    ws = (PROJECT_ROOT / "interface" / "websocket_manager.py").read_text(encoding="utf-8")
    assert 'blockers.append(f"conversation_reason:' in ws
    assert "/^conversation_reason:/" in lex, "lexicon missing conversation_reason:"

    # Every probe group the shell requires needs a description.
    assert "REQUIRED_RUNTIME_PROBES = ['kernel', 'inference', 'memory', 'scheduler', 'tool_governance']" in js
    for group in ("kernel", "inference", "memory", "scheduler", "tool_governance"):
        assert f"'probe:{group}'" in lex, f"lexicon missing probe:{group}"

    # Unknown tokens must still degrade to a sentence, never to a bare slug.
    assert "function fallback" in lex
    assert "does not have a description for" in lex


def test_server_keeps_legacy_shell_as_default_route():
    server = (PROJECT_ROOT / "interface" / "server.py").read_text(encoding="utf-8")

    assert 'ui = LEGACY_UI_INDEX if LEGACY_UI_INDEX.exists() else (SHELL_DIST_DIR / "index.html")' in server
    assert 'fallback = LEGACY_UI_INDEX if LEGACY_UI_INDEX.exists() else (SHELL_DIST_DIR / "index.html")' in server
    assert '"shell": "legacy_shell" if LEGACY_UI_INDEX.exists() else "react_shell"' in server


def test_react_shell_is_opt_in_so_original_hud_stays_canonical():
    server = (PROJECT_ROOT / "interface" / "server.py").read_text(encoding="utf-8")
    system = (PROJECT_ROOT / "interface" / "routes" / "system.py").read_text(encoding="utf-8")

    assert "AURA_ENABLE_REACT_SHELL" in server
    assert "if LEGACY_UI_INDEX.exists() and not _react_shell_enabled():" in server
    assert '"canonical_shell": "legacy_shell"' in server
    assert "experimental_shell_enabled" in system


def test_a_ready_worker_cannot_label_blocked_conversation_ready():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to execute the shipped health-card projection")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    publish = js[js.index("function publishHealthNeuralPulse"):js.index("function syncNeuralFeedMode")]
    script = """
const state = {}, window = {};
const NEURAL_LIVENESS_PULSE_MS = 30000, HEALTH_POLL_REMINDER_MS = 300000;
const healthPulseFingerprint = () => 'first';
const runtimeHealthBlockers = p => p.blockers;
const payloadRuntimeHealthy = () => false;
const conversationPayloadReady = () => false;
const conversationPayloadBusy = () => false;
const conversationLaneFromPayload = p => p.conversation_lane;
const bootSnapshotFromPayload = p => p.boot || {};
const queueNeuralLivenessCard = (headline, options) => console.log(options.fullMessage);
""" + publish + """
publishHealthNeuralPulse({
    blockers: ['conversation_ready', 'conversation_reason:chat_dependencies_warming'],
    conversation_lane: {state: 'ready'}
});
publishHealthNeuralPulse({
    blockers: ['healthy', 'runtime_contract_healthy', 'important:compute_orchestrator',
        'important:unified_runtime_pressure'],
    conversation_lane: {state: 'ready'},
    runtime_probe_healthy: true,
    proof_readiness_healthy: false,
    integrity: {proof_blockers: ['integrity:runtime_tainted:L']}
});
"""
    output = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    assert "conversation not ready; inference lane ready" in output
    assert "conversation ready" not in output
    assert "probes unreported" in output
    assert "probes pass" in output
    assert "blockers: important:compute_orchestrator, important:unified_runtime_pressure" in output
    assert "proof integrity degraded: runtime_tainted:L" in output
    assert "blockers: healthy" not in output


def test_proof_only_vault_failure_has_a_runtime_headline():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to execute the shipped health-card projection")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    publish = js[js.index("function healthPulseFingerprint"):js.index("function syncNeuralFeedMode")]
    script = """
const state = {}, window = {};
const NEURAL_LIVENESS_PULSE_MS = 30000, HEALTH_POLL_REMINDER_MS = 300000;
const runtimeHealthBlockers = () => [];
const payloadRuntimeHealthy = () => true;
const conversationPayloadReady = () => true;
const conversationPayloadBusy = () => false;
const conversationLaneFromPayload = () => ({state: 'ready'});
const bootSnapshotFromPayload = () => ({});
let now = 10000000;
Date.now = () => now;
const queueNeuralLivenessCard = (headline, options) => {
    state.lastNeuralPulseAt = now;
    console.log(JSON.stringify({headline, ...options}));
};
""" + publish + """
const integrity = {
    proof_blockers: ['integrity:Encrypted memory vault is unavailable.'],
    memory_vault: {state: 'unavailable', failure: 'key_unavailable'}
};
const payload = {status: 'ok', healthy: true, runtime_probe_healthy: true, proof_readiness_healthy: false, integrity};
publishHealthNeuralPulse(payload);
integrity.memory_vault.failure = 'existing_payload_unverified';
publishHealthNeuralPulse(payload);
now += NEURAL_LIVENESS_PULSE_MS + 1;
publishHealthNeuralPulse(payload);
now += HEALTH_POLL_REMINDER_MS;
publishHealthNeuralPulse(payload);
"""
    output = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    first, second, reminder = [json.loads(line) for line in output.splitlines()]
    assert first["headline"] == "Chat is ready. Proof certification has open checks."
    assert second["headline"] == "Chat is ready. Proof certification requires an authenticated memory vault."
    assert second["source"] == "Aura.Runtime" and second["level"] == "warning"
    assert "Encrypted memory vault is unavailable." in second["fullMessage"]
    assert reminder["headline"] == second["headline"] and not reminder["force"]


def test_nested_bootstrap_and_flat_health_use_the_same_reply_readiness():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to execute the shipped readiness projection")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    projection = js[js.index("function bootSnapshotFromPayload"):js.index("function runtimeHealthStatusText")]
    script = """
const state = {conversationReady: true};
const runtimeRevisionPolicyBlocker = () => null;
const runtimeRevisionPolicySatisfied = () => true;
const requiredProbesFromPayload = () => ({});
const requiredRuntimeProbesPass = () => true;
const laneHasActiveGeneration = lane => lane.active_generations > 0;
""" + projection + """
const live = {state: 'ready', conversation_ready: true, readiness_blockers: []};
const boot = {status: 'ready', ready: true, conversation_ready: true, blockers: []};
const nested = {conversation: {lane: live}, telemetry: {boot}};
const flat = {conversation_lane: live, conversation_ready: true, boot};
const failed = {...nested, conversation: {lane: {...live, conversation_ready: false}}};
const contradiction = {...nested, conversation_ready: false};
const missingLane = {telemetry: {boot}};
const busy = {...nested, conversation: {lane: {...live, conversation_ready: false, active_generations: 1}}};
console.log(JSON.stringify([nested, flat, failed, contradiction, missingLane, busy, {}].map(runtimeHealthBlockers)));
console.log(JSON.stringify([nested, flat, failed, contradiction, missingLane].map(payloadRuntimeHealthy)));
"""
    output = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    blockers, health = map(json.loads, output.splitlines())
    assert blockers == [[], [], ["conversation_ready"], ["conversation_ready"], ["conversation_ready"], [], []]
    assert health == [True, True, False, False, False]


def test_affect_gauges_render_the_scale_and_source_declared_by_health():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to execute the shipped gauge projection")
    js = (PROJECT_ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    render = js[js.index("function updateTelemetry"):js.index("function setLatencyStatus")]
    script = """
const state = {feelingSeen: true};
const DOM = {telemetry: {curiosity: {style: {}}, cVal: {}}};
const refreshMetricGuide = () => {};
""" + render + """
const t = DOM.telemetry;
updateTelemetry({curiosity: 1, metric_sources: {curiosity: 'liquid_substrate'}}, {affectPercentages: true});
console.log(t.curiosity.style.width, t.cVal.textContent, t.cVal.title);
updateTelemetry({curiosity: 0.9});
console.log(t.curiosity.style.width, t.cVal.textContent);
updateTelemetry({}, {affectPercentages: true});
console.log(t.curiosity.style.width, t.cVal.textContent);
"""
    output = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    assert output.splitlines() == ["1% 1% Source: liquid substrate", "1% 1%", "0% --"]
