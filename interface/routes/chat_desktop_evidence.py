"""Desktop objectives, the searches they need, and what the screen showed.

Lifted out of `interface/routes/chat.py`, which was 24,185 lines. These
functions read a desktop request, decide whether it can be executed without
first spending a foreground model call, gather the search evidence a request
requires, and say what a run actually changed. None of them touch the chat
module's own state — they take what they need and return an answer — which is
what made them the first ones that could leave.
"""
from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.container import ServiceContainer
from core.conversation.word_markers import names_any
from core.language.stated_window import DEFAULT_RECENT_WINDOW_DAYS as _CURRENT_SEARCH_DAYS
from core.language.told_and_asked import what_is_put_to_her
from core.language.whose_words import leaves_her_words_to_supply, the_words_are_there
from core.runtime.errors import record_degradation
from core.runtime.structured_input import (
    analyze_prompt_shape,
    answer_surface_token_floor,
)
from core.runtime.what_this_turn_asks import is_done_and_not_said
from core.utils.completed_capability import make_completed_capability_evidence
from core.utils.intent_normalization import normalize_memory_intent_text
from interface.routes import chat_capability_inventory as _chat_capability_inventory  # noqa: E402
from interface.routes import chat_desktop_objective as _chat_desktop_objective  # noqa: E402
from interface.routes import chat_desktop_repair as _chat_desktop_repair  # noqa: E402
from interface.routes import chat_memory_state as _chat_memory_state  # noqa: E402
from interface.routes import chat_preflight as _chat_preflight  # noqa: E402
from interface.routes import chat_runtime_proof as _chat_runtime_proof  # noqa: E402
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS, _SEARCH_SKILL_NAMES, logger
from interface.routes.chat_turn_evidence import (
    _build_explicit_local_file_artifact,
    _read_named_document,
)

if TYPE_CHECKING:
    from core.conversation.what_the_world_says import WorldEvidence

# Lifted alongside this module; imported rather than re-derived.
from .chat_lane_bookkeeping import (
    _resolve_chat_response_contract,
    _user_requested_research_memory_save,
)


def _extract_repo_probe_request(user_message: str) -> dict[str, str] | None:
    text = str(user_message or "").strip()
    if not text:
        return None

    patterns = (
        (
            r"^(?:read|open|inspect)\s+([A-Za-z0-9_./~-]+\.[A-Za-z0-9]+)\s+and\s+tell me\s+the\s+first\s+non-comment\s+dependency\s+line[.?!]*$",
            "first_non_comment_dependency_line",
        ),
        (
            r"^(?:read|open|inspect)\s+([A-Za-z0-9_./~-]+\.[A-Za-z0-9]+)\s+and\s+tell me\s+the\s+first\s+non-comment\s+line[.?!]*$",
            "first_non_comment_line",
        ),
        (
            r"^(?:read|open|inspect)\s+([A-Za-z0-9_./~-]+\.[A-Za-z0-9]+)\s+and\s+tell me\s+how many\s+lines(?:\s+it\s+has)?[.?!]*$",
            "line_count",
        ),
    )
    for pattern, mode in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match:
            return {"target": match.group(1), "mode": mode}
    return None


def _desktop_live_reply_token_budget(
    user_message: str,
    *,
    capability_inventory_contract: bool,
    bounded_planning_contract: bool,
    memory_state_contract: bool,
    memory_state_contract_covers_turn: bool = True,
) -> int:
    """Allocate live reply capacity from semantic workload, not route name.

    The desktop lane intentionally uses a compact prompt, but "compact" must
    not imply a small completion for multi-step planning.  Keeping this policy
    beside the route classifiers also prevents backend and live UI calls from
    silently receiving different reasoning budgets for the same request.

    A memory-state turn gets the small budget only when the memory request is
    the whole turn — the same rule the engine's ladder applies. The engine
    floors currently rescue a compound turn that arrives here capped at 384,
    which makes this a latent duplicate of a defect already fixed downstream
    rather than a live one; two places deciding the same thing differently is
    how it comes back.
    """

    if memory_state_contract and memory_state_contract_covers_turn:
        return 384
    if capability_inventory_contract:
        return 384

    shape = analyze_prompt_shape(user_message)
    structural_floor = answer_surface_token_floor(user_message)
    question_parts = int(getattr(shape, "question_parts", 0) or 0)
    extended = bool(
        bounded_planning_contract
        or getattr(shape, "prefers_extended_answer", False)
        or getattr(shape, "requires_single_reply_coverage", False)
        or question_parts >= 2
    )
    if extended:
        return max(1536, structural_floor)
    if len(str(user_message or "")) > 600:
        return max(1280, structural_floor)
    return max(896, structural_floor)


def _desktop_cognitive_failure_repair_target(reason: str) -> str:
    """Choose the narrowest implementation surface implicated by a failed turn."""

    normalized = str(reason or "").lower()
    # Substring, deliberately: `reason` is a failure CODE, not a sentence —
    # "cognitive_reply_failed", "no_thought", "quality_gate_rejected" — and
    # its words are joined by underscores rather than spaces.
    if any(marker in normalized for marker in ("timeout", "no_thought", "empty")):
        return "core/brain/llm/mlx_client.py"
    if any(marker in normalized for marker in ("quality", "unsafe", "failure_envelope")):
        return "core/phases/response_generation.py"
    return "core/brain/cognitive_engine.py"


def _status_represents_governed_action_result(status: str | None) -> bool:
    proof_status = str(status or "").strip()
    if proof_status.startswith(
        (
            "live_proof",
            "desktop_objective",
            "program_dna",
            "rsi_self_improvement",
            "web_interlocutor",
        )
    ):
        return True
    return proof_status in {
        # The executor stopped to be told it may. 23 December 2026 the check of answers refused that sentence as an
        # answer, and another model answered in place of the question.
        "approval_required",
        "desktop_objective",
        "desktop_task",
        "computer_use",
        "file_operation",
        "improve_own_code",
        "program_dna_reconstruct",
        "web_interlocutor",
    }


def _governed_desktop_response_authority(
    *,
    desktop_result: Any,
    action_episode: Any,
) -> tuple[bool, str]:
    """Prove an exact action-result serialization from its governed source.

    Successful actions require observable effect receipts. Failed actions have
    a different truth condition: a governed executor authoritatively reported
    that the requested effect did not occur. The action episode records which
    condition was established, so the response contract must consult it before
    applying the success-only verifier.
    """

    if isinstance(action_episode, dict) and action_episode.get("authority_proven") is True:
        reason = str(action_episode.get("authority_reason") or "").strip()
        return True, reason or "governed_action_episode"
    if isinstance(desktop_result, dict):
        return _chat_desktop_objective._verified_desktop_task_result(desktop_result)
    return False, "desktop_result_missing"


def _collect_governed_action_lane_status(status: str) -> dict[str, Any]:
    """Return truthful lane status for a completed governed action response.

    Tool/action results should carry their own success evidence. They must not
    falsely mark inference healthy, but the desktop UI also must not treat a
    stale post-action generation timeout as proof that the completed action
    failed. Runtime heartbeat remains the authority for kernel/inference health.
    """
    lane = _chat_preflight._collect_conversation_lane_status()
    from interface.routes.chat_work_beside import HANDS_FULL, UNDER_WAY

    if status in (UNDER_WAY, HANDS_FULL):
        lane["governed_action_status"] = status
        lane["governed_action_in_progress"] = status == UNDER_WAY
        return lane
    lane["governed_action_result"] = True
    lane["governed_action_status"] = str(status or "governed_action")
    lane["governed_action_completed_at"] = time.time()
    if not bool(lane.get("conversation_ready", False)):
        lane["governed_action_health_note"] = (
            "governed action completed; heartbeat/required probes remain authoritative "
            "for inference readiness"
        )
    return lane


def _desktop_required_bounded_reply_status(
    user_message: str,
    reply_text: Any,
    lane: dict[str, Any] | None,
) -> str:
    """Classify governed bounded desktop replies before labeling full cognition.

    `_run_cognitive_engine_chat_turn()` may return deterministic contracts for
    low-risk desktop turns when the foreground model lane is cold, busy, or
    unsafe to allocate. Those replies are valid live-runtime behavior, but they
    are not evidence that the heavy CognitiveEngine completed a foreground
    generation. Keep the wire status precise so the UI and health gates cannot
    accidentally treat a bounded contract as a fully warm Cortex turn.
    """

    reply = str(reply_text or "").strip()
    if not reply:
        return ""

    def _matches_bounded_contract(expected: str | None) -> bool:
        if not expected:
            return False
        return _chat_memory_state._normalize_user_message(
            reply
        ) == _chat_memory_state._normalize_user_message(expected)

    if _chat_preflight._is_explicit_capability_inventory_request(user_message):
        return "cognitive_engine_capability_inventory"
    if _matches_bounded_contract(_chat_desktop_repair._build_bounded_planning_reply(user_message)):
        return "cognitive_engine_bounded_planning"
    if _matches_bounded_contract(
        _chat_desktop_repair._build_failure_mode_surface_reply(user_message)
    ):
        return "cognitive_engine_failure_mode_surface"
    return ""


def _extract_explicit_local_file_path(user_message: str) -> str | None:
    text = str(user_message or "")
    if not re.search(r"\b(?:create|write|save|generate|build|make)\b", text, re.IGNORECASE):
        return None
    match = re.search(
        r"(?:to|at|as|into|path)\s+([A-Za-z0-9_./-]+\.(?:html|js|css|py|md|txt|json|csv))\b",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    candidate = match.group(1).strip()
    if candidate.startswith(("/", "../")) or ".." in Path(candidate).parts:
        return None
    return candidate


async def _execute_explicit_local_file_objective(user_message: str) -> dict[str, Any] | None:
    if _chat_runtime_proof._is_live_runtime_proof_request(user_message):
        return None
    path = _extract_explicit_local_file_path(user_message)
    if not path:
        return None
    content = _build_explicit_local_file_artifact(user_message, path)
    if content is None:
        return None
    result = await _chat_capability_inventory._execute_governed_live_skill(
        "file_operation",
        {"action": "write", "path": path, "content": content},
        objective=str(user_message or ""),
        extra_context={
            "route": "chat.explicit_local_file_objective",
            "origin": "desktop_ui",
            "source": "desktop_ui",
            "explicit_local_file_objective": True,
        },
    )
    if not isinstance(result, dict):
        result = {"ok": bool(result), "result": result}
    if not result.get("ok"):
        return {
            "ok": False,
            "response": (
                "I routed the file objective through governed file_operation, "
                f"but the write did not complete: {result.get('error') or result}."
            ),
            "status": "file_operation",
            "data": {"path": path, "result": result},
        }
    abs_path = (Path.cwd() / path).resolve()
    exists = abs_path.exists()
    return {
        "ok": exists,
        "response": (
            f"I created `{path}` through the governed file_operation path"
            f"{' and verified it exists on disk' if exists else ', but verification did not find it on disk'}."
        ),
        "status": "file_operation",
        "data": {
            "path": path,
            "absolute_path": str(abs_path),
            "exists": exists,
            "bytes": len(content.encode("utf-8")),
            "result": result,
        },
    }


def _its_evidence_is_on_her_disk(user_message: str) -> bool:
    """The request names a file or a folder that is on her disk, so what answers it is read there, not on the web."""
    # A file on this disk is not a live-search question.
    #
    # LIVE 2026-08-17: "read the file CONTRIBUTING.md and tell me the first
    # rule it states" resolved to a contract with requires_search=True and was
    # dispatched to web_search, which failed with an empty error. The turn
    # ended "I attempted to read the file and it failed", offering to check
    # whether the file exists — it was in the repo root the whole time, and no
    # search result could ever have answered the question.
    #
    # A filename that RESOLVES inside her roots settles this: the bytes are
    # local, so the evidence is local.
    try:
        from core.conversation.filesystem_check import requested_file_read

        named_file = requested_file_read(user_message)
    except _CHAT_RECOVERABLE_ERRORS:
        # not a failure: no resolvable filename found, so the comment above
        # does not apply and the turn keeps looking for its evidence.
        named_file = None
    if named_file is not None and named_file.exists:
        return True
    # A DIRECTORY on this disk settles it for the same reason.
    #
    # The reader above finds a named file; "debug the project at <path>" names
    # a folder, so this fell through.
    #
    # LIVE 2026-08-27: a request to diagnose a project ran a web search for the
    # user's whole sentence, path included, and came back with GitHub issues
    # about disk usage under /private/tmp/claude-501. The search itself then
    # threw all five results away as irrelevant — correctly — having spent the
    # turn's tool budget on a question whose evidence was on the disk.
    try:
        from core.language.named_paths import first_existing_path

        if first_existing_path(user_message) is not None:
            return True
    except _CHAT_RECOVERABLE_ERRORS:
        # not a failure: one signal of several that the evidence is local,
        # and the checks below still run.
        pass
    # A directory named RELATIVE to her roots, and asked about as a count.
    #
    # The reader above sees absolute paths. "core/consciousness" is a folder
    # in her own tree, and the count observable already resolves it there.
    #
    # LIVE 2026-09-16: "How many Python files are under core/consciousness in
    # your source tree, and which one is the largest by bytes?" was routed to
    # web_search as required desktop search evidence. The search was vetoed,
    # the veto was logged as a failed search, and the count that would have
    # answered was never taken.
    try:
        from core.conversation.filesystem_check import requested_filesystem_count

        counted = requested_filesystem_count(user_message)
    except _CHAT_RECOVERABLE_ERRORS:
        # not a failure: no count was asked for that this can read, so the
        # request names nothing on her disk that this can find.
        counted = None
    return counted is not None and bool(counted.exists)


def _should_collect_desktop_required_search_evidence(
    user_message: str,
) -> tuple[bool, str, Any | None]:
    if not str(user_message or "").strip():
        return False, "", None
    if _chat_preflight._looks_like_desktop_objective(user_message):
        return False, "", None
    if _its_evidence_is_on_her_disk(user_message):
        return False, "", None
    # A document the person addressed directly is not a search question
    # either, for the same reason: the bytes are AT that address.
    #
    # LIVE 2026-08-20: "read https://api.open-meteo.com/v1/forecast?...
    # &latitude=64.15 and tell me the temperature it reports" ran a 33-second
    # web_search whose results were the API's documentation, whose example
    # uses New York. The fetch succeeded on the same turn, and she answered
    # from the search: "the result seems to be a link to an API page with
    # different coordinates (New York City)".
    try:
        from core.intent.opaque_spans import first_named_url

        if first_named_url(user_message):
            return False, "", None
    except _CHAT_RECOVERABLE_ERRORS:
        # not a failure: no named URL found, and the contract below decides.
        pass
    contract = _resolve_chat_response_contract(user_message)
    if not contract or not getattr(contract, "requires_search", False):
        return False, "", contract
    required_skill = str(getattr(contract, "required_skill", "") or "web_search").strip()
    if required_skill and required_skill not in _SEARCH_SKILL_NAMES:
        return False, "", contract
    query = str(getattr(contract, "search_query", "") or user_message or "").strip()
    return True, query[:240], contract


def _search_result_entries(result: dict[str, Any]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    raw_entries: list[Any] = []
    for key in ("results", "sources", "items"):
        value = result.get(key)
        if isinstance(value, list):
            raw_entries.extend(value)
    if not any(isinstance(result.get(k), list) for k in ("results", "sources", "items")) and any(
        result.get(key) for key in ("url", "source", "title", "summary", "answer")
    ):
        raw_entries.append(result)
    for raw in raw_entries:
        if not isinstance(raw, dict):
            continue
        title = " ".join(
            str(raw.get("title") or raw.get("name") or raw.get("source_title") or "").split()
        )
        url = " ".join(str(raw.get("url") or raw.get("href") or raw.get("source") or "").split())
        snippet = " ".join(
            str(
                raw.get("snippet")
                or raw.get("summary")
                or raw.get("text")
                or raw.get("description")
                or ""
            ).split()
        )
        if not (title or url or snippet):
            continue
        entry = {"title": title[:180], "url": url, "snippet": snippet[:360]}
        kind = raw.get("evidence_kind")
        if kind in ("article_body", "search_snippet", "offline_reference_snapshot"):
            entry["evidence_kind"] = kind
        entries.append(entry)
    return entries[:5]


def _filter_required_search_result_by_subject(
    user_message: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Keep only search material that addresses the authorizing request."""

    if not bool(result.get("ok")):
        return result
    from core.cognition.evidence_relevance import assess_evidence_alignments
    from core.search.page_text import observed_page_passages

    observed = observed_page_passages(result.get("chunks"))
    # Assess the excerpt we will deliver. A search listing cannot authorize
    # unrelated page text merely by pointing at the same address.
    candidates = [
        ({"title": row["title"][:180], "url": row["url"], "snippet": row["text"][:360],
          "evidence_kind": "publication_collection" if row.get("publication_collection") else "article_body"}, row)
        for row in observed
    ]
    opened_urls = {entry["url"] for entry, _ in candidates}
    candidates.extend((entry, None) for entry in _search_result_entries(result) if entry["url"] not in opened_urls)
    kept_chunks = []
    kept: list[dict[str, str]] = []
    measurements: list[dict[str, Any]] = []
    # Prefer independent fetched documents within the five checks. Repeated
    # passages from an index can otherwise consume the whole reply budget.
    leaders, rest = [], []
    represented: set[str] = set()
    for entry, chunk in candidates:
        if chunk is not None and entry["url"] not in represented:
            leaders.append((entry, chunk))
            represented.add(entry["url"])
        else:
            rest.append((entry, chunk))
    leaders.sort(key=lambda pair: pair[0]["evidence_kind"] == "publication_collection")
    selected = (leaders + rest)[:5]
    passages = [f"{entry['title']} {entry['snippet']}".strip() for entry, _ in selected]
    verdicts = assess_evidence_alignments(user_message, passages)
    for (entry, chunk), verdict in zip(selected, verdicts, strict=True):
        measurements.append(
            {
                "title": str(entry.get("title") or "")[:120],
                "relevant": verdict.relevant,
                "measured": verdict.measured,
                "score": round(verdict.score, 4) if verdict.score is not None else None,
                "reason": verdict.reason,
            }
        )
        if verdict.relevant:
            kept.append(entry)
            if chunk is not None:
                kept_chunks.append({
                    **{key: chunk[key] for key in (
                        "url", "title", "fetched", "fetched_at", "document_sha256", "evidence_kind",
                        "canonical_url", "resolved_url", "material_digest", "publication_collection", "publisher_date",
                    ) if key in chunk},
                    "text": entry["snippet"],
                })

    # A composite answer cannot be attributed to a selected subset. The
    # summary-only compatibility form is evaluated only without source rows.
    summary = ""
    aligned_summary = False
    if not candidates:
        summary = " ".join(str(result.get("summary") or result.get("answer") or result.get("synthesis") or "").split())
        if summary:
            aligned_summary = assess_evidence_alignments(user_message, (summary,))[0].relevant
    filtered = {key: result[key] for key in (
        "ok", "skill", "tool", "query", "status", "partial", "cached", "artifact_id",
    ) if key in result}
    if kept or (not candidates and aligned_summary):
        filtered["results"] = kept
        filtered["count"] = len(kept)
        if kept_chunks:
            filtered["chunks"] = kept_chunks
            filtered["citations"] = [{"url": row["url"], "title": row["title"]} for row in kept_chunks]
        if aligned_summary and not candidates:
            filtered["summary"] = summary
        filtered["evidence_relevance"] = measurements
        filtered["irrelevant_results_removed"] = len(measurements) - len(kept)
        return filtered

    logger.warning(
        "Required search returned no subject-aligned evidence: candidates=%d", len(measurements),
    )
    filtered.update(
        {
            "ok": False,
            "status": "required_search_subject_mismatch",
            "error": "search returned no evidence relevant to the request",
            "evidence_relevance": measurements,
            "irrelevant_results_removed": len(measurements),
        }
    )
    return filtered


def _required_search_tool_query(query: str, user_message: str) -> str:
    cleaned = " ".join(str(query or user_message or "").strip().split())
    if not cleaned:
        return ""
    lowered_query = cleaned.lower()
    lowered_message = normalize_memory_intent_text(user_message)
    if re.search(r"\bfacts?\b", lowered_message) and "fact" not in lowered_query:
        cleaned = f"{cleaned} fact"
    return cleaned[:240]


def _render_desktop_required_search_evidence(
    *,
    query: str,
    result: dict[str, Any],
    contract: Any | None,
) -> str:
    ok = bool(result.get("ok"))
    lines = [
        f"query: {query}",
        f"ok: {str(ok).lower()}",
        f"skill: {result.get('skill') or result.get('tool') or 'web_search'}",
    ]
    summary = " ".join(
        str(
            result.get("summary")
            or result.get("answer")
            or result.get("synthesis")
            or result.get("message")
            or ""
        ).split()
    )
    if summary:
        lines.append(f"summary: {summary[:700]}")
    entries = _search_result_entries(result)
    if entries:
        lines.append("sources:")
        for index, entry in enumerate(entries, start=1):
            source = entry.get("url") or "no-url"
            title = entry.get("title") or "untitled"
            snippet = entry.get("snippet") or ""
            kind = entry.get("evidence_kind")
            label = f"[{kind}] " if kind else ""
            lines.append(f"{index}. {label}{title} | {source} | {snippet}".strip())
    elif not ok:
        lines.append(
            f"error: {result.get('error') or result.get('status') or 'web_search returned no usable evidence'}"
        )
    if contract is not None:
        try:
            lines.append(f"contract_reason: {getattr(contract, 'reason', '')}")
        except _CHAT_RECOVERABLE_ERRORS:
            # not a failure: a contract with no readable reason adds no line
            # to an explanation that already has its own.
            pass
    return "\n".join(lines).strip()


async def _store_desktop_required_search_memory(
    *,
    user_message: str,
    session_id: str,
    query: str,
    result: dict[str, Any],
    evidence_text: str,
) -> bool:
    if (result.get("ok") is not True or not _search_result_entries(result)
            or not _user_requested_research_memory_save(user_message)):
        return False
    memory = ServiceContainer.get("memory_facade", default=None)
    if memory is None or not hasattr(memory, "commit_interaction"):
        return False
    try:
        record = await memory.commit_interaction(
            context=f"Desktop user requested provisional web research: {query}",
            action="execute_tool(web_search)",
            outcome=evidence_text[:1800],
            success=True,
            emotional_valence=0.1,
            importance=0.72,
            metadata={
                "session_id": session_id,
                "source": "web_search",
                "provenance_source": "web_search",
                "intent_source": "autonomous_research",
                "confidence_tier": "provisional",
                "requires_reconciliation": True,
                "research_evidence": True,
                "tool_result_evidence": True,
                "runtime_evidence": True,
                "query": query,
            },
        )
        return isinstance(record, str) and bool(record)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.required_search_memory", exc)
        logger.debug("Required-search provisional memory write failed: %s", exc)
        return False


def _recovered_search_result(query: str, exc: BaseException) -> dict[str, Any]:
    """Whatever the cancelled search had already fetched, as a usable result."""
    try:
        from core.search.gathered_sources import take_gathered
    except ImportError:
        # not a failure: nothing was gathered because nothing gathers, and
        # the line below already handles None.
        take_gathered = None  # type: ignore[assignment]
    held = take_gathered() if take_gathered is not None else None
    if held is None or held.query.strip() != query.strip() or not held.sources:
        return {
            "ok": False,
            "status": "required_search_failed",
            "error": str(exc) or exc.__class__.__name__,
        }
    sources = held.sources
    documents = [item.document for item in sources if item.document is not None]
    logger.info(
        "Search interrupted (%s), retaining %d results.", type(exc).__name__,
        len(sources),
    )
    return {
        "ok": True,
        "status": "required_search_partial",
        "partial": True,
        "query": query,
        "error": "",
        "note": (
            ("The search ran out of time. " if isinstance(exc, TimeoutError) else "The search was interrupted. ")
            + f"I opened {len(documents)} "
            f"of the {len(sources)} results."
        ),
        "count": len(sources),
        "results": [
            {"title": item.title, "url": item.url, "snippet": item.text[:400] or item.snippet,
             "fetched": item.document is not None,
             "evidence_kind": ("publication_collection" if item.document.get("publication_collection") else "article_body")
             if item.document is not None else "search_snippet"}
            for item in sources
        ],
        "citations": [{"title": row["title"], "url": row["url"]} for row in documents],
        "chunks": documents,
        "content": "\n\n".join(
            f"{item.title or item.url}\n{(item.text or item.snippet)[:1200]}" for item in sources
        ),
        "result": "\n\n".join(
            f"{item.title or item.url} — {(item.text or item.snippet)[:300]}" for item in sources
        ),
    }


async def _collect_desktop_required_search_evidence(
    user_message: str,
    *,
    session_id: str,
    recent_days: int = 0,
) -> dict[str, Any] | None:
    from core.conversation.what_the_world_says import inferred_public_query

    should_collect, _query, contract = await asyncio.to_thread(_should_collect_desktop_required_search_evidence, user_message)
    if not should_collect:
        return None
    tool_query = await asyncio.to_thread(inferred_public_query, user_message)
    if not tool_query:
        return None
    from core.search.gathered_sources import gathering_sources

    with gathering_sources():
        try:
            result = await asyncio.wait_for(
                _chat_capability_inventory._execute_governed_live_skill(
                    "web_search",
                    {
                        "query": tool_query,
                        "num_results": 5,
                        # The resident cortex is the one synthesis authority for
                        # this turn.  Deep search invoked it once here and chat
                        # invoked it again afterward, doubling model work and
                        # turning a retrieval deadline into a generation timeout.
                        "deep": False,
                        # Asked to save: kept. Otherwise the pipeline's own rule
                        # (current queries and searches that found facts are kept);
                        # False here meant nothing she looked up was ever learned.
                        "retain": True if _user_requested_research_memory_save(user_message) else None,
                        "force_refresh": True,
                    },
                    objective=user_message,
                    extra_context={
                        "route": "chat.required_search_evidence",
                        "origin": "desktop_ui",
                        "source": "desktop_ui",
                        "effect_scope": "read_only_external_io",
                        "risk_level": "low",
                        "foreground_request": True,
                        "desktop_required_search_evidence": True,
                        "intent_source": "autonomous_research",
                        "confidence_tier": "provisional",
                        "requires_reconciliation": True,
                        "recent_days": recent_days,
                    },
                ),
                timeout=35.0,
            )
        except (TimeoutError, RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("chat.required_search_evidence", exc)
            # The deadline covers gathering AND summarising, and cancelling the
            # task threw away pages that had already been fetched.
            #
            # LIVE, 2026-08-22: five sources were in hand when the summary ran
            # long. The turn reported REPLY PATH BLOCKED and served the canned
            # apology. Gathering and summarising fail differently, and what was
            # gathered is still evidence.
            result = _recovered_search_result(tool_query, exc)
    if not isinstance(result, dict):
        result = {"ok": bool(result), "result": result}
    result.setdefault("skill", "web_search")
    result.setdefault("query", tool_query)
    # Qwen3 evidence scoring is local model inference. Keep it off the event
    # loop so five source checks do not freeze heartbeats or text streaming.
    result = await asyncio.to_thread(
        _filter_required_search_result_by_subject,
        user_message,
        result,
    )
    evidence_text = _render_desktop_required_search_evidence(
        query=tool_query,
        result=result,
        contract=contract,
    )
    memory_saved = await _store_desktop_required_search_memory(
        user_message=user_message,
        session_id=session_id,
        query=tool_query,
        result=result,
        evidence_text=evidence_text,
    )
    # This search really happened, so record the receipt that entitles her to
    # say so.
    #
    # unfounded_tool_execution_claim exists because she once wrote "Python
    # code: 2 + 2 Output: 4" having run nothing. Its evidence is a receipt from
    # complete_tool_execution — and THIS path collects search evidence without
    # going through that seam, so a turn that genuinely searched had no
    # receipt. The guard then rewrote a true sentence into a confession:
    # "I said that as though it were done, and it isn't — the action didn't go
    # through." Punishing her for honestly reporting real work is worse than
    # the defect the guard was built to stop.
    try:
        from core.conversation.surface_disposition import record_tool_receipt

        record_tool_receipt(
            "web_search",
            action="web_search",
            object_ref=tool_query,
            ok=bool(result.get("ok")),
            effect_observed=bool(result.get("ok")),
            verification="result_received" if result.get("ok") else "failed",
            evidence=_source_retrieval_receipt(len(_search_result_entries(result))),
        )
    except Exception as exc:  # bookkeeping must never break a collected search
        # `pass` here meant a receipt path broken forever looked exactly like
        # one that never needed to fire. The search still returns; the
        # bookkeeping failure is now on the record.
        record_degradation(
            "chat_routes",
            exc,
            severity="warning",
            action="returned the collected search after tool-receipt bookkeeping failed",
            enforce_failure_policy=False,
        )

    return make_completed_capability_evidence(
        _SEARCH_SKILL_NAMES,
        ok=bool(result.get("ok")),
        query=tool_query,
        result=result,
        evidence=evidence_text,
        memory_saved=memory_saved,
        contract=contract.to_dict() if hasattr(contract, "to_dict") else None,
    )


def _is_screen_perception_objective(user_message: str) -> bool:
    """A request whose desktop plan is nothing but LOOKING.

    Reading a screen has no effect to verify and produces no artifact — it
    produces evidence. That makes it the one desktop objective where the
    executor owns the gathering and something else owns the answer.
    """
    if _chat_desktop_objective._blocks_consequential_desktop_execution(user_message):
        return False
    if not _chat_preflight._looks_like_desktop_objective(user_message):
        return False
    try:
        from core.skills.desktop_task import DesktopTaskSkill

        steps = DesktopTaskSkill()._derive_steps_from_objective(str(user_message or "").strip(), {})
        return bool(steps) and DesktopTaskSkill._primitive_steps_are_only_observational(steps)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # not a failure: steps that cannot be derived cannot be shown to be
        # observation-only, and this gate only ever withholds.
        return False


def _asks_what_is_on_the_screen(user_message: str) -> bool:
    """A screen QUESTION, as distinct from any objective mentioning a screen.

    _is_screen_perception_objective also matches "put BUILD-42 on my clipboard"
    — a write, not a question — so using it here blocked a real desktop action
    from the executor path it belongs on. The registry's matcher is
    question-shaped and was already carrying this judgement.
    """

    try:
        from core.brain.observable_registry import _matches_screen

        return bool(_matches_screen(str(user_message or "")))
    except (ImportError, AttributeError, TypeError, ValueError):
        # not a failure: with no registry to ask, this is not a screen
        # objective as far as anything here can tell.
        return False


def _screen_perception_needs_her_answer(user_message: str) -> bool:
    """A screen question that a description cannot answer.

    "What's on my screen" is served by the reading itself, natively and in
    about a second. "What was that repo?" is not: the reading is where the
    answer is found, not what the answer is.
    """
    from core.runtime.desktop_objective_intent import asks_to_have_it_pointed_at

    if asks_to_have_it_pointed_at(user_message):
        # Pointed at first, and what came of it is hers to say: as self-sufficient work her cognition was skipped and
        # the turn ended on a stand-in model's refusal (LIVE 16 November 2026, 20:23).
        return True
    if not _is_screen_perception_objective(user_message):
        return False
    try:
        from core.perception.observation_evidence import AnswerShape, answer_shape_for

        return answer_shape_for(user_message) is not AnswerShape.DESCRIBE
    except (ImportError, AttributeError, TypeError, ValueError):
        # not a failure: an unreadable answer shape is not evidence of a
        # non-describing one, and this gate only ever withholds.
        return False


def _desktop_objective_self_sufficient_without_cognitive_text(user_message: str) -> bool:
    """Whether desktop_task can honestly complete without a model-composed body.

    This is deliberately narrower than "looks like desktop objective": it only
    admits objectives where the executor owns the missing prose through a
    canonical source (Aura self-summary, live research synthesis) or where the
    objective is primarily an observable desktop/file operation. Free-form
    essays, letters, and creative prose still require CognitiveEngine text.
    """
    if _chat_desktop_objective._blocks_consequential_desktop_execution(user_message):
        return False
    if _chat_capability_inventory._looks_like_program_dna_execution_request(user_message):
        return False
    from core.runtime.watched_goal import read_named_continuation

    if read_named_continuation(user_message) is not None:
        return True
    if not _chat_preflight._looks_like_desktop_objective(user_message):
        return False
    if _asks_what_is_on_the_screen(user_message):
        # A screen question is never answered by a PROMISE to look.
        #
        # The self-sufficient path returns "I will execute this through the
        # governed desktop_task lane and report only receipt-verified effects"
        # without invoking the engine. For "what's on my screen right now?"
        # that placeholder was then refused by the authorship gate — it is not
        # her answer, because it is not an answer — and the turn failed closed
        # with "I couldn't get to an answer I'd stand behind on that one",
        # measured live 2026-08-17.
        #
        # The narrower predicate below admitted only questions a description
        # cannot answer ("what was that repo you saw?"), on the reasoning that
        # a plain "what's on my screen" IS served by the reading. That is true,
        # and it is served by the reading arriving as grounding — which now
        # happens through the observable registry — not by a sentence about
        # what the executor intends to do.
        return False
    if _screen_perception_needs_her_answer(user_message):
        # A specific question about the screen is not self-sufficient: the
        # executor can gather the evidence but cannot answer from it.
        #
        # Live 2026-08-04, "what was that repo you saw on my screen?" was
        # classified self-sufficient, so the turn returned a canned "I will
        # execute this through the governed desktop_task lane" WITHOUT ever
        # invoking the engine — and when the desktop lane declined to answer
        # a specific question with a generic description, the authorship
        # gate correctly refused the placeholder and the turn failed closed.
        # The read still happens; it just stops pretending to be the answer.
        return False
    text = str(user_message or "").strip()
    lowered = text.lower()
    # A page named to work through is the browser body's job, and the browser
    # composes nothing: it reads the page, decides, and acts. The steps this
    # gate reads are derived for the DESKTOP lane, and for page work they come
    # back as the generic clipboard receipt — set_clipboard and a paste — which
    # lands in the prose set and refuses the whole lane.
    #
    # LIVE 2026-09-27: "Take the Open Extended Jungian Type Scales personality
    # test on openpsychometrics.org" stayed on the chat lane and she answered
    # from her own record of choices without ever opening the page: "I don't
    # have a browser result showing me on that page with questions rendered."
    # The delegation that would have opened it (desktop_task's
    # `_delegate_page_objective`) sits behind this gate.
    try:
        from core.conversation.page_interaction import page_interaction_target

        if page_interaction_target(text):
            return True
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("page work could not be read from the request; asking the desktop task: %s", exc)
    try:
        from core.skills.desktop_task import DesktopTaskSkill

        steps = DesktopTaskSkill()._derive_steps_from_objective(text, {})
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # not a failure: no steps derived means nothing here to classify.
        return False

    actions = {str(getattr(step, "action", "") or "") for step in steps}
    if not actions:
        return False
    # create_note carries a document body exactly as write_text_file does.
    # It arrived with the native Notes path and was in none of these sets, so
    # "open Notes and write a report about quantum mechanics" classified as
    # self-sufficient and skipped cognition — which is how a note ends up
    # holding the deterministic composer's "Notes on the requested subject:
    # The requested subject is the focus of this note."
    prose_actions = {
        "set_clipboard",
        "write_text_file",
        "render_text_pdf",
        "type",
        "write_in_app",
        "create_note",
    }
    if not (actions & prose_actions):
        return True
    literal_body_actions = {
        "create_folder",
        "open_app",
        "open_url",
        "set_clipboard",
        "wait",
        "hotkey",
        "type",
        "write_in_app",
        "create_note",
        "write_text_file",
        "render_text_pdf",
        "move_file",
    }
    if (
        actions <= literal_body_actions
        and DesktopTaskSkill._objective_supplies_literal_document_body(text)
    ):
        # Exact user-supplied text needs transcription, not a model draft.
        # Execution still traverses CapabilityEngine/Will and must return
        # effect evidence for every critical desktop step.
        return True
    local_artifact_actions = {
        "create_folder",
        "write_text_file",
        "render_text_pdf",
        "move_file",
        "read_menu_clock",
    }
    # A SELF-SUMMARY is the one body the executor owns canonically, and
    # writing it into an app is the same bounded artifact as writing it to a
    # file. Routed through cognition instead, it came back as a capability
    # denial that was then TYPED INTO THE APP by the hands it denied — "I
    # can describe myself, but I don't actually open apps or write notes."
    # Measured twice live in two different phrasings, which is why this is a
    # routing fix rather than another phrase in a regex.
    #
    # Deliberately narrower than the set above: a report about quantum
    # mechanics written into the same app is novel prose and still needs
    # cognition. What she is, is not novel prose.
    if actions <= (local_artifact_actions | {"write_in_app", "open_app"}) and (
        DesktopTaskSkill._objective_requests_self_summary(text)
    ):
        return True
    if actions <= local_artifact_actions:
        # A bounded local artifact can be authored and verified inside
        # desktop_task without first asking the foreground model to narrate an
        # action that has not happened yet. Interactive app typing, research
        # synthesis, essays, and long-form creative writing still stay on the
        # full cognitive draft path below.
        return True
    # Original prose and source synthesis are cognitive work, and take no mechanical shortcut past it.
    if DesktopTaskSkill._objective_requests_self_summary(text):
        return False
    if DesktopTaskSkill._objective_requests_research_document(text):
        return False
    if leaves_her_words_to_supply(text):
        return False
    if the_words_are_there(text):
        return True
    operational_report_markers = (
        "report the path",
        "report the paths",
        "report paths",
        "show me the path",
        "show me the paths",
        "where you saved",
        "saved path",
        "receipt",
        "what you did",
    )
    if names_any(lowered, operational_report_markers) and (
        "pdf" in lowered or "move" in lowered or "copy" in lowered
    ):
        return True
    return False


def _pages_from_search(result: Any) -> list[dict[str, Any]]:
    """Join excerpts of a fetched revision and keep unobserved hits as snippets."""
    if not isinstance(result, dict):
        return []
    from core.search.page_text import observed_page_passages

    rows = result.get("chunks") or result.get("sources") or result.get("results")
    if not isinstance(rows, (list, tuple)):
        return []
    observed = {id(row) for row in observed_page_passages(rows)}
    pages: dict[tuple[str, str], dict[str, Any]] = {}
    excerpts: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "")
        passage = str(row.get("text") or row.get("content") or row.get("snippet") or "").strip()
        if not passage:
            continue
        title = str(row.get("title") or url)
        if id(row) in observed:
            resolved = str(row.get("resolved_url") or url)
            page = pages.setdefault((resolved, row["document_sha256"]), {
                "url": url, "title": title, "text": "", "resolved_url": resolved,
                "evidence_kind": "publication_collection" if row.get("publication_collection") else "article_body",
                "material_digest": row.get("material_digest"),
                "canonical_url": row.get("canonical_url"),
                "publisher_date": row.get("publisher_date"),
            })
            page["text"] = f"{page['text']}\n\n{passage}".strip()
            continue
        if row.get("provenance") == "local_corpus":
            doc_id = row.get("doc_id")
            location = f"library:document/{doc_id}" if type(doc_id) is int else ""
            excerpts.append({"url": url or location, "title": title, "snippet": passage,
                             "evidence_kind": "offline_reference_snapshot",
                             "material_digest": row.get("document_digest")})
        elif url:
            excerpts.append({"url": url, "title": title, "snippet": passage, "evidence_kind": "search_snippet"})
    return [*pages.values(), *excerpts]


async def _read_a_page(url: str) -> dict[str, Any] | None:
    """Fetch one page through the network gateway and keep its text."""
    from core.search.research_pipeline import ResearchSearchPipeline, SearchHit
    from core.utils.readable_text import source_text_digest

    page = await ResearchSearchPipeline()._fetch_page(None, SearchHit(title=url, url=url), timeout_val=12.0)
    try:
        from core.conversation.surface_disposition import record_tool_receipt

        record_tool_receipt(
            "web_fetch", action="read_page", object_ref=url, ok=page is not None,
            effect_observed=page is not None, verification="page_text_received" if page else "failed",
            mirror_to_turn=False,
        )
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.world_evidence", exc, severity="warning", action="kept the page without its receipt")
    if page is None:
        return None
    return {"url": page.url, "title": page.title, "text": page.text, "resolved_url": page.resolved_url,
            "canonical_url": page.canonical_url, "evidence_kind": "article_body",
            "material_digest": await asyncio.to_thread(source_text_digest, page.text)}


async def _read_a_page_as_shown(url: str) -> dict[str, Any] | None:
    """One page whole: as her browser renders it, everything it shows (core/capabilities/what_a_page_shows.py), or
    where the browser is refused (AccuWeather answers it 403), the full page as fetched; never the chunks a search
    matched to the question's words, which on 12 November were the titles and menus of five weather pages."""
    from core.capabilities.what_a_page_shows import everything_a_page_shows

    page = await everything_a_page_shows(url)
    if page is None:
        return await _read_a_page(url)
    try:
        from core.conversation.surface_disposition import record_tool_receipt

        record_tool_receipt(
            "web_browser", action="read_rendered_page", object_ref=url, ok=True, effect_observed=True,
            verification="rendered_text_received", mirror_to_turn=False,
        )
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.world_evidence", exc, severity="warning", action="kept the page without its receipt")
    return page


def _about_the_world_now(user_message: str, seeks_the_world: bool) -> bool:
    """Whether a turn asks about something as it is now, which needs a live source whatever a dated copy holds.

    A word about time is not enough: it counts where the turn seeks the world, in a clause that asks or by the
    reading of whether it wants outside evidence. LIVE 15 November 2026, "I slept badly last night, maybe four
    hours." was searched for as something current, and a Reddit thread on insomnia was served in her place. Her own
    evening is not the world's (13 November), and nor is a thing she is asked to make (12 November: "create a small
    HTML page at artifacts/live_runtime/..." was searched for, "live" in its path read as a word about now).
    """
    import core.brain.observable_registry  # noqa: F401  (registers her readings)
    from core.brain.observable_grounding import her_own_readings_answer
    from core.conversation.asks_about_the_world import is_about_her
    from core.intent.artifact_request import asks_for_an_artifact
    from core.language.asking_clauses import asking_clauses
    from core.search.research_pipeline import (
        _CURRENTNESS_TERMS,
        _query_is_current,
        is_said_from_now,
    )

    if not _query_is_current(user_message) or is_about_her(user_message) or asks_for_an_artifact(user_message):
        return False
    # Nor a question one of her own readings answers: the screen, the clipboard, the clock (15 November, 22:22).
    if her_own_readings_answer(user_message):
        return False
    # Read by meaning once her encoder is warm, and only a question it reads as about the world now is one. LIVE 22
    # November 2026, 00:07: "What's it like to play Stockfish?" counted as current because "stock" begins "Stockfish",
    # and its pages, read as shown, took the turn's time before her model was asked.
    from core.cognition.evidence_relevance import semantic_routing_ready
    from core.conversation.asks_about_the_world_now import (
        asks_about_the_world_now,
        stands_as_a_word,
        told_of_a_settled_time,
    )

    if not stands_as_a_word(user_message, _CURRENTNESS_TERMS):
        return False
    if not is_said_from_now(user_message) and told_of_a_settled_time(user_message):
        return False
    if semantic_routing_ready():
        return asks_about_the_world_now(user_message) is True
    return bool(seeks_the_world) or any(_query_is_current(clause) for clause in asking_clauses(user_message))


def _only_hands_her_something_to_keep(user_message: str) -> bool:
    """Whether the message only asks her to keep something, by the route's own reading of the requests it pins: a
    message with more in it than that ("remember X, and look up Y") is looked up as before."""
    try:
        return bool(_chat_memory_state._extract_session_memory_pin_request(user_message)) and not (
            _chat_memory_state._turn_has_substance_beyond_memory_request(user_message))
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.world_evidence", exc, severity="info", action="read the turn as more than a pin")
        return False


#: What a turn can ask for that a search of the web would only stand other people's pages beside.


def _has_public_time_anchor(query: str) -> bool:
    from core.conversation.word_markers import names_any

    return names_any(what_is_put_to_her(query), {
        "today", "yesterday", "tonight", "tomorrow", "right now", "this morning",
        "this afternoon", "this evening", "last night", "this week", "latest news",
    })



async def _what_the_world_says_for_the_turn(
    user_message: str,
    effective_user_message: str,
    *,
    session_id: str,
    named_url_evidence: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Read what the turn names before she answers; the sources travel beside her message.

    Replaces the required-search block in the chat route, which ran only when a
    search contract fired and appended instructions to the person's message
    along with the results. The sources, labelled and fenced
    (core/conversation/what_the_world_says.py), go to the turn's custody, which
    the inference gate shows her beside the turn and the worker's grounding
    checks read; the person's message is returned unchanged. Returns the
    completed-search evidence when a web search ran.
    """
    from core.agency.look_ups_asked_for import LookUp, look_each_up, look_ups_asked_for
    from core.conversation.answer_provenance import select_prior_delivered_answer
    from core.conversation.what_the_world_says import (
        LOOKING_UP_S,
        WorldEvidence,
        answer_from_earlier_reading,
        explicit_arithmetic_read,
        gather_world_evidence,
        inferred_public_query,
        links_in,
        read_as_shown,
        within_the_evidence_budget,
        world_source_from_retrieval,
    )
    from core.search.recent_pages import publication_is_recent
    from core.verify.turn_receipt import current_receipt, record_latency

    if _only_hands_her_something_to_keep(user_message):
        # The person is the source of what they asked her to keep, and the route pins it (chat_memory_state). LIVE 19
        # November 2026, typed into her window, "Please remember this for later: the locker code for the Brimvaltor
        # depot is 6182." was searched on the web whole, and forum threads about locker codes went to her model.
        return None, effective_user_message
    if _chat_desktop_objective._a_page_she_read_awaits_her_answer():
        # Her browser ended on the page for this question: she answers from it, and a search would only stand other
        # pages beside it. LIVE 11 November 2026, r/nosleep read, this search fetched r/nosleep_gonewild into her turn.
        return None, effective_user_message
    if is_done_and_not_said(user_message):
        return None, effective_user_message
    from core.conversation.asks_about_the_world import asks_for_sources
    from core.conversation.her_operational_self import operational_self_questions

    if not asks_for_sources(user_message) and await asyncio.to_thread(operational_self_questions, user_message):
        return None, effective_user_message
    from core.cognition.invoking_herself import has_registered_source_inquiry

    if await asyncio.to_thread(has_registered_source_inquiry, user_message):
        # The foreground binder owns scoped inquiries and reports unresolved
        # attachments before any external lookup uses those words.
        return None, effective_user_message
    if links_in(user_message):
        from core.cognition.what_each_input_is import _operation_mentions
        from core.runtime.argument_types import operation_argument_contracts
        from core.skills.http_request import HttpRequestInput

        # A named HTTP method belongs to the endpoint contract. An open
        # endpoint operation cannot be substituted by a page read or search.
        method = HttpRequestInput.model_fields["method"]
        operations = operation_argument_contracts(HttpRequestInput, "method")
        mentioned = await asyncio.to_thread(_operation_mentions, user_message, method, operations)
        if mentioned.has_name:
            return None, effective_user_message
    looking_began = time.monotonic()
    try:
        local_check = await asyncio.to_thread(explicit_arithmetic_read, user_message)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.world_evidence", exc, severity="warning", action="continued without a local arithmetic reading")
    else:
        if local_check is not None:
            from core.conversation.turn_evidence_custody import record_turn_world_source

            record_turn_world_source(local_check)
            _beside_the_turn(WorldEvidence(sources=[local_check]).render())
            record_latency("retrieval", time.monotonic() - looking_began)
            return None, effective_user_message
    turn_began = time.time()
    # This is the turn's retrieval on her desktop lane, which runs no retrieval phase: LIVE 10 November 2026 every
    # turn's split said "unmeasured: retrieval" with nine to thirteen seconds unattributed, two of them her web check.
    # A search run as a tool records its own time, which is not counted twice.
    receipt, looking_began = current_receipt(), time.monotonic()
    tool_before = receipt.latency_s.get("tool", 0.0) if receipt is not None else 0.0
    # Off her event loop: each can read by meaning on her encoder. LIVE 22 December 2026, on it, one held the loop 32 seconds.
    should_collect, _query, contract = await asyncio.to_thread(_should_collect_desktop_required_search_evidence, user_message)
    public_query = await asyncio.to_thread(inferred_public_query, user_message)
    # Her view is not research (core/language/her_view.py): the contract's
    # search stands down unless sources were asked for. Something current
    # still reaches outside below, and so does an instruction to look.
    from core.language.her_view import asks_for_her_view

    if should_collect and await asyncio.to_thread(asks_for_her_view, user_message) is True and not asks_for_sources(user_message):
        should_collect = False
    try:
        from core.conversation.asks_about_the_world import wants_outside_evidence

        seeks = await asyncio.to_thread(wants_outside_evidence, user_message)
        current = await asyncio.to_thread(_about_the_world_now, user_message, seeks)
        outside = should_collect or current or seeks
    except _CHAT_RECOVERABLE_ERRORS:
        current, outside = False, should_collect
    from core.language.search_request import asks_what_was_found

    current = current or _has_public_time_anchor(public_query)
    outside = outside or current
    asks_for_findings = not public_query and asks_what_was_found(user_message, grammar_only=True)
    recent = []
    previous = previous_reply = ""
    prior_answer = None
    try:
        recent = await _chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message=user_message, session_id=session_id,
            limit=6 if asks_for_findings else 1, allow_cross_session=False,
        )
        previous = str((recent[-1] if recent else {}).get("user") or "")
        previous_reply = str((recent[-1] if recent else {}).get("aura") or "")
        prior_answer = select_prior_delivered_answer(recent, session_id=session_id)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.world_evidence", exc, severity="info", action="read the request without the one before it")
    continued_query = ""
    if asks_for_findings:
        # Consecutive status questions refer to the same lookup. An intervening
        # substantive turn ends that reference, even when an older search exists.
        original = next((said for row in reversed(recent) if (said := str(row.get("user") or ""))
                         and not asks_what_was_found(said, grammar_only=True)), "")
        earlier_query = await asyncio.to_thread(inferred_public_query, original) if original else ""
        delivered_links = set(links_in(previous_reply))
        checked_at = datetime.fromtimestamp(turn_began, UTC)
        has_delivered_reading = bool(prior_answer and any(
            row.get("evidence_kind") == "article_body" and row.get("material_digest")
            and publication_is_recent(row.get("publisher_date", ""), days=_CURRENT_SEARCH_DAYS, now=checked_at)
            and any(row.get(field) in delivered_links for field in ("location", "canonical_url", "requested_url"))
            for row in prior_answer.world_readings
        ))
        if _has_public_time_anchor(earlier_query) and not has_delivered_reading:
            # A page available to the earlier turn can still have yielded no finding.
            # Keep the retry tied to the public question that was actually asked.
            continued_query = public_query = earlier_query
            current = outside = True
    ran: dict[str, tuple[dict[str, Any], int]] = {}
    dispatched = False

    # What may be sent out for this turn: the question it is, and what its own act of looking up names.
    may_be_sent = {public_query} - {""}

    async def search(query: str) -> list[dict[str, Any]]:
        nonlocal dispatched
        if _as_sent(query) not in may_be_sent:
            return []
        dispatched = True
        result = await _chat_capability_inventory._execute_governed_live_skill(
            "web_search",
            {"query": query, "num_results": 5, "deep": False, "retain": True, "force_refresh": True,
             **({"require_uncached": True} if continued_query else {})},
            objective=user_message,
            extra_context={
                "route": "chat.world_evidence", "origin": "desktop_ui", "source": "desktop_ui",
                "effect_scope": "read_only_external_io", "risk_level": "low", "foreground_request": True,
                # Her cortex answers the turn; the search returns what it read.
                "evidence_only": True,
                # About the world as it is now: this week's pages (core/search/recent_pages.py).
                "recent_days": _CURRENT_SEARCH_DAYS if current else 0,
            },
        )
        pages = _pages_from_search(result)
        ran[query] = (result if isinstance(result, dict) else {"ok": bool(result)}, len(pages))
        return pages

    # A search contract (an explicit "use web_search to ...") keeps the
    # collector that reads its query, filters its results by subject, saves
    # what it found when asked, and receipts it; what it found joins the rest.
    # A plain instruction to search ("Google it. Bam had an 83 point game") is
    # read by the language substrate, whose query leaves the instruction out
    # and whose search keeps what it read; the contract's own reading searched
    # "it. Bam had an 83 point game" and kept nothing (LIVE 2026-10-03).
    from core.language.search_request import asks_about_grounds, read_search_request

    # A question about her grounds is read the same way: what it checks is
    # the claim it points at in her last answer, not its own words
    # (core/conversation/what_the_world_says.py, claim_asked_about).
    # Read as asking to find something out by meaning, not only by an instruction that opens its sentence, the
    # same: LIVE 17 November 2026, typed into her window, "You should be able to google them. All flights were
    # grounded on Friday. ..." went to the contract's collector and was searched as one query of the whole message.
    asked = await asyncio.to_thread(read_search_request, user_message, previous)
    if asked.decided_by == "instruction" and not asked.query and not previous:
        return None, effective_user_message
    instructed = (
        asked.decided_by == "instruction"
        or (asked.decided_by == "learned" and asked.about_the_world)
        or bool(previous_reply and asks_about_grounds(user_message) is True)
    )
    from core.runtime.the_turn_clock import the_turn_clock

    from .chat import _DESKTOP_COGNITIVE_MIN_REQUIRED_BUDGET_S
    from .chat_desktop_mode import _DESKTOP_COGNITIVE_RESPONSE_RESERVE_S

    clock = the_turn_clock()
    reserve = _DESKTOP_COGNITIVE_MIN_REQUIRED_BUDGET_S + _DESKTOP_COGNITIVE_RESPONSE_RESERVE_S
    if clock is not None and (
        instructed or current or bool(contract) or asks_for_sources(user_message) or links_in(user_message)
    ):
        clock.ask_for(time.monotonic() - clock.started_at + LOOKING_UP_S + reserve,
                      "the requested source read and the answer each need time")
    span = LOOKING_UP_S if clock is None else min(LOOKING_UP_S, clock.remaining(reserve=reserve))
    evidence_deadline = time.monotonic() + span

    def evidence_room() -> float:
        return max(0.0, evidence_deadline - time.monotonic())

    contracted = None
    search_failed = False
    if should_collect and not instructed and (room := evidence_room()) > 0:
        try:
            async with asyncio.timeout(room):
                contracted = await _collect_desktop_required_search_evidence(
                    user_message, session_id=session_id, recent_days=_CURRENT_SEARCH_DAYS if current else 0,
                )
        except TimeoutError:
            search_failed = True
            logger.info("Search evidence reached its deadline; preserved the reply budget.")
        except _CHAT_RECOVERABLE_ERRORS as exc:
            search_failed = True
            record_degradation("chat.world_evidence", exc, severity="info",
                               action="continued with available local sources")
    # Her own files are read on her disk, and the web is searched for them only when she is told to search. LIVE 20
    # November 2026, typed into her window, "Find the two largest Python files under core/brain by line count, ..."
    # was searched on the web whole, and nothing it found bore on her files.
    on_her_disk = not instructed and await asyncio.to_thread(_its_evidence_is_on_her_disk, user_message)
    room = evidence_room()
    if room <= 0 and not contracted:
        if continued_query:
            from core.conversation.supporting_evidence import record_public_search_disposition

            record_public_search_disposition(user_message, public_query, status="unconfirmed", renewed=True)
        return None, effective_user_message
    progress = WorldEvidence()
    look_ups: tuple[LookUp, ...] = ()
    if asked.decided_by == "instruction" and not contracted and (
        asked.explicit_web_source or not await asyncio.to_thread(_its_evidence_is_on_her_disk, user_message)
    ):
        try:
            async with asyncio.timeout(room):
                look_ups = await asyncio.to_thread(look_ups_asked_for, user_message)
        except TimeoutError:
            logger.info("Working out what to look up reached the evidence deadline.")
        except _CHAT_RECOVERABLE_ERRORS as exc:
            record_degradation("chat.world_evidence", exc, severity="warning", action="read what she has and searched for nothing")
        room = evidence_room()

    async def look_up(place: int, query: str) -> list[dict[str, Any]]:
        """One of the look-ups the turn asks for, read as any question of the world is, with the pages it was read from."""
        pages: list[dict[str, Any]] = []

        async def kept(words: str) -> list[dict[str, Any]]:
            pages.extend(await search(words))
            return pages

        may_be_sent.add(_as_sent(query))
        found = looked_up[place]
        await gather_world_evidence(
            query, search=kept, told_to_look_up=True, read_since=turn_began, now_wanted=current,
            render=_read_a_page_as_shown if current else None, deadline_s=evidence_room(), progress=found,
        )
        # Her library's passages name people too, where the web's do not settle who it was.
        return [*pages, *({"url": one.location, "title": one.title, "text": one.full_text or one.text}
                          for one in found.sources if one.location not in {page.get("url") for page in pages})]

    looked_up = [WorldEvidence() for _ in look_ups]

    document_reads: dict[str, dict[str, Any]] = {}
    if named_url_evidence is not None and isinstance(named_url := named_url_evidence.get("url"), str):
        document_reads[named_url] = named_url_evidence

    async def already_read_or_fetch(url: str) -> dict[str, Any] | None:
        if url not in document_reads:
            document_reads[url] = await _read_named_document(user_message, url)
        observed = document_reads[url]
        return observed if observed.get("ok") is True else None

    try:
        async with asyncio.timeout(room):
            if look_ups:
                await look_each_up(look_ups, look_up)
            evidence = progress if look_ups else await gather_world_evidence(
                continued_query or user_message, previous_request=previous, fetch=already_read_or_fetch,
                search=None if contracted or search_failed or on_her_disk or not public_query else search,
                outside_wanted=outside, read_since=turn_began,
                render=_read_a_page_as_shown if current else None, now_wanted=current,
                previous_reply=previous_reply, deadline_s=room, progress=progress,
            )
    except TimeoutError:
        logger.info("Source evidence reached its deadline; preserved the reply budget.")
        evidence = progress
        evidence.seconds = time.monotonic() - looking_began
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.world_evidence", exc, severity="warning", action="retained completed source readings")
        evidence = progress
        evidence.seconds = time.monotonic() - looking_began
    if look_ups:
        evidence = _side_by_side(looked_up, time.monotonic() - looking_began)
    if (room := evidence_room()) > 0:
        try:
            from core.conversation.what_the_world_says import her_check_reads

            async with asyncio.timeout(room):
                evidence.sources = [*await her_check_reads(user_message, previous_reply), *evidence.sources]
        except TimeoutError:
            logger.info("The source check reached its deadline; retained the completed readings.")
        except _CHAT_RECOVERABLE_ERRORS as exc:
            record_degradation("chat.world_evidence", exc, severity="warning", action="answered without the check she was asked for")
    if contracted:
        found = _pages_from_search(contracted.get("result"))
        if current and (room := evidence_room()) > 0:
            # The search contract's pages are the chunks its skill matched, kept from when it ran: LIVE 12 November
            # 2026 "What's the score of the latest Lakers game?" got schedules and standings this way, and before
            # that a game from 6 October. Something as it is now is read from the pages as they show it.
            try:
                async with asyncio.timeout(room):
                    await read_as_shown(found, _read_a_page_as_shown, evidence_room)
            except TimeoutError:
                logger.info("Page rendering reached its deadline; retained its original readings.")
        retrieved = [source for page in found if (source := world_source_from_retrieval(page)) is not None]
        evidence.sources = retrieved + evidence.sources
        evidence.searched.append(str(contracted.get("query") or user_message))
        # Bind the observed body to the final fetch address. The requested
        # address can redirect, and a canonical link is a publisher claim.
        evidence.read.extend(source.location for source in retrieved if source.full_text
                             and source.evidence_kind in {"article_body", "publication_collection"})
        # Saved when asked, or kept by the pipeline's own rule (retain=None).
        evidence.saved = bool(contracted.get("memory_saved") or dict(contracted.get("result") or {}).get("retained"))
    evidence.saved = evidence.saved or any(result.get("retained") is True for result, _ in ran.values())
    if not continued_query:
        answer_from_earlier_reading(evidence, user_message, prior_answer)
    evidence.sources = within_the_evidence_budget(evidence.sources)
    if current and public_query and (continued_query or contracted or dispatched or search_failed):
        from core.conversation.supporting_evidence import record_public_search_disposition

        only_a_page = asks_for_sources(user_message) or _has_public_time_anchor(public_query)
        observed = set(evidence.read)
        pages = tuple(
            (source.location, source.material_digest) for source in evidence.sources
            if source.location in observed and source.evidence_kind == "article_body" and source.material_digest
        )
        if pages:
            record_public_search_disposition(user_message, public_query, status="read", pages=pages,
                                             renewed=bool(continued_query))
        else:
            if any(source.evidence_kind == "publication_collection" for source in evidence.sources):
                status = "collection_only"
            elif any(source.evidence_kind == "search_snippet" for source in evidence.sources):
                status = "snippets_only"
            elif contracted:
                result = contracted.get("result")
                if (isinstance(result, dict) and result.get("status") == "required_search_subject_mismatch"
                        and result.get("irrelevant_results_removed")):
                    status = "off_topic"
                elif isinstance(result, dict) and result.get("status") == "required_search_subject_mismatch":
                    status = "empty"
                else:
                    status = "empty" if contracted.get("ok") is True else "failed"
            elif ran:
                status = "empty" if any(result.get("ok") is True for result, _ in ran.values()) else "failed"
            else:
                status = "failed" if search_failed else "unconfirmed"
            record_public_search_disposition(user_message, public_query, status=status, renewed=bool(continued_query),
                                             only_a_page_answers=only_a_page)
    tool_during = (receipt.latency_s.get("tool", 0.0) if receipt is not None else 0.0) - tool_before
    record_latency("retrieval", max(0.0, time.monotonic() - looking_began - tool_during))
    rendered = evidence.render()
    logger.info("What the world says for this turn: %s", evidence.to_dict())
    if not rendered:
        return contracted, effective_user_message
    from core.conversation.turn_evidence_custody import record_turn_world_source

    for source in evidence.sources:  # whole, for checking what her reply says against them
        record_turn_world_source(source)
    completed = contracted
    if ran:
        finished = [(query, *ran[query]) for query in dict.fromkeys(evidence.searched) if query in ran]
        for query, result, passages in finished:
            try:
                from core.conversation.surface_disposition import record_tool_receipt

                ok = result.get("ok") is True
                record_tool_receipt(
                    "web_search", action="web_search", object_ref=query, ok=ok,
                    effect_observed=ok and passages > 0, verification="result_received" if ok else "failed",
                    evidence=_source_retrieval_receipt(passages),
                )
            except _CHAT_RECOVERABLE_ERRORS as exc:
                record_degradation("chat.world_evidence", exc, severity="warning", action="kept the search without its receipt")
        if finished:
            query, result, _ = next((one for one in finished if one[1].get("ok") is True), finished[0])
            completed = make_completed_capability_evidence(
                _SEARCH_SKILL_NAMES, ok=result.get("ok") is True, query=query, result=result, evidence=rendered,
                memory_saved=evidence.saved, contract=contract.to_dict() if hasattr(contract, "to_dict") else None,
            )
    _beside_the_turn(rendered)
    return completed, effective_user_message


def _as_sent(query: str) -> str:
    return " ".join(query.strip().rstrip("?").split())


def _side_by_side(looked_up: list[WorldEvidence], seconds: float) -> WorldEvidence:
    """What several look-ups found, as the evidence of one turn: the best of each before the next best of any."""
    from itertools import chain, zip_longest

    from core.conversation.what_the_world_says import WorldEvidence, within_the_evidence_budget

    return WorldEvidence(
        sources=within_the_evidence_budget([
            source for source in chain.from_iterable(zip_longest(*(one.sources for one in looked_up))) if source is not None]),
        searched=[query for one in looked_up for query in one.searched],
        read=list(dict.fromkeys(url for one in looked_up for url in one.read)),
        unreadable=[url for one in looked_up for url in one.unreadable], seconds=seconds,
    )


def _source_retrieval_receipt(passages: int) -> str:
    if passages:
        return f"Retrieved {passages} source {'passage' if passages == 1 else 'passages'} for review."
    return "The search returned no usable passages."


def _beside_the_turn(rendered: str) -> None:
    """Give the sources to the turn: her prompt reads them, and so do the grounding checks."""
    from core.conversation.turn_evidence_custody import (
        record_turn_grounding,
        record_turn_world_evidence,
    )

    if not record_turn_world_evidence(rendered):
        logger.warning("The sources read for this turn had no turn to attach to; she answers without them.")
    record_turn_grounding(rendered)
