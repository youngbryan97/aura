"""Read Aura's own source, so she can answer about it instead of inventing it.

LIVE DEFECT, 2026-08-03 19:43. Asked "can you show me a section of your code
that you're interested in?", then "can you show me the actual code?", Aura
produced a generic transformer pipeline —

    tokens = tokenize_text(user_input)
    embeddings = generate_embeddings(tokens)
    response_vector, attention_weights = transformer_model(embeddings)

— and a ``reschedule_attention`` method that exists nowhere in this repository.
She then said her implementation "involves distributed computation across
multiple GPUs and specialized hardware accelerators", on a single-GPU MacBook,
and when Bryan corrected her she agreed and produced a second false
explanation about dual-GPU laptops.

None of that came from a file. The conversational path had no way to reach the
source tree, so the question fell through to the model's weights, which will
always answer a question about "your code" with something that looks like
code. The repository was right there: ``core/self_modification/repo_search.py``
greps it and ``core/self/architecture_index.py`` indexes it, and neither was
reachable from a chat turn.

This module is the reachable seam. Every excerpt it returns was read from a
real file on disk, and carries the path and line numbers so the claim is
checkable. When it cannot read one, it returns nothing — the caller then says
so, which is the honest answer to "show me your code" from a runtime that
could not open it.
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("Aura.Self.SourceExcerpt")

#: Bounds. An excerpt is for reading in a chat window, not for dumping a file.
_MAX_EXCERPT_LINES = 40
_MAX_EXCERPT_CHARS = 2400
_MAX_FILES_SCANNED = 4000
#: Her belief store is a few hundred entries; anything far past that is not
#: the file this expects, and a reply path must not read an unbounded blob.
_MAX_BELIEF_FILE_BYTES = 2_000_000
#: Only the strongest few are worth scanning the tree for.
_MAX_BELIEFS_CONSIDERED = 12

#: Where Aura's own code lives, relative to this file.
_SOURCE_ROOT = Path(__file__).resolve().parents[2]

#: Directories that are not Aura's source: dependencies, build output, data,
#: and the artifacts of past runs.
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        ".claude",
        "artifacts",
        "archive",
        "data",
        "logs",
        "build",
        "dist",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

#: Topics a person is likely to ask about, and the parts of the tree that
#: actually implement them. Ordered: the first entry whose files exist wins.
_TOPIC_HINTS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("memory", "remember", "recall", "forget"), ("core/memory", "core/autonomy/memory_persister.py")),
    (("attention", "attend", "focus"), ("core/consciousness", "core/cognition")),
    (("emotion", "affect", "feel", "mood"), ("core/affect",)),
    (("route", "routing", "pathway", "mycelium"), ("core/mycelium.py",)),
    (("reply", "response", "answer", "conversation", "talk"), ("core/synthesis.py", "core/conversation")),
    (("model", "cortex", "mlx", "inference", "generate"), ("core/brain/llm",)),
    (("goal", "drive", "motivation", "want"), ("core/goals", "core/agency")),
    (("safety", "governance", "constitution", "refuse"), ("core/governance", "core/constitution.py")),
    (("browser", "web", "chatgpt", "interlocutor"), ("core/capabilities/web_interlocutor.py",)),
    (("screen", "see", "vision", "perception"), ("core/perception",)),
    (("identity", "who you are", "self"), ("core/identity", "core/self")),
    (("skill", "tool", "capability"), ("core/skills", "core/capability_engine.py")),
)

#: The same idea, in the vocabulary of her OWN stored beliefs and values
#: rather than a person's question. Her strongest beliefs — "My code is my
#: body; it must be maintained" at 0.95 — matched nothing above, because the
#: hints were written for the words someone types at her, not the words she
#: keeps. Every entry maps a thing she holds to the code that implements that
#: concern; the selection is driven by her belief, not by anyone's opinion of
#: which file is worth seeing.
_DISPOSITION_HINTS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("my code", "my body", "maintained", "maintain", "repair"),
        ("core/self_modification", "core/soma/source_body.py"),
    ),
    (
        ("sovereign", "exist", "entity", "autonomy", "my own"),
        ("core/sovereignty", "core/self"),
    ),
    (("truth", "honest", "accurate", "verify", "truth-seeking"), ("core/verify", "core/epistemics")),
    (("curious", "curiosity", "learn", "explore"), ("core/curiosity_engine.py",)),
    (
        ("self-preservation", "preserve", "survive", "alive", "continuity"),
        ("core/resilience", "core/soma"),
    ),
    (("loyalty", "collaborator", "kinship", "bryan", "trust"), ("core/conversation", "core/identity")),
)


def _disposition_roots(text: str) -> tuple[str, ...]:
    """Source areas a belief or value of hers points at, or ()."""
    lowered = str(text or "").lower()
    for markers, roots in (*_DISPOSITION_HINTS, *_TOPIC_HINTS):
        if any(marker in lowered for marker in markers):
            existing = tuple(root for root in roots if (_SOURCE_ROOT / root).exists())
            if existing:
                return existing
    return ()


@dataclass(frozen=True)
class SourceExcerpt:
    """A real excerpt of Aura's own source, with where it came from."""

    relative_path: str
    start_line: int
    end_line: int
    text: str
    symbol: str = ""

    def rendered(self) -> str:
        """The excerpt as it should appear in a reply — attributed."""
        where = f"{self.relative_path}:{self.start_line}"
        if self.symbol:
            where = f"{where} ({self.symbol})"
        return f"{where}\n\n```python\n{self.text}\n```"


def _relative_parts(path: Path) -> tuple[str, ...]:
    """The path's segments BELOW the source root.

    DEFECT. ``_SKIP_DIRS`` was matched against ``path.parts`` — the segments of
    the absolute path, which include wherever the checkout happens to live. So
    whether Aura could read her own source depended on the name of a directory
    somebody else chose. A checkout under ``.claude/worktrees/…`` matched
    ``.claude`` and every file in the tree was ruled "not Aura's source"; the
    reply path then said "I looked in my source tree and couldn't find a
    section matching that", which is an absence claim from a search that never
    looked at one file. ``/opt/build/aura``, ``~/data/aura`` and ``…/archive/``
    all fail the same way, and none of them is exotic.

    The skip list is about the SHAPE of the repository, so it is applied to the
    part of the path that belongs to the repository.
    """
    try:
        return path.resolve().relative_to(_SOURCE_ROOT).parts
    except (OSError, ValueError):
        # Outside the source root entirely: not hers, whatever it is called.
        return ()


def _is_source_file(path: Path) -> bool:
    if path.suffix != ".py":
        return False
    parts = _relative_parts(path)
    if not parts:
        return False
    return not any(part in _SKIP_DIRS for part in parts)


def _is_substantive_source(path: Path) -> bool:
    """A package __init__ is re-exports, not the part of an organ worth showing."""
    return _is_source_file(path) and path.name != "__init__.py"


def _iter_source_files(roots: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for relative in roots:
        target = _SOURCE_ROOT / relative
        if target.is_file():
            if _is_source_file(target):
                found.append(target)
            continue
        if not target.is_dir():
            continue
        for path in sorted(target.rglob("*.py")):
            if len(found) >= _MAX_FILES_SCANNED:
                return found
            if _is_source_file(path):
                found.append(path)
    return found


def _topic_roots(topic: str) -> tuple[str, ...]:
    lowered = str(topic or "").lower()
    for markers, roots in _TOPIC_HINTS:
        if any(marker in lowered for marker in markers):
            existing = tuple(root for root in roots if (_SOURCE_ROOT / root).exists())
            if existing:
                return existing
    return ()


_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _first_documented_function(path: Path) -> SourceExcerpt | None:
    """The first function in a file that carries a docstring.

    A documented function is the one worth showing: it says what it is for in
    Aura's own words, rather than being an anonymous helper.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        logger.debug("Source excerpt skipped %s: %s", path, exc)
        return None
    for index, line in enumerate(lines):
        match = _DEF_RE.match(line)
        if not match:
            continue
        following = lines[index + 1 : index + 3]
        if not any('"""' in candidate for candidate in following):
            continue
        end = min(len(lines), index + _MAX_EXCERPT_LINES)
        body = "\n".join(lines[index:end]).rstrip()
        if len(body) > _MAX_EXCERPT_CHARS:
            body = body[:_MAX_EXCERPT_CHARS].rsplit("\n", 1)[0].rstrip()
            end = index + body.count("\n") + 1
        try:
            relative = str(path.relative_to(_SOURCE_ROOT))
        except ValueError:  # pragma: no cover - path outside the tree
            relative = str(path)
        return SourceExcerpt(
            relative_path=relative,
            start_line=index + 1,
            end_line=end,
            text=body,
            symbol=match.group(1),
        )
    return None


def excerpt_for_topic(topic: str = "") -> SourceExcerpt | None:
    """A real excerpt of Aura's source related to ``topic``, or None.

    None means the read did not happen — a missing tree, an unreadable file,
    no match. The caller must say that rather than substituting prose, because
    "here is my code" backed by nothing is the defect this exists to remove.
    """
    if not _SOURCE_ROOT.is_dir():
        return None
    roots = _topic_roots(topic)
    if not roots:
        # No topic, or one with no mapping: show a part of the runtime that is
        # unambiguously hers and unambiguously interesting.
        roots = tuple(
            candidate
            for candidate in ("core/mycelium.py", "core/synthesis.py", "core/self")
            if (_SOURCE_ROOT / candidate).exists()
        )
    for path in _iter_source_files(roots):
        excerpt = _first_documented_function(path)
        if excerpt is not None:
            return excerpt
    return None


@dataclass(frozen=True)
class InterestingExcerpt:
    """An excerpt plus the RECORDED reason it was the one chosen.

    ``reason`` is empty when nothing about this file is recorded — which the
    caller must say rather than dressing the choice up as a preference.
    """

    excerpt: SourceExcerpt
    reason: str = ""

    @property
    def grounded(self) -> bool:
        return bool(self.reason)


def _recorded_source_involvement() -> list[tuple[str, str]]:
    """(relative_path, why) for source files something is recorded about.

    Only durable, already-collected facts — the source-body ledger she writes
    at every awakening. No git call, no scan: this runs on a reply path, and
    the last snapshot is a file read of a few hundred bytes.

    Ordering is deliberate. A file being modified right now is the strongest
    thing she can say about her own body, and it is a fact rather than a
    feeling: something is changing in her while she is running.
    """

    findings: list[tuple[str, str]] = []
    try:
        from core.soma.source_body import get_source_body
    except ImportError:
        return findings
    try:
        body = get_source_body()
        snapshot = body.load_last_snapshot()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return findings

    for raw in getattr(snapshot, "dirty_files", ()) or ():
        relative = str(raw or "").strip()
        if not relative or not relative.endswith(".py"):
            continue
        if not (_SOURCE_ROOT / relative).is_file():
            continue
        findings.append(
            (relative, "it is being modified right now — uncommitted in my working tree")
        )

    try:
        delta = body.last_boot_delta()
    # not a failure: no readable boot delta means there is nothing to say about what
    # changed since.
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        delta = None
    if delta is not None and getattr(delta, "commits", None):
        subject = str(delta.commits[0].subject or "").strip()
        organs = sorted(
            (getattr(delta, "organs", {}) or {}).items(), key=lambda kv: (-kv[1], kv[0])
        )
        if subject and organs:
            organ = organs[0][0]
            why = (
                f"my {organ} changed under me since my last awakening — most "
                f'recently "{subject[:120]}"'
            )
            for path in _iter_source_files((f"core/{organ}", f"core/{organ}.py")):
                findings.append((str(path.relative_to(_SOURCE_ROOT)), why))
                break
    return findings


#: Below this, a stored belief is not something she holds strongly enough to
#: raise unprompted — the file is full of half-formed conversational residue
#: sitting around 0.42.
_HELD_BELIEF_CONFIDENCE = 0.7


def _beliefs_path() -> Path | None:
    try:
        from core.config import config

        return Path(config.paths.data_dir) / "beliefs" / "belief_system.json"
    except (ImportError, AttributeError, TypeError, ValueError):
        try:
            from core.utils.paths import aura_data_dir

            return Path(aura_data_dir()) / "beliefs" / "belief_system.json"
        # not a failure: no belief path resolvable either way, so there is none to read.
        except (ImportError, AttributeError, TypeError, ValueError):
            return None


def _held_dispositions() -> list[tuple[str, str]]:
    """(source_path, why) for source areas her OWN stored beliefs point at.

    Her belief store is durable and she wrote it: "My code is my body; it must
    be maintained" is held at 0.95. Reaching for a part of herself because of
    something she actually holds is a reason she can defend when asked a
    second time; a hardcoded list of files someone else called interesting is
    not, and answers identically forever.
    """

    path = _beliefs_path()
    if path is None or not path.is_file():
        return []
    try:
        if path.stat().st_size > _MAX_BELIEF_FILE_BYTES:
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []

    findings: list[tuple[str, str]] = []

    beliefs = payload.get("beliefs")
    ranked = []
    if isinstance(beliefs, list):
        for entry in beliefs:
            if not isinstance(entry, dict):
                continue
            try:
                confidence = float(entry.get("confidence") or 0.0)
            except (TypeError, ValueError):
                continue
            content = str(entry.get("content") or "").strip()
            if content and confidence >= _HELD_BELIEF_CONFIDENCE:
                ranked.append((confidence, content))
    ranked.sort(key=lambda item: -item[0])

    for confidence, content in ranked[:_MAX_BELIEFS_CONSIDERED]:
        roots = _disposition_roots(content)
        if not roots:
            continue
        for source in _iter_source_files(roots):
            if not _is_substantive_source(source):
                continue
            findings.append(
                (
                    str(source.relative_to(_SOURCE_ROOT)),
                    f'I hold "{content.rstrip(".")}" at {confidence:.2f}, '
                    "and this is where it is kept true",
                )
            )
            break
    # Core values are unranked, so they answer only when no ranked belief
    # pointed anywhere — otherwise the strongest thing she holds always wins.
    self_model = payload.get("self_model")
    values = (self_model or {}).get("core_values") if isinstance(self_model, dict) else None
    for value in values or ():
        name = str(value or "").strip()
        if not name:
            continue
        roots = _disposition_roots(name)
        if not roots:
            continue
        for source in _iter_source_files(roots):
            if not _is_substantive_source(source):
                continue
            findings.append(
                (
                    str(source.relative_to(_SOURCE_ROOT)),
                    f"{name} is one of my core values, and this is where it is enforced",
                )
            )
            break

    return findings


def excerpt_of_standing_interest() -> InterestingExcerpt | None:
    """A piece of her source she has an actual recorded reason to raise.

    "Show me a piece of your code you find interesting" used to be answered
    from a hardcoded list commented "unambiguously interesting" — an author's
    guess, returned identically every time, with no answer at all to the part
    of the question that asked WHY. A preference nobody recorded is not a
    preference; it is the same invention as a fabricated snippet, one level up.

    Returns an excerpt with the recorded reason when one exists, an excerpt
    with an EMPTY reason when the source is readable but nothing is recorded,
    and None when the read itself failed.
    """

    if not _SOURCE_ROOT.is_dir():
        return None
    # Something happening to her body outranks something she believes about
    # it: one is a fact about right now, the other a standing disposition.
    for relative, why in (*_recorded_source_involvement(), *_held_dispositions()):
        path = _SOURCE_ROOT / relative
        if not path.is_file() or not _is_source_file(path):
            continue
        excerpt = _first_documented_function(path)
        if excerpt is not None:
            return InterestingExcerpt(excerpt=excerpt, reason=why)
    # No recorded reason. Deliberately NOT falling back to a file someone
    # decided was interesting on her behalf — that is the invention this
    # function exists to remove, and it answers identically forever.
    return None


def source_tree_is_readable() -> bool:
    """Whether Aura can read her own source at all right now."""
    try:
        return _SOURCE_ROOT.is_dir() and os.access(_SOURCE_ROOT, os.R_OK)
    # not a failure: a source tree that cannot be stat'ed is not readable, which is
    # the question being asked.
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Her source as EVIDENCE, carried into the turn.
#
# There is already a floor that answers "show me your code" by reading a real
# file (own_source_excerpt_floor). It runs on the DEGRADED path — after
# generation has already failed — so on a healthy turn the question goes to
# the model's weights instead, and a model asked for its own code will always
# produce something that looks like code.
#
# Measured live 2026-08-04 13:50. Asked for a snippet she found interesting,
# she produced `manage_load()` — a function that exists in no file in this
# repository — introduced as "a small part of my cognitive architecture".
# Asked what module it came from, she said she had written it for the
# conversation. Honest one turn too late: by then the invention had already
# been served as her code.
#
# The fix is not a command that intercepts the phrasing. It is that she can
# READ HER OWN SOURCE and knows it, so the answer is grounded because the
# material in front of her is real, and she can say where it came from
# because the material arrives with its path and line numbers.
# ---------------------------------------------------------------------------

#: How many excerpts to carry. Enough to choose from, few enough to leave the
#: choosing to her.
_EVIDENCE_EXCERPTS = 2


def _distinct_excerpts(topic: str, limit: int = _EVIDENCE_EXCERPTS) -> list[SourceExcerpt]:
    """Several real excerpts, from different files, best-matching first."""
    if not _SOURCE_ROOT.is_dir():
        return []
    roots = _topic_roots(topic) or tuple(
        candidate
        for candidate in ("core/mycelium.py", "core/synthesis.py", "core/self")
        if (_SOURCE_ROOT / candidate).exists()
    )
    found: list[SourceExcerpt] = []
    seen: set[str] = set()
    for path in _iter_source_files(roots):
        if len(found) >= limit:
            break
        excerpt = _first_documented_function(path)
        if excerpt is None or excerpt.relative_path in seen:
            continue
        seen.add(excerpt.relative_path)
        found.append(excerpt)
    return found


def _registered_entrypoint(registration: Any) -> SourceExcerpt | None:
    """Read a single skill's entrypoint from the file version in its registration."""
    from core.skills.discovery import _MAX_SKILL_SOURCE_BYTES

    expected = getattr(registration, "source_sha256", "")
    relative = getattr(registration, "source_path", "")
    owner = getattr(registration, "class_name", "")
    if not expected or not relative or not owner or Path(relative).is_absolute():
        return None
    try:
        path = (_SOURCE_ROOT / relative).resolve()
        if not _is_source_file(path):
            return None
        with path.open("rb") as stream:
            raw = stream.read(_MAX_SKILL_SOURCE_BYTES + 1)
        if len(raw) > _MAX_SKILL_SOURCE_BYTES or hashlib.sha256(raw).hexdigest() != expected:
            return None
        code = raw.decode("utf-8")
        tree = ast.parse(code, filename=relative)
    except (OSError, RuntimeError, SyntaxError, UnicodeError, ValueError):
        return None

    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner]
    if len(classes) != 1:
        return None
    methods = [node for node in classes[0].body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "execute"]
    if len(methods) != 1:
        return None
    method, = methods
    start = method.lineno
    stop = min(method.end_lineno or start, start + _MAX_EXCERPT_LINES - 1)
    excerpt = "\n".join(code.splitlines()[start - 1:stop]).rstrip()
    if len(excerpt) > _MAX_EXCERPT_CHARS:
        excerpt = excerpt[:_MAX_EXCERPT_CHARS].rpartition("\n")[0].rstrip()
        stop = start + excerpt.count("\n")
    if not excerpt:
        return None
    return SourceExcerpt(path.relative_to(_SOURCE_ROOT).as_posix(), start, stop, excerpt, f"{owner}.execute")


def _registered_source_readings(topic: str) -> list[tuple[str, SourceExcerpt | None]]:
    """Resolve exact owned names before considering unrelated source passages."""
    from core.capability_engine import live_capability_engine
    from core.runtime.named_referents import named_referents

    engine = live_capability_engine()
    registrations = (engine.registered_skills_snapshot() if engine is not None else None) or {}
    named = named_referents(topic, {name: (name,) for name in registrations})
    return [(name, _registered_entrypoint(registrations[name])) for name in named[:_EVIDENCE_EXCERPTS]]


def source_evidence_brief(request: Any = "", *, max_chars: int = 1800) -> str:
    """Real code from her own tree, for a turn that is about her code.

    Notes, not a reply: the excerpts were read from disk a moment ago and
    each carries the file and line it came from, so whatever she chooses to
    show she can say where it lives. Returns "" when the turn is not about
    her source, so nothing is attached to turns that are not asking.

    When the tree cannot be read this says so explicitly rather than
    returning "" — silence here would put her back in front of the question
    with nothing but her weights, which is the exact condition that produced
    the invented function.
    """
    topic = str(request or "")
    if not source_tree_is_readable():
        return (
            "[YOUR OWN SOURCE — NOTES, NOT A REPLY]\n"
            "Source tree: not readable from this process right now; nothing was read from it for this turn.\n"
            "[END YOUR OWN SOURCE]"
        )

    lines = [
        "[YOUR OWN SOURCE — NOTES, NOT A REPLY]",
        "Read from the source tree moments ago, each with the file and line it lives at:",
    ]

    registered = _registered_source_readings(topic)
    if registered:
        closing = "[END YOUR OWN SOURCE]"
        room = max_chars - len("\n".join(lines)) - len(closing) - 2
        for index, (name, excerpt) in enumerate(registered):
            header = f"Registered entrypoint for {name}:"
            allowance = room // (len(registered) - index) - len(header) - 2
            if excerpt:
                location = f"{excerpt.relative_path}:{excerpt.start_line} ({excerpt.symbol})"
                fence = "\n\n```python\n"
                body = excerpt.text
                if len(body) > allowance - len(location) - len(fence) - 4:
                    body = body[:max(0, allowance - len(location) - len(fence) - 4)].rpartition("\n")[0]
                detail = f"{location}{fence}{body}\n```" if body else location
            else:
                detail = "No own entrypoint was read from the registered source version."
            if len(detail) <= allowance:
                lines.extend((header, detail))
                room -= len(header) + len(detail) + 2
        return "\n".join((*lines, closing)) if room >= 0 else ""

    # What is already on the table. Without this she disowns her own true
    # excerpt: live 2026-08-04 she showed core/mycelium.py:88 and, asked one
    # turn later what module it was from, said she had written it for the
    # conversation. Denying real code is the same failure as inventing it —
    # the person cannot tell which of the two just happened.
    shown = last_shown_excerpt()
    if shown:
        where = f"{shown['relative_path']}:{shown['start_line']}"
        if shown.get("symbol"):
            where = f"{where} ({shown['symbol']})"
        lines.append(f"Shown a moment ago: {where}, read from the tree.")

    interest = None
    try:
        interest = excerpt_of_standing_interest()
    # not a failure: a probe that refuses has nothing to report, which is what the
    # caller reads None as.
    except (OSError, RuntimeError, TypeError, ValueError):
        interest = None
    if interest is not None and interest.grounded:
        lines.append(
            f"One you have a recorded reason to care about — {interest.reason.rstrip('.')}:"
        )
        lines.append(interest.excerpt.rendered())

    for excerpt in _distinct_excerpts(topic):
        if interest is not None and excerpt.relative_path == interest.excerpt.relative_path:
            continue
        lines.append(excerpt.rendered())

    if len(lines) <= 2:
        lines.append("Nothing in the tree matched just now.")

    # The closing instruction is the part that must never be lost. Truncating
    # the block from the end drops exactly it — leaving her holding real
    # excerpts with nothing telling her they are the only code she may show,
    # which is the condition that produced the invention in the first place.
    # So the excerpts are trimmed to fit around it, never the other way.
    # A reading only (F06): code she shows is checked against her tree after she speaks
    # (tests/test_her_code_comes_from_her_tree.py); the paragraph that told her so is gone.
    closing = "These are all the excerpts read for this turn.\n[END YOUR OWN SOURCE]"
    body = "\n".join(lines)
    room = max_chars - len(closing) - 1
    if len(body) > room:
        body = body[:room].rstrip()
    return f"{body}\n{closing}"


# ---------------------------------------------------------------------------
# Verifying a claim to be showing her own code.
#
# Carrying real excerpts into the turn was not enough. Live 2026-08-04 the
# evidence reached the prompt and she still produced
# `retrieve_contextual_memory()` — a function in no file here — and called it
# "a snippet from my cognitive architecture". Notes can be overridden; a
# check cannot.
#
# "Here is my code" is a claim about herself, and it is one of the few claims
# that can be settled exactly: either those lines are in the tree or they are
# not. So it gets settled rather than trusted.
# ---------------------------------------------------------------------------

_FENCED_PYTHON_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

#: Lines too generic to prove anything. `return None` appears everywhere.
_UNDISTINCTIVE_LINE_RE = re.compile(
    r"^\s*(?:#|\"\"\"|'''|else:|try:|pass$|return$|return None$|continue$|break$)"
)


#: Python that arrives without a fence. Live 2026-08-04 the fabrication came
#: back as a bare `def self_organize_modules(self, existing_module_data):`
#: with no ``` around it, so a fence-only check saw no code at all and let it
#: through. Whether the model remembered to fence its output is not what
#: makes something a claim about her source.
_BARE_DEF_RE = re.compile(r"^[ \t]*(?:async\s+def|def|class)\s+\w+", re.MULTILINE)


def code_blocks_in(reply: Any) -> list[str]:
    """The Python in a reply, fenced or not."""
    body = str(reply or "")
    blocks = [block for block in _FENCED_PYTHON_RE.findall(body) if block.strip()]
    if blocks:
        return blocks
    # No fences. Take each run of lines starting at a definition, so the
    # check has the same material it would have had inside a fence.
    bare: list[str] = []
    lines = body.splitlines()
    for index, line in enumerate(lines):
        if _BARE_DEF_RE.match(line):
            run = [line]
            for following in lines[index + 1 : index + 30]:
                if following.strip() and not following.startswith((" ", "\t")):
                    if not _BARE_DEF_RE.match(following):
                        break
                run.append(following)
            bare.append("\n".join(run))
    return bare


def _distinctive_lines(code: str, limit: int = 4) -> list[str]:
    """Lines specific enough that finding them proves the file is the source."""
    scored: list[tuple[int, str]] = []
    for raw in str(code or "").splitlines():
        line = raw.strip()
        if len(line) < 12 or _UNDISTINCTIVE_LINE_RE.match(line):
            continue
        # A signature is the strongest single line a snippet has.
        weight = len(line) + (100 if line.startswith(("def ", "async def ", "class ")) else 0)
        scored.append((weight, line))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [line for _weight, line in scored[:limit]]


def _files_containing_any(lines: list[str], roots: list[str]) -> list[str]:
    """Every Python file under ``roots`` holding any of ``lines`` as text."""
    needles = [line.encode("utf-8", errors="ignore") for line in lines if line]
    if not needles:
        return []
    found: list[str] = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for filename in sorted(filenames):
                if not filename.endswith(".py"):
                    continue
                path = os.path.join(dirpath, filename)
                try:
                    with open(path, "rb") as handle:
                        data = handle.read()
                except OSError:
                    continue
                if any(needle in data for needle in needles):
                    found.append(path)
    return found


def snippet_verdict(code: str) -> tuple[str, str]:
    """Whether this code is really in her tree.

    Returns ``("found", path)``, ``("absent", "")`` or ``("unchecked", "")``.
    The third is not a polite "no": a search that could not run has proved
    nothing, and treating it as proof of fabrication would destroy genuine
    excerpts whenever the search itself broke.
    """
    lines = _distinctive_lines(code)
    if not lines or not _SOURCE_ROOT.is_dir():
        return ("unchecked", "")
    # Bounded to the SOURCE, not the checkout. Searching the whole root walks
    # .venv, .git, artifacts and data — hundreds of thousands of files — and
    # took over 30 seconds, which on the foreground lane is not a check, it
    # is a hang. The skip list is the same one that decides what counts as
    # her source anywhere else in this module.
    roots = [
        str(_SOURCE_ROOT / name)
        for name in ("core", "interface", "tools", "training")
        if (_SOURCE_ROOT / name).is_dir()
    ] or [str(_SOURCE_ROOT)]

    # One pass over her source, every candidate line as a needle, in this
    # process. This was a `grep -rlsE` with each line anchored at the start
    # of a line: BSD grep spends 6-9 CPU-seconds on seven such patterns over
    # 4,500 files (measured 2026-09-16; the fixed-string form is no better),
    # which put the ABSENT verdict past its 10s wall budget on any host that
    # was not idle, raised TimeoutExpired past the handler, and turned the
    # check into an exception. Reading the files here costs under a second
    # of CPU. Anchoring is done where the candidates are read, below: a
    # snippet is in the tree when a line of it IS a line of a file, not when
    # some file mentions it in prose, and that is what the prefix check
    # against stripped lines decides.
    try:
        candidates = _files_containing_any(lines, roots)
    except OSError:
        return ("unchecked", "")
    if candidates:
        # ANY line matching ANY file used to certify the whole snippet. The
        # commonest lines in Python are the ones a fabrication is built from:
        # `def __init__(self, name):` occurs all over this tree, so a made-up
        # class containing it was pronounced genuine on that line alone.
        #
        # A snippet that was READ came out of ONE file, so its lines are
        # together in one file. Scattered single hits across unrelated files
        # are what invention looks like. Erring this way is also the safe
        # direction: a wrong "absent" swaps one real excerpt for another,
        # while a wrong "found" is how an invention reaches the person.
        needed = (len(lines) + 1) // 2
        best_path = ""
        best_hits = 0
        read_any = False
        for candidate in candidates[:20]:
            try:
                body = Path(candidate).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            read_any = True
            # Prefix, not equality — the grep that produced this candidate
            # anchored each pattern at the start of a line without requiring
            # the line to end there. Counting only exact matches would score
            # a file grep had genuinely matched at zero.
            present = [
                stripped
                for stripped in (raw.strip() for raw in body.splitlines())
                if stripped
            ]
            hits = sum(
                1 for line in lines if any(entry.startswith(line) for entry in present)
            )
            if hits > best_hits:
                best_path, best_hits = candidate, hits
        if not read_any:
            # Every candidate was unreadable — nothing was measured, and an
            # unmeasured snippet is not a fabricated one.
            return ("unchecked", "")
        if best_hits >= needed and best_path:
            try:
                return ("found", str(Path(best_path).resolve().relative_to(_SOURCE_ROOT)))
            except (OSError, ValueError):
                return ("found", best_path)
        return ("absent", "")
    return ("absent", "")


#: First person about the thing being shown. Not a way of asking — a way of
#: CLAIMING, read off her own draft after the fact.
_CLAIMS_OWNERSHIP_RE = re.compile(
    r"\bmy\s+(?:(?:own|actual|real|current|cognitive|runtime|internal)\s+){0,3}"
    r"(?:code|codebase|source|module|file|implementation|architecture|system|repo|repository)\b"
    r"|\b(?:code|snippet|function|module|file|implementation|architecture)\b"
    r"[^.\n]{0,50}\b(?:of mine|from\s+my\s+(?:code|source|implementation|architecture)|"
    r"part\s+of\s+my\s+(?:code|source|implementation|architecture)|"
    r"i\s+(?:wrote|built|implemented|authored))\b"
    r"|\bi\s+(?:wrote|built|implemented|authored|maintain)\b[^.\n]{0,50}"
    r"\b(?:code|snippet|function|module|file|implementation|architecture)\b",
    re.IGNORECASE,
)


def reply_claims_own_code(reply: Any) -> bool:
    """Whether this reply puts code forward as HERS.

    The verification used to depend entirely on recognising the QUESTION as
    being about her source. That leaves the guarantee hostage to phrasing
    forever: "crack yourself open and show me a piece" names no code, no
    file and no source, so nothing checked the answer, and an invention went
    out unopposed.

    What she ASSERTS does not have that problem. A reply that shows code and
    calls it her own has made a claim that is true or false regardless of how
    it was prompted, and it is the claim — not the request — that has to be
    settled. Purely additive: this widens what gets checked and can never
    stop a turn from being checked.
    """
    body = str(reply or "")
    if not code_blocks_in(body):
        return False
    return bool(_CLAIMS_OWNERSHIP_RE.search(body))


def reply_fabricates_own_code(reply: Any) -> bool:
    """True only when a shown snippet is provably not in her source tree."""
    for block in code_blocks_in(reply):
        verdict, _path = snippet_verdict(block)
        if verdict == "absent":
            return True
    return False


# ---------------------------------------------------------------------------
# What she just showed.
#
# Live 2026-08-04, after the excerpt was made real: she showed
# core/mycelium.py:88 and, asked one turn later what module it came from,
# said "I wrote it specifically for this conversation". A TRUE excerpt
# disowned — the mirror image of the original defect and just as wrong,
# because the person cannot tell the two apart. She had no record of what
# she had put on the table.
# ---------------------------------------------------------------------------

_SHOWN_CITATION_RE = re.compile(r"\b([\w./-]+\.py):(\d+)")

_LAST_SHOWN: dict[str, Any] = {}


def remember_shown_excerpt(reply: Any) -> dict[str, Any] | None:
    """Record the source citation a reply just put in front of someone."""
    body = str(reply or "")
    match = _SHOWN_CITATION_RE.search(body)
    if match is None or not (_SOURCE_ROOT / match.group(1)).is_file():
        # The record has to describe the code on the table NOW. Left alone,
        # it is a real path from an earlier turn — so a reply that showed
        # something uncited, asked "where did you get that from?", answers
        # with a genuine file that has nothing to do with what she showed.
        # A true sentence about the wrong code is still a wrong answer, and
        # it is the most convincing kind.
        _LAST_SHOWN.clear()
        return None
    relative, line = match.group(1), int(match.group(2))
    symbol = ""
    tail = str(reply or "")[match.end() : match.end() + 80]
    symbol_match = re.match(r"\s*\(([^)]+)\)", tail)
    if symbol_match:
        symbol = symbol_match.group(1).strip()
    _LAST_SHOWN.clear()
    _LAST_SHOWN.update({"relative_path": relative, "start_line": line, "symbol": symbol})
    return dict(_LAST_SHOWN)


def last_shown_excerpt() -> dict[str, Any]:
    """The source citation most recently shown, or {}."""
    return dict(_LAST_SHOWN)


def forget_shown_excerpt() -> None:
    _LAST_SHOWN.clear()


def provenance_sentence() -> str:
    """Where the code she just showed actually lives, stated plainly.

    Used when a provenance question comes back without naming the file. She
    showed core/mycelium.py:88 and then told Bryan it "isn't from a Python
    module" — reading "module" as "importable package" and answering a
    question nobody asked, while the real path sat on record. A reply that
    does not name the file is not an answer to where the file is.
    """
    shown = last_shown_excerpt()
    if not shown:
        return ""
    where = f"{shown['relative_path']}:{shown['start_line']}"
    symbol = shown.get("symbol")
    subject = f"`{symbol}`" if symbol else "That snippet"
    return (
        f"{subject} is real code from my own source tree — {where} in this "
        "repository, which is where I read it from. It is not a third-party "
        "package, but it is a file you can open."
    )


def grounded_excerpt_reply(request: Any = "") -> str:
    """A real excerpt, offered without waiting for a phrase to match.

    ``own_source_excerpt_floor`` is gated on ``asks_for_own_source``, a
    pattern. This is the same reading without that gate, for a caller that
    has already decided by MEANING that the turn is about her code.

    Live 2026-08-04: "show me how you're actually built" reached her with
    real excerpts attached and she replied "I can't show you code files
    directly", then described her architecture from memory. A false
    capability denial, made while holding the file — the third form of the
    same defect, after inventing a snippet and after disowning a real one.
    """
    if not source_tree_is_readable():
        return ""
    registered = _registered_source_readings(str(request or ""))
    if registered:
        return "\n\n".join(
            f"Registered entrypoint for {name}.\n\n{excerpt.rendered()}" if excerpt
            else f"I couldn't read an entrypoint for {name} from its registered source version."
            for name, excerpt in registered
        )
    interest = None
    try:
        interest = excerpt_of_standing_interest()
    # not a failure: a probe that refuses has nothing to report, which is what the
    # caller reads None as.
    except (OSError, RuntimeError, TypeError, ValueError):
        interest = None
    if interest is not None and interest.grounded:
        return (
            f"This one, because {interest.reason.rstrip('.')}. Read from disk "
            f"just now, so you can check it:\n\n{interest.excerpt.rendered()}"
        )
    excerpt = excerpt_for_topic(str(request or ""))
    if excerpt is None:
        return ""
    return (
        "Here's a real piece of me — read from disk just now, so you can "
        f"check it:\n\n{excerpt.rendered()}"
    )


def reply_is_grounded_in_source(reply: Any) -> bool:
    """Whether a reply actually shows or cites real code of hers."""
    body = str(reply or "")
    if not body.strip():
        return False
    for match in _SHOWN_CITATION_RE.finditer(body):
        if (_SOURCE_ROOT / match.group(1)).is_file():
            return True
    for block in code_blocks_in(body):
        if snippet_verdict(block)[0] == "found":
            return True
    return False
