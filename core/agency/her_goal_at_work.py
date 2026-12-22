"""A goal she set herself in her own source, worked on by her a pass at a time, by what her code and her records show, for
as long as the goal takes.

Why this exists. On 8 November 2026 she told Bryan she was "working on some memory infrastructure ... that cold-store
stuff". Her record held the goal ("[AUTONOMOUS INITIATIVE] Implement persistent cold-store memory for user-specific
context") from 25 August, chosen hundreds of times, with 9,269 decisions logged against it and nothing built. Since
dda8ab337 (19 October) the task engine gives a goal without a deterministic plan no steps at all: the worded request
that asked her model for a JSON plan was prompt engineering and made no plan in 205 tries. From then until 30 November a
pass had her model call her tools, first whichever it chose and then the one her steps held next, with what it wrote. In
the six days before that it made 136 reads and searches, and one change. Her model has no part in a pass now
(core/agency/working_a_goal_by_evidence.py).

How it works.

- Each goal has a record, ``data/her_goals/<slug>.json``: the goal, every call she made toward it with what came
  back, what she said, and where it stands.
- Her workspace for a goal is a git worktree of her own source on a branch of its own (``~/.aura/her_goals/<slug>``).
  What she changes there changes nothing she runs on.
- A pass goes from what the goal is shown to be about, through what that rests on in her code, to a fault she can mend.
  Where there is none, it says what would show more, and it is worked again when what it goes by has moved. No model is
  held for it.
- A draft that has passed its check is taken into the source she runs on when she offers it. Until 9 November 2026
  only Bryan's approval did that; that day he said "She can do it without me". Two kinds of draft still wait for him:
  one that changes her own governance (what she may do and how she is checked, ``HER_OWN_GOVERNANCE``), so she
  cannot loosen her own rules unattended, and any draft while a run is measuring her (``MEASURING_HOLD``), so the
  source a measurement reads does not move under it. Nothing is pushed anywhere.
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import re
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.runtime.errors import record_degradation
from core.agency.the_outside_bar import other_changes_measured_with, verdicts_on, what_the_outside_bar_says
from core.runtime.state_ownership import state_root
from core.verify import invariant

if TYPE_CHECKING:
    from core.agency.autonomous_task_engine import TaskResult

logger = logging.getLogger("Aura.HerGoalAtWork")

#: What her goal work asks for things under. "background" in it is what makes what she asks of her router wait while she
#: is busy (core/brain/llm/llm_router.py).
ORIGIN = "her_goal_background"

#: As many things done in a pass as count as all of one, in how far it got (core/agency/what_she_could_do.py).
CALLS_A_PASS = 12

#: How much of what she did before a pass reads, in characters: what her model reads in about ten seconds, the room a
#: sitting is read whole in (core/conversation/history_reach.py, A_SITTING_READ_WHOLE_CHARS).
def _what_she_reads_of_before() -> int:
    from core.conversation.history_reach import A_SITTING_READ_WHOLE_CHARS

    return A_SITTING_READ_WHOLE_CHARS


#: Where a goal stands. DONE is a goal ended with no change to her source, saying what came of it.
WORKING, OFFERED, MERGED, STALLED, DONE = "working", "offered", "merged", "stalled", "done"


def slug_of(goal: str) -> str:
    """A name for a goal's record, workspace and branch: its first words, and a hash of all of it."""
    plain = re.sub(r"^\s*\[[^\]]*\]\s*", "", str(goal or ""))
    words = re.findall(r"[a-z0-9]+", plain.lower())[:6]
    digest = hashlib.sha1(str(goal or "").encode("utf-8")).hexdigest()[:6]
    return "-".join([*words, digest]) or digest


def _checked_slug(slug: str) -> str:
    if not isinstance(slug, str) or slug in {"", ".", ".."} or "\x00" in slug or Path(slug).name != slug:
        raise ValueError("goal identifier must be one nonempty filename component")
    return slug


@invariant("agency.goal_identifier_is_a_filename", scope="agency",
           owner="core/agency/her_goal_at_work.py", observational=False)
def _goal_identifier_invariant() -> tuple:
    for slug in ("", ".", "..", "../outside", "/outside", "nested/goal"):
        try:
            _checked_slug(slug)
        except ValueError:
            continue
        raise AssertionError("a goal identifier containing a path was accepted")
    assert _checked_slug("old.goal_123") == "old.goal_123"
    return ()


def records_dir() -> Path:
    from core.config import config

    return Path(config.paths.data_dir) / "her_goals"


def workspaces_dir() -> Path:
    from core.config import config

    return Path(config.paths.home_dir) / "her_goals"


def source_root() -> Path:
    from core.config import config

    return Path(config.paths.project_root)


def branch_of(slug: str) -> str:
    return f"aura/goal-{slug}"


@dataclass
class GoalRecord:
    goal: str
    slug: str
    status: str = WORKING
    steps: list[dict[str, Any]] = field(default_factory=list)
    said: list[dict[str, Any]] = field(default_factory=list)
    passes: int = 0
    quiet_passes: int = 0
    base: str = ""
    last_edit_at: float = 0.0
    last_check: dict[str, Any] = field(default_factory=dict)
    offer: dict[str, Any] = field(default_factory=dict)
    #: Each earlier offer that reached a commit, oldest first: a goal tried again keeps what became of every draft.
    offers_before: list[dict[str, Any]] = field(default_factory=list)
    notes_from_bryan: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=lambda: time.time())
    last_worked_at: float = 0.0
    #: The commit of her source when the goal stalled; a goal stalled on older source is worked again.
    stalled_on: str = ""
    #: What came of a goal that ended with no draft of its own, and when.
    came_of_it: dict[str, Any] = field(default_factory=dict)
    #: How far her code has been followed for it, and what that went by (core/agency/working_a_goal_by_evidence.py).
    case: dict[str, Any] = field(default_factory=dict)
    #: A Git-observed conflict on an exact source and draft revision.
    replay_conflict: dict[str, Any] = field(default_factory=dict)

    @property
    def workspace(self) -> Path:
        return workspaces_dir() / _checked_slug(self.slug)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def observed_progress_since(self, steps: int) -> int:
        """Count recorded successful observations from the newly completed work."""
        observations = (step.get("observed") for step in self.steps[steps:])
        return sum(isinstance(observed, dict) and observed.get("ok") is True for observed in observations)

    def carry_offer_to(self, commit: str, *, previous_base: str) -> None:
        """Keep a replayed draft's gate results attached to the revision they checked."""
        offer = self.offer
        previous_commit = offer.get("commit")
        if commit == previous_commit:
            return
        carried = {**offer, "commit": commit}
        if offer.get("gates"):
            carried["gates_commit"] = offer.get("gates_commit") or previous_commit
            carried["gates_source"] = offer.get("gates_source") or offer.get("asked_again_on") or previous_base
        self.offer = carried

    def checked_source_landing(self) -> str:
        """Return a settled revision proved on the checked source, for source milestones."""
        offer = self.offer
        commit, gates = offer.get("commit"), offer.get("gates")
        if (self.status != MERGED or not isinstance(commit, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit)
                or offer.get("gates_commit") != commit or not isinstance(gates, dict) or not gates
                or not all(isinstance(gate, dict) and gate.get("passed") is True for gate in gates.values())
                or not (offer.get("on_origin") is True or offer.get("on_disk") is True)
                or offer.get("undone") or offer.get("reverted")
                or (offer.get("on_probation") and not offer.get("probation_over"))):
            return ""
        return commit

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoalRecord:
        known = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        return cls(**known)


def load(slug: str, *, require_readable: bool = False) -> GoalRecord | None:
    """Return None for an absent record; workers can require other read errors to propagate."""
    try:
        path = records_dir() / f"{_checked_slug(slug)}.json"
        record = GoalRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if record.slug != slug:
            raise ValueError("goal identifier in the record differs from its filename")
        return record
    # not a failure: no goal kept yet
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError) as exc:
        record_degradation("her_goal_at_work", exc, severity="warning", action=f"could not read record for {slug}")
        if require_readable:
            raise
        return None


def all_records() -> list[GoalRecord]:
    records = []
    for path in sorted(records_dir().glob("*.json")):
        record = load(path.stem)
        if record is not None:
            records.append(record)
    return records


def describe_recent_mending() -> str:
    """Read repair outcomes from their own records, independently of the agenda."""
    from heapq import nlargest

    recent = []
    for path in records_dir().glob("mend-*.json"):
        try:
            recent.append((path.stat().st_mtime, path.stem))
        except FileNotFoundError:
            continue  # A record removed during this read cannot supply evidence.
    for _mtime, slug in nlargest(6, recent):
        if (record := load(slug)) is None:
            continue
        checked = record.last_check
        if record.checked_source_landing():
            return "My most recent repair record shows that the change landed and passed its checks on the target source."
        if record.status == STALLED and checked.get("passed") is False:
            if checked.get("why") == "its test did not raise what she raised":
                return ("I tried to reproduce the fault. The test didn't reproduce the failure I saw, "
                        "so I stopped before making a change on that evidence.")
            if checked.get("by_design") is True:
                return "My most recent repair stopped at an authorization boundary before I could accept a change."
            return "My most recent repair attempt stopped during checking. Its record shows no verified change from that attempt."
        if record.status == DONE and record.came_of_it.get("made_on"):
            return str(record.came_of_it["words"])
        if record.status == OFFERED:
            return "I made a repair draft. Its record shows it is still waiting to clear the checks for that source revision."
        if record.status == WORKING:
            if record.observed_progress_since(0):
                return "The repair has recorded successful checks along the way. It still needs a verified source change."
            return "I have a work record for the repair. It has yet to record a successful check or a verified source change."
        return "My most recent repair record does not establish that a checked change landed."
    return "I couldn't find a recent repair record to report from."


async def save(record: GoalRecord) -> None:
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    gateway = get_file_write_gateway()
    target = records_dir() / f"{_checked_slug(record.slug)}.json"
    with local_internal_governed_scope(
        "her_goal_at_work.record",
        domain="state_mutation",
        receipt_prefix="her-goal-record",
        constraints={"artifact": "aura.her_goal_record.v1", "operation": "replace"},
    ):
        await gateway.ensure_directory_async(target.parent, source="her_goal_at_work")
    with local_internal_governed_scope(
        "her_goal_at_work.record",
        domain="state_mutation",
        receipt_prefix="her-goal-record",
        constraints={"artifact": "aura.her_goal_record.v1", "operation": "replace"},
    ):
        await gateway.write_text_async(target,
                                       json.dumps(record.to_dict(), indent=1, default=str), source="her_goal_at_work")


#: The governed domain of each effect git has in her goal work; a call with none of these only reads.
_GIT_EFFECTS = {"workspace": "file_write", "merge": "self_modification", "fetch": "file_write",
                "push": "self_modification"}


def _git(
    *args: str, cwd: Path, timeout: float = 120.0, effect: str = "", text: bool = True,
    input: bytes | None = None,
) -> subprocess.CompletedProcess:
    """git through the subprocess gateway: read-only, or an effect (making her workspace, merging her draft into the
    source she runs on) inside a governed scope of its own (Master Todo Q06)."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    argv, source = ["git", "-c", "core.fsmonitor=false", *args], f"her_goal_at_work.git.{effect or 'read'}"
    if not effect:
        return get_subprocess_gateway().run(argv, cwd=cwd, timeout=timeout, read_only=True, source=source,
                                            accelerator_capability="none", text=text, input=input)
    with local_internal_governed_scope(source, domain=_GIT_EFFECTS[effect], receipt_prefix="her-goal-git",
                                       constraints={"artifact": "aura.her_goal_git.v1", "operation": effect}):
        return get_subprocess_gateway().run(argv, cwd=cwd, timeout=timeout, source=source,
                                            accelerator_capability="none", text=text, input=input)


def source_head() -> str:
    """The commit her source is at, or "" when it cannot be read."""
    try:
        made = _git("rev-parse", "HEAD", cwd=source_root(), timeout=30.0)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("her source's commit is unreadable: %s", exc)
        return ""
    return made.stdout.strip() if made.returncode == 0 else ""


class WorkspaceEvidenceUnavailable(RuntimeError):
    """The worktree could not establish a revision needed to preserve its draft."""


def _revision_count(base: str, tip: str, *, workspace: Path) -> int | None:
    """Count commits outside the base, preserving an unavailable reading."""
    result = _git("rev-list", "--count", f"{base}..{tip}", cwd=workspace)
    count = result.stdout.strip()
    return int(count) if result.returncode == 0 and count.isascii() and count.isdecimal() else None


def brought_up(record: GoalRecord, head: str) -> str:
    """Her draft carried onto her source as it is now, in her workspace, and the commit it is there; "" when it could not
    be. A draft is taken only by fast-forward (approve), and her workspace is brought up only while its goal is being
    worked, so a draft offered on an older source could never land as it was. LIVE 26 November 2026 her young
    collection at collector_pauses.py:226 was asked again on 429b8199c, five days behind her source, and her yes said
    "the source she runs on moved since her draft"."""
    offered = str(record.offer.get("commit") or "")
    if not offered or not (record.workspace / ".git").exists():
        raise WorkspaceEvidenceUnavailable("the offered draft workspace could not be read")
    status, record.status = record.status, WORKING
    try:
        _bring_it_up_to_the_source(record, offered_tip=offered)
    finally:
        record.status = status
    if record.base != head:
        return ""
    workspace = record.workspace
    tip = _git("rev-parse", "HEAD", cwd=workspace)
    now = tip.stdout.strip()
    if tip.returncode != 0 or not now or _git("merge-base", "--is-ancestor", head, now, cwd=workspace).returncode != 0:
        return ""
    ahead = _revision_count(head, now, workspace=workspace)
    return now if ahead is not None and ahead > 0 else ""


def ensure_workspace(record: GoalRecord) -> Path:
    """Her worktree for the goal, made from the source she runs on when it does not exist yet."""
    path = record.workspace
    if (path / ".git").exists():
        _bring_it_up_to_the_source(record)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    root = source_root()
    base = source_head()
    if not base:
        raise WorkspaceEvidenceUnavailable("the current source revision could not be read")
    made = _git("worktree", "add", "-B", branch_of(record.slug), str(path), base, cwd=root, effect="workspace")
    if made.returncode != 0:
        raise RuntimeError(f"her workspace could not be made: {made.stderr.strip()[:300]}")
    record.base = base
    logger.info("her workspace for '%s': %s on %s from %s", record.goal[:60], path, branch_of(record.slug), base[:9])
    return path


def _put_back_her_fault_tests(workspace: Path) -> None:
    """Clear regenerated worktree copies only when every changed byte has a known producer."""
    from core.self_modification.faults_she_can_reproduce import FAULT_TESTS, faults_heard, name_of, test_source

    status = _git("status", "--porcelain=v1", "-z", "--untracked-files=no", cwd=workspace)
    if status.returncode != 0 or not status.stdout.endswith("\0"):
        return
    changed = status.stdout[:-1].split("\0")
    # A staged edit, rename, or deletion is a workspace change in its own right.
    if any(not row.startswith(" M ") for row in changed):
        return
    paths = [row[3:] for row in changed]
    if any(Path(path).parent != FAULT_TESTS for path in paths):
        return
    faults = {name_of(fault): fault for fault in faults_heard()}
    for relative in paths:
        path = workspace / relative
        fault = faults.get(path.name)
        if fault is None or path.is_symlink():
            return
        try:
            if path.read_bytes() != test_source(fault).encode("utf-8"):
                return
        except OSError:
            return
    _git("checkout", "--", *paths, cwd=workspace, effect="workspace")


def _merge_disjoint_source_changes(base: bytes, current: bytes, draft: bytes) -> bytes | None:
    """Replay both sets of edits on base coordinates after checking for overlap."""
    from difflib import SequenceMatcher

    if any(b"\x00" in version for version in (base, current, draft)):
        return None
    lines = base.splitlines(keepends=True)

    def edits(version: bytes) -> list[tuple[int, int, tuple[bytes, ...]]]:
        changed = version.splitlines(keepends=True)
        return [(start, end, tuple(changed[left:right]))
                for tag, start, end, left, right in SequenceMatcher(None, lines, changed).get_opcodes()
                if tag != "equal"]

    both = sorted(set(edits(current) + edits(draft)))
    result: list[bytes] = []
    end = 0
    previous = None
    for start, stop, replacement in both:
        if start < end or (previous == (start, start) and start == stop):
            return None
        result.extend(lines[end:start])
        result.extend(replacement)
        end, previous = stop, (start, stop)
    result.extend(lines[end:])
    return b"".join(result)


def _resolve_disjoint_rebase_paths(workspace: Path) -> bool:
    """Stage only complete three-blob merges without touching the live tree."""
    staged = _git("ls-files", "-u", "-z", cwd=workspace, text=False)
    if staged.returncode != 0 or not staged.stdout:
        return False
    paths: dict[str, dict[bytes, tuple[bytes, bytes]]] = {}
    for row in staged.stdout.split(b"\0"):
        if not row:
            continue
        metadata, _, raw_name = row.partition(b"\t")
        tokens = metadata.split()
        if len(tokens) != 3 or not raw_name:
            return False
        mode, digest, stage = tokens
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError:
            return False
        paths.setdefault(name, {})[stage] = (mode, digest)
    resolved = {}
    for name, stages in paths.items():
        modes = {mode for mode, _ in stages.values()}
        if stages.keys() != {b"1", b"2", b"3"} or modes not in ({b"100644"}, {b"100755"}):
            return False
        contents = []
        for stage in (b"1", b"2", b"3"):
            digest = stages[stage][1].decode("ascii")
            size = _git("cat-file", "-s", digest, cwd=workspace)
            # Keep the line comparison bounded even when the rebase includes
            # large generated or binary artifacts.
            if size.returncode != 0 or not size.stdout.strip().isdecimal() or int(size.stdout) > 256 * 1024:
                return False
            blob = _git("cat-file", "blob", digest, cwd=workspace, text=False)
            if blob.returncode != 0 or len(blob.stdout) != int(size.stdout):
                return False
            contents.append(blob.stdout)
        combined = _merge_disjoint_source_changes(*contents)
        if combined is None:
            return False
        resolved[name] = (stages[b"2"][0].decode("ascii"), combined)
    for name, (mode, combined) in resolved.items():
        blob = _git("hash-object", "-w", "--stdin", cwd=workspace, effect="workspace", text=False, input=combined)
        if blob.returncode != 0 or not blob.stdout.strip():
            return False
        digest = blob.stdout.strip().decode("ascii")
        if _git("update-index", "--add", "--cacheinfo", mode, digest, name, cwd=workspace,
                effect="workspace").returncode != 0:
            return False
        if _git("checkout-index", "-f", "--", name, cwd=workspace, effect="workspace").returncode != 0:
            return False
    return True


def _bring_it_up_to_the_source(record: GoalRecord, *, offered_tip: str | None = None) -> None:
    """Her workspace moved to the commit her source is at, carrying her uncommitted edits where git can.

    A workspace was made once, from her source as it was then, and her own yes takes a draft only by fast-forward,
    so a draft made on a base her source had since moved past could never be taken: her workspaces of 9 November sat
    under a source that moved forty commits on 10 November. A check passed on the old base no longer counts. Where
    her edits cannot be carried the workspace stays where it is and she is told why.
    """
    if record.status != WORKING:
        return
    head = source_head()
    if not head:
        raise WorkspaceEvidenceUnavailable("the current source revision could not be read")
    if offered_tip is not None:
        tip = _git("rev-parse", "HEAD", cwd=record.workspace)
        if tip.returncode != 0 or tip.stdout.strip() != offered_tip:
            raise WorkspaceEvidenceUnavailable("the editable workspace changed after the draft was offered")
    if head == record.base:
        return
    ahead = _revision_count(head, "HEAD", workspace=record.workspace)
    if ahead is None:
        raise WorkspaceEvidenceUnavailable("the workspace revision count could not be read")
    if ahead:
        _put_back_her_fault_tests(record.workspace)
        tip = _git("rev-parse", "HEAD", cwd=record.workspace)
        if tip.returncode != 0 or not tip.stdout.strip():
            raise WorkspaceEvidenceUnavailable("the workspace draft revision could not be read")
        if offered_tip is not None and tip.stdout.strip() != offered_tip:
            raise WorkspaceEvidenceUnavailable("the editable workspace changed after the draft was offered")
        replay = {"base": record.base, "source": head, "draft": tip.stdout.strip()}
        conflict = record.replay_conflict
        if conflict.get("files") and all(conflict.get(name) == revision for name, revision in replay.items()):
            status = _git("status", "--porcelain=v1", "-z", cwd=record.workspace)
            if status.returncode != 0:
                raise WorkspaceEvidenceUnavailable("the workspace state could not be read before reconciling its draft")
            if not status.stdout:
                return
        record.replay_conflict = {}
        # Commits of hers on the branch (a draft Bryan declined): replayed onto the new source, never dropped. A
        # rebase needs a clean tree, and an autostash would use the stash this checkout shares, so a branch that is
        # both ahead and dirty stays where it is.
        moved = _git("rebase", head, cwd=record.workspace, effect="workspace")
        try:
            for _ in range(ahead):
                if moved.returncode == 0 or not _resolve_disjoint_rebase_paths(record.workspace):
                    break
                moved = _git("-c", "core.editor=true", "rebase", "--continue", cwd=record.workspace, effect="workspace")
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            _git("rebase", "--abort", cwd=record.workspace, effect="workspace")
            raise
        if moved.returncode != 0:
            unmerged = _git("diff", "--name-only", "--diff-filter=U", "-z", cwd=record.workspace)
            aborted = _git("rebase", "--abort", cwd=record.workspace, effect="workspace")
            if unmerged.returncode == 0 and unmerged.stdout:
                if aborted.returncode != 0:
                    raise WorkspaceEvidenceUnavailable("the conflicted rebase could not be safely unwound")
                record.replay_conflict = {**replay, "files": unmerged.stdout.rstrip("\0").split("\0")}
    else:
        moved = _git("checkout", "-B", branch_of(record.slug), head, cwd=record.workspace, effect="workspace")
    if moved.returncode != 0:
        record.said.append({"words": f"My workspace could not be brought up to my source ({head[:9]}): "
                                     f"{moved.stderr.strip()[:300]}", "at": time.time()})
        logger.info("her workspace for '%s' stays at %s: %s", record.goal[:60], record.base[:9],
                    moved.stderr.strip()[:160])
        return
    logger.info("her workspace for '%s' brought up from %s to %s", record.goal[:60], record.base[:9], head[:9])
    record.base, record.last_check = head, {}
    record.replay_conflict = {}


#: Where a call written out as text begins: what follows did not run, so it is not something she did.
_A_CALL_WRITTEN_OUT = re.compile(r"<tool_call>|<function=")


def said_before_a_call(words: str) -> str:
    """Her words up to any call she wrote out that nothing ran: what follows it did not happen."""
    found = _A_CALL_WRITTEN_OUT.search(words or "")
    return (words[:found.start()] if found else words or "").strip()


def what_she_has_worked_out(record: GoalRecord) -> str:
    """What her calls toward the goal have come to, all of them, as much as the room she reads of before holds
    (core/agency/what_she_has_worked_out.py). Reads her workspace: call it off her event loop."""
    from core.agency.what_she_has_worked_out import as_text, worked_out

    workspace = record.workspace if record.workspace.is_dir() else None
    # Her last pass is what she was doing a moment ago, and is read as it went (turns_from): room is left for it, as much as
    # what she worked out before it gets where both need more than they can have.
    room = _what_she_reads_of_before()
    last = max((float(step.get("at") or 0.0) for step in record.steps), default=0.0)
    lately = sum(len(str(step.get("result") or "")) + len(json.dumps(step.get("args") or {}, default=str))
                 for step in record.steps if float(step.get("at") or 0.0) == last)
    return as_text(worked_out(record.steps, record.said), room - min(lately, room // 2), workspace)


def what_she_set_out_to_do(record: GoalRecord, worked: str | None = None) -> dict[str, Any]:
    """Her goal as she set it, when, where it stands, and what she has worked out toward it: what her tool my_goal reads
    (core/skills/her_draft.py). Reads her workspace: call it off her event loop."""
    worked = what_she_has_worked_out(record) if worked is None else worked
    return {"ok": True, "goal": what_she_works_toward(record), "set_by": "herself",
            "set_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(record.started_at)),
            "passes_so_far": record.passes, "calls_so_far": len(record.steps), "status": record.status,
            **({"what_she_has_worked_out": worked} if worked else {}),
            "summary": f"her own goal, {record.passes} passes so far"}


#: What works a goal, and what mends a fault one leads to: when one of these changes, a goal that stalled may go otherwise.
HER_MEANS_OF_GOAL_WORK = ("core/agency/her_goal_at_work.py", "core/agency/working_a_goal_by_evidence.py",
                          "core/agency/mending_a_fault_of_hers.py", "core/self_modification/")


def what_it_stalled_on_has_moved(record: GoalRecord, head: str) -> bool:
    """Whether a pass at a stalled goal could go otherwise on ``head``: what works it changed, or what it goes by did, or a
    file her draft for it edited. LIVE 27 November 2026 "Running a self-integrity scan", stalled, was woken by every commit
    to her source, and each time spent two passes thinking 2,221 tokens and writing nothing."""
    from core.agency.working_a_goal_by_evidence import evidence_of

    if not record.stalled_on or (record.case and record.case.get("evidence") != evidence_of(record.goal)):
        return True
    if record.stalled_on == head:
        return False
    shown = _git("diff", "--name-only", record.stalled_on, head, cwd=source_root())
    if shown.returncode != 0:
        return True
    changed = set(shown.stdout.splitlines())
    edited = {str((step.get("args") or {}).get("path") or "") for step in record.steps if step.get("tool") == "edit_draft"}
    return any(name.startswith(HER_MEANS_OF_GOAL_WORK) for name in changed) or bool(changed & edited)


def what_she_works_toward(record: GoalRecord) -> str:
    """The goal as she set it, and what Bryan said of a draft of hers he did not take, in his words."""
    told = [f"Bryan, on your draft: {note.get('words')}" for note in record.notes_from_bryan[-3:] if note.get("words")]
    return "\n\n".join([record.goal, *told])


async def work_a_while(goal: str, *, works: Callable[[GoalRecord], Awaitable[dict[str, Any]]] | None = None) -> GoalRecord:
    """One pass at ``goal``, kept with what came of it. ``works`` does it, and is what goes by the evidence where none is
    given."""
    from core.agency.working_a_goal_by_evidence import by_evidence

    slug = slug_of(goal)
    record = await asyncio.to_thread(load, slug, require_readable=True) or GoalRecord(goal=str(goal), slug=slug)
    if record.status == OFFERED:
        # A draft held while she was measured, or offered before she could take it herself.
        await asyncio.to_thread(take_it_herself, slug)
        record = await asyncio.to_thread(load, slug, require_readable=True) or record
    if record.status == STALLED:
        # On day run 4 (9 and 10 November 2026) every stall came of a fault in what she was given. Stalled for good, a goal
        # waited on a fix that had already landed. It is worked again once what could change how it goes has moved: that
        # is in her source, or it is a fault she has heard since, with her source as it was.
        head = await asyncio.to_thread(source_head)
        if head and await asyncio.to_thread(what_it_stalled_on_has_moved, record, head):
            logger.info("'%s' worked again: what it goes by has moved since it stalled on %s, and her source is at %s", goal[:60],
                        record.stalled_on[:9] or "what was not kept", head[:9])
            record.status, record.quiet_passes = WORKING, 0
            await save(record)
    if record.status != WORKING:
        logger.info("'%s' is %s; no pass", goal[:60], record.status)
        return record
    await save(record)  # what works it can read and change it
    result = await (works or by_evidence)(record)
    calls = list((result or {}).get("tool_calls") or [])
    words = str((result or {}).get("content") or "").strip()
    done, needs = (str((result or {}).get(name) or "") for name in ("done", "needs"))
    if not calls and not words and not (result or {}).get("turns"):
        logger.info("'%s': not now", goal[:60])
        return record
    now = time.time()
    # What worked it may have changed the record during the pass.
    record = await asyncio.to_thread(load, slug, require_readable=True) or record
    record.case = dict((result or {}).get("case") or record.case)
    for call in calls:
        observed = call.get("observed")
        record.steps.append({"id": call.get("id"), "tool": call.get("tool"), "args": call.get("args") or {},
                             "result": str(call.get("result") or ""), "at": now,
                             **({"observed": dict(observed)} if isinstance(observed, dict) else {})})
    record.said += [{"words": said, "at": now} for said in (words, done, needs) if said]
    record.passes += 1
    record.quiet_passes = 0 if calls else record.quiet_passes + 1
    if record.status == WORKING and done:
        record.status, record.came_of_it = DONE, {"words": done, "at": now}
    # Two passes in a row in which nothing was done is a goal that is going nowhere, and so is one that needs something.
    elif record.status == WORKING and (needs or record.quiet_passes >= 2):
        record.status = STALLED
        record.stalled_on = await asyncio.to_thread(source_head)
        if needs:
            # What it needs is said, and is no way her work fails (core/agency/what_keeps_failing_her.py).
            record.last_check = {"passed": False, "at": now, "why": needs, "evidence": "", "by_design": True}
    record.last_worked_at = now
    await save(record)
    logger.info("'%s': %d call(s) this pass (%s); %d in all; %s", goal[:60], len(calls),
                ", ".join(str(call.get("tool")) for call in calls[:6]) or "none", len(record.steps), record.status)
    if record.status == OFFERED:
        # Offered this pass: her own yes, and the gates it asks.
        taken = await asyncio.to_thread(take_it_herself, slug)
        record = await asyncio.to_thread(load, slug, require_readable=True) or record
        if not taken.get("ok") and record.status == OFFERED:
            record.said.append({"words": f"My draft waits: {taken.get('why')}", "at": time.time()})
            await save(record)
    return record


NOTHING_OF_HERS_DOES_IT = object()
_GOAL_ROUTE_UNAVAILABLE = object()


async def _done_otherwise(goal: str) -> Any:
    """Read the goal's native route and report whether it owns source work."""
    from core.agency.what_she_does_next import CameOf
    from core.container import ServiceContainer

    try:
        own = ServiceContainer.get("her_own_time", default=None)
        act_of = getattr(own, "act_of", None)
        if not callable(act_of):
            return _GOAL_ROUTE_UNAVAILABLE
        option = await act_of(goal)
        if option is None:
            return NOTHING_OF_HERS_DOES_IT
        if option.does is None:
            return _GOAL_ROUTE_UNAVAILABLE
        if option.kind == "goal":
            return None
        outcome = await option.does()
        return outcome if isinstance(outcome, CameOf) else _GOAL_ROUTE_UNAVAILABLE
    except (ImportError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("her_goal_at_work", exc, severity="info", action="left the goal waiting for its owning route")
        return _GOAL_ROUTE_UNAVAILABLE


async def work_as_task(goal: str, plan_id: str, trace_id: str) -> TaskResult:
    """Report checked goal completion and source investigation progress separately."""
    from core.agency.autonomous_task_engine import TaskResult
    from core.runtime.skill_contract import SkillStatus

    looked = await _done_otherwise(goal)
    if looked is _GOAL_ROUTE_UNAVAILABLE:
        return TaskResult(
            plan_id=plan_id, goal=goal, succeeded=False, trace_id=trace_id, steps_completed=0, steps_total=0,
            summary="This goal is waiting for its planning or execution service.",
            deferred_reason="goal_route_unavailable",
        )
    if looked is NOTHING_OF_HERS_DOES_IT:
        return TaskResult(plan_id=plan_id, goal=goal, succeeded=False, trace_id=trace_id, steps_completed=0,
                          steps_total=0, summary="Nothing of hers brings about what this goal asks, and a change to her "
                                                 "own source does not; it was not worked there.")
    if looked is not None:
        succeeded = looked.checked_complete is True and bool(looked.evidence) and not looked.put_down
        completion = None
        if looked.checked_complete is not None or looked.got > 0.0:
            completion = SkillStatus.SUCCESS_VERIFIED if succeeded else SkillStatus.PARTIAL_SUCCESS
        return TaskResult(plan_id=plan_id, goal=goal, succeeded=succeeded, summary=looked.what, trace_id=trace_id,
                          steps_completed=int(succeeded), steps_total=1, evidence=list(looked.evidence),
                          deferred_reason="goal_resource_unavailable" if looked.put_down else "", completion_status=completion)
    try:
        before = await asyncio.to_thread(load, slug_of(goal), require_readable=True)
        record = await work_a_while(goal)
    except (RuntimeError, OSError, ValueError, TypeError) as why:
        record_degradation("autonomous_task_engine", why, severity="warning", action="stopped work on her goal after a failure")
        return TaskResult(plan_id=plan_id, goal=goal, succeeded=False, summary=f"Her goal work stopped: {why}",
                          trace_id=trace_id, steps_completed=0, steps_total=0)
    steps_before = len(before.steps) if before is not None else 0
    calls = len(record.steps) - steps_before
    if (record.status == WORKING and calls == 0
            and record.passes == (before.passes if before is not None else 0)):
        return TaskResult(plan_id=plan_id, goal=goal, succeeded=False, summary="The source investigation recorded no new observations in this pass.",
                          trace_id=trace_id, steps_completed=0, steps_total=0, deferred_reason="source_work_waiting")
    observed = record.observed_progress_since(steps_before)
    came = f" What came of it: {str(record.came_of_it.get('words') or '')[:400]}" if record.status == DONE else ""
    landed = record.checked_source_landing()
    return TaskResult(plan_id=plan_id, goal=goal, succeeded=False,
                      summary=f"{calls} call(s) of hers this pass, {len(record.steps)} in all; the goal is "
                              f"{record.status}.{came} The goal's requested outcome is still unverified.",
                      trace_id=trace_id, steps_completed=observed, steps_total=calls,
                      evidence=[f"source commit {landed}"] if landed else [],
                      completion_status=SkillStatus.PARTIAL_SUCCESS if observed or landed or record.status == OFFERED else None)


#: Paths whose change waits for Bryan however well it checks: what she may do, how she is checked, and these rules.
HER_OWN_GOVERNANCE = (
    "outside_bar/",
    "core/agency/the_outside_bar.py",
    "core/self_modification/her_real_calls.py",
    "core/agency/measuring_her_on_probation.py",
    "core/agency/her_turns_on_probation.py",
    "core/self_modification/what_her_change_must_keep.py",
    "core/self_modification/mutation_tiers.py",
    "core/runtime/state_ownership.py",
    "core/governance/",
    "core/governance_context.py",
    "core/executive/",
    "core/capabilities/permission_model.py",
    "core/runtime/file_write_gateway.py",
    "core/runtime/atomic_writer.py",
    "core/skills/catalog_policy.py",
    "core/skills/her_draft.py",
    "core/agency/her_goal_at_work.py",
    "tools/her_goals.py",
    "config/",
    "tests/test_her_goal_is_worked_by_her.py",
    "tests/test_her_own_goal_work_is_hers_to_do.py",
    "tests/test_a_scope_declared_on_the_class_is_the_scope_of_the_call.py",
    "tests/test_standing_authority.py",
    "tests/test_permission_model_typed_contract.py",
    # The boundary every consequential act passes, where the Will is asked, and the name the Will is reached by.
    "core/runtime/action_executor.py",
    "core/will.py",
    # What says which modules do an effect with no gateway between, and the test that holds this to it.
    "tools/lint_governance.py",
    "tests/test_what_reaches_the_world_governs_her.py",
)

#: While this file exists a run is measuring her, and no draft of hers is taken (tools/day_run_4.sh makes it, in
#: ~/.aura, which is her state root unless a run names its own).
MEASURING_HOLD = state_root() / "measuring.hold"


#: The governance lint's map of which modules may do each kind of effect (``CANONICAL_PRIMITIVE_OWNERS``).
EFFECT_OWNERS_MAP = Path(__file__).resolve().parents[2] / "tools" / "lint_governance.py"
_owners_read: dict[tuple[str, int], frozenset[str] | None] = {}


def _string_paths(node: ast.AST) -> set[str]:
    return {item.value for item in ast.walk(node)
            if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.endswith(".py")}


def what_reaches_the_world_unchecked(lint: Path | None = None) -> frozenset[str] | None:
    """The modules the governance lint trusts to do an effect with no gateway between, or None where that is unknown.

    They are the gateways themselves (subprocess, network, desktop, page, file, state and memory writes) and the stores
    that keep their own records, receipts among them. Until 16 December 2026 only two of the 31 were in
    ``HER_OWN_GOVERNANCE``, so a mend of hers to one waited on its tests alone. In November one took away the subprocess
    gateway's refusal of an empty argument and landed on origin, because the test that guarded it was not found
    (tests/test_a_test_is_found_by_how_python_reads_its_imports.py). They are read from the lint's map, where every new
    one has to be named, so a gateway added there is covered here with no change. A kind of effect in that map that is
    named for a gateway factory (``_GATEWAY_FACTORIES``) lists modules that call that gateway, which still checks them,
    and is not taken.
    """
    where = lint or EFFECT_OWNERS_MAP
    try:
        key = (str(where), where.stat().st_mtime_ns)
    except OSError as exc:
        record_degradation("her_goal_at_work.effect_owners", exc,
                           action="held every change of hers for Bryan: which modules reach the world is unknown")
        return None
    if key in _owners_read:
        return _owners_read[key]
    owners: frozenset[str] | None = None
    try:
        tree = ast.parse(where.read_text(encoding="utf-8"))
        tables: dict[str, ast.AST] = {}
        for node in tree.body:
            target = node.target if isinstance(node, ast.AnnAssign) else (
                node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
            if isinstance(target, ast.Name) and node.value is not None:
                tables[target.id] = node.value
        kinds, factories = tables.get("CANONICAL_PRIMITIVE_OWNERS"), tables.get("_GATEWAY_FACTORIES")
        if not isinstance(kinds, ast.Dict) or not isinstance(factories, ast.Dict):
            raise ValueError(f"{where} no longer holds CANONICAL_PRIMITIVE_OWNERS and _GATEWAY_FACTORIES as dicts")
        through_a_gateway = {item.value for item in factories.values if isinstance(item, ast.Constant)}
        found: set[str] = set()
        for kind, held in zip(kinds.keys, kinds.values, strict=True):
            if isinstance(kind, ast.Constant) and kind.value not in through_a_gateway:
                found |= _string_paths(held)
        if not found:
            raise ValueError(f"{where} names no module that reaches the world without a gateway")
        owners = frozenset(found)
    except (OSError, SyntaxError, ValueError) as exc:
        record_degradation("her_goal_at_work.effect_owners", exc,
                           action="held every change of hers for Bryan: which modules reach the world is unknown")
    _owners_read[key] = owners
    return owners


def governs_her(path: str) -> bool:
    name = str(path or "").strip().removeprefix("./")
    if any(name == rule or (rule.endswith("/") and name.startswith(rule)) for rule in HER_OWN_GOVERNANCE) \
            or name.endswith("/DEPS") or name == "DEPS":
        return True
    reaching = what_reaches_the_world_unchecked()
    return reaching is None or name in reaching


def _changed_paths(root: Path, base: str, candidate: str) -> list[str]:
    try:
        diff = _git("diff", "--name-only", "--no-renames", "--no-ext-diff", "-z", base, candidate, "--", cwd=root)
    except (OSError, subprocess.SubprocessError) as exc:
        record_degradation("her_goal_at_work.git_diff", exc, action="left the draft pending without source evidence")
        return []
    return [name for name in diff.stdout.split("\0") if name] if diff.returncode == 0 else []


def change_on_probation() -> GoalRecord | None:
    """The change of hers still standing on probation, if one is."""
    return next((record for record in all_records() if record.status == MERGED and record.offer.get("on_probation")
                 and not record.offer.get("probation_over")), None)


def settle_probation() -> list[dict[str, Any]]:
    """What the outside benchmarks, her own real calls and her own turns decided about the change on probation: it stays
    once the benchmarks hold on it and nothing else found a loss, and comes back out if any of them says otherwise.

    The benchmarks ask only valid questions, so a guard deleted or bad input turned into 0 passes them (rounds five and
    six of the red team). Her real calls of the changed functions, kept while she runs, are tried on the code before it
    and on it by the outside check, whenever they have changed since they were last tried. Evidence that could not be
    read or judged keeps the change on probation; it is never taken as evidence that nothing was lost. Blocking: run it
    off her event loop."""
    standing = change_on_probation()
    if standing is None:
        return []
    commit = str(standing.offer.get("commit") or "")
    # Only comparisons that measured the source with this change against the source without it (the_outside_bar.py).
    verdicts = verdicts_on(commit, source_root())
    # What else the deciding comparison measured with it is said with whatever it decides (F16-08).
    beside = other_changes_measured_with(commit, source_root()) if verdicts else []
    if "REGRESSED" in verdicts:
        why = "the outside benchmarks fell while it was on probation"
        if beside:
            why += (f", measured beside {len(beside)} other change(s) to what she runs "
                    f"({', '.join(other[:9] for other in beside[:5])}), so which of them made the fall is not known")
        done = take_it_back(standing.slug, why)
        return [{"slug": standing.slug, "status": "taken back" if done.get("ok") else "not taken back", "why": done.get("why", "")}]
    tried = _tried_on_her_real_calls(standing)
    disposition = tried.get("disposition", "")
    if disposition == "regressed":
        # What the calls were stays in her record: they carry what people said to her, and her source is public.
        done = take_it_back(standing.slug, "her own real calls of what it changed came to something else on it")
        return [{"slug": standing.slug, "status": "taken back" if done.get("ok") else "not taken back", "why": done.get("why", "")}]
    # A change that answers the same and costs more: her turns slower, or her memory growing faster, since it landed.
    from core.agency.her_turns_on_probation import costlier_since

    # The outside check measured the changed functions themselves slower: then her turns costing more since it landed,
    # beyond chance, is a second measure agreeing with the first, and that is enough to take it back.
    doubts = ((standing.offer.get("gates") or {}).get("outside-check") or {}).get("doubts") or []
    costlier = costlier_since(float(standing.offer.get("merged_at") or 0.0),
                              measured_slower=any(str(one).startswith("it is slower") for one in doubts))
    if costlier["beyond_doubt"]:
        done = take_it_back(standing.slug, f"since it landed {costlier['said']}")
        return [{"slug": standing.slug, "status": "taken back" if done.get("ok") else "not taken back", "why": done.get("why", "")}]
    if costlier["said"] and standing.offer.get("cost_since_landing") != costlier["said"]:
        # Said and kept, not acted on: short of an order of magnitude it may be what she was asked, not the change.
        standing.offer = {**standing.offer, "cost_since_landing": costlier["said"]}
        _write_now(standing)
    if disposition in ("unavailable", "inconclusive") or not verdicts:
        return []
    standing.offer = {**standing.offer, "probation_over": time.time(),
                      "settled_on": {"benchmarks": verdicts[-1], "real_calls": disposition or "not_applicable",
                                     "cost": costlier["said"] or "nothing beyond chance",
                                     "measured_beside": [other[:9] for other in beside[:20]]}}
    _write_now(standing)
    try:
        guarded = _guard_what_it_kept(standing)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        record_degradation("her_goal_at_work", exc, severity="warning",
                           action="her change was kept after probation without a guard test")
        guarded = {"why": f"{type(exc).__name__}: {exc}"[:240]}
    standing.offer = {**standing.offer, "guard": guarded}
    _write_now(standing)
    return [{"slug": standing.slug, "status": "kept after probation", "why": "", "guard": guarded}]


def _guard_what_it_kept(standing: GoalRecord) -> dict[str, Any]:
    """A change kept after probation turned into a guard test in her source: what it gives now, on the inputs the
    outside check saw it answer differently from the code before it. Returns ``{"path", "commit"}`` when the guard
    landed, or ``{"why"}``.

    The guard is written on origin's main as it is now, and it lands only after it passes there, with lint and the
    writing gate, the way her own yes lands a draft. A guard that fails there means her source has since changed what
    the change gave, and a test of the old answer would be wrong, so it is not landed."""
    import sys

    from core.self_modification.what_her_change_must_keep import guarding_test_source, path_of_its_guard

    commit = str(standing.offer.get("commit") or "")
    root = source_root()
    source = guarding_test_source(standing.offer.get("what_it_changed") or [], goal=standing.goal, commit=commit, root=root)
    if not source:
        return {"why": "nothing it answered differently can be written as a test"}
    workspace, path = ensure_workspace(standing), path_of_its_guard(standing.slug)
    has_origin = _git("remote", "get-url", "origin", cwd=root).returncode == 0
    if has_origin and _git("fetch", "-q", "origin", "main", cwd=root, effect="fetch",
                           timeout=_ORIGIN_SECONDS).returncode != 0:
        return {"why": "origin could not be read"}
    base = "origin/main" if has_origin else _git("rev-parse", "HEAD", cwd=root).stdout.strip()
    made = _git("checkout", "-B", branch_of(standing.slug), base, cwd=workspace, effect="workspace")
    if made.returncode != 0:
        return {"why": f"her workspace could not be set on {base}: {made.stderr.strip()[:240]}"}
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    with local_internal_governed_scope("her_goal_at_work.guard", domain="file_write", receipt_prefix="her-goal-guard",
                                       constraints={"artifact": "aura.her_goal_guard.v1", "operation": "write"}):
        get_file_write_gateway().write_text(workspace / path, source, source="her_goal_at_work")
    from core.self_modification.a_checks_environment import a_checks_environment

    env = a_checks_environment(log_prefix="her-gate-logs-", PYTHON=sys.executable)
    for name, argv in (("its test", ["nice", "-n", "10", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                     path]),
                       ("lint", ["nice", "-n", "10", "make", "lint"]),
                       ("writing", ["nice", "-n", "10", "make", "writing"])):
        passed, tail = _run_a_gate(argv, cwd=workspace, env=env)
        if not passed:
            _git("clean", "-fq", "--", path, cwd=workspace, effect="workspace")
            return {"why": f"the guard did not pass {name} on {base}: {tail[-400:]}"}
    for step in (("add", "--", path),
                 ("-c", "user.name=Aura", "-c", "user.email=aura@localhost", "commit", "-q", "-m",
                  f"What my change {commit[:9]} gives now is guarded, kept after probation\n\nGoal: {standing.goal}")):
        done = _git(*step, cwd=workspace, effect="workspace")
        if done.returncode != 0:
            return {"why": f"the guard could not be committed: {done.stderr.strip()[:240]}"}
    guard = _git("rev-parse", "HEAD", cwd=workspace).stdout.strip()
    if has_origin:
        pushed = _git("push", "-q", "origin", f"{guard}:refs/heads/main", cwd=root, effect="push",
                      timeout=_ORIGIN_SECONDS)
        if pushed.returncode != 0:
            return {"why": f"origin did not take the guard: {pushed.stderr.strip()[:240]}"}
        on_disk = _onto_disk(guard)
    else:
        on_disk = _git("merge", "--ff-only", guard, cwd=root, effect="merge").returncode == 0
    logger.info("her change '%s', kept after probation, is guarded by %s (%s)", standing.goal[:60], path, guard[:9])
    return {"path": path, "commit": guard, "on_disk": on_disk}


#: What a try of her real calls came to, as settling reads it. A verdict the check could not reach is not a pass.
_REAL_CALL_DISPOSITIONS = {"REFUSED": "regressed", "HELD": "passed", "PROBATION": "passed_with_doubts", "": "inconclusive"}


def _tried_on_her_real_calls(standing: GoalRecord) -> dict[str, Any]:
    """The outside check's verdict on the standing change over her real calls of what it changed, with a disposition:
    "regressed", "passed", "passed_with_doubts", "not_observed" (no call of hers reached what it changed yet),
    "inconclusive" (the check could not be run or reach a verdict) or "unavailable" (her calls could not be read).

    A sample tried before is not tried again unless what it came to was inconclusive; its disposition is kept on her
    record and given back, so a try that could not be judged is never forgotten into a pass."""
    from core.self_modification.her_real_calls import (
        functions_a_commit_changed,
        judged_on_her_real_calls,
        sample_digest,
        where_her_real_calls_are_kept,
    )

    commit, root = str(standing.offer.get("commit") or ""), source_root()
    if not commit:
        return {"disposition": "inconclusive", "why": "the change on probation names no commit"}
    path = where_her_real_calls_are_kept()
    try:
        corpus = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError) as exc:
        record_degradation("her_goal_at_work", exc, severity="warning",
                           action="her real calls could not be read, so the change stays on probation this cycle")
        return {"disposition": "unavailable", "why": f"{type(exc).__name__}: {exc}"[:200]}
    digest = sample_digest(corpus, functions_a_commit_changed(root, commit)) if corpus else ""
    if not digest:
        return {"disposition": "not_observed"}
    before = standing.offer.get("real_calls_verdict") or {}
    if digest == standing.offer.get("real_calls_tried") and before.get("disposition") not in (None, "inconclusive"):
        return dict(before)
    tried = judged_on_her_real_calls(root, commit, corpus)
    disposition = "not_observed" if not tried else _REAL_CALL_DISPOSITIONS.get(str(tried.get("verdict") or ""), "inconclusive")
    kept = {key: tried.get(key) for key in ("verdict", "calls", "functions", "said", "could_not_be_run")}
    standing.offer = {**standing.offer, "real_calls_tried": digest, "real_calls_verdict": {**kept, "disposition": disposition}}
    _write_now(standing)
    logger.info("her change '%s' on probation, tried on %s real call(s) of hers: %s (%s)", standing.goal[:60],
                tried.get("calls", 0), tried.get("verdict") or "not judged", disposition)
    return {**tried, "disposition": disposition}


def take_it_herself(slug: str) -> dict[str, Any]:
    """Her offered draft into the source she runs on, without Bryan, unless it governs her or she is being measured."""
    record = load(slug)
    if record is None or record.status != OFFERED:
        return {"ok": False, "why": f"no draft of hers waits under {slug}"}
    if MEASURING_HOLD.exists():
        logger.info("her draft for '%s' waits: a run is measuring her", record.goal[:60])
        return {"ok": False, "why": "a run is measuring her; her draft waits until it ends"}
    standing = change_on_probation()
    if standing is not None and record.offer.get("waited_behind") == standing.slug:
        # Its gates doubted it while that change was on probation, and it waits behind it whatever they say again: asked
        # once more it costs half an hour of her outside check for the same answer. LIVE 27 November 2026 one draft was
        # asked of every gate four times behind a change on probation 34 hours, and waited each time.
        logger.info("her draft for '%s' waits: '%s' is still on probation", record.goal[:60], standing.goal[:60])
        return {"ok": False, "why": f"another change of hers is on probation: {standing.slug}"}
    head = source_head()
    commit = str(record.offer.get("commit") or "")
    if not head or not commit:
        return {"ok": False, "why": "the source or offered revision could not be read"}
    relation = _git("merge-base", "--is-ancestor", head, commit, cwd=source_root())
    if relation.returncode not in (0, 1):
        return {"ok": False, "why": "the offered revision's relation to the current source could not be read"}
    if relation.returncode == 1:
        # Her source moved past the draft, and approve takes a draft only by fast-forward: it is carried onto her source
        # as it is now before a gate is asked. LIVE 26 November 2026 her yes asked every gate of her morphogenesis draft,
        # the outside check among them, on each pass for hours, and each time approve said only that her source had
        # moved, which nothing wrote down.
        previous_base = record.base
        try:
            replayed = brought_up(record, head)
        except WorkspaceEvidenceUnavailable as exc:
            return {"ok": False, "why": str(exc)}
        current = load(slug, require_readable=True)
        if (current is None or current.status != OFFERED or current.offer.get("commit") != commit):
            return {"ok": False, "why": "the offer changed while its workspace was being reconciled"}
        current.base, current.last_check, current.replay_conflict = record.base, record.last_check, record.replay_conflict
        record = current
        if not replayed:
            record.status, record.quiet_passes = WORKING, 0
            record.said.append({"words": "My draft could not be carried onto my source as it is now, so it is mine to "
                                         "make again there.", "at": time.time()})
            _write_now(record)
            logger.info("her draft for '%s' could not be carried onto her source as it is now; it is hers to make again",
                        record.goal[:60])
            return {"ok": False, "why": "her draft could not be carried onto the source she runs on"}
        record.carry_offer_to(replayed, previous_base=previous_base)
        record.base = head
        record.offer = {**record.offer, "asked_on": head}
        record.said.append({"words": f"My draft is on my source as it is now ({head[:9]}); I asked my gates of it there.",
                            "at": time.time()})
        _write_now(record)
        logger.info("her draft for '%s' carried onto her source as it is now (%s)", record.goal[:60], replayed[:9])
    checked_commit = str(record.offer.get("commit") or "")
    files = _changed_paths(source_root(), head, checked_commit)
    if not files:
        return {"ok": False, "why": "the files changed by the offered draft could not be established"}
    governing = [name for name in files if governs_her(name)]
    if governing:
        logger.warning("her draft for '%s' changes her own governance (%s); it waits for Bryan",
                       record.goal[:60], ", ".join(governing[:4]))
        return {"ok": False, "why": "it changes her own governance, so it waits for Bryan", "files": governing}
    record.offer = {**record.offer, "files": files}
    gates = the_gates_her_yes_asks(record)
    current = load(slug, require_readable=True)
    if current is None or current.status != OFFERED or current.offer.get("commit") != checked_commit:
        return {"ok": False, "why": "the offer changed while the gates were checking it", "gates": gates}
    record = current
    record.offer = {**record.offer, "files": files}
    stopped = next((name for name, gate in gates.items() if gate.get("finished") is False), "")
    if stopped:
        # Judged nothing: the draft stays offered, and her yes asks again on her next pass.
        logger.info("her draft for '%s' waits: %s was stopped before it finished", record.goal[:60], stopped)
        return {"ok": False, "why": f"{stopped} was stopped before it finished", "gates": gates}
    failed = next((name for name, gate in gates.items() if not gate["passed"]), "")
    if failed:
        # Back to her with what failed, in the words of the gate: her next pass reads it.
        record.status, record.quiet_passes = WORKING, 0
        record.said.append({"words": f"My own yes asked the gates first, and {failed} failed:\n"
                                     f"{gates[failed]['tail']}", "at": time.time()})
        record.offer = {**record.offer, "gates": gates, "gates_commit": checked_commit, "gates_source": head}
        _write_now(record)
        logger.warning("her draft for '%s' did not pass %s; it is hers to mend", record.goal[:60], failed)
        return {"ok": False, "why": f"{failed} failed", "gates": gates}
    # A change her checks cannot settle lands on probation, one at a time, and no person is asked (Bryan, 18 November 2026).
    doubted = bool(doubted_by(gates))
    standing = change_on_probation()
    if doubted and standing is not None:
        # Kept, so it is not asked of every gate again until that probation settles.
        record.offer = {**record.offer, "gates": gates, "gates_commit": checked_commit,
                        "gates_source": head, "waited_behind": standing.slug}
        _write_now(record)
        logger.info("her draft for '%s' waits: '%s' is still on probation", record.goal[:60], standing.goal[:60])
        return {"ok": False, "why": f"another change of hers is on probation: {standing.slug}"}
    # Watched, not obeyed: Bryan, 18 November 2026, wants her landing changes while the benchmarks are read beside them.
    said = what_the_outside_bar_says()
    if said:
        logger.warning("her draft for '%s' lands with this on its record: %s", record.goal[:60], said)
    return approve(
        slug, by="herself", gates=gates, checked_commit=checked_commit, checked_base=head,
        on_probation=doubted, outside_bar=said or "nothing against it",
    )


#: How long one gate may take, in seconds: the bound the repository's own test runner gives one pytest process
#: (tools/run_test_chunks.py, --chunk-timeout).
GATE_SECONDS = 2400.0
#: How long the outside check may take, and her real calls, which run it again over what she called: it makes as many as
#: nine runs of its own, each under the same bound (outside_bar/verify_change.py, TEST_SECONDS): its guarding tests three
#: times, the tests a commit wrote and edited, and three runs of calls. Under one gate's bound it was stopped part way
#: on every change that a widely read module guards.
OUTSIDE_CHECK_SECONDS = 9 * GATE_SECONDS


def _failing_without_the_draft(record: GoalRecord, said: str, env: dict[str, str]) -> list[str]:
    """The tests a failed tests gate named that fail on her source without the draft too, all of them, or [] when any
    one passes there. A test that fails either way is not the draft's to answer for. LIVE 17 to 22 November 2026 her
    mend of the subprocess gateway's argument check was held back by six tests that were not its own; whether they
    failed without it too nothing asked, and now her yes asks."""
    import sys
    import tempfile

    failed = sorted({line.split(" - ", 1)[0] for line in re.findall(r"^(?:FAILED|ERROR) (\S+.*)$", said, re.MULTILINE)})
    head, commit = source_head(), str(record.offer.get("commit") or "")
    if not failed or not head or not commit:
        return []
    found = _git("merge-base", commit, head, cwd=record.workspace)
    base = found.stdout.strip() if found.returncode == 0 else ""
    if not base:
        return []
    beside = Path(tempfile.mkdtemp(prefix="her-tests-without-the-draft-")) / "source"
    made = _git("worktree", "add", "-q", "--detach", str(beside), base, cwd=record.workspace, effect="workspace")
    if made.returncode != 0:
        return []
    try:
        outcome, there = _run_a_gate(["nice", "-n", "10", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                      "-p", "no:randomly", *failed], cwd=beside, env=env)
    finally:
        _git("worktree", "remove", "--force", str(beside), cwd=record.workspace, effect="workspace")
    failing_there = {line.split(" - ", 1)[0] for line in re.findall(r"^(?:FAILED|ERROR) (\S+.*)$", there, re.MULTILINE)}
    return failed if outcome is False and set(failed) <= failing_there else []


def _imports_module(source: str | bytes, dotted: str) -> bool:
    """Whether code imports module ``dotted`` however the import is written: ``import a.b.c``, ``from a.b.c import x``,
    and ``from a.b import c`` with ``c`` among other names or inside parentheses."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    parent, _, stem = dotted.rpartition(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == dotted or alias.name.startswith(dotted + ".")
                                                for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and (
                (node.module or "") == dotted or (node.module or "").startswith(dotted + ".")
                or (node.module == parent and any(alias.name == stem for alias in node.names))):
            return True
    return False


def tests_that_touch(
    changed: list[str], workspace: Path, *, test_paths: set[str] | None = None, revision: str = "",
) -> list[str]:
    """The test files that name a changed module, and the changed test files themselves.

    Named by its dotted name or its path, or imported however the import is written. LIVE 26 November 2026 her mend of
    ``_coerce_argv`` made the refusal its contract test asserts dead, and neither her repair nor her tests gate ran that
    test: it imports ``from core.runtime import shutdown_coordinator, subprocess_gateway``, which holds neither text.

    A revision comparison may already know which tests could matter. Only
    parse those tests, reading the same committed version that grep searched.
    """
    tests = {name for name in changed if Path(name).name.startswith("test_") and name.endswith(".py")}
    if test_paths is not None:
        tests.intersection_update(test_paths)
        if not test_paths:
            return []
    rev = (revision,) if revision else ()

    def files(found: subprocess.CompletedProcess) -> set[str]:
        paths = {name.partition(":")[2] if revision else name for name in found.stdout.split("\0") if name}
        paths = {name for name in paths if Path(name).name.startswith("test_") and name.endswith(".py")}
        return paths if test_paths is None else paths & test_paths

    for name in changed:
        if (not name.endswith(".py") or Path(name).name.startswith("test_")
                or (not revision and not (workspace / name).exists())):
            continue
        dotted = name[:-3].removesuffix("/__init__").replace("/", ".")
        stem = dotted.rsplit(".", 1)[-1]
        found = _git("grep", "-l", "-z", "-F", "-e", dotted, "-e", name, *rev, "--", "tests", cwd=workspace, timeout=60.0)
        named = files(found)
        spelled = _git("grep", "-l", "-z", "-w", "-F", "-e", stem, *rev, "--", "tests", cwd=workspace, timeout=60.0)
        for line in files(spelled) - named:
            try:
                if revision:
                    committed = _git("show", f"{revision}:{line}", cwd=workspace, timeout=30.0)
                    if committed.returncode != 0:
                        continue
                    source = committed.stdout
                else:
                    source = (workspace / line).read_bytes()
                if _imports_module(source, dotted):
                    named.add(line)
            except OSError:
                continue
        tests.update(named)
    return sorted(tests)


def _run_a_gate(argv: list[str], *, cwd: Path, env: dict[str, str], seconds: float = 0.0) -> tuple[bool | None, str]:
    """Whether the gate passed, and the end of what it said; None when it was stopped before it finished, which judged
    nothing: its process killed by a signal, out of its time, or her runtime shutting down around it. A caller that
    asks only ``if not passed`` counts it as not passed, as before.

    LIVE 20 November 2026 a restart of her runtime killed two gates of hers mid-run ("make: *** [writing] Terminated:
    15", and an outside check that said nothing), and each was recorded as her draft failing.
    """
    from core.governance_context import local_internal_governed_scope
    from core.runtime.shutdown_coordinator import is_shutdown_requested
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    try:
        with local_internal_governed_scope("her_goal_at_work.gate", domain="tool_execution",
                                           receipt_prefix="her-goal-gate",
                                           constraints={"artifact": "aura.her_goal_gate.v1", "operation": "check"}):
            # The offline suite and the tree's gates load no model.
            done = get_subprocess_gateway().run(argv, cwd=cwd, env=env, timeout=seconds or GATE_SECONDS,
                                                capture_output=True, source="her_goal_at_work.gate",
                                                accelerator_capability="none")
    except subprocess.TimeoutExpired:
        return None, f"stopped after {seconds or GATE_SECONDS:.0f} s"
    out = ((done.stdout or "") + (done.stderr or "")).strip()[-1500:]
    if done.returncode < 0 or is_shutdown_requested():
        return None, out
    return done.returncode == 0, out


def the_gates_her_yes_asks(record: GoalRecord) -> dict[str, dict[str, Any]]:
    """Run the gates on an independent checkout of the exact offered commit."""
    import tempfile

    commit = str(record.offer.get("commit") or "")
    if not commit:
        return {"checkout": {"passed": False, "finished": False, "tail": "the offer has no commit to check"}}
    with tempfile.TemporaryDirectory(prefix="her-gate-checkout-") as temporary:
        workspace = Path(temporary) / "source"
        original = record.workspace
        made = _git("worktree", "add", "-q", "--detach", str(workspace), commit, cwd=original, effect="workspace")
        if made.returncode != 0:
            return {"checkout": {"passed": False, "finished": False, "tail": made.stderr.strip()[-400:]}}
        try:
            return _ask_gates_in_checkout(record, workspace)
        finally:
            removed = _git("worktree", "remove", "--force", str(workspace), cwd=original, effect="workspace")
            if removed.returncode != 0:
                logger.warning("Could not remove the gate checkout: %s", removed.stderr.strip()[-400:])


def _ask_gates_in_checkout(record: GoalRecord, workspace: Path) -> dict[str, dict[str, Any]]:
    """What her own yes asks of a draft before it goes into the source she runs on (F05).

    Her check_draft runs the test files her draft changed or named, so a draft that changed only a module and named no
    test passed on its compile and lint alone. Before she takes one herself it now passes the tests that name each
    module it changed, the smoke suite, lint, layering, the writing gate, the governance lint and the DEPS check, then
    the outside check, alone and again over her real calls of what the draft changes. They run in the order given and
    stop at the first that fails. Bryan's yes is his own judgment and asks none.
    """
    import sys
    import tempfile

    from core.self_modification.a_checks_environment import a_checks_environment

    with tempfile.TemporaryDirectory(prefix="her-gate-evidence-") as scratch:
        shown = Path(scratch)
        # A developer's environment, not her runtime's: under her production governance 20 tests fail that pass at a shell.
        env = a_checks_environment(log_dir=str(shown / "logs"), PYTHON=sys.executable)
        tests = tests_that_touch(list(record.offer.get("files") or []), workspace)
        gates: list[tuple[str, list[str]]] = []
        if tests:
            # In one order, the files', so a red found here and asked again without the draft is asked in the same order.
            gates.append(("tests", ["nice", "-n", "10", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                    "-p", "no:randomly", *tests]))
        # A draft her yes takes lands on origin's main (approve), so it asks what a push there is asked: the gates below
        # and the governance and DEPS checks.
        gates += [(name, ["nice", "-n", "10", "make", name])
                  for name in ("smoke", "lint", "layering", "writing", "governance-lint", "deps-check")]
        # Last, from clean checkouts, by code that shares nothing with her search: does the change keep what worked?
        # Replayed on 18 November 2026 it refused her overfit 052670e4a, which every gate above had passed. After the fifth
        # red team it holds three of her other landed changes and puts two on probation.
        outside = source_root() / "outside_bar" / "verify_change.py"
        # Each judging gate writes its verdict as data, which is what her yes decides by; its words are for people. The
        # outside check's verdict also carries what it counted as lost, for her next try to keep (what_her_change_must_keep).
        if record.offer.get("commit") and outside.exists():
            gates.append(("outside-check", ["nice", "-n", "10", sys.executable, str(outside), "--repo", str(workspace),
                                            "--commit", str(record.offer["commit"]),
                                            "--result", str(shown / "outside-check.json")]))
            # And the same check over her real calls of what the draft changes, by the code she runs, not her draft's.
            gates.append(("her-real-calls", ["nice", "-n", "10", sys.executable, "-m", "core.self_modification.her_real_calls",
                                             "judge", "--repo", str(workspace), "--commit", str(record.offer["commit"]),
                                             "--result", str(shown / "her-real-calls.json")]))
        results: dict[str, dict[str, Any]] = {}
        for name, argv in gates:
            started = time.time()
            outcome, tail = _run_a_gate(argv, cwd=source_root() if name == "her-real-calls" else workspace, env=env,
                                        seconds=OUTSIDE_CHECK_SECONDS if name in JUDGING_GATES else GATE_SECONDS)
            before = _failing_without_the_draft(record, tail, env) if name == "tests" and outcome is False else []
            if before:
                outcome, tail = True, (f"{tail}\n\nEach test that failed fails on her source without the draft too, so none "
                                       f"is the draft's: {', '.join(before[:10])}")
            said = _the_verdict_written(shown / f"{name}.json") if name in JUDGING_GATES else {}
            if name in JUDGING_GATES and outcome is True and not said:
                outcome, tail = None, "the judging process returned without a verdict for this revision"
            if said:
                expected = str(record.offer.get("commit") or "")
                if said.get("commit") != expected:
                    outcome, tail = None, "the judging receipt names a different revision"
                elif said.get("verdict") not in ("HELD", "PROBATION", "REFUSED", "NOT_APPLICABLE"):
                    outcome, tail = None, "the judging receipt did not establish an outcome"
                elif outcome is not None and outcome != (said["verdict"] != "REFUSED"):
                    outcome, tail = None, "the process and judging receipt disagree"
            passed = outcome is True
            results[name] = {"passed": passed, "finished": outcome is not None, "seconds": round(time.time() - started, 1),
                             "tail": tail, **({"files": len(tests)} if name == "tests" else {})}
            if name in JUDGING_GATES:
                results[name]["verdict"] = str(said.get("verdict") or "") if outcome is not None else ""
                if name == "outside-check" and outcome is False and results[name]["verdict"] == "REFUSED":
                    results[name]["must_keep"] = _what_the_outside_check_says_to_keep(said)
                elif name == "outside-check" and results[name]["verdict"] == "PROBATION":
                    results[name]["what_it_changed"] = _what_the_outside_check_doubted(said)
                    # What it doubted, in its words: probation reads whether the check measured it slower.
                    results[name]["doubts"] = [str(one)[:300] for one in (said.get("doubts") or [])][:20]
            if not passed:
                break
        return results


#: The gates that judge the change itself, each writing its verdict as data (HELD, PROBATION, REFUSED, NOT_APPLICABLE).
JUDGING_GATES = ("outside-check", "her-real-calls")


def _the_verdict_written(path: Path) -> dict[str, Any]:
    """Read a gate's structured verdict, leaving absent evidence empty."""
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return said if isinstance(said, dict) else {}


def doubted_by(gates: dict[str, dict[str, Any]]) -> list[str]:
    """Find probation verdicts and uncertainty in older retained gate records."""
    return [name for name in JUDGING_GATES if name in gates and gates[name].get("passed")
            and gates[name].get("verdict") not in ("HELD", "NOT_APPLICABLE")]


def _what_the_outside_check_says_to_keep(said: dict[str, Any]) -> list[dict[str, Any]]:
    """The inputs the outside check counted as lost that can be written as a test; [] when it wrote none."""
    from core.self_modification.what_her_change_must_keep import keepable

    shown = said.get("counterexamples") or []
    return [one for one in shown if isinstance(one, dict) and keepable(one)] if isinstance(shown, list) else []


def _what_the_outside_check_doubted(said: dict[str, Any]) -> list[dict[str, Any]]:
    """The inputs the outside check saw the change answer differently and counted as a doubt, that a guard can be
    written of if the change survives probation; [] when it wrote none."""
    from core.self_modification.what_her_change_must_keep import guardable

    shown = said.get("counterexamples") or []
    return [one for one in shown if isinstance(one, dict) and guardable(one)] if isinstance(shown, list) else []


#: How long a fetch or a push to origin may take, in seconds: the bound her other git calls are given.
_ORIGIN_SECONDS = 120.0


def _replayed_on_origin(record: GoalRecord, commit: str, *, autonomous: bool) -> dict[str, Any]:
    """Replay and check the landing candidate without rewriting the offered draft's editable workspace."""
    import tempfile

    original = record.workspace
    if not record.base or _git("merge-base", "--is-ancestor", record.base, commit, cwd=original).returncode != 0:
        return {"why": "the offered draft does not have a verified source base"}
    with tempfile.TemporaryDirectory(prefix="her-origin-checkout-") as temporary:
        workspace = Path(temporary) / "source"
        made = _git("worktree", "add", "-q", "--detach", str(workspace), commit, cwd=original, effect="workspace")
        if made.returncode != 0:
            return {"why": f"her draft could not be checked out for replay: {made.stderr.strip()[:240]}"}
        try:
            upstream = _git("rev-parse", "origin/main", cwd=workspace).stdout.strip()
            if not upstream:
                return {"why": "origin's main could not be read for replay"}
            replayed = _git("-c", "user.name=Aura", "-c", "user.email=aura@localhost", "rebase", "--onto", upstream, record.base,
                            cwd=workspace, effect="workspace")
            if replayed.returncode != 0:
                return {"why": f"her draft does not apply on origin's main: {replayed.stderr.strip()[:240]}"}
            landed = _git("rev-parse", "HEAD", cwd=workspace).stdout.strip()
            if not landed or landed == upstream:
                return {"why": "replay produced no draft to land on origin's main"}
            if autonomous:
                files = _changed_paths(workspace, upstream, landed)
                if not files:
                    return {"why": "the files changed by the replayed draft could not be established"}
                if any(governs_her(name) for name in files):
                    return {"why": "the replayed draft changes her own governance, so it waits for Bryan"}
                candidate = replace(record, base=upstream, offer={**record.offer, "commit": landed, "files": files})
                gates = _ask_gates_in_checkout(candidate, workspace)
                failed = next((name for name, gate in gates.items() if gate.get("passed") is not True), "")
                if failed or not gates:
                    return {"why": f"her draft, replayed on origin's main, did not pass {failed or 'its gates'}",
                            "replay_check": {"commit": landed, "base": upstream, "gates": gates}}
                outside = gates.get("outside-check", {})
                return {"landed": landed, "base": upstream, "gates": gates, "gates_commit": landed,
                        "doubted_on_replay": bool(doubted_by(gates)),
                        "what_it_changed": outside.get("what_it_changed", [])}
            return {**_check_manually_approved_replay(record, workspace, landed), "base": upstream}
        finally:
            removed = _git("worktree", "remove", "--force", str(workspace), cwd=original, effect="workspace")
            if removed.returncode != 0:
                logger.warning("Could not remove the origin replay checkout: %s", removed.stderr.strip()[-400:])


def _check_manually_approved_replay(record: GoalRecord, workspace: Path, commit: str) -> dict[str, Any]:
    """Keep the focused checks for a replay of an explicitly approved draft."""
    tests = tests_that_touch(list(record.offer.get("files") or []), workspace)
    if tests:
        import sys

        from core.self_modification.a_checks_environment import a_checks_environment

        env = a_checks_environment(log_prefix="her-gate-logs-")
        passed, tail = _run_a_gate(["nice", "-n", "10", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                    *tests], cwd=workspace, env=env)
        if not passed:
            return {"why": f"her draft, replayed on origin's main, fails its tests: {tail[-400:]}"}
    verdict, doubted_on = _judged_again(workspace, commit)
    if verdict == "REFUSED":
        return {"why": "her draft, replayed on origin's main, is refused by the outside check there"}
    return {"landed": commit, "doubted_on_replay": verdict not in ("HELD", "NOT_APPLICABLE"),
            "what_it_changed": doubted_on}


def _judged_again(workspace: Path, commit: str) -> tuple[str, list[dict[str, Any]]]:
    """The outside check's verdict on ``commit`` in the replay checkout: HELD, PROBATION, REFUSED, or
    NOT_APPLICABLE where her source has no outside check, with the inputs it doubted. A verdict not written is "" and
    counts as a doubt."""
    import sys
    import tempfile

    outside = source_root() / "outside_bar" / "verify_change.py"
    if not outside.exists():
        return "NOT_APPLICABLE", []
    from core.self_modification.a_checks_environment import a_checks_environment

    with tempfile.TemporaryDirectory(prefix="her-gate-evidence-") as scratch:
        shown = Path(scratch) / "outside-check-again.json"
        env = a_checks_environment(log_dir=str(Path(scratch) / "logs"))
        passed, _tail = _run_a_gate(["nice", "-n", "10", sys.executable, str(outside), "--repo", str(workspace),
                                     "--commit", commit, "--result", str(shown)], cwd=workspace, env=env)
        said = _the_verdict_written(shown)
    verdict = str(said.get("verdict") or "")
    if said and said.get("commit") != commit:
        return "REFUSED", []
    if verdict == "REFUSED":
        return verdict, []
    if passed is True and verdict in ("HELD", "PROBATION", "NOT_APPLICABLE"):
        return verdict, _what_the_outside_check_doubted(said) if verdict == "PROBATION" else []
    # No verdict written: a check that failed is not taken to have held, and one that passed without saying is a doubt.
    return ("" if passed else "REFUSED"), []


def _onto_origin(record: GoalRecord, commit: str, *, autonomous: bool) -> dict[str, Any]:
    """Her draft on origin's main before it goes into the source she runs on, so the two cannot part.

    Her own yes took a draft into her source on disk only. A deploy fast-forwards her source to origin's main, so it
    would then have found the two parted. Where origin's main has moved past her draft's base, the draft is replayed
    onto it and checked in an independent checkout, and the replayed commit is what lands. Returns
    ``{"landed": commit}``, ``{"why": ...}`` when it could not land, or ``{}`` when her source has no origin.
    """
    root = source_root()
    if _git("remote", "get-url", "origin", cwd=root).returncode != 0:
        return {}
    offered = commit
    saved = record.offer.get("origin_attempt") or {}
    previous = saved.get("landing") if saved.get("offered") == offered else None
    if previous:
        commit = previous["landed"]
    refused = ""
    for attempt in range(3):  # two pushes at most, then verify the last outcome
        fetched = _git("fetch", "-q", "origin", "main", cwd=root, effect="fetch", timeout=_ORIGIN_SECONDS)
        if fetched.returncode != 0:
            return {"why": f"origin could not be read: {fetched.stderr.strip()[:240]}"}
        if _git("merge-base", "--is-ancestor", commit, "origin/main", cwd=root).returncode == 0:
            return previous or {"landed": commit}
        if attempt == 2:
            break
        landing = previous or {"landed": commit, "base": record.base}
        if autonomous and commit != offered and landing.get("gates_commit") != commit:
            # A pre-existing push receipt can be reconciled above. To send it again needs proof for this revision.
            commit, landing = offered, {"landed": offered, "base": record.base}
        upstream = _git("rev-parse", "origin/main", cwd=root).stdout.strip()
        if not upstream:
            return {"why": "origin's main could not be read for landing"}
        if landing.get("base") != upstream:
            landing = _replayed_on_origin(record, offered, autonomous=autonomous)
            if "why" in landing:
                return landing
            commit = landing["landed"]
        if landing.get("doubted_on_replay") and change_on_probation() is not None:
            return {"why": "her draft, replayed on origin's main, is in doubt there, and another change of hers is "
                           "already on probation"}
        current = load(record.slug, require_readable=True)
        if current is None or current.status != OFFERED or current.offer.get("commit") != offered:
            return {"why": "the offer changed while the replay was being checked"}
        record.offer["origin_attempt"] = {"offered": offered, "landing": landing}
        _write_now(record)
        previous = landing
        try:
            pushed = _git("push", "-q", "origin", f"{commit}:refs/heads/main", cwd=root, effect="push",
                          timeout=_ORIGIN_SECONDS)
        except (OSError, subprocess.SubprocessError) as exc:
            refused = str(exc)
            continue
        if pushed.returncode == 0:
            return landing
        refused = pushed.stderr.strip()
    return {"why": f"origin did not take her draft: {refused[:240]}"}


def _onto_disk(commit: str) -> bool:
    """Her landed commit into the source she runs on, when that adds nothing but hers.

    When origin's main moved past her source, fast-forwarding would also bring every commit between onto the disk of
    a running process, which imports some modules lazily. Then the disk takes it at the next deploy, and the running
    process has it from her loop (core/self_modification/into_the_running_process.py).
    """
    root = source_root()
    if _git("merge-base", "--is-ancestor", "HEAD", commit, cwd=root).returncode != 0:
        return False
    authors = _git("log", "--format=%an", f"HEAD..{commit}", cwd=root)
    if authors.returncode != 0 or any(author != "Aura" for author in authors.stdout.split()):
        return False
    return _git("merge", "--ff-only", commit, cwd=root, effect="merge").returncode == 0


def approve(
    slug: str, *, by: str = "Bryan", gates: dict[str, Any] | None = None,
    checked_commit: str | None = None, checked_base: str | None = None,
    on_probation: bool = False, outside_bar: str = "",
) -> dict[str, Any]:
    """A yes, Bryan's or her own: her offered draft lands on origin's main and in the source she runs on.

    Her source must not have moved past the draft. When her source has an origin, the draft lands there first, so her
    source and origin cannot part (``_onto_origin``); then it goes onto her disk when that adds nothing but hers.
    """
    record = load(slug)
    if record is None or record.status != OFFERED:
        return {"ok": False, "why": f"no draft of hers waits under {slug}"}
    root = source_root()
    commit = str(record.offer.get("commit") or "")
    if by == "herself":
        if not checked_commit or checked_commit != commit or not gates or any(
            gate.get("passed") is not True for gate in gates.values()
        ):
            return {"ok": False, "why": "the offered commit no longer matches its passing gates"}
        if not checked_base or source_head() != checked_base:
            return {"ok": False, "why": "the source has changed since her gates checked the draft"}
        files = _changed_paths(root, checked_base, commit)
        if not files or any(governs_her(name) for name in files):
            return {"ok": False, "why": "the draft's changes could not be established within her authority"}
        record.offer.update(files=files, gates_commit=checked_commit, on_probation=on_probation,
                            outside_bar_at_landing=outside_bar)
    moved = _git("merge-base", "--is-ancestor", "HEAD", commit, cwd=root)
    if moved.returncode != 0:
        return {"ok": False, "why": "the source she runs on moved since her draft; she has to bring her draft up to it"}
    landed = _onto_origin(record, commit, autonomous=by == "herself")
    if "why" in landed:
        current = load(slug, require_readable=True)
        if current is None or current.status != OFFERED or current.offer.get("commit") != commit:
            return {"ok": False, "why": "the offer changed while the replay was being checked"}
        if "replay_check" in landed:
            record.offer["origin_replay_check"] = landed["replay_check"]
        record.said.append({"words": f"My yes could not land my draft: {landed['why']}", "at": time.time()})
        _write_now(record)
        logger.warning("her draft for '%s' did not land: %s", record.goal[:60], landed["why"][:200])
        return {"ok": False, "why": landed["why"]}
    if landed:
        commit, on_disk = landed["landed"], _onto_disk(landed["landed"])
        if landed.get("gates_commit"):
            gates = landed["gates"]
            record.offer["gates_commit"] = landed["gates_commit"]
            record.offer["on_probation"] = landed["doubted_on_replay"]
        elif landed.get("doubted_on_replay"):
            record.offer["on_probation"] = True
    else:
        merged = _git("merge", "--ff-only", commit, cwd=root, effect="merge")
        if merged.returncode != 0:
            return {"ok": False, "why": merged.stderr.strip()[:300]}
        on_disk = True
    record.status = MERGED
    record.offer["merged_at"] = time.time()
    record.offer["taken_by"] = by
    record.offer["commit"] = commit
    record.offer["on_origin"] = bool(landed)
    record.offer.pop("origin_attempt", None)
    record.offer["on_disk"] = on_disk
    if gates is not None:
        record.offer["gates"] = gates  # the receipt of her own yes: what each gate said
    # What the outside check saw it answer differently, from the commit that landed: a guard is written of it if it
    # survives probation.
    changed = (landed.get("what_it_changed") if "gates_commit" in landed or landed.get("doubted_on_replay")
               else ((gates or {}).get("outside-check") or {}).get("what_it_changed"))
    if changed:
        record.offer["what_it_changed"] = changed
    _write_now(record)
    logger.info("%s took her draft for '%s' (%s)%s%s", by, record.goal[:60], commit[:9],
                ", on origin" if landed else "", "" if on_disk else "; her disk takes it at the next deploy")
    return {"ok": True, "commit": commit, "on_origin": bool(landed), "on_disk": on_disk}


def take_it_back(slug: str, why: str) -> dict[str, Any]:
    """A draft of hers that was taken and did not hold, reverted the way it went in: on origin, then on her disk.

    The goal is then stalled on the source as it is, so her loop tries it again once that source has moved.
    """
    record = load(slug)
    if record is None or record.status != MERGED:
        return {"ok": False, "why": f"no taken draft of hers under {slug}"}
    root, workspace, commit = source_root(), ensure_workspace(record), str(record.offer.get("commit") or "")
    has_origin = _git("remote", "get-url", "origin", cwd=root).returncode == 0
    if has_origin and _git("fetch", "-q", "origin", "main", cwd=root, effect="fetch",
                           timeout=_ORIGIN_SECONDS).returncode != 0:
        return {"ok": False, "why": "origin could not be read"}
    base = "origin/main" if has_origin else _git("rev-parse", "HEAD", cwd=root).stdout.strip()
    steps = (("checkout", "-B", branch_of(slug), base),
             ("-c", "user.name=Aura", "-c", "user.email=aura@localhost", "revert", "--no-edit", commit))
    for step in steps:
        done = _git(*step, cwd=workspace, effect="workspace")
        if done.returncode != 0:
            return {"ok": False, "why": f"her revert could not be made: {done.stderr.strip()[:240]}"}
    revert = _git("rev-parse", "HEAD", cwd=workspace).stdout.strip()
    if has_origin:
        pushed = _git("push", "-q", "origin", f"{revert}:refs/heads/main", cwd=root, effect="push",
                      timeout=_ORIGIN_SECONDS)
        if pushed.returncode != 0:
            return {"ok": False, "why": f"origin did not take her revert: {pushed.stderr.strip()[:240]}"}
        on_disk = _onto_disk(revert)
    else:
        on_disk = _git("merge", "--ff-only", revert, cwd=root, effect="merge").returncode == 0
    record.status, record.stalled_on = STALLED, source_head()
    record.offer = {**record.offer, "reverted": revert, "reverted_at": time.time(), "reverted_on_disk": on_disk}
    record.said.append({"words": f"My mend did not hold, and I took it back out: {why}", "at": time.time()})
    _write_now(record)
    logger.warning("her mend for '%s' did not hold and was taken back out (%s): %s", record.goal[:60],
                   revert[:9], why[:160])
    return {"ok": True, "revert": revert, "on_disk": on_disk}


def note_on_offer(slug: str, **facts: Any) -> bool:
    """Facts about what became of a draft of hers, kept on its offer: what of it was loaded into her running process,
    when it was undone there and why. Her record of what she changed is read from these
    (core/agency/what_she_changed.py); whether they were written."""
    record = load(slug)
    if record is None or not record.offer:
        return False
    record.offer = {**record.offer, **facts}
    _write_now(record)
    return True


def mends_undone_on_record() -> list[str]:
    """Her taken drafts undone in her running process and still in her source, from her records: an undo heard
    before her last start is taken back after it."""
    return [record.slug for record in all_records()
            if record.status == MERGED and (record.offer or {}).get("undone") and not record.offer.get("reverted")]


def decline(slug: str, words: str) -> dict[str, Any]:
    """Bryan's no, in his words: the goal goes back to her with them."""
    record = load(slug)
    if record is None or record.status != OFFERED:
        return {"ok": False, "why": f"no draft of hers waits under {slug}"}
    record.notes_from_bryan.append({"words": str(words or "").strip(), "at": time.time(), "draft": record.offer})
    record.status = WORKING
    record.offer = {}
    record.quiet_passes = 0
    _write_now(record)
    return {"ok": True}


def _write_now(record: GoalRecord) -> None:
    """For Bryan's answers, given outside her event loop (tools/her_goals.py)."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    target = records_dir() / f"{_checked_slug(record.slug)}.json"
    with local_internal_governed_scope(
        "her_goal_at_work.answer",
        domain="state_mutation",
        receipt_prefix="her-goal-answer",
        constraints={"artifact": "aura.her_goal_record.v1", "operation": "replace"},
    ):
        get_file_write_gateway().write_text(target,
                                            json.dumps(record.to_dict(), indent=1, default=str),
                                            source="her_goal_at_work")


__all__ = ["CALLS_A_PASS", "GoalRecord", "MERGED", "OFFERED", "ORIGIN", "STALLED", "WORKING", "all_records",
           "approve", "decline", "ensure_workspace", "load", "save", "slug_of", "work_a_while"]
