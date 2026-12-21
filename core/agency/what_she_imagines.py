"""Ideas of hers, put together from what she holds by ways that differ in kind (F26).

Each part of her that holds something is read into one form, an Element: the part it came from, the key her code finds
it by, what kind of thing it is in her code's own kind names, and what it is linked to. No one's words are read. A link
is a relation her code names and the key of what it relates to. Four ways put an idea together from a spark and what
she holds:

- remembered: an element that shares links with the spark, drawn the more often the rarer what they share;
- like it: an element that shares no link with the spark but has the same shape of links, the same relations to things
  whose own links are alike (one round of Weisfeiler and Lehman's refinement);
- put together: the same thing as another part of her holds it;
- otherwise: one link of the spark exchanged for another that goes with the rest of it, and what goes with the new one.

An idea says what the spark could carry that it does not. How far that holds is read off the rest of what she holds:
of the elements that share links with the spark, outside those the idea was made of, how many carry what the idea says.
Beside it stands what chance would give: how many of all her elements carry it. Her model has no part in any of this.

An idea reached again, by any way, grows stronger, and every idea fades as she imagines on. Each way is tried with a
chance drawn from how many of its ideas held beyond chance before, so the ways whose ideas hold are tried more.

What is read is gated as her memory is (core/runtime/what_is_not_to_be_read.py). A part that cannot say what it holds
is left out and named, never read as holding nothing.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from core.agency import trying_on_her_board as on_her_board
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.the_laboratory import seeded

Link = tuple[str, str]
Name = tuple[str, str]

SCHEMA = "what_she_imagined"
_JOURNAL_WRITER = checked_lock("agency.what_she_imagines.journal")


@dataclass(frozen=True)
class Element:
    """One thing she holds, in the one form every part of her is read into."""

    part: str
    key: str
    #: What kind of thing it is, as her code names its kinds.
    about: str
    links: frozenset[Link]
    #: The store it was read from, the record in it, and when that was kept.
    came_from: tuple[str, str, float]

    @property
    def name(self) -> Name:
        return (self.part, self.key)


@dataclass(frozen=True)
class Idea:
    """What a way put together: what the spark could carry that it does not, and what that was read from."""

    way: str
    spark: Name
    made_of: tuple[Name, ...]
    proposes: frozenset[Link]
    #: What the spark would no longer carry, where the idea is of it being otherwise.
    drops: frozenset[Link] = frozenset()

    @property
    def id(self) -> str:
        said = [list(self.spark), sorted(map(list, self.proposes)), sorted(map(list, self.drops))]
        return hashlib.sha256(json.dumps(said).encode()).hexdigest()[:16]


class Held:
    """Everything she holds, indexed by what it is linked to."""

    def __init__(self, elements: Iterable[Element]) -> None:
        self.elements: dict[Name, Element] = {e.name: e for e in elements if e.links}
        self.carrying: dict[Link, set[Name]] = defaultdict(set)
        self.by_key: dict[str, set[Name]] = defaultdict(set)
        for name, element in self.elements.items():
            self.by_key[element.key].add(name)
            for link in element.links:
                self.carrying[link].add(name)
        self._labels: dict[str, tuple[str, ...]] = {}
        self._refinements: dict[str, int] = {}
        self._classes: dict[tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]], int] = {}
        self._shapes: dict[Name, Counter[tuple[str, int]]] = {}

    def rarity(self, link: Link) -> float:
        """How much carrying a link says of what carries it: the log of how many elements there are over how many
        carry it. A link every element carries says nothing."""
        return math.log((len(self.elements) + 1) / (len(self.carrying.get(link, ())) + 1))

    def _label(self, key: str) -> tuple[str, ...]:
        """What a linked-to thing is: the kinds of the elements that are it, or the thing itself where it is none."""
        if key not in self._labels:
            kinds = sorted({self.elements[name].about for name in self.by_key.get(key, ())})
            self._labels[key] = ("kinds", *kinds) if kinds else ("literal", key)
        return self._labels[key]

    def _refined(self, key: str) -> int:
        if key not in self._refinements:
            around = tuple(sorted((relation, self._label(target)) for name in self.by_key.get(key, ())
                                  for relation, target in self.elements[name].links))
            signature = (self._label(key), around)
            self._refinements[key] = self._classes.setdefault(signature, len(self._classes))
        return self._refinements[key]

    def shape(self, name: Name) -> Counter[tuple[str, int]]:
        """Each of an element's relations, with the kind of what it relates to and the relations that has in turn."""
        if name not in self._shapes:
            self._shapes[name] = Counter((relation, self._refined(target)) for relation, target in self.elements[name].links)
        return self._shapes[name]

    def sharing(self, links: Iterable[Link], *, besides: Iterable[Name] = ()) -> Counter:
        """Each element that carries any of ``links``, weighed by how rare what it shares is."""
        out: Counter = Counter()
        left_out = set(besides)
        for link in links:
            weight = self.rarity(link)
            for name in self.carrying.get(link, ()):
                if name not in left_out:
                    out[name] += weight
        return out


def _drawn(weights: Mapping[Any, float], rng: random.Random) -> Any:
    """One of ``weights``' keys, drawn as often as its weight; None where no weight is above nothing."""
    keyed = sorted(((k, w) for k, w in weights.items() if w > 0), key=lambda kw: repr(kw[0]))
    total = sum(w for _, w in keyed)
    if total <= 0:
        return None
    at = rng.random() * total
    for key, weight in keyed:
        at -= weight
        if at < 0:
            return key
    return keyed[-1][0]


def _as_often_by_chance(n: int, out_of: int, rate: float) -> float:
    """How likely ``n`` or more of ``out_of`` would carry something that ``rate`` of all carry, by chance alone."""
    if rate <= 0.0:
        return 0.0 if n > 0 else 1.0
    if rate >= 1.0:
        return 1.0
    log_p, log_q = math.log(rate), math.log1p(-rate)
    terms = [math.lgamma(out_of + 1) - math.lgamma(k + 1) - math.lgamma(out_of - k + 1) + k * log_p
             + (out_of - k) * log_q for k in range(n, out_of + 1)]
    top = max(terms, default=-math.inf)
    return 0.0 if top == -math.inf else min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    size = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return dot / size if size else 0.0


# ── the ways ──────────────────────────────────────────────────────────


def remembered(spark: Element, held: Held, rng: random.Random) -> Idea | None:
    """What she holds with the spark: an element sharing its links, drawn the more often the rarer they are."""
    partner = _drawn(held.sharing(spark.links, besides=[spark.name]), rng)
    if partner is None:
        return None
    proposes = held.elements[partner].links - spark.links
    return Idea("remembered", spark.name, (spark.name, partner), frozenset(proposes)) if proposes else None


def like_it(spark: Element, held: Held, rng: random.Random) -> Idea | None:
    """An element elsewhere with the spark's shape: no link in common, the same relations to like things."""
    near = set(held.sharing(spark.links)) | {spark.name}
    mine = held.shape(spark.name)
    likeness = {name: _cosine(mine, held.shape(name)) for name in held.elements if name not in near}
    partner = _drawn(likeness, rng)
    if partner is None:
        return None
    proposes = held.elements[partner].links - spark.links
    return Idea("like it", spark.name, (spark.name, partner), frozenset(proposes)) if proposes else None


def put_together(spark: Element, held: Held, rng: random.Random) -> Idea | None:
    """The spark joined to the same thing as another part of her holds it."""
    others = {name: float(len(held.elements[name].links)) for name in held.by_key.get(spark.key, ())
              if name != spark.name}
    partner = _drawn(others, rng)
    if partner is None:
        return None
    proposes = held.elements[partner].links - spark.links
    return Idea("put together", spark.name, (spark.name, partner), frozenset(proposes)) if proposes else None


def otherwise(spark: Element, held: Held, rng: random.Random) -> Idea | None:
    """One link of the spark exchanged for another of the same relation that goes with the rest of it, and what goes
    with the new link more often than with all she holds."""
    gone = rng.choice(sorted(spark.links))
    rest = spark.links - {gone}
    alike = held.sharing(rest, besides=[spark.name])
    if not any(weight > 0 for weight in alike.values()):
        # The rest of it says nothing of what it is like (there is none, or everything carries it): all are alike.
        alike = Counter({name: 1.0 for name, e in held.elements.items()
                         if name != spark.name and any(r == gone[0] for r, _ in e.links)})
    instead: Counter = Counter()
    for name, weight in alike.items():
        for link in held.elements[name].links:
            if link[0] == gone[0] and link not in spark.links:
                instead[link] += weight
    chosen = _drawn(instead, rng)
    if chosen is None:
        return None
    with_it = held.carrying[chosen]
    everyone = len(held.elements)
    beside = Counter(link for name in with_it for link in held.elements[name].links
                     if link not in rest and link != gone and link != chosen)
    # What goes with it is what its carriers carry more often than chance would bring about even once among all the
    # links looked at: a tail of the binomial below one over how many were looked at.
    follows = {link for link, n in beside.items()
               if _as_often_by_chance(n, len(with_it), len(held.carrying[link]) / everyone) * len(beside) < 1.0}
    return Idea("otherwise", spark.name, (spark.name, *sorted(with_it)), frozenset({chosen} | follows),
                drops=frozenset({gone}))


WAYS: dict[str, Callable[[Element, Held, random.Random], Idea | None]] = {
    "remembered": remembered, "like it": like_it, "put together": put_together, "otherwise": otherwise,
}


# ── what holds ─────────────────────────────────────────────────────────


def holds(idea: Idea, held: Held) -> float:
    """How far what the idea says is borne out by the rest of what she holds: of the elements that share the spark's
    links, outside those the idea was made of, the part that carries each link it proposes, weighed by what they share."""
    spark = held.elements.get(idea.spark)
    if spark is None or not idea.proposes:
        return 0.0
    judges = held.sharing(spark.links - idea.drops, besides=idea.made_of)
    total = sum(judges.values())
    if total <= 0:
        return 0.0
    return sum(sum(w for name, w in judges.items() if link in held.elements[name].links) / total
               for link in idea.proposes) / len(idea.proposes)


def chance(idea: Idea, held: Held) -> float:
    """What holds would come to for links drawn with no reason: how many of all her elements carry each."""
    everyone = len(held.elements)
    if not idea.proposes or not everyone:
        return 0.0
    return sum(len(held.carrying.get(link, ())) / everyone for link in idea.proposes) / len(idea.proposes)


# ── the parts of her that are read ─────────────────────────────────────


def _times() -> tuple[tuple[float, float], ...]:
    from core.runtime.what_is_not_to_be_read import times_not_to_be_read

    return times_not_to_be_read()


def _readable(times: tuple[tuple[float, float], ...], *stamps: object) -> bool:
    """The rule her memory reads by: every time a record keeps must be readable, and it must keep one."""
    from core.conversation.transcript_scope import recorded_time
    from core.runtime.what_is_not_to_be_read import may_be_read_during

    if not times:
        return True
    dates = [at for at in (recorded_time(s) for s in stamps) if at is not None]
    return bool(dates) and all(may_be_read_during(at, times) for at in dates)


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _knowledge_db() -> Path:
    from core.config import config

    return Path(config.paths.knowledge_graph_db)


def _episodes_db() -> Path:
    from core.config import config

    return Path(config.paths.home_dir) / "episodic.db"


def _a_node_may_be_read(times: tuple[tuple[float, float], ...], created: object, metadata: object) -> bool:
    """Whether a node of her knowledge graph may be read: every time it keeps, when it was kept and when what it came
    from was made, must be readable."""
    try:
        provenance = (json.loads(str(metadata or "{}")) or {}).get("provenance") or {}
    except (TypeError, ValueError, AttributeError):
        return False
    made = provenance.get("when_created") if isinstance(provenance, dict) else None
    return _readable(times, created, *([made] if made is not None else []))


def knowledge(times: tuple[tuple[float, float], ...]) -> list[Element]:
    """Her knowledge graph: each node with the relations it has, both ways."""
    path = _knowledge_db()
    if not path.exists():
        return []
    nodes: dict[str, tuple[str, float]] = {}
    links: dict[str, set[Link]] = defaultdict(set)
    with closing(_read_only(path)) as conn:
        for node, kind, created, metadata in conn.execute("SELECT id, type, created_at, metadata FROM knowledge"):
            if _a_node_may_be_read(times, created, metadata):
                nodes[str(node)] = (str(kind or ""), float(created or 0.0))
        for a, rel, b, created in conn.execute("SELECT from_id, relation_type, to_id, created_at FROM relationships"):
            a, b = str(a), str(b)
            if a in nodes and b in nodes and _readable(times, created):
                links[a].add((str(rel), b))
                links[b].add((f"~{rel}", a))
    return [Element("knowledge", key, nodes[key][0], frozenset(held), ("knowledge_graph", key, nodes[key][1]))
            for key, held in links.items()]


_WORLDS_READ: dict[Path, tuple[float, tuple[Element, ...]]] = {}


def worlds(times: tuple[tuple[float, float], ...]) -> list[Element]:
    """Each world she has learned: what each of her acts there brought about, and what opened with which act."""
    # Where her worlds are kept is what_she_learned's to say, and tests move it there.
    from core.runtime.what_she_learned import _kept_in

    out = []
    for path in sorted(_kept_in().glob("*.json")):
        try:
            at = path.stat().st_mtime
        except OSError:
            continue
        if not _readable(times, at):
            continue
        kept = _WORLDS_READ.get(path)
        if kept is None or kept[0] != at:
            kept = (at, _a_world(path, at))
            _WORLDS_READ[path] = kept
        out.extend(kept[1])
    return out


def _a_world(path: Path, at: float) -> tuple[Element, ...]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if isinstance(record, dict) and "rules" in record:
        return _a_board(path.stem, at)
    if not isinstance(record, dict) or "world" not in record or "acts" not in record:
        return ()
    links: set[Link] = set()
    for act, answers in (record.get("moves") or {}).items():
        # "tried" is every act's record together, beside each act's own.
        if act != "tried" and isinstance(answers, dict):
            links |= {(f"answers {act}", effect) for effect, n in answers.items() if isinstance(n, (int, float)) and n > 0}
    opens = record.get("opens") or {}
    if isinstance(opens, dict) and isinstance(opens.get("with_it"), dict):
        links |= {("opens with", act) for act in opens["with_it"]}
    return (Element("world", path.stem, "world", frozenset(links), ("worlds", path.stem, at)),) if links else ()


def _a_board(world: str, at: float) -> tuple[Element, ...]:
    """Each kind of piece she has learned on a board of hers, read off the rules her board learner keeps of it, with
    the parts kept beside put back (core/runtime/what_she_learned.py): each step she saw it offered or take, whether
    it went on past the first square, what it became, and what else it was seen to do. A kind is named by its number
    on that board, as her learner names it."""
    from core.runtime.what_she_learned import recall

    rules = recall(world).get("rules")
    if not isinstance(rules, dict) or not isinstance(rules.get("seen"), dict):
        return ()
    links: dict[str, set[Link]] = defaultdict(set)
    for kind, steps in rules["seen"].items():
        for step, seen in (steps.items() if isinstance(steps, dict) else ()):
            if not isinstance(seen, dict):
                continue
            far = [n for n in (*seen.get("offered", ()), *seen.get("withheld", ())) if isinstance(n, (int, float))]
            if far or (seen.get("took") or 0) > 0:
                links[str(kind)].add(("steps", str(step)))
            if any(n > 1 for n in far):
                links[str(kind)].add(("goes on", str(step)))
    for kind, into in (rules.get("becomes") or {}).items():
        links[str(kind)] |= {("becomes", f"{world}/{other}") for other in into}
    for what in ("crosses", "passes", "takes_passing", "takes_again"):
        held = rules.get(what) or ()
        for kind in (held if isinstance(held, (list, dict)) else ()):
            links[str(kind)].add(("does", what))
    return tuple(Element("board", f"{world}/{kind}", "kind", frozenset(held), ("worlds", world, at))
                 for kind, held in sorted(links.items()) if held)


def memory(times: tuple[tuple[float, float], ...]) -> list[Element]:
    """What she remembers doing: each tool her episodes used, how those came out and which way they felt."""
    path = _episodes_db()
    if not path.exists():
        return []
    links: dict[str, set[Link]] = defaultdict(set)
    last: dict[str, float] = {}
    with closing(_read_only(path)) as conn:
        for stamp, used, success, valence in conn.execute(
                "SELECT timestamp, tools_used, success, emotional_valence FROM episodes"):
            if not _readable(times, stamp):
                continue
            try:
                tools = [str(t) for t in json.loads(used or "[]")]
            except (TypeError, ValueError):
                continue
            felt = float(valence or 0.0)
            for tool in tools:
                links[tool].add(("came out", "as meant" if success else "otherwise"))
                if felt:
                    links[tool].add(("felt", "toward" if felt > 0 else "away"))
                last[tool] = max(last.get(tool, 0.0), float(stamp or 0.0))
    return [Element("memory", tool, "tool", frozenset(held), ("episodes", tool, last[tool])) for tool, held in links.items()]


def _code_graph_db() -> Path:
    """Where her code graph keeps what it read of her source: data/code_graph.db under the folder her source is in, where
    ``CodeGraph`` keeps it when it is given no other (core/introspection/code_graph.py). Nothing of that module is
    imported here: it would join her largest import cycle by this one edge."""
    return Path(__file__).resolve().parents[2] / "data" / "code_graph.db"


def _module_of(file_path: str) -> str:
    return str(file_path).removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def _imported(target: str, importer: str, modules: Mapping[str, Any]) -> str:
    """The module of hers an import names, the longest part of it that is one, from the top; or from the importer's
    package, as a graph built before 16 December 2026 kept a relative import, though never the package itself; or,
    where it names none of hers, the outside module it is from."""
    parts = str(target).split(".")
    package = importer.split(".")[:-1]
    for prefix, shortest in ((parts, 1), ([*package, *parts], len(package) + 1)):
        for end in range(len(prefix), shortest - 1, -1):
            name = ".".join(prefix[:end])
            if name in modules:
                return name
    return parts[0]


#: What was read of her code graph: its file and when it was changed, the times not to be read, the elements read, and
#: each file it read with when that was changed as it read it.
_SOURCE_READ: dict[tuple[str, float, tuple[tuple[float, float], ...]],
                   tuple[list[Element], list[tuple[str, float]]]] = {}
#: The program building her code graph again, where one was started and may still run.
_BUILDING: dict[str, Any] = {}


def _behind(root: Path, files: Iterable[tuple[str, float]]) -> bool:
    """Whether a file her code graph read has been changed, or is gone, since it read it. A file it has never read is
    found by the next building of it that any change starts."""
    for file_path, at in files:
        try:
            if os.stat(root / file_path).st_mtime > at:
                return True
        except OSError:
            return True
    return False


def _build_again(path: Path) -> None:
    """Start her code graph's building again, as a program of its own at the lowest priority, where none is running. It
    reads again only the files changed since it last read them. The graph read meanwhile is the one built last."""
    import subprocess

    from core.governance_context import GovernanceViolation, local_internal_governed_scope
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    running = _BUILDING.get(str(path))
    if running is not None and running.poll() is None:
        return
    root = path.parent.parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH", ""))))}
    command = [sys.executable, "-m", "core.introspection.code_graph", "--root", str(root)]
    try:
        with local_internal_governed_scope("what_she_imagines.code_graph", domain="tool_execution",
                                           constraints={"argv": command}):
            _BUILDING[str(path)] = get_subprocess_gateway().spawn(
                command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=False, source="what_she_imagines.code_graph",
                accelerator_capability="none")
    except (OSError, ValueError, GovernanceViolation) as why:
        record_degradation("what_she_imagines", why, action="her source was read as her code graph was last built")


def source(times: tuple[tuple[float, float], ...]) -> list[Element]:
    """Her own source: each module of hers with what it imports, read off her code graph
    (core/introspection/code_graph.py) as it was last built. A module changed in a time not to be read is not read.
    Where a file the graph read has changed since, it is built again in a program of its own."""
    path = _code_graph_db()
    if not path.exists():
        _build_again(path)
        return []
    key = (str(path), path.stat().st_mtime, times)
    if key not in _SOURCE_READ:
        with closing(_read_only(path)) as conn:
            files = [(str(f), float(at)) for f, at in conn.execute("SELECT file_path, last_modified FROM file_index")
                     if at is not None]
            imports = conn.execute(
                "SELECT source_file, target_name FROM relationships WHERE rel_type = 'imports'").fetchall()
        modules = {_module_of(file_path): (file_path, at) for file_path, at in files if _readable(times, at)}
        links: dict[str, set[Link]] = defaultdict(set)
        for file_path, target in imports:
            importer = _module_of(file_path)
            if importer in modules and target:
                to = _imported(str(target), importer, modules)
                if to != importer:
                    links[importer].add(("imports", to))
        read = [Element("source", module, "module", frozenset(held), ("code_graph", *modules[module]))
                for module, held in links.items()]
        _SOURCE_READ.clear()
        _SOURCE_READ[key] = (read, files)
    read, files = _SOURCE_READ[key]
    if _behind(path.parent.parent, files):
        _build_again(path)
    return read


def feelings(times: tuple[tuple[float, float], ...]) -> list[Element]:
    """What she has come to feel about each thing. Every time a thing was present stays in what she feels about it, so
    it is read only where no time not to be read lies between when it was first present and when last. A thing first
    present before her ledger kept times keeps none, and is read only where every time may be."""
    from core.affect.feelings_about import get_feelings_about
    from core.runtime.what_is_not_to_be_read import may_read_exchange

    ledger = get_feelings_about()
    now = time.time()
    out = []
    for name in ledger.status():
        profile = ledger.profile(name)
        if profile is None or not may_read_exchange(profile.first_at, profile.last_at, times):
            continue
        felt = frozenset(("feels", kind) for kind, value in profile.feelings.items() if value > 0)
        if felt:
            out.append(Element("feelings", name, name.split(":", 1)[0] if ":" in name else "thing", felt,
                               ("feelings_about", name, profile.last_at or now)))
    return out


READERS: dict[str, Callable[[tuple[tuple[float, float], ...]], list[Element]]] = {
    "knowledge": knowledge, "worlds": worlds, "memory": memory, "feelings": feelings, "source": source,
}


@dataclass
class WhatSheHolds:
    held: Held
    #: Each part that could not say what it holds, and why.
    unread: dict[str, str] = field(default_factory=dict)
    #: The times not to be read, as they were when it was read.
    times: tuple[tuple[float, float], ...] = ()


def what_she_holds(readers: Mapping[str, Callable[[tuple[tuple[float, float], ...]], list[Element]]] | None = None,
                   ) -> WhatSheHolds | None:
    """Everything her parts can say they hold. None where what is not to be read cannot be told: then nothing is."""
    from core.runtime.what_is_not_to_be_read import CannotTellError

    try:
        times = _times()
    except CannotTellError as why:
        record_degradation("what_she_imagines", why, severity="warning",
                           action="nothing of hers was read to imagine from")
        return None
    elements: list[Element] = []
    unread: dict[str, str] = {}
    for part, read in (READERS if readers is None else readers).items():
        try:
            elements.extend(read(times))
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RuntimeError) as why:
            unread[part] = f"{type(why).__name__}: {why}"
    return WhatSheHolds(Held(elements), unread, times)


# ── what she keeps of it ───────────────────────────────────────────────


def _record_path() -> Path:
    from core.runtime.state_ownership import state_root

    return state_root() / "data" / f"{SCHEMA}.json"


@dataclass
class Imagined:
    """What came of each way, the ideas that stick, and how many times she has imagined."""

    #: Each way: how many of its ideas held beyond chance, of how many it put together or tried to.
    ways: dict[str, list[int]] = field(default_factory=dict)
    ideas: dict[str, dict[str, Any]] = field(default_factory=dict)
    times: int = 0
    #: Each idea tried in the world: what she foresaw of it, kept before it was tried, and what came of it after.
    trials: list[dict[str, Any]] = field(default_factory=list)
    #: Each way: how many of its ideas were borne out where they were tried, of how many were tried.
    borne: dict[str, list[int]] = field(default_factory=dict)
    #: Each way of starting (``STARTS``): how many of the ideas begun from it held beyond chance, of how many.
    starts: dict[str, list[int]] = field(default_factory=dict)
    #: The ideas that faded last, as many as there is room for: each with its spark, its ways, its strength when it
    #: faded, and how many times she had imagined by then.
    faded: list[dict[str, Any]] = field(default_factory=list)

    def strength(self, idea_id: str) -> float:
        """Each time an idea was reached, by any way, counts for less the longer she has imagined since."""
        return sum(1.0 / (1.0 + self.times - at) for at in self.ideas[idea_id]["reached"])

    def kept(self) -> list[str]:
        return sorted(self.ideas, key=lambda i: (-self.strength(i), i))

    def fade(self, room: int) -> None:
        """Only the strongest stay, as many as there is room to offer: the rest fade, and the last of those are kept
        with how strong each was when it faded."""
        for idea_id in self.kept()[room:]:
            idea = self.ideas[idea_id]
            self.faded.append({"idea": idea_id, "spark": idea.get("spark"), "ways": idea.get("ways", []),
                               "strength": round(self.strength(idea_id), 6), "times": self.times})
            del self.ideas[idea_id]
        del self.faded[:-room or None]


def load() -> Imagined:
    try:
        raw = json.loads(_record_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Imagined()
    except (OSError, ValueError) as why:
        record_degradation("what_she_imagines", why, severity="warning", action="she imagines as if for the first time")
        return Imagined()
    raw = raw.get("payload", raw) if isinstance(raw, dict) and raw.get("schema_name") == SCHEMA else raw
    try:
        return Imagined(ways={k: [int(v[0]), int(v[1])] for k, v in raw.get("ways", {}).items()},
                        ideas=dict(raw.get("ideas", {})), times=int(raw.get("times", 0)),
                        trials=list(raw.get("trials", [])),
                        borne={k: [int(v[0]), int(v[1])] for k, v in raw.get("borne", {}).items()},
                        starts={k: [int(v[0]), int(v[1])] for k, v in raw.get("starts", {}).items()},
                        faded=list(raw.get("faded", [])))
    except (AttributeError, TypeError, ValueError, IndexError) as why:
        record_degradation("what_she_imagines", why, severity="warning", action="she imagines as if for the first time")
        return Imagined()


def keep(imagined: Imagined) -> bool:
    """Keep what she has imagined. LIVE 17 and 18 December 2026 nothing she imagined was kept, 57 times: written outside
    a governed scope, it was refused where she runs and let through in a test."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    payload = {"ways": imagined.ways, "ideas": imagined.ideas, "times": imagined.times, "trials": imagined.trials,
               "borne": imagined.borne, "starts": imagined.starts, "faded": imagined.faded}
    try:
        with local_internal_governed_scope("what_she_imagines.keep", domain="file_write"):
            get_file_write_gateway().write_json(_record_path(), payload, schema_name=SCHEMA, schema_version=1,
                                                require_sync=True, source="what_she_imagines")
    except (OSError, RuntimeError, TypeError, ValueError) as why:
        record_degradation("what_she_imagines", why, severity="warning", action="what she imagined was not kept")
        return False
    return True


# ── imagining ──────────────────────────────────────────────────────────


def a_spark(held: Held, rng: random.Random) -> Element | None:
    """What she starts from: drawn over what she holds, what was kept last the likeliest."""
    newest = sorted(held.elements.values(), key=lambda e: (-e.came_from[2], e.name))
    name = _drawn({e.name: 1.0 / (1.0 + rank) for rank, e in enumerate(newest)}, rng)
    return None if name is None else held.elements[name]


def what_she_is_doing(held: Held, times: tuple[tuple[float, float], ...]) -> dict[Name, float]:
    """What her acts of late were about, as far as one names something she holds: the element an act names by its
    key, or by the record it was read from, counted the less the further back the act is among her choices
    (core/agency/what_she_does_next.py). An act in a time not to be read is not read."""
    from core.agency.what_she_does_next import KEPT, get_what_she_does_next

    named: dict[str, list[Name]] = defaultdict(list)
    for element in held.elements.values():
        named[element.key].append(element.name)
        if len(element.came_from) > 1 and str(element.came_from[1]) != element.key:
            named[str(element.came_from[1])].append(element.name)
    chosen = sorted((c for c in get_what_she_does_next().choices(last=KEPT) if _readable(times, c.at)),
                    key=lambda c: -c.at)
    out: dict[Name, float] = defaultdict(float)
    for rank, act in enumerate(chosen):
        for name in named.get(str(act.id).split(":", 1)[-1], ()):
            out[name] += 1.0 / (1.0 + rank)
    return dict(out)


def _from_what_she_is_doing(held: Held, rng: random.Random, doing: Mapping[Name, float]) -> Element | None:
    name = _drawn({name: weight for name, weight in doing.items() if name in held.elements}, rng)
    return None if name is None else held.elements[name]


#: The ways she can start from where she is not given a spark, each drawn as often as the ideas begun from it held.
STARTS: dict[str, Callable[[Held, random.Random, Mapping[Name, float]], Element | None]] = {
    "the newest": lambda held, rng, doing: a_spark(held, rng),
    "what she is doing": _from_what_she_is_doing,
}


def _started(held: Held, imagined: Imagined, rng: random.Random,
             doing: Mapping[Name, float]) -> tuple[str, Element] | None:
    """A way of starting, drawn from a Beta over how many of the ideas begun from it held beyond chance, among those
    that have somewhere to start; and where it starts."""
    drawn = []
    for way, start in STARTS.items():
        element = start(held, rng, doing)
        if element is not None:
            h, t = imagined.starts.get(way, [0, 0])
            drawn.append((rng.betavariate(h + 1, t - h + 1), way, element))
    if not drawn:
        return None
    _, way, element = max(drawn, key=lambda d: d[0])
    return way, element


def imagine(held: Held, imagined: Imagined, rng: random.Random, *, spark: Name | None = None,
            room: int, doing: Mapping[Name, float] | None = None) -> list[tuple[Idea, float, float]]:
    """One time of imagining: each way tried with the chance drawn from how its ideas came out, in what she holds and
    where they were tried, from one spark. Without one, where it starts is drawn as the ways are (``STARTS``). Each idea
    comes back with how far it holds and what chance would give."""
    begun = None
    if spark is not None:
        start = held.elements.get(spark)
    else:
        began = _started(held, imagined, rng, doing or {})
        begun, start = began if began is not None else (None, None)
    if start is None:
        return []
    imagined.times += 1
    out = []
    for way, make in WAYS.items():
        held_n, tried_n = imagined.ways.get(way, [0, 0])
        borne_n, out_n = imagined.borne.get(way, [0, 0])
        if rng.random() >= rng.betavariate(held_n + borne_n + 1, tried_n - held_n + out_n - borne_n + 1):
            continue
        idea = make(start, held, rng)
        h, c = (holds(idea, held), chance(idea, held)) if idea is not None else (0.0, 0.0)
        imagined.ways[way] = [held_n + int(h > c), tried_n + 1]
        if idea is None:
            continue
        kept = imagined.ideas.setdefault(idea.id, {
            "spark": list(idea.spark), "proposes": sorted(map(list, idea.proposes)),
            "drops": sorted(map(list, idea.drops)), "ways": [], "reached": []})
        kept["ways"] = sorted(set(kept["ways"]) | {way})
        kept["reached"].append(imagined.times)
        trying = TRIED_IN.get(idea.spark[0])
        if trying is not None and trying.then is not None and "then" not in kept:
            kept["then"] = trying.then(held, idea.spark)
        if begun is not None:
            kept["began"] = sorted(set(kept.get("began", [])) | {begun})
        kept.update(holds=h, chance=c)
        out.append((idea, h, c))
    if begun is not None and out:
        h_n, t_n = imagined.starts.get(begun, [0, 0])
        imagined.starts[begun] = [h_n + sum(h > c for _, h, c in out), t_n + len(out)]
    imagined.fade(room)
    return out


def _room() -> int:
    from core.agency.what_she_could_do import OF_A_SORT

    return OF_A_SORT * len(WAYS)


def imagined_once(spark: Name | None = None) -> Any:
    """Imagine once from what she holds and keep what sticks. What came of it is how many of the ideas held beyond
    chance. Blocks; run it in a thread."""
    from core.agency.what_she_does_next import CameOf

    began = time.monotonic()
    holding = what_she_holds()
    if holding is None:
        return CameOf(got=0.0, what="what is not to be read could not be told", seconds=time.monotonic() - began)
    with _JOURNAL_WRITER:
        imagined = load()
        try:
            doing = what_she_is_doing(holding.held, holding.times) if spark is None else {}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as why:
            record_degradation("what_she_imagines", why, action="she started from what she holds, not from what she is doing")
            doing = {}
        ideas = imagine(holding.held, imagined, seeded("imagining"), spark=spark, room=_room(), doing=doing)
        if not keep(imagined):
            # Nothing outside stopped it, so it came to nothing and is learned from as that. Kept as put down it taught her
            # nothing, and LIVE 17 and 18 December 2026 she chose it 56 times.
            return CameOf(got=0.0, what="the ideas could not be retained", seconds=time.monotonic() - began)
    _in_mind(imagined, [idea.id for idea, _, _ in ideas])
    bore_out = sum(h > c for _, h, c in ideas)
    unread = f"; not read: {', '.join(sorted(holding.unread))}" if holding.unread else ""
    return CameOf(got=bore_out / len(ideas) if ideas else 0.0,
                  what=f"{len(ideas)} ideas, {bore_out} held beyond chance{unread}",
                  seconds=time.monotonic() - began,
                  evidence=tuple(f"{idea.way}:{idea.id}" for idea, _, _ in ideas))


def _in_mind(imagined: Imagined, ideas: Iterable[str]) -> None:
    """The ideas just reached or tried, brought to mind for her feelings (core/affect/feelings_about.py), and which she
    still holds, so what she felt about one that faded goes with it."""
    from core.affect.feelings_about import bring_to_mind, no_longer_held

    no_longer_held("idea", imagined.ideas)
    bring_to_mind(f"idea:{idea}" for idea in ideas if idea in imagined.ideas)


def for_the_page() -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any]]] | None:
    """What her imagining keeps, for the page, the words her knowledge graph keeps for each spark of it there that may
    be read, and what she has come to feel about each idea, where that may be read. None where nothing is kept yet.
    Blocks; run it in a thread."""
    from dataclasses import asdict

    from core.runtime.what_is_not_to_be_read import CannotTellError

    if not _record_path().is_file():
        return None
    record = asdict(load())
    sparks = [*(i.get("spark") for i in record["ideas"].values()), *(g.get("spark") for g in record["faded"]),
              *(t.get("spark") for t in record["trials"])]
    keys = {str(s[1]) for s in sparks if isinstance(s, list) and len(s) == 2 and s[0] == "knowledge"}
    try:
        times = _times()
        words = _knowledge_words(keys, times) if keys else {}
    except (CannotTellError, OSError, sqlite3.Error) as why:
        record_degradation("what_she_imagines", why, action="the page shows her ideas without their words or feelings")
        return record, {}, {}
    from core.affect.feelings_about import get_feelings_about

    named = [*record["ideas"], *(str(t.get("idea", "")) for t in record["trials"])]
    felt = get_feelings_about().felt_about((f"idea:{name}" for name in named), times)
    return record, words, {name.split(":", 1)[1]: about for name, about in felt.items()}


# ── trying an idea in the world ────────────────────────────────────────


def _knowledge_words(keys: Iterable[str], times: tuple[tuple[float, float], ...]) -> dict[str, str]:
    """The words her knowledge graph keeps for each of ``keys`` that may be read, by the gate its reader reads by."""
    wanted = sorted(set(keys))
    path = _knowledge_db()
    if not wanted or not path.exists():
        return {}
    out: dict[str, str] = {}
    with closing(_read_only(path)) as conn:
        for at in range(0, len(wanted), 500):
            some = wanted[at:at + 500]
            rows = conn.execute(f"SELECT id, content, created_at, metadata FROM knowledge WHERE id IN "
                                f"({','.join('?' * len(some))})", some)
            for node, content, created, metadata in rows:
                if str(content or "").strip() and _a_node_may_be_read(times, created, metadata):
                    out[str(node)] = str(content)
    return out


def _library() -> Any:
    from core.knowledge.local_corpus import get_local_corpus_store

    library = get_local_corpus_store()
    return library if library.has_documents() else None


def _npmi(both: int, one: int, other: int, documents: int) -> float:
    """How much more often two things are written of together than apart would give, on a scale from -1, never
    together, through 0, as often as chance, to 1, only ever together: pointwise mutual information over what it is
    at most (Bouma 2009, "Normalized (pointwise) mutual information in collocation extraction")."""
    if both <= 0:
        return -1.0
    if both >= documents:
        return 1.0
    return math.log(both * documents / (one * other)) / -math.log(both / documents)


def in_her_library(kept: Mapping[str, Any], times: tuple[tuple[float, float], ...], budget_s: float,
                   rng: random.Random) -> dict[str, Any]:
    """How far up what goes with the spark in her library each thing the idea joins to it comes. Each is scored by how
    much more often her library writes of it with the spark than apart would give (``_npmi``), and ranked against
    every other thing her knowledge graph holds that is not linked to the spark already, counted in a random order
    for as long as the act takes: the part of those it scores above, ties counting half. Nothing is searched outside
    this computer, and no words are kept: only keys and counts.

    Scored on her graph's own links, half of them held out, this ranked a link at 0.663 of the rest where how often
    it is written of with the spark, against how often it is written of at all, ranked it at 0.642 (16 December 2026)."""
    library = _library()
    if library is None:
        return {"unknown": "her library holds nothing"}
    spark = str(kept["spark"][1])
    joined = sorted({str(target) for _rel, target in kept.get("proposes", ())} - {spark})
    holding = {element.key: element for element in knowledge(times)}
    linked = {target for _rel, target in holding[spark].links} if spark in holding else set()
    words = _knowledge_words([spark, *joined, *holding], times)
    joined = [key for key in joined if key in words]
    if spark not in words or not joined:
        return {"unknown": "what the idea joins cannot be read in her knowledge graph"}
    ends = time.monotonic() + max(0.0, float(budget_s))
    documents = library.document_count()
    with_spark = library.holding_every([words[spark]], deadline_s=max(0.0, ends - time.monotonic()))
    if not with_spark or not documents:
        return {"unknown": "her library does not hold the spark"}

    def scored(key: str) -> float | None:
        left = ends - time.monotonic()
        alone = library.holding_every([words[key]], deadline_s=left) if left > 0 else None
        if not alone:
            return None
        left = ends - time.monotonic()
        both = library.holding_every([words[spark], words[key]], deadline_s=left) if left > 0 else None
        return None if both is None else _npmi(both, with_spark, alone, documents)

    ranks: dict[str, float] = {}
    for key in joined:
        score = scored(key)
        if score is not None:
            ranks[key] = score
    if not ranks:
        return {"unknown": "her library does not hold what the idea joins"}
    others = [key for key in sorted(set(holding) & set(words)) if key != spark and key not in ranks and key not in linked]
    rng.shuffle(others)
    against: list[float] = []
    for key in others:
        if time.monotonic() >= ends:
            break
        score = scored(key)
        if score is not None:
            against.append(score)
    if not against:
        return {"unknown": "nothing else she holds could be counted against it in time"}
    rank = {key: (sum(s < score for s in against) + 0.5 * sum(s == score for s in against)) / len(against)
            for key, score in ranks.items()}
    mean = sum(rank.values()) / len(rank)
    return {"rank": mean, "borne out": mean > 0.5, "each": rank, "against": len(against)}


def can_be_tried_in_her_library(kept: Mapping[str, Any], times: tuple[tuple[float, float], ...]) -> bool:
    """Whether her library is there and the spark and something the idea joins to it can be read."""
    spark = str(kept["spark"][1])
    joined = {str(target) for _rel, target in kept.get("proposes", ())} - {spark}
    if not joined or _library() is None:
        return False
    words = _knowledge_words([spark, *joined], times)
    return spark in words and any(key in words for key in joined)


@dataclass(frozen=True)
class Trying:
    """How a part of her tries an idea about one of its own things: whether it can, the trial, and, where the trial is
    of what comes after, what the part held as the idea was kept."""

    can: Callable[[Mapping[str, Any], tuple[tuple[float, float], ...]], bool]
    run: Callable[[Mapping[str, Any], tuple[tuple[float, float], ...], float, random.Random], dict[str, Any]]
    then: Callable[[Held, Name], dict[str, Any]] | None = None


#: Each part of her that can try an idea about one of its own things. An idea from a part not here is offered only as
#: more imagining. A board's idea waits on what the board shows after it. Started from what she is doing, all 300 sparks
#: measured on 16 December 2026 were kinds on her board, and none of their ideas could be tried.
TRIED_IN: dict[str, Trying] = {
    "knowledge": Trying(can_be_tried_in_her_library, in_her_library),
    "board": Trying(on_her_board.can_be_tried, partial(on_her_board.tried, read_board=_a_board),
                    then=on_her_board.board_then),
}


def as_foreseen(imagined: Imagined) -> tuple[int, int]:
    """Of the ideas tried, how many came out as she foresaw: borne out where they held beyond chance in what she
    holds, and not where they did not."""
    came = [t for t in imagined.trials if isinstance(t.get("came"), dict) and "borne out" in t["came"]]
    return sum(bool(t["came"]["borne out"]) == bool(t["foresaw"]["beyond chance"]) for t in came), len(came)


def tried_once(idea_id: str, budget_s: float) -> Any:
    """Try an idea of hers where the part it is about can. What she foresaw of it is kept before anything is tried,
    and what came of it after. Blocks; run it in a thread."""
    from core.agency.what_she_does_next import CameOf
    from core.runtime.what_is_not_to_be_read import CannotTellError

    began = time.monotonic()
    try:
        times = _times()
    except CannotTellError as why:
        record_degradation("what_she_imagines", why, severity="warning", action="the idea was not tried")
        return CameOf(what="what is not to be read could not be told", seconds=time.monotonic() - began)
    with _JOURNAL_WRITER:
        imagined = load()
        kept = imagined.ideas.get(idea_id)
        if kept is None:
            return CameOf(put_down=True, what="the idea faded before it was tried", seconds=time.monotonic() - began)
        try_it = TRIED_IN.get(str(kept["spark"][0]))
        if try_it is None:
            return CameOf(put_down=True, what=f"nothing in her {kept['spark'][0]} can try it", seconds=0.0)
        holds_, chance_ = float(kept.get("holds", 0.0)), float(kept.get("chance", 0.0))
        trial_id = uuid4().hex
        trial: dict[str, Any] = {
            "id": trial_id, "idea": idea_id, "spark": list(kept["spark"]), "ways": list(kept.get("ways", [])),
            "proposes": [list(link) for link in kept.get("proposes", [])], "at": time.time(),
            "foresaw": {"holds": holds_, "chance": chance_, "beyond chance": holds_ > chance_},
        }
        imagined.trials.append(trial)
        if not keep(imagined):
            return CameOf(got=0.0, what="the prediction could not be retained", seconds=time.monotonic() - began)
    try:
        came = try_it.run(kept, times, budget_s, seeded("trying an idea"))
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RuntimeError) as why:
        # Only what kind of failure it was is kept: what it says may hold what was being counted.
        record_degradation("what_she_imagines", why, action="the idea was tried and nothing came of it")
        came = {"unknown": type(why).__name__}
    with _JOURNAL_WRITER:
        imagined = load()
        kept_trial = next((row for row in reversed(imagined.trials) if row.get("id") == trial_id), None)
        if kept_trial is None:
            return CameOf(got=0.0, what="the trial record could not be recovered", seconds=time.monotonic() - began)
        kept_trial["came"], kept_trial["seconds"] = came, time.monotonic() - began
        if "borne out" in came:
            for way in trial["ways"]:
                borne_n, out_n = imagined.borne.get(way, [0, 0])
                imagined.borne[way] = [borne_n + int(came["borne out"]), out_n + 1]
        if not keep(imagined):
            return CameOf(got=0.0, what="the trial result could not be retained", seconds=time.monotonic() - began)
        _in_mind(imagined, [idea_id])
    if "rank" not in came:
        return CameOf(what=str(came.get("unknown", "")), seconds=time.monotonic() - began)
    return CameOf(got=float(came["rank"]), seconds=time.monotonic() - began,
                  what=f"tried against {came['against']} other things she holds; it came above "
                       f"{came['rank']:.0%} of them, {'as' if came['borne out'] == trial['foresaw']['beyond chance'] else 'not as'} "
                       f"she foresaw", evidence=(f"tried:{idea_id}",))


def ideas_to_take_up() -> list[Any]:
    """Imagining offered beside everything else she could do: once from wherever she starts, and once more from each
    idea that has stuck, strongest first; and each of those tried, where the part it is about can try it. No
    threshold makes any of them an act."""
    from core.agency.what_she_could_do import GOING_ON_S, OF_A_SORT, _asking
    from core.agency.what_she_does_next import Option
    from core.runtime.what_is_not_to_be_read import CannotTellError

    imagined = load()
    tried = sum(t for _, t in imagined.ways.values())
    held = sum(h for h, _ in imagined.ways.values())
    curiosity = _asking("curiosity")

    async def once(spark: Name | None = None) -> Any:
        return await asyncio.to_thread(imagined_once, spark)

    try:
        times: tuple[tuple[float, float], ...] | None = _times()
    except CannotTellError:
        times = None
    agreed, tried_out = as_foreseen(imagined)
    out = [Option("imagine:from what she holds", "imagine", "imagine from what she holds",
                  "she holds things that can be put together in ways that differ in kind",
                  known={"tried": tried / (tried + 2.0), "held": (held + 1.0) / (tried + 2.0)},
                  drives={"curiosity": curiosity}, cost_s=GOING_ON_S / OF_A_SORT, does=once)]
    for idea_id in imagined.kept()[:OF_A_SORT]:
        kept = imagined.ideas[idea_id]
        strength = imagined.strength(idea_id)
        spark = (str(kept["spark"][0]), str(kept["spark"][1]))
        out.append(Option(f"imagine:{idea_id}", "imagine", f"go on imagining from {spark[1]} in her {spark[0]}",
                          f"an idea of hers from {spark[0]} that stuck",
                          known={"holds": float(kept.get("holds", 0.0)), "beyond chance": float(
                              kept.get("holds", 0.0) > kept.get("chance", 0.0)), "strength": strength / (strength + 1.0)},
                          drives={"curiosity": curiosity}, cost_s=GOING_ON_S / OF_A_SORT,
                          does=lambda spark=spark: once(spark)))
        # The idea tried, where the part it is about can try it.
        trying = TRIED_IN.get(spark[0])
        try:
            triable = trying is not None and times is not None and trying.can(kept, times)
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as why:
            record_degradation("what_she_imagines", why, action="an idea of hers was not offered to be tried")
            triable = False
        if triable:
            borne_n, out_n = (sum(imagined.borne.get(way, [0, 0])[i] for way in kept.get("ways", [])) for i in (0, 1))
            out.append(Option(f"try:{idea_id}", "try", f"try her idea about {spark[1]} in her {spark[0]}",
                              f"an idea of hers from {spark[0]} that her {spark[0]} can try",
                              known={"holds": float(kept.get("holds", 0.0)), "beyond chance": float(
                                  kept.get("holds", 0.0) > kept.get("chance", 0.0)),
                                  "borne out before": (borne_n + 1.0) / (out_n + 2.0),
                                  "as foreseen": (agreed + 1.0) / (tried_out + 2.0)},
                              drives={"curiosity": curiosity}, cost_s=GOING_ON_S / OF_A_SORT,
                              does=lambda idea_id=idea_id: asyncio.to_thread(tried_once, idea_id, GOING_ON_S / OF_A_SORT)))
    return out
