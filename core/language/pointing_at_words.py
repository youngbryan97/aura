"""Which words of a text answer a question, or that none of them do.

The model behind this writes nothing. For each word it gives how well an answer starts there and how well one ends there, and
it gives the same for "it does not say". So all that can come out is a stretch of the text that was put in, and how much better
it answers than silence does.

It began as DeBERTa-v3 trained on questions whose answer is often not in the text (``BEGAN_AS``). There are two of it. One was
taught on requests for tools, hers and others, by tools/teach_her_to_point.py. The other reads for facts and is as it began: on
108 questions of SimpleQA with the same paragraphs it pointed at the answer for 40, and the one taught on requests for 30. Half
of each set of weights did no better than the taught one (22 December 2026).

Both are kept beside her other models and are never fetched while she runs. Without them nothing here answers, and whoever
asked goes on as if there were no such reader.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.utils.lengths_on_metal import padding_for

logger = logging.getLogger("Aura.Language.PointingAtWords")

__all__ = ["BEGAN_AS", "KeptReader", "Pointed", "held", "kept_at", "point", "point_in_each", "prewarm_pointing", "put_on_the_chip", "read_with"]

BEGAN_AS = "deepset/deberta-v3-base-squad2"
#: What it is counted at in the model lane, in GB: 184 million parameters and what reading a request takes.
LANE_GB = 1.0
#: How many questions are read together at most, and what their number is brought up to a multiple of.
_TOGETHER, _ROWS = 32, 8

_LOCK = checked_lock("pointing_at_words.reader")
_LOADED: dict[str, Any] = {}


@dataclass(frozen=True, slots=True)
class KeptReader:
    """One set of weights: the folder it is kept in, what goes on without it, what is loaded of it now, how it is loaded where it
    does not point, and what it is counted at in the model lane."""

    name: str
    without: str
    loaded: dict[str, Any] = field(default_factory=dict)
    loads: Callable[[Path], Any] | None = None
    lane_gb: float = LANE_GB


_REQUESTS = KeptReader("pointing-at-words", "requests are read without it", _LOADED)
_FACTS = KeptReader("reading-for-facts", "her library is searched and not read")


@dataclass(frozen=True, slots=True)
class Pointed:
    """What the model made of one question: for each piece of the text where it is, how well an answer starts and ends there, and
    how well "it does not say" does."""

    places: tuple[tuple[int, int], ...]
    starts: tuple[float, ...]
    ends: tuple[float, ...]
    nowhere: float

    def of(self, start: int, end: int) -> float:
        """Score only answers whose first piece comes no later than their last."""
        if end <= start:
            return float("-inf")
        begun = worth = float("-inf")
        for (first, last), begins, ends in zip(self.places, self.starts, self.ends, strict=True):
            if first < end and last > start:
                begun = max(begun, begins)
                worth = max(worth, begun + ends)
        return worth - self.nowhere

    def best(self, taken: Collection[tuple[int, int]] = ()) -> tuple[float, int, int]:
        """The best answer that shares no word with ``taken``: how much better than silence, and where it is."""
        found, begun = (float("-inf"), 0, 0), (float("-inf"), 0)
        for (first, last), starts, ends in zip(self.places, self.starts, self.ends, strict=True):
            if any(first < end and last > start for start, end in taken):
                begun = (float("-inf"), 0)
                continue
            # The best place to start is the best so far, whichever word it ends on.
            begun = max(begun, (starts, first), key=lambda one: one[0])
            if (worth := begun[0] + ends - self.nowhere) > found[0]:
                found = (worth, begun[1], last)
        return found


def kept_at(which: KeptReader = _REQUESTS) -> Path:
    """Where it is kept."""
    from core.config import config

    return Path(config.paths.home_dir) / "models" / which.name


def held() -> bool:
    """Whether it is loaded now. Asking never loads it."""
    with _LOCK:
        return "read" in _LOADED


def point(said: str, questions: Sequence[str]) -> list[Pointed] | None:
    """What ``said`` answers to each question, or None where there is no reader now or it could not read. Not on the event loop: it
    may load."""
    if not said.strip():
        return None
    return read_with(_REQUESTS, [(question, said) for question in questions], _TOGETHER)


def point_in_each(texts: Sequence[str], question: str) -> list[Pointed] | None:
    """What each of ``texts`` answers to one question, or None as with ``point``. Texts of about one length are read together, so
    that little is spent on filling short ones up."""
    order = sorted(range(len(texts)), key=lambda at: len(texts[at]))
    read = read_with(_FACTS, [(question, texts[at]) for at in order], _ROWS)
    return None if read is None else [one for _at, one in sorted(zip(order, read, strict=True), key=lambda pair: pair[0])]


def read_with(which: KeptReader, pairs: Sequence[tuple[str, str]], together: int) -> list[Any] | None:
    """What a kept reader makes of each (question, text), or None where there is none now or it could not read."""
    if not pairs or (read := _reader(which)) is None:
        return None
    try:
        return [one for at in range(0, len(pairs), together) for one in read(pairs[at:at + together])]
    except Exception as exc:  # noqa: BLE001 - the chip can run out of room under it, and a request is still answered without it
        record_degradation("pointing_at_words", exc, severity="info", action=which.without)
        return None


def prewarm_pointing() -> bool:
    """Load the reader of requests and read once, so nobody waits for either. Not on the event loop. The reader of facts is loaded with
    her library (core/conversation/library_answers.py)."""
    return point("The reader is ready.", ["What is ready?"]) is not None


def _reader(which: KeptReader = _REQUESTS) -> Any | None:
    with _LOCK:
        if "read" in which.loaded:
            return which.loaded["read"]
    if not _there(str(kept_at(which)), which.without) or not _admitted(which):
        return None
    with _LOCK:
        if "read" not in which.loaded:
            try:
                which.loaded["read"] = (which.loads or _loaded)(kept_at(which))
            except Exception as exc:  # noqa: BLE001 - an absent reader answers nothing, and whoever asked goes on without it
                record_degradation("pointing_at_words", exc, severity="info", action=which.without)
        read = which.loaded.get("read")
    if read is None:
        _give_back(which, "no_reader")
    return read


@lru_cache(maxsize=4)
def _there(where: str, without: str) -> bool:
    if (Path(where) / "config.json").is_file():
        return True
    logger.info("nothing is kept at %s: %s", where, without)
    return False


def put_on_the_chip(kind: Any, where: Path, together: int, **how: Any) -> tuple[Any, Callable[[Sequence[tuple[str, str]]], Any]]:
    """The model of ``kind`` kept at ``where``, and what makes its input out of pairs of texts, tokenized as ``how`` says. The last
    pair fills a batch up to ``together``, so that the chip compiles for few shapes."""
    import torch
    from transformers import AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(where, local_files_only=True)

    def rows_of(pairs: Sequence[tuple[str, str]]) -> Any:
        rows = [*pairs, *pairs[-1:] * (-len(pairs) % together)]
        return tokenizer([first for first, _ in rows], [second for _, second in rows], return_tensors="pt", padding=True, **padding_for(device), **how)

    return kind.from_pretrained(where, local_files_only=True, dtype=torch.float32).eval().to(device), rows_of


def _loaded(where: Path) -> Any:
    import torch
    from transformers import AutoModelForQuestionAnswering

    model, rows_of = put_on_the_chip(AutoModelForQuestionAnswering, where, _ROWS, truncation="only_second", return_offsets_mapping=True)

    def read(pairs: Sequence[tuple[str, str]]) -> list[Pointed]:
        # Other models of hers come out wrong on this chip when texts are read together (core/utils/lengths_on_metal.py). This one
        # does not: 22 December 2026, 28 questions of each of three requests, none further than 0.001 from the processor's.
        pair = rows_of(pairs)
        offsets = pair.pop("offset_mapping").tolist()
        with torch.inference_mode():
            out = model(**pair.to(model.device))
        starts, ends = out.start_logits.float().cpu().tolist(), out.end_logits.float().cpu().tolist()
        pointed = []
        for row in range(len(pairs)):
            inside = [at for at, part in enumerate(pair.sequence_ids(row)) if part == 1]
            pointed.append(Pointed(tuple((offsets[row][at][0], offsets[row][at][1]) for at in inside),
                                tuple(starts[row][at] for at in inside), tuple(ends[row][at] for at in inside),
                                starts[row][0] + ends[row][0]))
        return pointed

    return read


def _admitted(which: KeptReader) -> bool:
    """Whether there is room for it in the lane every model this host loads is counted in. The lane writes its ledger as it
    admits, so it is asked with nothing held."""
    from core.runtime import model_lane_control as lanes

    with _LOCK:
        if "lease" in which.loaded:
            return True
        if which.loaded.get("admitting"):
            return False
        which.loaded["admitting"] = True
    lease = None
    try:
        lease = lanes.acquire_synchronous_in_process_model_lane(
            owner_id=which.name, model_path=str(kept_at(which)), purpose="serve", request_gb=which.lane_gb, priority=20, preemptible=True,
            evict=partial(_evict, which), reload_on_demand=True, metadata={"engine": "pointing_at_words", "model_role": "extractive_reader"},
        )
    except lanes.ModelLaneControlError as exc:
        logger.info("%s waits for room in the model lane (%s)", which.name, exc)
    finally:
        with _LOCK:
            which.loaded.pop("admitting", None)
            if lease is not None:
                which.loaded["lease"] = lease
    return lease is not None


def _evict(which: KeptReader, _owner: Any, reason: str) -> bool:
    _give_back(which, f"eviction:{reason}")
    logger.info("%s given back to the lane (%s)", which.name, reason)
    return True


def _give_back(which: KeptReader, reason: str) -> None:
    with _LOCK:
        which.loaded.pop("read", None)
        lease = which.loaded.pop("lease", None)
    if callable(release := getattr(lease, "release", None)):
        release(reason=f"pointing_at_words_{reason}")
