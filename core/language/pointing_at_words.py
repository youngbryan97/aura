"""Which words of a text answer a question, or that none of them do.

The model behind this writes nothing. For each word it gives how well an answer starts there and how well one ends there, and
it gives the same for "it does not say". So all that can come out is a stretch of the text that was put in, and how much better
it answers than silence does.

It began as DeBERTa-v3 trained on questions whose answer is often not in the text (``BEGAN_AS``), and was taught on requests for
tools, hers and others, by tools/teach_her_to_point.py. What she was taught is kept beside her other models and is never fetched
while she runs. Without it nothing here answers, and whoever asked goes on as if there were no such reader.
"""
from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.utils.lengths_on_metal import padding_for

logger = logging.getLogger("Aura.Language.PointingAtWords")

__all__ = ["BEGAN_AS", "Pointed", "held", "kept_at", "point", "prewarm_pointing"]

BEGAN_AS = "deepset/deberta-v3-base-squad2"
#: What it is counted at in the model lane, in GB: 184 million parameters and what reading a request takes.
LANE_GB = 1.0
#: How many questions are read together at most, and what their number is brought up to a multiple of.
_TOGETHER, _ROWS = 32, 8

_LOCK = checked_lock("pointing_at_words.reader")
_LOADED: dict[str, Any] = {}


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


def kept_at() -> Path:
    """Where what she was taught is kept."""
    from core.config import config

    return Path(config.paths.home_dir) / "models" / "pointing-at-words"


def held() -> bool:
    """Whether it is loaded now. Asking never loads it."""
    with _LOCK:
        return "read" in _LOADED


def point(said: str, questions: Sequence[str]) -> list[Pointed] | None:
    """What ``said`` answers to each question, or None where there is no reader now or it could not read. Not on the event loop: it
    may load."""
    if not said.strip() or not questions:
        return None
    read = _reader()
    if read is None:
        return None
    try:
        return [one for at in range(0, len(questions), _TOGETHER) for one in read(said, questions[at:at + _TOGETHER])]
    except Exception as exc:  # noqa: BLE001 - the chip can run out of room under it, and a request is still answered without it
        record_degradation("pointing_at_words", exc, severity="info", action="this request is read without it")
        return None


def prewarm_pointing() -> bool:
    """Load it and read once, so nobody waits for either. Not on the event loop."""
    return point("The reader is ready.", ["What is ready?"]) is not None


def _reader() -> Any | None:
    with _LOCK:
        if "read" in _LOADED:
            return _LOADED["read"]
    if not _there(str(kept_at())) or not _admitted():
        return None
    with _LOCK:
        if "read" not in _LOADED:
            try:
                _LOADED["read"] = _loaded(kept_at())
            except Exception as exc:  # noqa: BLE001 - an absent reader answers nothing, and whoever asked goes on without it
                record_degradation("pointing_at_words", exc, severity="info", action="requests are read without it")
        read = _LOADED.get("read")
    if read is None:
        _give_back("no_reader")
    return read


@lru_cache(maxsize=4)
def _there(where: str) -> bool:
    if (Path(where) / "config.json").is_file():
        return True
    logger.info("nothing is kept at %s: requests are read without a reader that points", where)
    return False


def _loaded(where: Path) -> Any:
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(where, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(where, local_files_only=True, dtype=torch.float32).eval().to(device)

    def read(said: str, questions: Sequence[str]) -> list[Pointed]:
        # Other models of hers come out wrong on this chip when texts are read together (core/utils/lengths_on_metal.py). This one
        # does not: 22 December 2026, 28 questions of each of three requests, none further than 0.001 from the processor's.
        # The last question fills the batch up, so that the chip compiles for few shapes.
        rows = [*questions, *questions[-1:] * (-len(questions) % _ROWS)]
        pair = tokenizer(rows, [said] * len(rows), return_tensors="pt", return_offsets_mapping=True, truncation="only_second",
                         padding=True, **padding_for(device))
        offsets = pair.pop("offset_mapping").tolist()
        with torch.inference_mode():
            out = model(**pair.to(device))
        starts, ends = out.start_logits.float().cpu().tolist(), out.end_logits.float().cpu().tolist()
        read = []
        for row in range(len(questions)):
            inside = [at for at, part in enumerate(pair.sequence_ids(row)) if part == 1]
            read.append(Pointed(tuple((offsets[row][at][0], offsets[row][at][1]) for at in inside),
                                tuple(starts[row][at] for at in inside), tuple(ends[row][at] for at in inside),
                                starts[row][0] + ends[row][0]))
        return read

    return read


def _admitted() -> bool:
    """Whether there is room for it in the lane every model this host loads is counted in. The lane writes its ledger as it
    admits, so it is asked with nothing held."""
    from core.runtime import model_lane_control as lanes

    with _LOCK:
        if "lease" in _LOADED:
            return True
        if _LOADED.get("admitting"):
            return False
        _LOADED["admitting"] = True
    lease = None
    try:
        lease = lanes.acquire_synchronous_in_process_model_lane(
            owner_id="pointing-at-words", model_path=str(kept_at()), purpose="serve", request_gb=LANE_GB, priority=20, preemptible=True,
            evict=_evict, reload_on_demand=True, metadata={"engine": "pointing_at_words", "model_role": "extractive_reader"},
        )
    except lanes.ModelLaneControlError as exc:
        logger.info("it waits for room in the model lane (%s)", exc)
    finally:
        with _LOCK:
            _LOADED.pop("admitting", None)
            if lease is not None:
                _LOADED["lease"] = lease
    return lease is not None


def _evict(_owner: Any, reason: str) -> bool:
    _give_back(f"eviction:{reason}")
    logger.info("given back to the lane (%s)", reason)
    return True


def _give_back(reason: str) -> None:
    with _LOCK:
        _LOADED.pop("read", None)
        lease = _LOADED.pop("lease", None)
    if callable(release := getattr(lease, "release", None)):
        release(reason=f"pointing_at_words_{reason}")
