"""Her model's own state as it wrote something, kept with what came of what it wrote.

A reading of her model's state is worth what it tells of how her work comes out, and nothing tells that but her work's
outcomes. The latent bridge reads five directions that were fitted to how she felt (core/consciousness/latent_bridge.py);
whether her model's state also carries whether what it is writing will hold up has to be learned, from her own record,
before anything is made of it. This keeps that record: for a generation somebody asks it of, the state of the residual
stream where her model has read everything it was given and nearly all of what it wrote, and, kept beside it by whoever
learns what came of the writing, whether it came out well.

Where it is read. At the middle steered layer, from that layer's steering hook's tap, before its own injection
(core/consciousness/affective_steering.py). Every steered layer below it has pushed her felt state into the stream, along
its steering directions, and the push stays in the stream above it; so every direction pushed along below is taken out of
what is kept. What is left is what her model computed, less the pushes themselves. What the layers between made of those
pushes is not taken out by this: the unsteered control in the experiment of coupling is what measures that.

Two states are kept: where it had read what it was given (the last token of the prompt, read before the first token it
wrote), and where it stopped. The worker says how many tokens it feeds her model before the first it writes, and the pass
that feeds the last of them is where the prompt was read: what she writes may be checked several tokens a pass (drafts
taken from the prompt), so a pass's length does not tell reading from writing. Where the worker does not say, the first
pass of one token marks writing begun; and where the passes do not meet the count, the prompt's end is kept as unknown.

The worker half (``attach``, ``begun``, ``ended``) runs in her model's worker; the half that asks and keeps runs where her
work is done, and the two meet in the generation request (``record_her_state``) and its result (``her_state``).
"""
from __future__ import annotations

import contextlib
import json
import logging
import time
import uuid
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.observation_pass import in_observation_pass

logger = logging.getLogger("Aura.HerModelState")

#: Set by whoever asks her model for something whose outcome it will learn: the box is filled with her model's state as it
#: wrote the answer. A box, not a value, so that a task the asking spawned fills the asker's.
STATE_BOX: ContextVar[dict[str, Any] | None] = ContextVar("her_model_state_box", default=None)

#: The record, one row a line, each naming the file its states are in.
RECORD = "kept.jsonl"


# ── where her work is done ─────────────────────────────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def her_state_asked_for() -> Iterator[dict[str, Any]]:
    """Within this, each generation of her model's is asked to bring back its state; the box holds the last one heard."""
    box: dict[str, Any] = {}
    token = STATE_BOX.set(box)
    try:
        yield box
    finally:
        STATE_BOX.reset(token)


def asked_for() -> bool:
    return STATE_BOX.get() is not None


def heard(result: Mapping[str, Any]) -> None:
    """A generation's result, where its state is asked for: the state goes in the box, the last over the earlier."""
    box = STATE_BOX.get()
    state = result.get("her_state") if isinstance(result, Mapping) else None
    if box is not None and isinstance(state, Mapping) and state.get("written_end"):
        box["state"] = dict(state)


def states_of(state: Mapping[str, Any]) -> np.ndarray:
    """The two states a result brought, as rows of one array (where it had read what it was given, where it stopped); an
    unknown row is NaN."""
    width = int(state["width"])
    rows = []
    for name in ("prompt_end", "written_end"):
        raw = state.get(name)
        rows.append(np.frombuffer(raw, dtype=np.float16).astype(np.float32) if raw else np.full(width, np.nan, np.float32))
    return np.stack(rows)


def _where() -> Path:
    from core.runtime.state_ownership import state_root

    return state_root() / "state" / "her_model_states"


async def kept(kind: str, state: Mapping[str, Any] | None, came_out_well: bool, **about: Any) -> bool:
    """A state of her model's kept with what came of what it wrote then; whether it was kept. ``kind`` names what was
    being written, so a reading is learned from like with like; ``about`` is kept as it is told, for whoever reads the
    record."""
    if not state or not state.get("written_end"):
        logger.info("her model's state was asked for as she wrote %s, and none came back with what she wrote", kind)
        return False
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    where = _where()
    name = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}.npy"
    import io

    held = io.BytesIO()
    np.save(held, states_of(state).astype(np.float16), allow_pickle=False)
    row = {"at": time.time(), "kind": kind, "came_out_well": bool(came_out_well), "states": name,
           "layer": state.get("layer"), "width": state.get("width"), "taken_out": state.get("taken_out"),
           "passes": state.get("passes"), **about}
    gateway = get_file_write_gateway()
    try:
        with local_internal_governed_scope("her_model_state.kept", domain="file_write"):
            await gateway.ensure_directory_async(where, source="her_model_state")
            await gateway.write_bytes_async(where / name, held.getvalue(), source="her_model_state")
            await gateway.append_text_async(where / RECORD, json.dumps(row, default=str) + "\n", source="her_model_state")
    except (OSError, RuntimeError, PermissionError) as why:
        from core.runtime.errors import record_degradation

        record_degradation("her_model_state", why, action="kept no state of her model's for this outcome")
        return False
    return True


def kept_so_far(kind: str | None = None, *, root: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """What has been kept: one row a record of the states (where it had read what it was given, then where it stopped),
    whether each came out well, and the rows of the record as they were written."""
    where = root or _where()
    rows: list[dict[str, Any]] = []
    try:
        lines = (where / RECORD).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return np.zeros((0, 2, 0), np.float32), np.zeros(0, bool), []
    states = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # not a failure: a line cut short as the record was written
        if kind is not None and row.get("kind") != kind:
            continue
        try:
            states.append(np.load(where / str(row["states"]), allow_pickle=False).astype(np.float32))
        except (OSError, ValueError, KeyError):
            continue
        rows.append(row)
    if not states:
        return np.zeros((0, 2, 0), np.float32), np.zeros(0, bool), []
    width = max(s.shape[-1] for s in states)
    same = [i for i, s in enumerate(states) if s.shape[-1] == width]
    return (np.stack([states[i] for i in same]), np.array([bool(rows[i]["came_out_well"]) for i in same]),
            [rows[i] for i in same])


# ── her model's worker ─────────────────────────────────────────────────────────────────────────────────────────────

class StateRecorder:
    """Reads one layer's stream, pass by pass, for the generation that asked; keeps the last token's state where the
    prompt had been read and where it stopped, each with the pushed directions taken out."""

    def __init__(self, layer_idx: int, pushed_along: np.ndarray) -> None:
        self.layer_idx = int(layer_idx)
        self.taken_out = 0
        self._basis: np.ndarray | None = None
        if pushed_along.size:
            # An orthonormal basis of every direction pushed along below; directions shared between layers count once.
            u, s, _vt = np.linalg.svd(np.asarray(pushed_along, np.float64).T, full_matrices=False)
            rank = int((s > s.max() * max(pushed_along.shape) * np.finfo(np.float32).eps).sum()) if s.size else 0
            self._basis = u[:, :rank].astype(np.float32) if rank else None
            self.taken_out = rank
        self._recording = False
        self._prompt_end: Any = None
        self._last: Any = None
        self._last_length = 0
        self._writing = False
        self._unclear = False
        self._passes = 0
        self._passed_by = 0
        #: The tokens fed to her model before the first it writes, where the worker said; and how many it has been fed.
        self._prompt_tokens: int | None = None
        self._fed = 0
        self._prompt_pass: Any = None
        #: Why the last generation that asked brought nothing back, for the log that says so.
        self.why_none = ""

    def begin(self, recording: bool) -> None:
        self._recording = bool(recording)
        self._prompt_end = self._last = self._prompt_pass = None
        self._last_length = 0
        self._writing = self._unclear = False
        self._passes = self._passed_by = 0
        self._prompt_tokens, self._fed = None, 0
        self.why_none = ""

    def prompt_of(self, tokens: int) -> None:
        """An attempt at the generation begins, feeding ``tokens`` before the first it writes: what was kept of the
        prompt's end before (an earlier attempt's) is let go."""
        if not self._recording:
            return
        self._prompt_tokens, self._fed = max(0, int(tokens)), 0
        self._prompt_end = self._prompt_pass = None
        self._writing = self._unclear = False

    def take(self, h: Any) -> None:
        """A pass's stream at this layer, before this layer's injection. Kept by reference: nothing here waits on it."""
        if not self._recording:
            return
        if in_observation_pass():
            self._passed_by += 1
            return
        try:
            length = int(h.shape[1])
            last = h[0, -1, :]
        except (AttributeError, IndexError, TypeError):
            return
        self._passes += 1
        if self._prompt_tokens is not None:
            if self._prompt_pass is not None:
                # The pass that read the prompt's end is computed by now, or nearly: read once here, a wait of less than
                # a pass once a generation, and let go, with the chunk of the prompt it holds.
                self._prompt_end, self._prompt_pass = self._as_kept(self._prompt_pass), None
            before, self._fed = self._fed, self._fed + length
            if before < self._prompt_tokens <= self._fed:
                # Read at the next pass: reading it now would wait on this one before it is built.
                self._prompt_pass = last if self._fed == self._prompt_tokens else None
                self._writing = True
            self._last, self._last_length = last, length
            return
        if length == 1 and not self._writing:
            # The first pass of one token feeds back the first token written: the pass before it, of more than one, read
            # the end of the prompt. (A prompt whose last chunk was one token, one in a prefill step's worth, is taken for
            # writing begun a pass early, and what is kept as the prompt's end is the chunk before it.) Reading it here
            # waits on that pass, once a generation.
            self._writing = True
            if self._last is not None and self._last_length > 1:
                self._prompt_end = self._as_kept(self._last)
        elif length > 1 and self._writing:
            self._unclear = True
        self._last, self._last_length = last, length

    def ended(self) -> dict[str, Any] | None:
        """What was kept for the generation that asked, ready to go back with its result; None where nothing was."""
        recording, self._recording = self._recording, False
        if not recording:
            self.why_none = "no generation asked for it was begun"
            return None
        if self._last is None:
            self.why_none = (f"its layer was passed {self._passed_by} time(s), each in an observation pass"
                             if self._passed_by else "its layer's tap was never called")
            return None
        written_end = self._as_kept(self._last)
        if self._prompt_tokens is not None:
            prompt_end = self._as_kept(self._prompt_pass) if self._prompt_pass is not None else self._prompt_end
        else:
            prompt_end = self._prompt_end if self._writing and not self._unclear else None
        self._prompt_end = self._last = self._prompt_pass = None
        if written_end is None:
            self.why_none = "its state could not be read back from the model"
            return None
        return {"layer": self.layer_idx, "width": int(written_end.shape[-1]), "taken_out": self.taken_out,
                "passes": self._passes, "dtype": "float16", "written_end": written_end.astype(np.float16).tobytes(),
                "prompt_end": prompt_end.astype(np.float16).tobytes() if prompt_end is not None else None}

    def _as_kept(self, last: Any) -> np.ndarray | None:
        try:
            values = np.asarray(last.astype(_float32()) if hasattr(last, "astype") and not isinstance(last, np.ndarray)
                                else last, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError, RuntimeError):
            return None
        if self._basis is not None and self._basis.shape[0] == values.shape[0]:
            values = values - self._basis @ (self._basis.T @ values)
        return values


def _float32() -> Any:
    import mlx.core as mx

    return mx.float32


_RECORDER: StateRecorder | None = None


def attach(steering_engine: Any, layers: Any) -> StateRecorder | None:
    """A recorder on the middle steered layer's tap, with every direction pushed along below it taken out; None where her
    model has no steered layer free to read."""
    global _RECORDER
    hooks = {getattr(hook, "_layer_idx", None): hook for hook in getattr(steering_engine, "_hooks", [])}
    steered = sorted(idx for idx in hooks if isinstance(idx, int) and 0 <= idx < len(layers))
    free = [idx for idx in steered if getattr(hooks[idx], "unsteered_tap", None) is None]
    if not free:
        return None
    layer = free[len(free) // 2]
    library = getattr(steering_engine, "_library", None)
    below = [np.asarray(sv.v, np.float32).reshape(-1) for idx in steered if idx < layer
             for sv in ((library.get_vectors_for_layer(idx) or library.vectors) if library is not None else {}).values()]
    recorder = StateRecorder(layer, np.stack(below) if below else np.zeros((0, 0), np.float32))
    hooks[layer].unsteered_tap = recorder.take
    _RECORDER = recorder
    logger.info("her model's state is read at layer %d, %d directions pushed along below it taken out", layer,
                recorder.taken_out)
    return recorder


def begun(job: Mapping[str, Any]) -> None:
    """A generation begins in her worker: its state is read where it asks for it, and nobody else's is."""
    if _RECORDER is not None:
        _RECORDER.begin(bool(job.get("record_her_state")))


def prompt_of(tokens: int) -> None:
    """The worker begins an attempt at the generation that asked, feeding ``tokens`` before the first it writes."""
    if _RECORDER is not None:
        _RECORDER.prompt_of(tokens)


def ended() -> dict[str, Any] | None:
    """What was read for the generation that asked, or None; where none, the log says why."""
    if _RECORDER is None:
        logger.info("her model's state was asked for and none was read: no layer is read for it")
        return None
    state = _RECORDER.ended()
    if state is None:
        logger.info("her model's state was asked for and none was read: %s", _RECORDER.why_none)
    return state
