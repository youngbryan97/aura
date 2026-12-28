"""A reading fitted on the model she is running: kinds told apart by its states at the end of a transcript.

The states belong to a model, so a fit does not outlive it: it is made in her own process, on the model that is running,
from invented examples. Each example's states are read once, kept by the hash of its transcript, and only what is new is
read again. The probabilities are calibrated on predictions made out of fold, since a classifier fitted on a few hundred
examples in thousands of dimensions is surer than it is right.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from core.runtime.errors import record_degradation
from core.runtime.evidence_ancestry import note_model_evidence
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.Understanding")

__all__ = ["Fitted", "FittedOnHerModel", "fit", "share_transcript_observations"]

#: How strongly the classifier is held back. Chosen on the examples' own folds, 23 November 2026.
REGULARISED = 0.01
#: How many folds the calibration is taken over.
FOLDS = 5
#: How many examples one job of the worker reads.
A_BATCH = 8
#: How many of the sets kept under other identities are compared: the last few, since each is held in memory while it is.
KEPT_COMPARED = 3
_TRANSCRIPT_STATES: ContextVar[dict[tuple[int, str, str], np.ndarray] | None] = ContextVar(
    "aura_transcript_states", default=None,
)
#: How long a batch waits for room on the lane, in all, and the longest pause between two tries at it.
PATIENCE_S, LONGEST_PAUSE_S = 1800.0, 60.0


@contextmanager
def share_transcript_observations() -> Iterator[None]:
    """Share observed states between readers during one admitted read of a turn."""
    observations = {}
    token = _TRANSCRIPT_STATES.set(observations)
    try:
        yield
    finally:
        observations.clear()
        _TRANSCRIPT_STATES.reset(token)


@dataclass
class Fitted:
    """The classifiers, one a depth, and what their probabilities are worth."""

    classes: tuple[str, ...]
    #: For each depth: the mean and spread its states are put on, the weights, and the intercepts.
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    #: What the log-odds are divided by so that a probability means what it says.
    temperature: float = 1.0
    #: How the fit did on examples it was not fitted on: the kind told, whether anything was asked, and how many.
    told: float = 0.0
    told_asking: float = 0.0
    over: int = 0
    #: Kinds fitted apart from these, over the same states. Theirs are given too, and what these say is as it was without them.
    beside: Fitted | None = None

    def probabilities(self, state: np.ndarray) -> dict[str, float]:
        """The calibrated probability of each kind for one state of (depths, sketch)."""
        total = np.zeros(len(self.classes))
        for depth, (mean, spread, weights, bias) in enumerate(self.parts):
            logits = weights @ ((state[depth] - mean) / spread) + bias
            total += _softmax(logits)
        mean_p = np.clip(total / len(self.parts), 1e-9, 1.0)
        tempered = _softmax(np.log(mean_p) / self.temperature)
        apart = self.beside.probabilities(state) if self.beside is not None else {}
        return {**apart, **{name: float(p) for name, p in zip(self.classes, tempered, strict=True)}}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _one_depth(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    from sklearn.linear_model import LogisticRegression

    mean, spread = X.mean(axis=0), X.std(axis=0)
    spread = np.where(spread > 1e-6, spread, 1.0)
    model = LogisticRegression(C=REGULARISED, max_iter=2000, class_weight="balanced")
    model.fit((X - mean) / spread, labels)
    weights, bias = np.asarray(model.coef_), np.asarray(model.intercept_)
    if len(model.classes_) == 2:  # two kinds are fitted as one boundary: the first kind is where it is not crossed
        weights, bias = np.vstack([np.zeros_like(weights), weights]), np.concatenate([np.zeros_like(bias), bias])
    return mean, spread, weights, bias, tuple(str(c) for c in model.classes_)


def _averaged(states: np.ndarray, labels: np.ndarray) -> Fitted:
    parts, classes = [], ()
    for depth in range(states.shape[1]):
        mean, spread, weights, bias, classes = _one_depth(states[:, depth].astype(np.float64), labels)
        parts.append((mean, spread, weights, bias))
    return Fitted(classes=classes, parts=parts)


def _temperature(log_p: np.ndarray, truth: np.ndarray) -> float:
    """The temperature under which the truth was likeliest, over predictions made out of fold (Guo and others 2017)."""
    best, best_nll = 1.0, math.inf
    for exponent in np.linspace(-1.5, 1.5, 61):
        t = float(math.exp(exponent))
        p = _softmax(log_p / t)
        nll = -float(np.log(np.clip(p[np.arange(len(truth)), truth], 1e-12, 1.0)).mean())
        if nll < best_nll:
            best, best_nll = t, nll
    return best


def fit(states: np.ndarray, labels: Sequence[str], *, seed: int = 0, kind_of_nothing: str = "talk") -> Fitted:
    """The classifiers over every example, and what they are worth on examples they were not fitted on.
    ``kind_of_nothing`` is the kind that is the absence of the rest, told apart from them all."""
    from sklearn.model_selection import StratifiedKFold

    said = np.asarray([str(label) for label in labels])
    whole = _averaged(states, said)
    index = {name: i for i, name in enumerate(whole.classes)}
    out = np.zeros((len(said), len(whole.classes)))
    smallest = min(int((said == name).sum()) for name in whole.classes)
    folds = min(FOLDS, smallest)
    if folds < 2:
        return whole
    for train, held in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(states, said):
        part = _averaged(states[train], said[train])
        for row in held:
            for name, p in part.probabilities(states[row]).items():
                out[row, index[name]] = p
    log_p = np.log(np.clip(out, 1e-9, 1.0))
    truth = np.asarray([index[name] for name in said])
    whole.temperature = _temperature(log_p, truth)
    picked = out.argmax(axis=1)
    whole.told = float((picked == truth).mean())
    nothing = index.get(kind_of_nothing, -1)
    whole.told_asking = float(((picked != nothing) == (truth != nothing)).mean())
    whole.over = len(said)
    return whole


@dataclass
class _Held:
    fitted: Fitted | None = None
    states: dict[str, np.ndarray] = field(default_factory=dict)
    model: str = ""
    learning: bool = False
    #: The learning under way still has examples for her model to read, and that waits until nobody is waiting.
    needs_her_model: bool = False
    cohort: tuple[tuple[str, str], ...] = ()


def _unambiguous_examples(
    declared: Sequence[tuple[str, str]],
) -> tuple[tuple[tuple[str, str], ...], int]:
    labels: dict[str, set[str]] = defaultdict(set)
    for kind, text in declared:
        labels[text].add(kind)
    unambiguous = tuple((next(iter(kinds)), text) for text, kinds in labels.items() if len(kinds) == 1)
    return unambiguous, len(labels) - len(unambiguous)


class FittedOnHerModel:
    """Kinds told apart by her model's states, from examples of each: (kind, transcript)."""

    def __init__(self, name: str, examples: Callable[[], Sequence[tuple[str, str]]], *, kind_of_nothing: str,
                 root: Path | None = None) -> None:
        self.name, self._examples, self._nothing, self._root = name, examples, kind_of_nothing, root
        self._lock = checked_lock(f"understanding.{name}")
        self._held = _Held()

    # ── its examples and what it keeps ───────────────────────────────

    def examples(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._examples())

    def fit_over(self, states: np.ndarray, kinds: Sequence[str]) -> Fitted:
        """The classifiers over the examples read, one state and one kind for each."""
        return fit(states, kinds, kind_of_nothing=self._nothing)

    def _where(self, model: str) -> Path:
        from core.runtime.state_ownership import state_root

        root = self._root or (state_root() / "data" / "understanding")
        return root / f"{self.name}-{hashlib.sha256(model.encode()).hexdigest()[:16]}.npz"

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def _load(self, model: str) -> dict[str, np.ndarray]:
        if model.startswith("boot:"):
            with self._lock:
                return dict(self._held.states) if self._held.model == model else {}
        return self._kept_in(self._where(model))

    def _kept_in(self, path: Path) -> dict[str, np.ndarray]:
        if not path.is_file():
            return {}
        try:
            with np.load(path, allow_pickle=False) as kept:
                keys, states = kept["keys"], kept["states"]
                if (
                    keys.ndim != 1 or states.ndim != 3 or len(keys) != len(states)
                    or keys.dtype.kind != "U" or states.dtype.kind != "f"
                    or not all(states.shape[1:]) or len(set(keys.tolist())) != len(keys)
                ):
                    raise ValueError("saved example states do not match their transcript keys")
                finite = np.isfinite(states).all(axis=(1, 2))
                return {str(key): state for key, state, valid in zip(keys, states, finite, strict=True) if valid}
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            record_degradation(self.name, exc, severity="info", action="the states kept for the examples are read again")
            return {}

    async def _save(self, model: str, states: dict[str, np.ndarray]) -> None:
        if model.startswith("boot:"):
            with self._lock:
                if self._held.model != model:
                    self._held.fitted, self._held.cohort = None, ()
                    self._held.model = model
                self._held.states = dict(states)
            return
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        def encode() -> bytes:
            keys = sorted(states)
            buffer = io.BytesIO()
            np.savez(buffer, keys=np.asarray(keys), states=np.stack([states[k] for k in keys]).astype(np.float16))
            return buffer.getvalue()

        payload = await asyncio.to_thread(encode)
        with local_internal_governed_scope("understanding.states", domain="file_write"):
            await get_file_write_gateway().write_bytes_async(self._where(model), payload, source="understanding.states")

    @staticmethod
    def model_of(client: Any) -> str:
        """Use the observation owner’s basis when the client reports one."""
        basis = getattr(client, "turn_state_basis", None)
        if callable(basis):
            return basis()
        path = str(getattr(client, "model_path", "") or "")
        try:
            return str(Path(path).resolve()) if path else ""
        except OSError:
            return path

    def ready(self, client: Any) -> bool:
        model = self.model_of(client)
        with self._lock:
            return self._held.fitted is not None and self._held.model == model

    async def ready_with_what_is_kept(self, client: Any, learning: asyncio.Task[None] | None) -> bool:
        """Whether it reads now, after the fit under way where every example is already read.

        That fit takes seconds and is made once in a run of hers. On 27 December 2026 a request came six seconds
        before it was done. It went on unread, and to the wrong tool.
        """
        while True:
            # Whether a fit is under way is asked first. One that ends between the two questions is then seen as ready.
            with self._lock:
                held = self._held
                to_wait_for = not held.needs_her_model and (held.learning or (learning is not None and not learning.done()))
            if await asyncio.to_thread(self.ready, client):
                return True
            if not to_wait_for:
                return False
            await asyncio.sleep(0.05)

    def status(self) -> dict[str, Any]:
        declared = self.examples()
        examples, conflicts = _unambiguous_examples(declared)
        with self._lock:
            held = self._held
            fitted = held.fitted
            return {"ready": fitted is not None, "learning": held.learning, "examples": len(held.states),
                    "of": len(examples), "declared_examples": len(declared), "conflicting_transcripts": conflicts,
                    **({"told": round(fitted.told, 3), "told_asking": round(fitted.told_asking, 3),
                        "temperature": round(fitted.temperature, 3)} if fitted else {})}

    # ── fitting it, while nobody is waiting ──────────────────────────

    async def learn(self, client: Any, *, waiting: Any = None) -> bool:
        """Read what examples are not yet read and fit. ``waiting`` says whether a person is; while one is, nothing is read."""
        model = await asyncio.to_thread(self.model_of, client)
        ask = getattr(client, "states_at_turn", None)
        if not model or not callable(ask):
            return False
        declared = self.examples()
        given, conflicts = _unambiguous_examples(declared)
        if len({kind for kind, _text in given}) < 2:
            logger.warning("%s has fewer than two unambiguous example classes", self.name)
            return False
        cohort = tuple((kind, self._key(text)) for kind, text in given)
        with self._lock:
            already_fitted = self._held.fitted is not None and self._held.model == model and self._held.cohort == cohort
            if self._held.learning or already_fitted:
                return already_fitted
            self._held.learning = True
        try:
            states = await asyncio.to_thread(self._load, model)
            wanted = {self._key(text): text for _, text in given}
            missing = [(key, text) for key, text in wanted.items() if key not in states]
            logger.info(
                "%s: %d of %d distinct usable transcripts already encoded, %d need encoding before fitting. "
                "%d declared examples, %d transcripts excluded for conflicting labels.",
                self.name, len(wanted) - len(missing), len(wanted), len(missing), len(declared), conflicts,
            )

            with self._lock:
                self._held.needs_her_model = bool(missing)

            def same_basis() -> bool:
                return self.model_of(client) == model

            if len(missing) == len(wanted):
                states = await self._read_the_same_before(model, wanted, ask, waiting, same_basis)
            unread = [(key, text) for key, text in missing if key not in states]
            for at in range(0, len(unread), A_BATCH):
                batch = unread[at:at + A_BATCH]
                got = await self._read_when_it_can([text for _key, text in batch], ask, waiting, same_basis=same_basis)
                if not got:
                    break
                states.update({key: state for (key, _text), state in zip(batch, got, strict=True)})
            if not same_basis():
                return False
            if any(key not in states for key in wanted):
                if states:
                    await self._save(model, states)
                logger.info("%s: %d of %d examples are read; the rest wait for a quieter time.", self.name,
                            sum(1 for key in wanted if key in states), len(wanted))
                return False
            if missing:
                await self._save(model, {key: states[key] for key in wanted})

            def fit_cohort() -> Fitted:
                return self.fit_over(np.stack([states[key] for key in wanted]), [kind for kind, _text in given])

            fitted = await asyncio.to_thread(fit_cohort)
            if not same_basis():
                return False
            with self._lock:
                self._held.fitted, self._held.states, self._held.model = fitted, {k: states[k] for k in wanted}, model
                self._held.cohort = cohort
            logger.info("%s is read on %s: the kind told on %.1f%% of %d examples kept out, and whether it is any of "
                        "them on %.1f%%; its probabilities are tempered by %.2f.", self.name, Path(model).name,
                        100 * fitted.told, fitted.over, 100 * fitted.told_asking, fitted.temperature)
            return True
        except (RuntimeError, OSError, TypeError, ValueError, ImportError) as exc:
            record_degradation(self.name, exc, severity="warning", action=f"{self.name} is not read this time")
            return False
        finally:
            with self._lock:
                self._held.learning = self._held.needs_her_model = False

    async def _read_the_same_before(
        self, model: str, wanted: dict[str, str], ask: Any, waiting: Any, same_basis: Callable[[], bool],
    ) -> dict[str, np.ndarray]:
        """The states kept under another identity, where a few examples read now come out the same to the last bit.

        An identity covers the code that serves her model, so a change to that code sets every reading aside, whatever
        it changed. 23 December 2026: thirteen sets kept under thirteen identities were the same to the bit, and each had
        cost minutes in which nothing a person asked for was read. So one batch is read again and compared. It has the
        longest transcript in it, since a change in where a long one is cut shows nowhere else. Where nothing kept is the
        same, that batch is the beginning of the new reading.
        """
        if model.startswith("boot:"):
            return {}
        others = await asyncio.to_thread(self._kept_for_others, model, frozenset(wanted))
        if not others:
            return {}
        newest = sorted(others[0])
        longest = max(newest, key=lambda key: len(wanted[key]))
        batch = [longest, *(key for key in newest if key != longest)][:A_BATCH]
        got = await self._read_when_it_can([wanted[key] for key in batch], ask, waiting, same_basis=same_basis)
        if not got:
            return {}
        now = dict(zip(batch, got, strict=True))
        for kept in others:
            if all(key in kept and np.array_equal(kept[key], now[key].astype(kept[key].dtype)) for key in batch):
                logger.info("%s: %d examples read again are the same to the bit, so %d kept readings stand.",
                            self.name, len(batch), len(kept))
                return kept
        logger.info("%s: %d examples read again differ from every reading kept, so all are read again.", self.name, len(batch))
        return now

    def _kept_for_others(self, model: str, wanted: frozenset[str]) -> list[dict[str, np.ndarray]]:
        """What is kept of the wanted examples under other identities, the newest first."""
        own = self._where(model)
        paths = sorted((path for path in own.parent.glob(f"{self.name}-*.npz") if path != own),
                       key=lambda path: path.stat().st_mtime, reverse=True)
        found = ({key: state for key, state in self._kept_in(path).items() if key in wanted} for path in paths[:KEPT_COMPARED])
        return [kept for kept in found if kept]

    @staticmethod
    async def _read_when_it_can(
        texts: list[str], ask: Any, waiting: Any, *, same_basis: Callable[[], bool] | None = None,
    ) -> list[np.ndarray]:
        """Read one batch within the resident model’s background admission."""
        waited, pause = 0.0, 1.0
        while waited < PATIENCE_S:
            if same_basis is not None and not same_basis():
                return []
            if not (callable(waiting) and waiting()):
                got = list(await ask(texts, in_a_turn=False))
                if same_basis is not None and not same_basis():
                    return []
                if len(got) == len(texts):
                    return got
            await asyncio.sleep(pause)
            waited += pause
            pause = min(pause * 2.0, LONGEST_PAUSE_S)
        return []

    # ── reading one ───────────────────────────────────────────────────

    async def read_one(
        self, text: str, *, client: Any, observed_only: bool = False,
    ) -> dict[str, float] | None:
        """The probability of each kind for one transcript, or None where it is not read."""
        with self._lock:
            fitted, model = self._held.fitted, self._held.model
        now = await asyncio.to_thread(self.model_of, client)
        if fitted is None or model != now:
            logger.info("%s did not read a turn: %s.", self.name,
                        "it is not fitted yet" if fitted is None else f"it was fitted on {model or 'no model'}, and her model "
                        f"reads as {now or 'nothing'} now")
            return None
        observations = _TRANSCRIPT_STATES.get()
        key = (id(client), model, self._key(text))
        state = observations.get(key) if observations is not None else None
        if state is None:
            if observed_only:
                return None
            got = await client.states_at_turn([text], in_a_turn=True)
            if len(got) != 1:
                logger.info("%s did not read a turn: her model gave %d states for it.", self.name, len(got))
                return None
            state = got[0]
        if model != self.model_of(client):
            logger.info("%s did not read a turn: her model changed while it was read.", self.name)
            return None
        if observations is not None:
            observations[key] = state
        note_model_evidence()
        return fitted.probabilities(state)
