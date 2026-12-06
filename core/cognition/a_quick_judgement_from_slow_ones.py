"""A quick judgement learned from slow ones: what her first look misses, fitted to what her longer looks found.

Anything she judges two ways, at a glance and after thinking it through, gives her pairs to learn from: the thing, what
the glance said, and what the thinking found. Where the two differ, the glance missed something, and what it missed can
be learned, so that next time the glance says what thinking would have found without the thinking. A player's sense
of a position grows this way, and so does a craftsman's eye.

The glance here is a weighted sum (each part of the thing counted on its own); what it misses is how the parts go
together, so what is learned is one hidden layer over which parts are present. A thing is the set of its parts present,
as indices; nothing here knows what the parts are. The fit is to the chance of the outcome each judgement implies, on
the scale her own outcomes showed, so a large difference between two judgements of a thing already lost counts for
little. How wide the layer is, and how long it is fitted, are chosen by how well it foretells what it was not fitted
on: things from separate occasions are held back, and the narrowest layer that foretells them best is kept.

The fit runs in a process of its own. LIVE 4 December 2026, 15:08, between games: fitted on a thread of her runtime it
held a core for minutes, and her event loop waited 12.4 seconds on 3% of a core while it did ("Ran meanwhile:
Aura_Cognition_5 92% of a core at a_quick_judgement_from_slow_ones.py:61 _dense").
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from zipfile import BadZipFile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["LearnedJudgement", "learned_from_slow_ones"]

#: Of the occasions the things came from, the share held back to judge a fit by.
HELD_BACK_SHARE = 0.1
#: Widths of the hidden layer tried, narrowest first: each twice the last.
WIDTHS = (8, 16, 32, 64)
#: Passes over what it is fitted on without the held-back loss improving, before a fit stops.
PATIENCE = 2
#: Passes at most.
PASSES_AT_MOST = 40
#: The fit's learning rate and its pull toward nothing (Adam, with its usual moments).
RATE = 1e-3
PULL = 1e-5
#: Things fitted together in one step.
BATCH = 1024
#: The unit the layer's output is learned in, in the judgement's own units: the layer is fitted on numbers near one.
UNIT = 100.0
#: The background operation owns at most thirty minutes, including its child.
FIT_WORKER_BUDGET_S = 1800.0


@dataclass
class LearnedJudgement:
    """One hidden layer: a row of weights into it for each part, its biases, and its output's weights and bias; the
    output is in the judgement's own units."""

    first: np.ndarray
    first_bias: np.ndarray
    out: np.ndarray
    out_bias: float
    held_out_before: float
    held_out_after: float

    def of(self, parts: list[np.ndarray]) -> np.ndarray:
        """What the layer adds to the first look, for each thing given as the indices of its parts."""
        hidden = np.stack([self.first_bias + self.first[p[p >= 0]].sum(axis=0) for p in parts])
        return np.maximum(hidden, 0.0) @ self.out + self.out_bias


def _dense(parts: np.ndarray, width: int) -> np.ndarray:
    present = np.zeros((len(parts), width), dtype=np.float32)
    rows, columns = np.nonzero(parts >= 0)
    present[rows, parts[rows, columns]] = 1.0
    return present


def _fit(parts: np.ndarray, glance: np.ndarray, target: np.ndarray, scale: float, fitted_on: np.ndarray,
         held: np.ndarray, inputs: int, hidden: int, rng: np.random.Generator) -> tuple[float, list[np.ndarray]]:
    weights = [rng.normal(0, 0.05, (inputs, hidden)).astype(np.float32), np.zeros(hidden, dtype=np.float32),
               rng.normal(0, 0.05, hidden).astype(np.float32), np.zeros(1, dtype=np.float32)]
    first_moment = [np.zeros_like(w) for w in weights]
    second_moment = [np.zeros_like(w) for w in weights]

    def chance(index: np.ndarray, w: list[np.ndarray]) -> tuple[np.ndarray, ...]:
        present = _dense(parts[index], inputs)
        inner = present @ w[0] + w[1]
        hidden_out = np.maximum(inner, 0)
        added = (hidden_out @ w[2] + w[3][0]) * UNIT
        return present, inner, hidden_out, 1 / (1 + np.exp(-(glance[index] + added) / scale))

    def loss(index: np.ndarray, w: list[np.ndarray]) -> float:
        total = 0.0
        for start in range(0, len(index), 8192):
            part = index[start:start + 8192]
            total += float(np.sum((chance(part, w)[3] - target[part]) ** 2))
        return total / max(1, len(index))

    best, best_weights, waited, step = loss(held, weights), [w.copy() for w in weights], 0, 0
    for _ in range(PASSES_AT_MOST):
        order = rng.permutation(fitted_on)
        for start in range(0, len(order), BATCH):
            index = order[start:start + BATCH]
            present, inner, hidden_out, p = chance(index, weights)
            g = (2 * (p - target[index]) * p * (1 - p) / scale * UNIT / len(index)).astype(np.float32)
            into_hidden = (g[:, None] * weights[2][None, :]) * (inner > 0)
            grads = [present.T @ into_hidden, into_hidden.sum(axis=0), hidden_out.T @ g, np.array([g.sum()])]
            step += 1
            for k, (w, grad) in enumerate(zip(weights, grads)):
                grad = grad + PULL * w
                first_moment[k] = 0.9 * first_moment[k] + 0.1 * grad
                second_moment[k] = 0.999 * second_moment[k] + 0.001 * grad * grad
                w -= (RATE * (first_moment[k] / (1 - 0.9 ** step))
                      / (np.sqrt(second_moment[k] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        now = loss(held, weights)
        if now < best:
            best, best_weights, waited = now, [w.copy() for w in weights], 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    return best, best_weights


def learned_from_slow_ones(parts: np.ndarray, glance: np.ndarray, slow: np.ndarray, occasions: np.ndarray, *,
                           inputs: int, scale: float, seed: int = 0,
                           widths: tuple[int, ...] = WIDTHS) -> LearnedJudgement | None:
    """What a glance misses, learned: ``parts`` holds each thing's present parts as indices below ``inputs`` (padded
    with -1), ``glance`` and ``slow`` its two judgements in one unit, ``occasions`` which occasion it came from, and
    ``scale`` the judgement that reads as about three chances in four; ``widths`` are the layer's widths tried,
    narrowest first. None where too few occasions to hold any back, or where no layer foretells what it was not fitted
    on better than the glance alone.

    Fitted in a child process. A live runtime can keep its existing judgement
    if that fit is unavailable; offline callers may complete the fit locally."""
    asked = {
        "parts": np.asarray(parts, dtype=np.int32),
        "glance": np.asarray(glance, dtype=np.float64),
        "slow": np.asarray(slow, dtype=np.float64),
        "occasions": np.asarray(occasions),
        "inputs": np.array(int(inputs)),
        "scale": np.array(float(scale)),
        "seed": np.array(int(seed)),
        "widths": np.asarray(widths, dtype=np.int64),
    }
    found = _in_a_process_of_its_own(asked)
    if found is None:
        from core.runtime.state_ownership import RuntimeProfile, runtime_profile

        if runtime_profile() is RuntimeProfile.LIVE:
            return None
        return _learned_here(parts, glance, slow, occasions, inputs=inputs, scale=scale, seed=seed, widths=widths)
    if not bool(found["learned"]):
        return None
    return LearnedJudgement(first=found["first"], first_bias=found["first_bias"], out=found["out"],
                            out_bias=float(found["out_bias"]), held_out_before=float(found["held_out_before"]),
                            held_out_after=float(found["held_out_after"]))


def _in_a_process_of_its_own(asked: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    """Give the child seekable files so the caller only waits for completion."""
    from core.governance_context import GovernanceViolation
    from core.runtime.errors import record_degradation
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    root = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    for threads in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[threads] = "1"
    try:
        with tempfile.TemporaryFile() as request, tempfile.TemporaryFile() as result, tempfile.TemporaryFile() as errors:
            np.savez(request, **asked)
            request.seek(0)
            child = get_subprocess_gateway().spawn(
                [sys.executable, "-m", "core.cognition.a_quick_judgement_from_slow_ones"],
                cwd=root, env=environment, stdin=request, stdout=result, stderr=errors,
                text=False, start_new_session=False, read_only=True,
                source="cognition.a_quick_judgement_from_slow_ones",
                accelerator_capability="none",
            )
            try:
                child.wait(timeout=FIT_WORKER_BUDGET_S)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
            if child.returncode != 0:
                errors.seek(max(0, errors.tell() - 600))
                tail = errors.read(600).decode("utf-8", "replace")
                raise RuntimeError(f"exit {child.returncode}: {tail}")
            result.seek(0)
            with np.load(result, allow_pickle=False) as found:
                return {name: found[name] for name in found.files}
    except (BadZipFile, GovernanceViolation, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        record_degradation(
            "cognition.a_quick_judgement_from_slow_ones", exc, severity="warning",
            action="the isolated fit gave no result; the existing judgement stays in service",
        )
        return None


def _learned_here(parts: np.ndarray, glance: np.ndarray, slow: np.ndarray, occasions: np.ndarray, *,
                  inputs: int, scale: float, seed: int = 0,
                  widths: tuple[int, ...] = WIDTHS) -> LearnedJudgement | None:
    """``learned_from_slow_ones``, fitted in this process."""
    occasions = np.asarray(occasions)
    distinct = np.unique(occasions)
    if len(distinct) < 2 or len(parts) < 2:
        return None
    rng = np.random.default_rng(seed)
    held_occasions = set(rng.choice(distinct, size=max(1, int(len(distinct) * HELD_BACK_SHARE)), replace=False).tolist())
    is_held = np.array([o in held_occasions for o in occasions.tolist()])
    held, fitted_on = np.where(is_held)[0], np.where(~is_held)[0]
    if not len(fitted_on):
        return None
    glance = np.asarray(glance, dtype=np.float64)
    target = 1 / (1 + np.exp(-np.clip(np.asarray(slow, dtype=np.float64), -30 * scale, 30 * scale) / scale))
    before = float(np.mean((1 / (1 + np.exp(-glance[held] / scale)) - target[held]) ** 2))
    best: tuple[float, list[np.ndarray]] | None = None
    for hidden in widths:
        tried = _fit(parts, glance, target, scale, fitted_on, held, inputs, hidden, rng)
        if best is not None and tried[0] >= best[0]:
            # A wider layer that foretells no better is not kept, and no wider one is tried.
            break
        best = tried
    if best is None or not best[0] < before:
        return None
    w = best[1]
    # Kept in the judgement's units: the first layer and its bias scaled up, so the layer's output needs no scaling.
    return LearnedJudgement(first=w[0] * UNIT, first_bias=w[1] * UNIT, out=w[2].copy(), out_bias=float(w[3][0] * UNIT),
                            held_out_before=before, held_out_after=float(best[0]))


def _answer_one() -> int:
    """Read one private request file and leave the fitted result in another."""
    if hasattr(os, "nice"):
        os.nice(10)
    with np.load(sys.stdin.buffer, allow_pickle=False) as asked:
        learned = _learned_here(asked["parts"].astype(np.int64), asked["glance"], asked["slow"], asked["occasions"],
                                inputs=int(asked["inputs"]), scale=float(asked["scale"]), seed=int(asked["seed"]),
                                widths=tuple(int(w) for w in asked["widths"]))
    if learned is None:
        np.savez(sys.stdout.buffer, learned=np.array(False))
    else:
        np.savez(
            sys.stdout.buffer, learned=np.array(True), first=learned.first, first_bias=learned.first_bias,
            out=learned.out, out_bias=np.array(learned.out_bias),
            held_out_before=np.array(learned.held_out_before), held_out_after=np.array(learned.held_out_after),
        )
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_answer_one())
