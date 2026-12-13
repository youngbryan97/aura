"""Her one-shot memory's recall where her model runs: on the GPU, inside each decode step, nothing read back per token.

MEASURED 20 October 2026, her 27B with her app down (tools/her_decode_with_each_channel.py): 17.4 tokens a second
plainly, 10.2 with this recall made the old way. Each token the old way read the hidden state back to the CPU from
inside the forward pass (which stops the GPU from working on the next token while Python works on this one), picked
the rows its principal may see out of every entry in a Python loop, copied those rows' keys (a gigabyte at 48,764
entries of 5,120) and ran two matrix-vector products on the CPU, then did all of it a second time to blend.

This is the same recall (core/brain/nonparametric_worker.py ``make_tapped_nonparametric_processor``):

* the k nearest of the entries she may see, by cosine centred on the store's mean, gated at the store's threshold;
* not twice running from the same nearest entry;
* weight ``base_lam`` x confidence x (0.6 + 0.8 free energy), capped as before;
* the kNN-LM distribution: a softmax of minus distance over temperature, by each entry's weight, onto its next token.

What changes is where and when. The entries she may see are chosen and put on the GPU once, and again only when the
store changes. The mean is the store's at the start of the reply, and each token's query is given back to it when the
reply ends (``NonParametricMemory.took_queries``). Each token's recall is a few MLX operations evaluated with the
token. And the blend is over the whole vocabulary, (1 - lam) p_LM + lam p_kNN, where the old way blended the model's
64 likeliest tokens and left every other logit as it was. Where recall does not fire, the model's logits are returned
untouched.
"""
from __future__ import annotations

import logging
from typing import Any
from weakref import ReferenceType, ref

import numpy as np

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.RecallOnTheGpu")

__all__ = ["RecallOnTheGpu"]

#: A worker keeps one reusable GPU copy. In-flight processors own their view.
_HELD: tuple[ReferenceType, str, dict[str, Any]] | None = None
_HELD_LOCK = checked_lock("recall_on_the_gpu.held")
_DEGENERATE = 1e-6


def _with_the_mean(on: dict[str, Any], view: dict[str, Any]) -> dict[str, Any]:
    """``on`` centred on the mean in ``view``: the parts of each similarity that depend on the mean, and the gate."""
    import mlx.core as mx

    mu = mx.array(view["mu"])
    km = on["keys"] @ mu
    mm = mx.sum(mu * mu)
    out = {**on, "mu": mu, "km": km, "mm": mm,
           "key_centered": mx.sqrt(mx.maximum(on["key_norms"] - 2.0 * km + mm, 0.0)),
           "gate": float(view["gate"]), "mean_generation": int(view.get("mean_generation", -1)),
           "exact_tolerance": view.get("exact_tolerance")}
    mx.eval(out["km"], out["key_centered"])
    return out


def _on_the_gpu(memory: Any, principal: str) -> dict[str, Any]:
    """Read a principal's GPU view for one coherent revision and calibration."""
    import mlx.core as mx

    global _HELD
    if not principal.strip():
        raise ValueError("GPU recall requires a principal")
    view = memory.mean_view()
    generation = view["generation"]
    with _HELD_LOCK:
        held = _HELD
        reuse = (
            held is not None and held[0]() is memory and held[1] == principal
            and held[2]["generation"] == generation
        )
        if not reuse:
            _HELD = None
    if reuse:
        on = held[2]
        if view["mean_generation"] == on["mean_generation"]:
            return on
        on = _with_the_mean(on, view)
        with _HELD_LOCK:
            if _HELD is held:
                _HELD = (held[0], principal, on)
        return on
    # Release the previous idle cache view before staging a new key matrix.
    del held
    seen = memory.visible_to(principal)
    on = _with_the_mean({
        "n": int(seen["keys"].shape[0]),
        "generation": seen["generation"],
        "keys": mx.array(seen["keys"]),
        "key_norms": mx.array(seen["key_norms"]),
        "token_ids": mx.array(seen["token_ids"].astype(np.int32)),
        "weights": mx.maximum(mx.array(seen["weights"]), 0.0),
        "dist_scale": float(seen["dist_scale"]),
        "max_lambda": float(seen["max_lambda"]),
    }, seen)
    mx.eval(on["keys"])
    with _HELD_LOCK:
        if _HELD is None:
            _HELD = (ref(memory, _forget_store), principal, on)
    return on


def _forget_store(store: ReferenceType) -> None:
    global _HELD
    retired = None
    with _HELD_LOCK:
        if _HELD is not None and _HELD[0] is store:
            retired, _HELD = _HELD, None
    del retired


class RecallOnTheGpu:
    """One reply's recall: a logits processor reading the tap's hidden state, and what it gives the store at the end."""

    def __init__(self, memory: Any, *, principal: str, k: int = 4, temperature: float = 0.1,
                 free_energy: float | None = 0.7, base_lam: float = 0.25, max_lam: float = 0.35) -> None:
        self.memory, self.principal = memory, str(principal)
        self.k, self.temperature = max(1, int(k)), float(temperature)
        self.fe = 0.5 if free_energy is None else float(free_energy)
        self.base_lam, self.max_lam = float(base_lam), float(max_lam)
        self.entries = _on_the_gpu(memory, self.principal)
        self.queries: list[Any] = []
        self.fired: list[Any] = []
        self.last_fired: Any = None
        #: The pass its products with every key were taken for, its queries and those products.
        self._pass: tuple[Any, Any, Any] | None = None

    def _with_every_key(self, hidden: Any, of_a_pass: tuple[Any, int] | None) -> tuple[Any, Any]:
        """A position's query and its product with every key: a pass's positions all in one, since the keys are a gigabyte and
        are read once either way."""
        import mlx.core as mx

        if of_a_pass is None:
            q = hidden.reshape(-1).astype(mx.float32)
            q = q / mx.maximum(mx.linalg.norm(q), 1e-8)
            return q, self.entries["keys"] @ q
        hiddens, at = of_a_pass
        if self._pass is None or self._pass[0] is not hiddens:
            queries = hiddens.astype(mx.float32)
            queries = queries / mx.maximum(mx.linalg.norm(queries, axis=-1, keepdims=True), 1e-8)
            self._pass = (hiddens, queries, self.entries["keys"] @ queries.T)
        return self._pass[1][at], self._pass[2][:, at]

    def __call__(self, tokens: Any, logits: Any, *, hidden: Any = None, of_a_pass: tuple[Any, int] | None = None) -> Any:
        """``logits`` with what recall adds to them, from ``hidden``, the last position's hidden state; ``of_a_pass``, where it is
        one of a pass's positions, is all of theirs and which it is."""
        import mlx.core as mx

        on = self.entries
        if hidden is None or on["n"] == 0:
            return logits
        q, kq = self._with_every_key(hidden, of_a_pass)
        qm = mx.sum(q * on["mu"])
        qq = mx.sum(q * q)
        q_centered = mx.sqrt(mx.maximum(qq - 2.0 * qm + on["mm"], 0.0))
        denominator = on["key_centered"] * q_centered
        sims = mx.where(denominator > _DEGENERATE,
                        (kq - on["km"] - qm + on["mm"]) / mx.maximum(denominator, _DEGENERATE), -1.0)
        vocabulary = logits.shape[-1]
        ids = on["token_ids"]
        sims = mx.where((ids >= 0) & (ids < vocabulary), sims, -1.0)
        k = min(self.k, on["n"])
        nearest = mx.argpartition(-sims, k - 1)[:k] if k < on["n"] else mx.arange(on["n"])
        near_sims = sims[nearest]
        best = mx.max(near_sims)
        first = nearest[mx.argmax(near_sims)]
        gate = on["gate"]
        fires = (q_centered > _DEGENERATE) & (best >= gate)
        last_fired = self.last_fired if self.last_fired is not None else mx.array(-1)
        fires = fires & (first != last_fired)
        lam = self.base_lam * ((best - gate) / max(1e-6, 1.0 - gate)) * (0.6 + 0.8 * self.fe)
        lam = mx.clip(mx.minimum(mx.minimum(lam, self.max_lam), 0.9), 0.0, on["max_lambda"])
        # The kNN-LM distribution over the neighbours above the gate.
        distance = mx.sqrt(mx.maximum(on["key_norms"][nearest] + qq - 2.0 * kq[nearest], 0.0))
        scaled = -distance / (max(1e-6, self.temperature) * on["dist_scale"])
        weights = on["weights"][nearest]
        weights = mx.where(mx.sum(weights) > 0, weights, mx.ones_like(weights))
        mass = mx.exp(scaled - mx.max(scaled)) * weights * (near_sims >= gate)
        total = mx.sum(mass)
        fires = fires & (total > 0) & (lam > 1e-6)
        lam = mx.where(fires, lam, 0.0)
        # The entry stored for this very context decides the token; any other only informs it
        # (NonParametricMemory.holds_this_context).
        tolerance = on.get("exact_tolerance")
        chosen = on["token_ids"][first]
        exact = mx.array(False)
        if tolerance is not None:
            exact = (
                (q_centered > _DEGENERATE) & (best >= gate) & (best >= 1.0 - float(tolerance))
                & (chosen >= 0) & (chosen < vocabulary) & (first != last_fired)
            )
        ids = on["token_ids"][nearest]
        p_knn = mx.zeros((vocabulary,), dtype=mx.float32).at[mx.clip(ids, 0, vocabulary - 1)].add(
            mx.where(ids < vocabulary, mass / mx.maximum(total, 1e-30), 0.0))
        raw = logits.astype(mx.float32)
        normaliser = mx.logsumexp(raw, axis=-1, keepdims=True)
        blended = mx.logaddexp(mx.log(1.0 - lam) + raw - normaliser, mx.log(lam) + mx.log(p_knn).reshape(raw.shape))
        moved = fires | exact
        self.last_fired = mx.where(moved, first, last_fired)
        self.queries.append(q)
        self.fired.append(moved)
        one_entry = mx.zeros((vocabulary,), dtype=mx.float32).at[mx.clip(chosen, 0, vocabulary - 1)].add(1.0)
        decided = mx.log(mx.maximum(one_entry, 1e-30)).reshape(raw.shape) + normaliser
        # Where it fires, the blend at the scale of the model's own logits; where it does not, those logits untouched,
        # for whatever processes them next (a repetition penalty treats a positive logit and a negative one apart).
        return mx.where(exact, decided, mx.where(fires, blended + normaliser, raw)).astype(logits.dtype)

    def processor(self, tap: Any) -> Any:
        """The logits processor for a generation, reading ``tap.last_hidden``."""
        return lambda tokens, logits: self(tokens, logits, hidden=getattr(tap, "last_hidden", None), of_a_pass=getattr(tap, "of_a_pass", None))

    def given_back(self) -> None:
        """The reply's queries into the store's mean, and how many tokens recall moved, once the reply has ended."""
        import mlx.core as mx

        if not self.queries:
            return
        try:
            queries = mx.stack(self.queries)
            fired = mx.stack(self.fired)
            mx.eval(queries, fired)
            moved = int(np.asarray(fired).sum())
            self.memory.took_queries(np.asarray(queries), interpolated=moved, fallthrough=len(self.queries) - moved)
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("a reply's queries were not given back to the store: %s", exc)
        self.queries, self.fired, self._pass = [], [], None
