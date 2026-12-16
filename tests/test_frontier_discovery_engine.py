"""Tests for the Frontier Discovery Engine and its live, causal, governed wiring.

The engine's whole claim to soundness is that it never asserts the unverified. These
tests pin that contract: exact proofs are PROVEN, false laws are REFUTED with a real
counterexample, unformalizable claims are CONJECTURE (and the rendered text never
asserts them), survivors are committed into the belief substrate, governance can veto,
and the safe parser cannot be tricked into running code.
"""
from __future__ import annotations

import asyncio
import os
import tempfile

import pytest

from core.discovery.frontier_discovery_engine import (
    EpistemicStatus,
    FrontierDiscoveryEngine,
    get_frontier_discovery_engine,
)


@pytest.fixture
def engine(tmp_path):
    """A hermetic engine: temp KB, commit disabled (no belief-substrate side effects)."""
    return FrontierDiscoveryEngine(
        db_path=str(tmp_path / "fde.db"), commit_enabled=False, default_max_time_s=4.0
    )


# ── epistemic discipline: the assertion gate ────────────────────────────────
def test_true_modular_law_is_proven(engine):
    r = engine.assess_claim("Is n^5 - n divisible by 30 for all integers n?")
    v = r["verdict"]
    assert v["status"] == EpistemicStatus.PROVEN.value
    assert v["exhaustive"] is True
    assert "Proven" in r["rendered"]


def test_false_law_is_refuted_with_counterexample(engine):
    r = engine.assess_claim("is n^5 - n divisible by 7")
    v = r["verdict"]
    assert v["status"] == EpistemicStatus.REFUTED.value
    # n=2: 2^5 - 2 = 30, 30 % 7 == 2 != 0 — a real counterexample.
    assert v["counterexample"] == 2
    assert "Refuted" in r["rendered"]


def test_claim_assessment_retains_all_coordinates_of_a_named_lattice_counterexample(engine):
    expression = "(stock^2 - stock) * (boxes^2 - boxes)"
    claim = f"Is {expression} divisible by 4 for all integers stock and boxes?"
    verdict = engine.assess_claim(claim)["verdict"]
    assert verdict["status"] == "proven" and verdict["exhaustive"] is True
    assert "independent factors" in verdict["falsification_plan"]

    result = engine.assess_claim(claim.replace("divisible by 4", "divisible by 8"))
    verdict = result["verdict"]
    assert verdict["status"] == "refuted" and verdict["counterexample"] == {"stock": 2, "boxes": 2}
    assert "stock=2, boxes=2" in result["rendered"]
    assert engine.assess_claim(claim.replace(" and boxes", ""))["verdict"]["status"] == "conjecture"


def test_congruence_phrasing_is_parsed_and_proven(engine):
    r = engine.assess_claim("n^3 ≡ n (mod 6)")
    assert r["verdict"]["status"] == EpistemicStatus.PROVEN.value


def test_unformalizable_claim_is_conjecture_and_never_asserted(engine):
    r = engine.assess_claim("dark matter is made of axions")
    v = r["verdict"]
    assert v["status"] == EpistemicStatus.CONJECTURE.value
    # The cardinal rule: an unverified claim is NEVER phrased as fact.
    rendered = r["rendered"].lower()
    assert "not asserting" in rendered
    assert "conjecture" in rendered


def test_render_distinguishes_supported_from_proven():
    proven = FrontierDiscoveryEngine.render(
        _mk(EpistemicStatus.PROVEN, "n^3 ≡ n (mod 6)", exhaustive=True, trials=6)
    )
    supported = FrontierDiscoveryEngine.render(
        _mk(EpistemicStatus.SUPPORTED, "a_n = n*n", trials=10)
    )
    assert "Proven" in proven
    assert "NOT a proof" in supported and "supported" in supported.lower()


# ── safe parser cannot be tricked into running code ─────────────────────────
@pytest.mark.parametrize(
    "payload",
    ["__import__('os').system('echo x')", "n.__class__", "open('x')", "n + foo", "eval('1')"],
)
def test_safe_poly_parser_rejects_code(payload):
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    assert compile_open_integer_expression(payload, scope=("n",)) is None


def test_safe_poly_parser_accepts_real_polynomial():
    from core.cognition.the_floor_she_stands_on import run
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    compiled = compile_open_integer_expression("n**5 - n", scope=("n",))
    assert compiled is not None
    assert run(compiled.code, (2,)) == 30 and run(compiled.code, (3,)) == 240


def test_huge_modulus_uses_the_polynomial_degree_and_only_the_complete_claim(engine):
    factor = 10**84
    query = f"Is {factor}*(n^5 - n) divisible by {30 * factor} for all integers n?"
    outcome = engine.assess_claim(query)["verdict"]
    assert outcome["status"] == "proven"
    assert outcome["trials"] == 6
    for compound in (
        f"{factor}*(n^5-n) is divisible by {30 * factor} and n is even",
        "A claim in the book says n^3 - n is divisible by 6",
        "Is n^3 - n divisible by 6 for positive integers below 10?",
    ):
        assert engine.assess_claim(compound)["verdict"]["status"] == "conjecture"


def test_sparse_multivariate_congruence_and_checked_counterexample():
    from core.cognition.floor_polynomial_congruence import prove_polynomial_divisibility
    from core.cognition.the_floor_she_stands_on import _Meter, run
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    def proof(expression, divisor, *, fuel=10_000):
        program = compile_open_integer_expression(expression, scope=("x", "y"))
        assert program is not None
        return program, prove_polynomial_divisibility(program, divisor, meter=_Meter(fuel, integer_bits=2048))

    _, closed = proof("x**3 - x + y**3 - y", 6)
    assert closed.status == "proved" and closed.checked == 5
    program, refuted = proof("x*(x-1) + y", 2)
    assignment = dict(refuted.counterexample)
    assert refuted.status == "refuted" and run(program.code, (assignment["y"], assignment["x"])) % 2 == 1
    assert proof("x % 5 - x", 3)[1].status == "unresolved"
    assert proof("x**40 * y**40", 3, fuel=1)[1].status == "unresolved"


def test_one_lattice_divisor_covers_multiple_moduli_and_signed_inputs():
    from math import gcd

    from core.cognition.floor_polynomial_congruence import fixed_polynomial_divisor
    from core.cognition.the_floor_she_stands_on import _Meter
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    def fixed(expression, budget=10_000):
        program = compile_open_integer_expression(expression, scope=("x", "y"))
        assert program is not None
        return fixed_polynomial_divisor(program, meter=_Meter(budget, integer_bits=512))

    exact = fixed("x*(x-1)*y*(y-1)")
    assert exact is not None and exact.divisor == 4 and exact.checked == 3
    interleaved = fixed("x*y*(x-1)*(y-1)")
    assert interleaved is not None and interleaved.divisor == 4 and interleaved.checked == 3
    assert interleaved.counterexample(3) == (2, 2)
    assert exact.counterexample(2) is None and exact.counterexample(3) == (2, 2)
    assert gcd(*(x * (x - 1) * y * (y - 1) for x in range(-5, 6) for y in range(-5, 6))) == exact.divisor
    zero = fixed("x*y-y*x")
    assert zero is not None and zero.divisor == 0 and zero.checked == 0
    unit = fixed("x**20+y**20+1")
    assert unit is not None and unit.divisor == 1 and unit.checked == 1
    assert fixed("x*y-y*x", budget=1) is None
    assert fixed("x % 3 + y") is None


def test_structured_candidates_reuse_the_floor_divisor_witness(engine, monkeypatch):
    def repeat(_predicate, _cases, *, exhaustive):
        raise AssertionError("a certified divisor attempted another residue scan")

    monkeypatch.setattr(engine._falsifier, "test", repeat)
    families = {
        "polynomial_divisibility": engine._polynomial_divisibility_candidates(),
        "modular_identity": engine._modular_identity_candidates(),
    }
    for domain, candidates in families.items():
        for candidate in candidates:
            closed = engine._check_candidate(domain, candidate)
            if all(candidate.predicate(n) for n in candidate.cases):
                assert closed.status is EpistemicStatus.PROVEN
            else:
                assert closed.status is EpistemicStatus.REFUTED
                assert closed.counterexample is not None and not candidate.predicate(closed.counterexample)


# ── the closed discovery loop ────────────────────────────────────────────────
def test_discovery_cycle_proves_real_modular_identities(engine):
    report = engine.run_discovery_cycle(max_time_s=4.0).to_dict()
    statements = {c["statement"] for c in report["proven"]}
    # These are genuine theorems the engine rediscovers by exhaustive residue checking.
    assert "For every integer n, n^3 ≡ n (mod 6)." in statements
    assert "For every integer n, n^5 ≡ n (mod 30)." in statements
    assert report["refuted"] > 0  # it actually kills false candidates, not just confirms
    assert all(c["exhaustive"] for c in report["proven"])


def test_discovery_cycle_is_bounded(engine):
    import time

    start = time.monotonic()
    engine.run_discovery_cycle(max_time_s=1.0)
    assert time.monotonic() - start < 8.0  # generous CI headroom; must not run away


def test_discovery_dedups_across_cycles(engine):
    first = engine.run_discovery_cycle(max_time_s=4.0)
    assert first.proven
    later = engine.run_discovery_cycle(max_time_s=4.0)
    assert {c.statement for c in first.proven}.isdisjoint(c.statement for c in later.proven)
    assert first.refuted > 0 and later.known_refutations == first.refuted
    exhausted = engine.run_discovery_cycle(max_time_s=4.0)
    assert exhausted.candidates_examined == 0
    assert not exhausted.proven and not exhausted.supported
    assert {d["statement"] for d in engine.knowledge(limit=100)} >= {c.statement for c in first.proven}


def test_frontier_advances_across_families_and_fresh_process_instances(tmp_path):
    path = str(tmp_path / "frontier.db")
    first = FrontierDiscoveryEngine(db_path=path, commit_enabled=False, max_candidates=3)
    report = first.run_discovery_cycle()
    assert report.candidates_examined == 3 and report.refuted == 1
    assert {law.domain for law in report.proven} == {"modular_identity", "polynomial_divisibility"}

    reopened = FrontierDiscoveryEngine(db_path=path, commit_enabled=False, max_candidates=3)
    resumed = reopened.run_discovery_cycle()
    assert resumed.candidates_examined == 3
    assert resumed.not_novel == 2 and resumed.known_refutations == 1
    assert {law.formal_form for law in report.proven}.isdisjoint(law.formal_form for law in resumed.proven)


def test_a_failed_predicate_is_unresolved_without_a_counterexample():
    from core.discovery.frontier_discovery_engine import ExactFalsifier

    def predicate(n):
        return 2 // n == 2

    verdict = ExactFalsifier().test(predicate, (1, 0, 2), exhaustive=True)
    assert verdict.status is EpistemicStatus.CONJECTURE
    assert verdict.counterexample is None and verdict.trials == 1


def test_existing_user_proof_does_not_block_autonomous_retention(tmp_path):
    import sqlite3

    path = str(tmp_path / "frontier.db")
    statement = "For every integer n, 30 divides n^5 - n."
    formal = "(n^5 - n) % 30 == 0  ∀ n"
    with sqlite3.connect(path) as old:
        old.execute(
            """CREATE TABLE discoveries (
                id TEXT PRIMARY KEY, statement TEXT NOT NULL UNIQUE, domain TEXT NOT NULL,
                formal_form TEXT NOT NULL, status TEXT NOT NULL, confidence REAL NOT NULL,
                trials INTEGER NOT NULL, exhaustive INTEGER NOT NULL, provenance TEXT NOT NULL,
                receipt_id TEXT, created_at REAL NOT NULL
            )"""
        )
        old.execute("INSERT INTO discoveries VALUES (?, ?, 'user_claim', ?, 'proven', "
                    "0.97, 6, 1, 'user', NULL, 1)", ("disc-original", statement, formal))
    engine = FrontierDiscoveryEngine(db_path=path, commit_enabled=False, max_candidates=600)
    first = engine.run_discovery_cycle()
    assert any(claim.formal_form == formal for claim in first.proven)
    assert "proof_storage_unavailable" not in first.notes

    reopened = FrontierDiscoveryEngine(db_path=path, commit_enabled=False, max_candidates=600)
    second = reopened.run_discovery_cycle()
    assert second.candidates_examined == 0 and not second.proven
    with sqlite3.connect(path) as restored:
        rows = restored.execute("SELECT domain, provenance FROM discoveries WHERE statement=? ORDER BY domain",
                                (statement,)).fetchall()
    assert rows == [("polynomial_divisibility", "structured"), ("user_claim", "user")]


@pytest.mark.parametrize("already_observed", [False, True])
def test_rechecks_retained_proof_and_recovers_legacy_scientific_projection(tmp_path, monkeypatch, already_observed):
    import json
    import sqlite3

    from core.cognition import outcome_ledger
    from core.cognition.scientific_engine import ScientificEngine

    frontier = str(tmp_path / "fde.db")
    hypotheses = str(tmp_path / "science.db")
    outcomes = str(tmp_path / "outcomes.db")
    engine = FrontierDiscoveryEngine(db_path=frontier, commit_enabled=False, max_candidates=1)
    proof, = engine.run_discovery_cycle().proven
    ledger = outcome_ledger.OutcomeLedger(db_path=outcomes)
    monkeypatch.setattr(outcome_ledger, "_ledger", ledger)
    monkeypatch.setattr(ledger, "_distribute_credit", lambda _: None)
    science = ScientificEngine(db_path=hypotheses)
    hyp = science.form_hypothesis(proof.statement, predicted_observable="verifier_holds", expected=1.0)
    legacy = science.run_experiment(hyp)
    note = "frontier_discovery:modular_identity"
    assert legacy and ledger.resolve(legacy, 1.0, note=note) is not None
    with sqlite3.connect(outcomes) as db:
        db.execute("UPDATE outcome_receipts SET context_json=? WHERE receipt_id=?",
                   (json.dumps({"predicted_observable": "verifier_holds", "notes": [note]}), legacy))
    if already_observed:
        with sqlite3.connect(hypotheses) as db:
            db.execute("UPDATE hypotheses SET trials=1,supports=1,evidence_json=? WHERE hypothesis_id=?",
                       (json.dumps([{"observed": 1.0, "expected": 1.0, "note": note}]), hyp))

    engine = FrontierDiscoveryEngine(db_path=frontier, scientific_engine=science, max_candidates=1)
    recovered = engine.run_discovery_cycle()
    assert recovered.commitments_recovered == 1
    observed = science.get(hyp)
    assert observed is not None and observed.trials == 1
    assert (observed.receipt_id == legacy) is already_observed
    assert observed.evidence[0]["receipt_id"] == observed.receipt_id
    with sqlite3.connect(frontier) as db:
        assert db.execute("SELECT receipt_id FROM discoveries WHERE statement=?", (proof.statement,)).fetchone()[0]

    reopened = ScientificEngine(db_path=hypotheses)
    receipt = reopened.record_verified_observation(
        proof.statement, prior_confidence=0.97, note=note,
    )
    assert receipt == observed.receipt_id and reopened.get(hyp).trials == 1


# ── integer-sequence law discovery (SUPPORTED only — finite data is no proof) ─
def test_sequence_law_finds_squares(engine):
    c = engine.discover_sequence_law([i * i for i in range(10)])
    assert c is not None
    assert c.status is EpistemicStatus.SUPPORTED  # never PROVEN from finite terms
    assert "n" in c.formal_form  # closed form is expressed in n, not SafeExpression's 'a'


def test_sequence_law_returns_none_when_no_closed_form(engine):
    # A deliberately irregular sequence the bounded GA should not perfectly fit.
    c = engine.discover_sequence_law([2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
    assert c is None or c.status is EpistemicStatus.SUPPORTED


# ── causal commit into the mind (ScientificEngine / world_state) ─────────────
class _FakeSci:
    """Captures the hypothesis→experiment→observe calls the engine makes."""

    def __init__(self):
        self.formed = []
        self.experiments = []
        self.observed = []

    def form_hypothesis(self, claim, *, predicted_observable, expected, prior_confidence):
        self.formed.append((claim, predicted_observable, expected, prior_confidence))
        return f"hyp-{len(self.formed)}"

    def run_experiment(self, hyp_id, **kw):
        self.experiments.append(hyp_id)
        return f"rcpt-{hyp_id}"

    def observe(self, hyp_id, observed, note="", *, experiment_id):
        assert experiment_id == f"rcpt-{hyp_id}"
        self.observed.append((hyp_id, observed, note))
        return hyp_id

    def record_verified_observation(self, claim, *, prior_confidence, note):
        hyp_id = self.form_hypothesis(
            claim, predicted_observable="verifier_holds", expected=1.0, prior_confidence=prior_confidence,
        )
        experiment = self.run_experiment(hyp_id)
        return experiment if self.observe(hyp_id, 1.0, note=note, experiment_id=experiment) else None


def test_proven_law_commits_into_belief_substrate(tmp_path):
    sci = _FakeSci()
    eng = FrontierDiscoveryEngine(
        db_path=str(tmp_path / "fde.db"), commit_enabled=True, scientific_engine=sci
    )
    r = eng.assess_claim("Is n^5 - n divisible by 30 for all integers n?")
    assert r["verdict"]["status"] == EpistemicStatus.PROVEN.value
    assert r["verdict"]["committed"] is True
    # The causal chain actually fired into the (fake) ScientificEngine.
    assert len(sci.formed) == 1
    assert sci.experiments == ["hyp-1"]
    assert sci.observed and sci.observed[0][1] == 1.0  # proof => observed pass-rate 1.0


def test_governance_veto_blocks_commit(tmp_path):
    sci = _FakeSci()
    eng = FrontierDiscoveryEngine(
        db_path=str(tmp_path / "fde.db"),
        commit_enabled=True,
        scientific_engine=sci,
        will_decide_fn=lambda payload: {"approved": False},
    )
    r = eng.assess_claim("Is n^5 - n divisible by 30 for all integers n?")
    assert r["verdict"]["status"] == EpistemicStatus.PROVEN.value
    assert r["verdict"]["committed"] is False
    assert sci.formed == []  # veto means nothing was written to belief


def test_samples_and_unavailable_authorization_add_no_scientific_observation(tmp_path):
    from core.discovery.frontier_discovery_engine import DiscoveryReport

    def unnamed(_):
        return {}

    sci = _FakeSci()
    engine = FrontierDiscoveryEngine(
        db_path=str(tmp_path / "fde.db"), commit_enabled=True, scientific_engine=sci, will_decide_fn=unnamed,
    )
    sample = engine._evaluate_candidate(
        statement="An unbounded claim only tried on three samples", formal_form="P(n)", predicate=lambda n: n < 3,
        cases=range(3), exhaustive=False, domain="user_claim", provenance="test", falsification_plan="try another n",
    )
    report = DiscoveryReport(0, 1, 1)
    engine._record_discovery(sample, report)
    assert sample in report.supported and not sample.committed
    result = engine.assess_claim("n^3 ≡ n (mod 6)")["verdict"]
    assert result["status"] == "proven" and not result["committed"]
    assert not sci.formed and not sci.observed


def test_refuted_law_never_commits(tmp_path):
    sci = _FakeSci()
    eng = FrontierDiscoveryEngine(
        db_path=str(tmp_path / "fde.db"), commit_enabled=True, scientific_engine=sci
    )
    eng.assess_claim("is n^2 - n divisible by 5")  # false (n=3: 6, 6%5=1)
    assert sci.formed == []


# ── singleton + container registration ───────────────────────────────────────
def test_singleton_and_container_registration():
    eng = get_frontier_discovery_engine()
    assert get_frontier_discovery_engine() is eng
    from core.container import ServiceContainer

    assert ServiceContainer.has(FrontierDiscoveryEngine.SERVICE_NAME)


def test_a_cleared_container_gets_the_engine_back():
    """Registration used to happen once, beside construction.

    So a container cleared afterwards lost the service name for the rest of
    the process while the engine went on existing, and every lookup failed on
    an object that was right there. This test failed inside a chunk and passed
    alone, which is what that shape looks like from outside.
    """
    from core.container import ServiceContainer

    engine = get_frontier_discovery_engine()
    ServiceContainer.clear()
    assert not ServiceContainer.has(FrontierDiscoveryEngine.SERVICE_NAME)

    again = get_frontier_discovery_engine()
    assert again is engine, "clearing the container must not build a second engine"
    assert ServiceContainer.has(FrontierDiscoveryEngine.SERVICE_NAME)


# ── response-lane wiring (live, causal) ──────────────────────────────────────
async def test_response_lane_routes_discovery_question():
    from core.brain.reasoning_strategies import ReasoningStrategies, StrategyResult

    async def _gen(*_a, **_k):
        return ""

    rs = ReasoningStrategies(_gen)
    assert rs._should_discover("is n^5 - n divisible by 30 for all n") is True
    assert rs._should_discover("what's the weather today") is False

    result = await rs._try_discovery("is n^5 - n divisible by 30 for all n")
    assert isinstance(result, StrategyResult)
    assert result.metadata.get("frontier_discovery") is True
    assert result.metadata.get("epistemic_status") == EpistemicStatus.PROVEN.value
    assert "Proven" in result.content


async def test_response_lane_ignores_non_discovery_question():
    from core.brain.reasoning_strategies import ReasoningStrategies

    async def _gen(*_a, **_k):
        return ""

    rs = ReasoningStrategies(_gen)
    assert await rs._try_discovery("tell me a joke") is None


# ── autonomous-loop wiring (live runtime driver) ─────────────────────────────
async def test_autonomous_loop_runs_discovery_tick(tmp_path, monkeypatch):
    import core.discovery.frontier_discovery_engine as fde_mod
    from core.autonomy.autonomous_initiative_loop import AutonomousInitiativeLoop

    # Methods exist and are coroutines; the idle lane has an executable runtime path.
    assert asyncio.iscoroutinefunction(AutonomousInitiativeLoop._discovery_loop)
    assert asyncio.iscoroutinefunction(AutonomousInitiativeLoop._run_discovery_cycle_once)

    fresh = FrontierDiscoveryEngine(db_path=str(tmp_path / "loop.db"), commit_enabled=False)
    monkeypatch.setattr(fde_mod, "get_frontier_discovery_engine", lambda **kw: fresh)

    loop = AutonomousInitiativeLoop(orchestrator=None)
    sentinel = object()
    loop._discovery_task = sentinel
    assert sentinel in loop._core_tasks()  # _core_tasks actually returns the discovery slot

    feed: list = []
    monkeypatch.setattr(loop, "_emit_feed", lambda *a, **k: feed.append((a, k)), raising=False)
    visible = []
    monkeypatch.setattr(loop, "_queue_visible_update", visible.append, raising=False)

    await loop._run_discovery_cycle_once()
    assert any(k.get("category") == "Discovery" for _a, k in feed), feed
    assert "added 0 law(s) to belief" in feed[0][0][1]
    assert visible == []


# ── helpers ──────────────────────────────────────────────────────────────────
def _mk(status, statement, *, exhaustive=False, trials=0):
    from core.discovery.frontier_discovery_engine import Conjecture

    return Conjecture(
        statement=statement, domain="modular_identity", formal_form="", status=status,
        confidence=0.9, trials=trials, exhaustive=exhaustive,
        falsification_plan="checking all residues mod 6",
    )
