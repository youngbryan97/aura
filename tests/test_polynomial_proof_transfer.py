from fractions import Fraction
from itertools import permutations

from core.cognition import stated_polynomials
from core.reasoning.polynomial_consequence import verifies_polynomial_value
from core.reasoning.polynomial_proof_transfer import transfer_polynomial_proof
from core.reasoning.relational_correspondence import exact_correspondences


def test_fixed_predicates_allow_renaming_operands_but_keep_relation_meanings():
    source = [("earlier", ("red", "blue")), ("observed", ("blue",))]
    relay = [("earlier", ("green", "gray")), ("observed", ("gray",))]
    wrong = [("later", ("green", "gray")), ("observed", ("gray",))]
    assert exact_correspondences(source, relay, fixed_predicates=True).mappings[0].objects == {
        "red": "green", "blue": "gray",
    }
    assert exact_correspondences(source, wrong).mappings
    assert not exact_correspondences(source, wrong, fixed_predicates=True).mappings


def test_reordered_renamed_statements_keep_a_witness_and_its_exact_identity(monkeypatch):
    previous = stated_polynomials.asked_about_polynomials("x=2. y=7. Find x^2-y.")
    assert previous and previous.derivation

    def do_not_solve_again(*args, **kwargs):
        raise AssertionError("an exact correspondence should avoid a second elimination")

    monkeypatch.setattr(stated_polynomials, "prove_polynomial_value", do_not_solve_again)
    later = stated_polynomials.asked_about_polynomials("v=7. u=2. Evaluate u^2-v.", prior=previous.derivation)
    assert later and later.derivation and later.answers[0][1] == "-3"
    assert later.certificate["correspondence"] == {"axes": [1, 0], "premises": [1, 0]}
    assert "v = 7, u = 2" in later.how
    assert verifies_polynomial_value(later.derivation.premises, later.derivation.target, later.derivation.proof)


def test_each_permutation_rechecks_its_proof_and_rejects_a_changed_quantity():
    source = stated_polynomials.asked_about_polynomials("a=3. b=4. c=7. Find a^2-b*c.").derivation
    for order in permutations(range(3)):
        rows = tuple({tuple(term[i] for i in order): value for term, value in row.items()}
                     for row in reversed(source.premises))
        target = {tuple(term[i] for i in order): value for term, value in source.target.items()}
        restored = transfer_polynomial_proof(source, rows, target)
        assert restored and restored.proof.value == Fraction(-19)
        assert verifies_polynomial_value(rows, target, restored.proof)
        assert not transfer_polynomial_proof(source, rows, {**target, (0, 0, 0): 1})
        assert not transfer_polynomial_proof(source, (*rows[:2], {(0, 0, 0): 1}), target)


def test_same_conversation_followup_tries_the_previously_checked_derivation(monkeypatch):
    from core.cognition.question_continuation import continue_question

    prove = stated_polynomials.prove_polynomial_value
    calls = []

    def count(*args):
        calls.append(args)
        return prove(*args)

    monkeypatch.setattr(stated_polynomials, "prove_polynomial_value", count)
    next_turn = continue_question("x=2. y=7. Find x^2-y.", "What is x^2-y?")
    assert next_turn == "x=2. y=7. What is x^2-y?"
    assert len(calls) == 1
