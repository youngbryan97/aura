from core.cognition.interpretation_inquiry_policy import minimum_inquiry_plan
from core.cognition.relational_generalization import Interpretation, RelationalGeneralizer
from core.reasoning.observation_separation import minimum_observation_plan


def test_minimax_can_choose_a_better_first_question_than_the_widest_immediate_split():
    names = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
    facts = ("a", "b", "c", "d", "e", "f")
    masks = (120, 106, 92, 7, 67, 235)
    readings = tuple(Interpretation(name, believed_facts=tuple(
        (fact, bool(mask & (1 << index))) for fact, mask in zip(facts, masks, strict=True)
    )) for index, name in enumerate(names))
    generalizer = RelationalGeneralizer()
    leading = generalizer.plan_discrimination(readings, observations={})
    assert leading[0].proposition == "a" and leading[0].remaining_if == (4, 4)
    policy = minimum_inquiry_plan(names, leading)
    assert policy.status == "bounded_strategy"
    assert policy.first_proposition == "b"
    assert policy.worst_case_observations == 3

    for answer in (False, True):
        observations = {"b": (answer, "observed result")}
        audits = generalizer.scrutinize(readings, observations=observations)
        remaining = tuple(audit.hypothesis for audit in audits if not audit.contradicted)
        inquiries = generalizer.plan_discrimination(readings, observations=observations)
        continued = minimum_inquiry_plan(remaining, inquiries)
        assert continued.worst_case_observations == 2


def test_an_unconstrained_reading_survives_both_actions_and_prevents_certainty():
    readings = (
        Interpretation("left", believed_facts=(("moved", True),)),
        Interpretation("right", believed_facts=(("moved", False),)),
        Interpretation("uncertain"),
    )
    questions = RelationalGeneralizer().plan_discrimination(readings, observations={})
    assert questions[0].remaining_if == (2, 2)
    policy = minimum_inquiry_plan(tuple(row.hypothesis for row in readings), questions)
    assert policy.status == "unresolved"
    assert policy.first_proposition is None and policy.worst_case_observations is None


def test_shared_planner_accepts_multiple_measured_outcomes_from_one_instrument():
    plan = minimum_observation_plan(6, ((0b000011, 0b001100, 0b110000), (0b010101, 0b101010)))
    assert plan.status == "bounded_strategy"
    assert plan.first == 0
    assert plan.worst_case_observations == 2
