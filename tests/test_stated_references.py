"""Check joins across independently authored passages and quoted labels."""

import pytest

from core.cognition.stated_references import asked_from_stated_relations

pytestmark = pytest.mark.usefixtures("grammars_loaded")

FILMS = (
    'Kara directed “Winter? Again!”. Leo wrote “Winter? Again!”. '
    'Noa wrote “Cable”. Kara directed “Cable”. Leo wrote “Release!”.'
)


@pytest.mark.parametrize(("wording", "answer"), [
    (FILMS + " Which titles did Kara direct and Leo write?", "Winter? Again!"),
    (FILMS + " Who wrote the title that Kara directed?", "Leo, Noa"),
    (FILMS + " What did Kara write and Leo direct?", "No match in the stated relationships."),
    ('“Old Bell” was restored by Mei. Omar painted “Old Bell”. Mei restored “Fuse Box”. '
     'What did Mei restore and Omar paint?', "Old Bell"),
    ('Ari performed in “Light Shift”. Mateo directed “Light Shift”. Mateo directed “Relay”. '
     'What did Mateo direct and Ari perform in?', "Light Shift"),
    ('Who reviewed the item that Rina assembled? Sam reviewed “Cable”. Rina assembled “Cable”. '
     'Pavel reviewed “Glass”.', "Sam"),
    ('“Harbour Line” is a film. Nila directed “Harbour Line”. Ari wrote “Harbour Line”. '
     'Which films did Nila direct and Ari write?', "Harbour Line"),
    ('“Relay Kit” is a device. Nila assembled “Relay Kit”. Ari tested “Relay Kit”. '
     'Who tested the device that Nila assembled?', "Ari"),
    ('“North Module” is a device. Rina inspected “North Module”. “North Module” was repaired by Lev. '
     'Lev repaired “South Module”. Which devices were inspected by Rina and repaired by Lev?', "North Module"),
    ('“North Module” is a device. Rina inspected “North Module”. “North Module” was repaired by Lev. '
     'Lev repaired “South Module”. Which devices did Lev repair and Rina inspect?', "North Module"),
    ('Eli labeled “North Mark” and sealed “North Mark”. '
     'Eli labeled “East Mark” and Rae sealed “East Mark”. What did Eli label and Eli seal?', "North Mark"),
    ('“Ridge A” is a specimen. Nara labeled “Ridge A”. Keo rinsed “Ridge A”. Leda recorded “Ridge A”. '
     'Nara labeled “Ridge B”. Keo rinsed “Ridge B”. '
     'Which specimens did Nara label, Keo rinse and Leda record?', "Ridge A"),
])
def test_the_answer_requires_both_stated_relationships(wording, answer):
    read = asked_from_stated_relations(wording)
    (span, value), = read.answers
    assert value == answer and wording[slice(*span)].endswith("?")


def test_each_join_answer_can_cite_the_independent_source_statements():
    from core.cognition.whole_question_problem import work_whole_question

    question = FILMS + " Which titles did Kara direct and Leo write?"
    result = work_whole_question({"text": question})
    proof, = result[-1]["source_support"]
    assert proof["answer"] == "Winter? Again!"
    assert [question[a:b].strip() for a, b in proof["spans"]] == [
        'Kara directed “Winter? Again!”.', 'Leo wrote “Winter? Again!”.',
    ]


@pytest.mark.parametrize("constraint", [
    'Except “Cable”.',
    'Exclude “Cable” from the results.',
    'Omit “Cable” from the answer.',
])
def test_an_answer_scope_fragment_compiles_to_a_distinctness_constraint(constraint):
    wording = FILMS + " What did Kara direct? " + constraint
    read = asked_from_stated_relations(wording)
    assert read is not None and read.answers[0][1] == "Winter? Again!"
    shown, spans = read.source_support[0]
    assert shown == "Winter? Again!"
    assert [wording[a:b].strip() for a, b in spans] == [
        'Kara directed “Winter? Again!”.', constraint,
    ]


@pytest.mark.parametrize("constraint", [
    'Omit “Cable” from my notes.',
    'Do not exclude “Cable”.',
    'Exclude “a resource no one mentioned”.',
    'Could Kara exclude “Cable”?',
])
def test_a_fragment_cannot_change_the_answer_without_binding_to_the_current_question(constraint):
    assert asked_from_stated_relations(FILMS + " What did Kara direct? " + constraint) is None


@pytest.mark.parametrize(("actors", "verbs", "past", "labels"), [
    (("Sena", "Miro"), ("braze", "polish"), ("brazed", "polished"), ("Cap Q", "Cut R")),
    (("Rafa", "Wen"), ("acquire", "exhibit"), ("acquired", "exhibited"), ("print M", "study P")),
    (("Ira", "Zia"), ("harvest", "measure"), ("harvested", "measured"), ("basket L", "bunch T")),
])
def test_voice_reordering_and_new_vocabulary_preserve_the_same_relation(actors, verbs, past, labels):
    first, second = actors
    one, two = verbs
    done, checked = past
    common, decoy = labels
    facts = [
        f'{first} {done} "{common}".',
        f'"{common}" was {checked} by {second}.',
        f'{second} {checked} "{decoy}".',
    ]
    active = f"What did {first} {one} and {second} {two}?"
    passive = f"What was {checked} by {second} and {done} by {first}?"
    for text in (" ".join([*facts, active]), " ".join([passive, *facts[::-1]])):
        result = asked_from_stated_relations(text)
        assert result is not None and result.answers[0][1] == common
        support = result.source_support[0][1]
        assert len(support) == 2 and all(common in text[slice(*span)] for span in support)
    reversed_roles = f"{second} {done} \"{common}\". " + " ".join([*facts[1:], active])
    assert asked_from_stated_relations(reversed_roles).answers[0][1] == "No match in the stated relationships."


@pytest.mark.parametrize("wording", [
    FILMS + " Which planets did Kara direct and Leo write?",
    FILMS.replace("Kara directed", "Kara might have directed") + " What did Kara direct and Leo write?",
    FILMS.replace("Leo wrote", "Noa claimed that Leo wrote") + " What did Kara direct and Leo write?",
    FILMS.replace("Leo wrote", "Leo did not write") + " What did Kara direct and Leo write?",
    FILMS + " What did Kara direct and Leo write? Then send the results.",
    FILMS + " What was written or directed by Kara?",
    FILMS + " What was written and directed by Kara?",
    'Who wrote the title that Kara directed?',
])
def test_unread_scope_does_not_become_an_asserted_join(wording):
    assert asked_from_stated_relations(wording) is None
