from itertools import permutations

import pytest

from core.cognition.scale_diagram import ScaleDiagram, checked_scale_comparison, read_written_scale_comparison
from core.cognition.worked_apart import ENGINES, passes_required_replay

ASK = "Could you draw Elm and Bay as circles to scale?"
FIRST = "Elm is 90 mm across."
SECOND = "Bay has a radius of 0.02 m."
GAP = "Their centers are 10 cm apart."


def test_fragment_order_does_not_change_the_graph_or_bind_radius_as_diameter():
    for clauses in permutations((FIRST, SECOND, GAP, ASK)):
        raw = read_written_scale_comparison(" ".join(clauses))
        assert raw == {"names": ["Elm", "Bay"], "size_units": ["mm", "m"],
                       "radii": ["45", "1/50"], "separation": "10", "unit": "cm"}
        _, evidence = checked_scale_comparison(ScaleDiagram.model_validate(raw))
        assert evidence["radii"] == ["9/2", "2"] and evidence["surface_gap"] == "7/2"
        assert [item["label"] for item in evidence["plot"]["series"][:2]] == ["Elm", "Bay"]


def test_repaired_numbers_are_the_only_ones_drawn_and_the_reply_must_replay():
    raw = read_written_scale_comparison(
        "Okay, circle North: radius 3, sorry 4 cm; circle South diameter 2/3 m. "
        "Centre-to-centre distance: 1 m. Plot them to scale."
    )
    inputs = ScaleDiagram.model_validate(raw).model_dump(mode="json")
    answer = ENGINES["scale diagram"](inputs)
    assert answer[-1]["radii"] == ["1/25", "1/3"]
    assert passes_required_replay("scale diagram", inputs, answer)
    inputs["names"].reverse()
    assert not passes_required_replay("scale diagram", inputs, answer)


def test_matching_names_and_order_are_both_required():
    text = "Disc Lynx has a radius of 4 cm. The diameter of Rhea is 30 mm. "
    text += "Rhea and Lynx are 9 cm apart center to center. Show discs Lynx and Rhea to scale."
    given = read_written_scale_comparison(text)
    assert given["names"] == ["Lynx", "Rhea"]
    assert given["radii"] == ["4", "15"]
    assert read_written_scale_comparison(text.replace("Rhea and Lynx are", "Lynx and Ceres are")) is None


@pytest.mark.parametrize(("slot", "other"), [
    (FIRST, "Elm is about 90 mm across."), (SECOND, "Elm has a radius of 0.02 m."),
    (FIRST, "Elm is 90 across."), (FIRST, "Maybe Elm is 9 mm across."),
    (FIRST, "Elm is 5/0 m across."), (SECOND, "Is Bay 2 m across?"),
    (ASK, "Don't show Elm and Bay as circles to scale."), (ASK, "Plot them to scale."),
    (ASK, "Could you draw Elm and Oak as circles to scale?"),
    (GAP, "They are 10 cm apart."), (GAP, "Their edges are 10 cm apart."),
    (GAP, GAP + " And share it."), (GAP, GAP + " " + GAP),
    (ASK, 'She asked “Could you draw Elm and Bay as circles to scale?”'),
])
def test_no_unsupported_inference_or_silently_dropped_work(slot, other):
    text = " ".join([ASK, GAP, FIRST, SECOND]).replace(slot, other)
    assert not read_written_scale_comparison(text)


@pytest.mark.parametrize("gap", ["1 cm", "17 s", "2 mm", "5/0 m"])
def test_invalid_or_incompatible_geometry_cannot_claim_a_picture(gap):
    text = " ".join([ASK, GAP, FIRST, SECOND]).replace("10 cm", gap)
    inputs = ScaleDiagram.model_validate(read_written_scale_comparison(text)).model_dump(mode="json")
    _, _, reply, evidence = ENGINES["scale diagram"](inputs)
    assert evidence == {"status": "unresolved"} and "aura-plot" not in reply


@pytest.mark.parametrize("gap", ["The edge-to-edge gap is 3.5 cm.", "Surface to surface gap: 7/2 cm."])
def test_clearance_and_center_distance_have_distinct_semantics(gap):
    text = " ".join([ASK, GAP, FIRST, SECOND])
    direct = read_written_scale_comparison(text)
    assert direct["separation"] == "10"
    assert read_written_scale_comparison(text.replace(GAP, gap)) == direct
    assert read_written_scale_comparison(text.replace(GAP, gap.replace("cm", "s"))) is None


@pytest.mark.parametrize("opening", ["", "Hey, ", "Well, uh — "])
@pytest.mark.parametrize(("gap", "number"), [
    ("4 cm", "4"), ("4—sorry, 5cm", "5"), ("4.2, I meant 5.3 cm", "5.3"),
])
def test_a_name_after_a_discourse_marker_and_a_corrected_length(opening, gap, number):
    from core.language.formal_clauses import formal_clauses

    text = opening + f"Right has radius 2 cm. Left has radius 1 cm. Centers are {gap} apart. Draw circles Right and Left to scale."
    clauses = formal_clauses(text, limit=4, lengths=True)
    assert text[slice(*clauses[0].span)] == "Right has radius 2 cm"
    if number != "4":
        (start, kept, end), = clauses[2].repairs
        assert text[kept:end] == number and text[start] == "4"
    given = read_written_scale_comparison(text)
    assert given["names"] == ["Right", "Left"] and given["separation"] == number


@pytest.mark.parametrize("replacement", ["5,000cm", "5.3.1cm", "5e2cm", "3 to 8cm", "5cm and delete it"])
def test_a_correction_must_supply_one_complete_length(replacement):
    text = f"Right has radius 2 cm. Left has radius 1 cm. Centers are 4—sorry, {replacement} apart. Draw circles Right and Left to scale."
    assert not read_written_scale_comparison(text)


@pytest.mark.parametrize("request_text", [
    "Hey, show a scale diagram here comparing the sizes of the Moon and Earth, then put their centres at the real average distance on the same scale.",
    "Use their mean separation. Could you plot a scale drawing of Earth and the Moon?",
    "Sketch a to-scale diagram of Earth and Moon and include the average distance.",
])
def test_relative_dimensions_and_actual_placement_are_two_independent_views(request_text):
    from core.cognition.scale_diagram import earth_moon_diagram, earth_moon_view

    view = earth_moon_view(request_text)
    assert view == "both"
    reply, data = earth_moon_diagram(view)
    near, far = data["views"]
    assert near == earth_moon_diagram("size")[1]
    assert far == earth_moon_diagram("distance")[1]
    assert reply.count("```aura-plot") == 2 and "would show" not in reply


def test_the_same_named_pair_grammar_uses_only_the_supplied_dimensions():
    text = "Sketch a scale diagram comparing Elm and Bay. " + " ".join([SECOND, GAP, FIRST])
    assert read_written_scale_comparison(text) == read_written_scale_comparison(" ".join([ASK, FIRST, SECOND, GAP]))


@pytest.mark.parametrize("words", [
    "I joked, ‘Draw a scale diagram of Earth and Moon.’",
    "Don't draw a scale diagram of Earth and Moon.",
    "Show a scale drawing of Earth and Moon, then send it.",
    "Show a scale diagram of Elm and Elm.",
    "Show a scale diagram of Elm and Bay. Plot them at a made up separation.",
    "Show a scale diagram of Elm and Bay. Use the average distance. Use the average distance.",
])
def test_unconsumed_work_and_non_requests_are_not_rendered(words):
    from core.cognition.scale_reading import requested_scale_views

    assert requested_scale_views(words) is None
