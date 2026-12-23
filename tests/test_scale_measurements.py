"""The native scale diagram keeps the measurements and the picture in agreement."""

import json

import pytest

from core.cognition.scale_diagram import ScaleDiagram, read_written_scale_comparison
from core.cognition.worked_apart import ENGINES, passes_required_replay


def _read(request):
    given = read_written_scale_comparison(request)
    assert given is not None
    return ScaleDiagram.model_validate(given).model_dump(mode="json")


def test_diameters_are_halved_after_an_exact_conversion_to_the_distance_unit():
    given = _read(
        "Could you plot two circles to scale with diameters of 2 inches and 3.81cm, "
        "their centres are 1/4 m apart?"
    )
    _, _, text, evidence = ENGINES["scale diagram"](given)
    assert evidence["radii"] == ["127/5000", "381/20000"]
    assert evidence["second_to_first_diameter_ratio"] == "3/4"
    assert evidence["surface_gap"] == "4111/20000"
    assert "**4111/20000 m**" in text
    chart = json.loads(text.split("```aura-plot\n")[1].split("\n```")[0])
    assert chart == evidence["plot"]
    assert chart["scale"] == "equal" and chart["axes"] == ["Distance (m)"] * 2
    first, second, gap = chart["series"]
    assert first["radius"] == 0.0254 and second["radius"] == 0.01905
    assert second["points"] == [[0.25, 0]]
    assert gap["points"] == [[0.0254, 0], [0.23095, 0]]


@pytest.mark.parametrize(("sizes", "distance", "radii", "gap"), [
    ("radii 9/2 and 2 cm", "10 cm", ["9/2", "2"], "7/2"),
    ("radii 1 and 2 mm", "1 cm", ["1/10", "1/5"], "7/10"),
    ("radii 1 Mm and 5 mm", "2 Mm", ["1", "1/200000000"], "199999999/200000000"),
    ("diameters 2 μm and 4 µm", "3 µm", ["1", "2"], "0"),
    ("radii 0.1 and 0.2 m", "0.3 m", ["1/10", "1/5"], "0"),
])
def test_shared_units_distinct_prefixes_and_tangency(sizes, distance, radii, gap):
    given = _read(f"Draw two circles to scale with {sizes}, with centers {distance} apart.")
    *_, evidence = ENGINES["scale diagram"](given)
    assert evidence["radii"] == radii
    assert evidence["surface_gap"] == gap


@pytest.mark.parametrize(("sizes", "distance"), [
    ("radii 2 min and 10 mm", "25 cm"),
    ("radii 2 and 10 m", "25 ms"),
    ("radii 2 and 3 widgets", "20 widgets"),
    ("diameters 1 m and 3 mm", "5 cm"),
    ("radii 1/0 and 2 cm", "12 cm"),
    ("radii 1 and 1 cm", "2.00000000000000000001 cm"),
    ("radii 1 and 1.00000000000000000001 cm", "3 cm"),
    ("radii 1 m and 0.00000000000000000001 m", "3 m"),
    ("radii 1 and 2 mm", "9007199254740992 mm"),
])
def test_invalid_dimensions_and_lost_geometry_do_not_emit_a_plot(sizes, distance):
    given = _read(f"Draw two circles to scale with {sizes}, with centers {distance} apart.")
    _, _, text, evidence = ENGINES["scale diagram"](given)
    assert evidence == {"status": "unresolved"}
    assert "aura-plot" not in text


def test_declines_conflicting_or_unbound_measurements():
    with pytest.raises(ValueError, match="either two radii or two diameters"):
        ScaleDiagram(radii=["1", "2"], diameters=["3", "4"], separation="12", unit="cm")
    assert read_written_scale_comparison(
        "Draw two circles to scale with radii 1 cm and 2, centers 12 m apart."
    ) is None
    assert read_written_scale_comparison(
        "Draw two circles to scale with radii 1 and 2 cm, centers 12 m apart. Also delete it."
    ) is None


def test_replay_checks_the_actual_markdown_and_coordinates():
    given = _read("Draw two circles to scale with diameters 1 ft and 8 in, centers 3 ft apart.")
    claimed = ENGINES["scale diagram"](given)
    assert passes_required_replay("scale diagram", given, claimed)
    asked, answer, text, evidence = claimed
    assert not passes_required_replay("scale diagram", given, (asked, answer, text.split("```")[0], evidence))
    evidence["plot"]["series"][1]["radius"] = 99
    assert not passes_required_replay("scale diagram", given, claimed)
