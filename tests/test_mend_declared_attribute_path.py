from pathlib import Path

import pytest

from core.self_modification.attribute_path_repair import attribute_path_changes
from core.self_modification.proposals_without_a_model import proposals_without_a_model


_MODULE = """\
measurement = make_instrument()
REFERENCE = measurement.channels.reference
"""
_USE = """\
def read():
    from instrument import measurement as meter
    return meter.reference + 1
"""


@pytest.mark.parametrize(
    "declaration, use",
    [
        (_MODULE, _USE),
        (_MODULE, _USE.replace("meter.reference", "meter.µ_reference").replace(" + 1", " + 1")),
        (_MODULE + "OTHER = measurement.backup.reference\n", _USE),
        (_MODULE, _USE.replace("    return", "    meter = another_instrument()\n    return")),
        (_MODULE + "if override:\n    measurement = other()\n", _USE),
    ],
)
def test_only_an_unambiguous_projection_of_the_import_is_a_candidate(tmp_path, declaration, use):
    (tmp_path / "instrument.py").write_text(declaration, encoding="utf-8")
    at = len(use.splitlines())
    expected = [use.replace("meter.reference", "meter.channels.reference")] if (declaration, use) == (_MODULE, _USE) else []
    assert list(attribute_path_changes(use, tmp_path, at)) == expected


def test_real_project_path_mend_is_a_generated_candidate():
    root = Path(__file__).resolve().parents[1]
    path = "core/agency/practising_between_games.py"
    current = (root / path).read_text(encoding="utf-8")
    original = current.replace("config.paths.project_root", "config.project_root", 1)
    assert original != current
    line = original[:original.index("return config.project_root")].count("\n") + 1

    origin, _ = next(proposals_without_a_model(
        "", {path: original}, root, [((path, line), 1.0)], "builtins.AttributeError", templates=False,
    ))

    assert origin == "declared_attribute_path"
    assert list(attribute_path_changes(original, root, line)) == [current]
