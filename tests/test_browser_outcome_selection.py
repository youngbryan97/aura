"""A visible outcome can identify examples without a table name or an HTML reader."""

from copy import deepcopy

import pytest

from core.cognition.browser_table_observation import TableGoal
from core.skills.browser_measurement_receipt import verified_browser_measurements, verified_browser_rule
from core.skills.browser_measurements import learn_browser_measurements
from core.skills.browser_workflow import BrowserMeasurementSpec, BrowserWorkflowSkill
from tests.test_browser_measurements import CAPTION, DOCUMENT, HIDDEN, LINKED, PAINTED, UNNAMED, _rehash


def test_one_explicit_goal_selects_the_observation_instrument():
    assert TableGoal(caption="tray").model_dump(mode="json") == {"kind": "visible_table", "caption": "tray"}
    assert TableGoal(column="sum").model_dump(mode="json") == {"kind": "visible_table", "column": "sum"}
    for choices in ({}, {"caption": "tray", "column": "sum"}):
        with pytest.raises(ValueError):
            TableGoal(**choices)
    for prefix in ("Learn", "Read and learn", "Find and learn"):
        text = f'{prefix} “heat flow”.\n<p>Find table "archive" and learn "anything".</p>'
        request = BrowserMeasurementSpec.from_trial(text)
        assert request.outcome == "heat flow" and request.caption is None
        assert (request.observation == "find_table") == prefix.startswith("Find")
    for words in ('Who said “learn”?', 'Learn "heat" then click', 'Maybe find and learn "heat".',
                  'Find and learn "heat" or "price".', 'Do not learn "heat"', 'Can you learn "heat"?'):
        with pytest.raises(ValueError):
            BrowserMeasurementSpec.from_trial(words + "\n" + DOCUMENT)


@pytest.mark.asyncio
@pytest.mark.parametrize(("document", "title"), [(UNNAMED, ""), (DOCUMENT, CAPTION), (LINKED, CAPTION)])
async def test_one_rendered_measurement_is_selected_by_column_alone(document, title):
    # Another table and surrounding text are irrelevant to this column.
    page = ("<p>Find and learn “waste”.</p>" + DOCUMENT.replace("remainder", "waste")
            + document.replace("remainder", "ReMaInDeR"))
    answer = await learn_browser_measurements(page, None, "remainder")
    assert answer["ok"] and answer["effect_verified"], answer
    receipt = answer["receipt"]
    assert receipt["observation"]["observed_caption"] == title
    assert verified_browser_rule(receipt, page, None, "remainder") is not None
    assert verified_browser_rule(receipt, page, CAPTION, "remainder") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [HIDDEN, PAINTED])
async def test_trial_revisits_the_same_column_with_the_same_rendered_title(document, tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    document = document.strip()
    blocked = await learn_browser_measurements(document, None, "remainder")
    assert not blocked["ok"]
    result = await BrowserWorkflowSkill().safe_execute(
        {"trial": 'Find and learn "remainder".\n' + document}, {"browser_measurements_only": True},
    )
    assert result["ok"] and result["effect_verified"], result
    receipt = result["receipt"]
    observed = verified_browser_measurements(receipt, document, None, "remainder", discover=True)
    assert observed and observed.steps == 2
    assert verified_browser_measurements(receipt, document, None, "remainder") is None
    assert verified_browser_measurements(receipt, document, None, "fill", discover=True) is None
    changed = deepcopy(receipt)
    changed["observation"]["observed_caption"] = "Another title"
    _rehash(changed)
    assert verified_browser_measurements(changed, document, None, "remainder", discover=True) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [UNNAMED, UNNAMED.replace("<td>9", "<td>n/a")])
async def test_a_second_matching_table_requires_disambiguation_before_exploration(second):
    page = DOCUMENT + second + '<button onclick="document.querySelectorAll(\'table\')[1].remove()">Hide</button>'
    result = await learn_browser_measurements(page, None, "remainder", discover=True)
    assert not result["ok"] and "More than one" in result["error"]
    assert "receipt" not in result
    assert (await learn_browser_measurements(page, CAPTION, "remainder"))["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("page", [
    '<p>remainder</p>' + DOCUMENT.replace("remainder", "waste"),
    DOCUMENT.replace("<th>remainder", "<th hidden>remainder"),
    DOCUMENT.replace("<th>fill", "<th>remainder"),
    LINKED.replace('id="station"', 'id="station" hidden'),
    UNNAMED.replace("<table>", '<table aria-rowcount="55">'),
    DOCUMENT.replace("<table>", '<table aria-labelledby="bad">'),
])
async def test_scope_visibility_and_completeness_still_apply_without_a_caption(page):
    rejected = await learn_browser_measurements(page, None, "remainder", measurements_only=True)
    assert not rejected["ok"] and "receipt" not in rejected
