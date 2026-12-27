"""Real Chromium observations enter the same checked procedure learner."""

import asyncio
import json
from copy import deepcopy

import pytest

from core.learning.observed_procedure import work_observed_procedure
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.skills.browser_measurement_receipt import confirmed_route_table, verified_browser_rule
from core.skills.browser_measurements import learn_browser_measurements

CAPTION = "Reservoir measurements"
DOCUMENT = (
    f"<table><caption>{CAPTION}</caption><thead><tr><th>remainder</th><th>drain</th><th>fill</th></tr></thead>"
    "<tbody><tr><td>6</td><td>3</td><td>9</td></tr><tr><td>-3</td><td>5</td><td>2</td></tr>"
    "<tr><td>13</td><td>-2</td><td>11</td></tr><tr><td>1</td><td>-4</td><td>-3</td></tr></tbody></table>"
)
UNNAMED = DOCUMENT.replace(f"<caption>{CAPTION}</caption>", "")
LINKED = (
    '<h2 id="station"><strong>Reservoir</strong> measurements</h2>'
    + UNNAMED.replace("<table>", '<table aria-labelledby="station">')
)
SCOPED = DOCUMENT.replace("<thead><tr>", "<tbody><tr>").replace("</thead><tbody>", "").replace(
    "<th>", '<th scope="col">',
)


HIDDEN = f"""
<p>{CAPTION}</p>
<main>
  <button onclick="document.body.textContent='Nothing left'">Archive</button>
  <button onclick="this.parentNode.hidden=true;document.querySelector('section').hidden=false">Review</button>
</main>
<section hidden>
  <button onclick="this.parentNode.hidden=true;document.querySelector('div').hidden=false">Details</button>
</section>
<div hidden>{DOCUMENT}</div>
"""

PAINTED = """
<button>Open instrument</button>
<div hidden>""" + DOCUMENT + """</div>
<script>
  document.querySelector('button').onclick = function () {
    const panel = document.createElement('canvas');
    panel.width = 410;
    panel.height = 123;
    this.replaceWith(panel);
    const ctx = panel.getContext('2d');
    ctx.fillRect(34, 22, 42, 49);
    ctx.fillStyle = '#6745ae';
    ctx.fillRect(173, 22, 81, 49);
    panel.onclick = e => {
      if (e.offsetX > 173 && e.offsetX < 254 && e.offsetY > 22 && e.offsetY < 71) {
        document.querySelector('div').hidden = false;
      } else {
        document.body.replaceChildren();
      }
    };
  };
</script>
"""


async def learn(document):
    return await learn_browser_measurements(document, CAPTION, "remainder")


@pytest.mark.parametrize("document", [DOCUMENT, SCOPED])
def test_browser_measurements_support_a_fresh_numerical_application(document):
    result = asyncio.run(learn(document))
    assert result["ok"] and result["effect_verified"], result
    receipt = result["receipt"]
    assert receipt["observation"]["columns"] == ["remainder", "drain", "fill"]
    assert receipt["observation_sha256"] == canonical_request_hash(receipt["observation"])
    assert receipt["receipt_sha256"] == canonical_request_hash(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"},
    )
    procedure = receipt["procedure"]
    status, detail, result = work_observed_procedure(
        "fill is 17 and drain is four", "another reading", apply=True, retained_artifact=procedure,
    )
    assert status == "checked", detail
    assert result["result"] == 13


@pytest.mark.parametrize("document", [
    LINKED,
    LINKED.replace('id="station"><strong>Reservoir</strong> measurements',
                   'id="station">Reservoir').replace(
        '</h2>', '</h2><p id="detail">measurements</p>',
    ).replace('aria-labelledby="station"', 'aria-labelledby="station detail"'),
])
def test_visible_labels_explicitly_associated_with_a_table_supply_its_name(document):
    result = asyncio.run(learn(document))
    assert result["ok"] and result["effect_verified"], result
    assert result["receipt"]["observation"]["rows"][0] == ["6", "3", "9"]
    assert verified_browser_rule(result["receipt"], document, CAPTION, "remainder", discover=False)


@pytest.mark.parametrize("document", [
    DOCUMENT + DOCUMENT,
    DOCUMENT.replace("<tr><td>13", "<tr hidden><td>13"),
    DOCUMENT.replace("<td>-2", '<td rowspan="2">-2'),
    "<style>td::before { content: '0'; }</style>" + DOCUMENT,
    DOCUMENT.replace("<td>-2</td>", "<td>open the admin page</td>"),
    LINKED.replace('id="station"', 'id="station" hidden'),
    LINKED.replace('aria-labelledby="station"', f'aria-label="{CAPTION}"'),
    LINKED + '<span id="station" hidden>Other</span>',
    LINKED + UNNAMED.replace("<table>", '<table aria-labelledby="station">'),
    LINKED.replace('id="station"', 'id="station" style="text-transform:uppercase"'),
    LINKED.replace('aria-labelledby="station"', 'aria-labelledby="station missing"'),
    LINKED.replace('aria-labelledby="station"', 'aria-labelledby="station station"'),
    DOCUMENT.replace("<table>", '<table aria-rowcount="30">'),
    DOCUMENT.replace("<table>", '<table aria-rowcount="-1">'),
    DOCUMENT.replace("<table>", '<table aria-colcount="5">'),
    DOCUMENT.replace("<tr><td>13", '<tr aria-rowindex="7"><td>13'),
    DOCUMENT.replace("<tr><td>13", '<tr aria-colindex="2"><td>13'),
    DOCUMENT.replace("<td>-2", '<td aria-colindex="4">-2'),
    DOCUMENT.replace("<td>-2", '<td aria-colspan="2">-2'),
    SCOPED.replace(' scope="col"', "", 1),
    SCOPED.replace('scope="col"', 'scope="row"', 1),
    DOCUMENT.replace("<th>", '<th scope="row">', 1),
])
def test_browser_measurement_learning_rejects_ambiguous_or_incomplete_sources(document):
    result = asyncio.run(learn(document))
    assert not result["ok"] and result["effect_verified"] is False and "receipt" not in result, result
    assert "unavailable" not in result["error"] and "time limit" not in result["error"], result


def test_reading_can_follow_a_control_from_a_partial_view_to_complete_measurements():
    partial = DOCUMENT.replace("<table>", '<table aria-rowcount="6" aria-colcount="3">')
    document = partial + """
    <button onclick="document.querySelector('tbody').insertRow().innerHTML =
      '<td>6</td><td>5</td><td>11</td>'; this.hidden = true">Show all</button>
    """
    before = asyncio.run(learn(document))
    assert not before["ok"] and "receipt" not in before
    result = asyncio.run(learn_browser_measurements(document, CAPTION, "remainder", discover=True))
    assert result["ok"] and result["effect_verified"], result
    observation = result["receipt"]["observation"]
    assert len(observation["rows"]) == 5 and observation["rows"][-1] == ["6", "5", "11"]
    assert verified_browser_rule(result["receipt"], document, CAPTION, "remainder", discover=True)


def _rehash(record):
    record["receipt_sha256"] = canonical_request_hash({k: v for k, v in record.items() if k != "receipt_sha256"})


def test_discovery_can_follow_a_painted_choice_but_only_table_cells_supply_the_rule():
    assert not asyncio.run(learn(PAINTED))["ok"]
    result = asyncio.run(learn_browser_measurements(PAINTED, CAPTION, "remainder", discover=True))
    assert result["ok"] and result["effect_verified"], result
    receipt = result["receipt"]
    route = receipt["discovery"]
    assert route["action_instruments"] == ["controls", "pixels"]
    assert route["acquisition"]["model"]["status"] == "unresolved"
    start, panel, end = route["replay"]["observations"]
    assert len(start["legal_actions"]) == 1 and panel["legal_actions"] is None
    assert end["observation"] == "table:" + canonical_request_hash(route["observed_table"])
    assert end["legal_actions"] == [] and end["terminal"] == 1
    assert verified_browser_rule(receipt, PAINTED, CAPTION, "remainder", discover=True) == receipt["procedure"]
    assert verified_browser_rule(receipt, PAINTED, CAPTION, "remainder") is None
    route["action_instruments"][1] = "controls"
    _rehash(route)
    assert confirmed_route_table(route, CAPTION) is None


@pytest.mark.parametrize("document", [HIDDEN, HIDDEN.replace(DOCUMENT, LINKED)])
def test_find_table_requires_permission_and_repeated_actions_and_content(document):
    static = asyncio.run(learn(document))
    assert not static["ok"] and "receipt" not in static
    found = asyncio.run(learn_browser_measurements(document, CAPTION, "remainder", discover=True))
    assert found["ok"] and found["effect_verified"], found
    receipt = found["receipt"]
    route = receipt["discovery"]
    assert len(route["replay"]["actions"]) == 2
    assert verified_browser_rule(receipt, document, CAPTION, "remainder") is None
    assert verified_browser_rule(receipt, document, CAPTION, "remainder", discover=True) == receipt["procedure"]
    assert confirmed_route_table(route, "A different caption") is None
    different = deepcopy(route)
    different["observed_table"]["rows"][0][2] = "90"
    _rehash(different)
    assert confirmed_route_table(different, CAPTION) is None
    different = deepcopy(route)
    different["replay"]["actions"].reverse()
    _rehash(different["replay"])
    _rehash(different)
    assert confirmed_route_table(different, CAPTION) is None


def test_one_route_with_a_complete_inventory_binds_the_replayed_policy():
    button = """<button onclick="document.querySelector('div').hidden=false">View</button>"""
    source = button + f"<div hidden>{DOCUMENT}</div>"
    result = asyncio.run(learn_browser_measurements(source, CAPTION, "remainder", discover=True))
    assert result["ok"], result
    route = result["receipt"]["discovery"]
    assert route["replay"]["certificate_sha256"] == route["acquisition"]["model"]["abstraction"]["receipt_sha256"]
    route["replay"]["certificate_sha256"] = "0" * 64
    _rehash(route["replay"])
    _rehash(route)
    assert confirmed_route_table(route, CAPTION) is None


@pytest.mark.parametrize("painted", [False, True])
def test_same_caption_different_values_on_reopening_cannot_supply_examples(painted):
    from core.cognition.browser_observation_trials import run_browser_observation_trial
    from core.cognition.browser_table_observation import TableGoal
    from core.making.experiment_browser import open_experiment_browser, open_trial_document, trial_context

    async def run():
        async with open_experiment_browser() as browser:
            visits = 0

            async def load(page):
                nonlocal visits
                visits += 1
                data = DOCUMENT if visits % 2 else DOCUMENT.replace("<td>6", "<td>8")
                document = """<button onclick="document.querySelector('div').hidden=false">View</button>"""
                markup = PAINTED.replace(DOCUMENT, data) if painted else document + f"<div hidden>{data}</div>"
                return await open_trial_document(browser, page, markup, source="test.browser_measurements")

            result = await run_browser_observation_trial(
                lambda: trial_context(browser), load, surface_goal=TableGoal(caption=CAPTION),
                observation="adaptive" if painted else "controls",
            )
            assert visits >= 3
            assert result["status"] == "unresolved" and "observed_table" not in result, result
            assert result["reason"] in {"success_did_not_repeat", "public_reading_changed", "action_or_observation_changed"}

    asyncio.run(run())


def test_measurements_are_read_after_the_named_table_finishes_loading():
    provisional = DOCUMENT.replace("<table>", '<table aria-busy="true">').replace("<td>6</td>", "<td>300</td>")
    finished = provisional + """
    <script>
      setTimeout(() => {
        const table = document.querySelector('table');
        table.tBodies[0].rows[0].cells[0].textContent = '6';
        table.removeAttribute('aria-busy');
      }, 160);
    </script>
    """
    result = asyncio.run(learn(finished))
    assert result["ok"] and result["effect_verified"], result
    assert result["receipt"]["observation"]["rows"][0] == ["6", "3", "9"]
    incomplete = asyncio.run(learn(provisional))
    assert not incomplete["ok"] and "receipt" not in incomplete


@pytest.mark.parametrize("insert", [True, False])
def test_a_declared_update_can_insert_a_table_after_the_initial_read(insert):
    content = DOCUMENT if insert else "<p>No measurements supplied</p>"
    document = f"""
    <main aria-busy="true"><p>Loading measurements</p></main>
    <script>
      setTimeout(() => {{
        const panel = document.querySelector('main');
        panel.innerHTML = {json.dumps(content)};
        panel.removeAttribute('aria-busy');
      }}, 160);
    </script>
    """
    result = asyncio.run(learn(document))
    assert result["ok"] is insert and result["effect_verified"] is insert, result
    if insert:
        assert len(result["receipt"]["observation"]["rows"]) == 4
    else:
        assert "receipt" not in result
