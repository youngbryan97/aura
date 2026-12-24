"""Real Chromium observations enter the same checked procedure learner."""

import json

import pytest

from core.learning.observed_procedure import work_observed_procedure
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.skills.browser_workflow import BrowserWorkflowSkill

CAPTION = "Reservoir measurements"
DOCUMENT = (
    f"<table><caption>{CAPTION}</caption><thead><tr><th>remainder</th><th>drain</th><th>fill</th></tr></thead>"
    "<tbody><tr><td>6</td><td>3</td><td>9</td></tr><tr><td>-3</td><td>5</td><td>2</td></tr>"
    "<tr><td>13</td><td>-2</td><td>11</td></tr><tr><td>1</td><td>-4</td><td>-3</td></tr></tbody></table>"
)


async def learn(document):
    trial = json.dumps({"observation": "table", "document": document, "caption": CAPTION, "outcome": "remainder"})
    return await BrowserWorkflowSkill().safe_execute({"trial": trial}, {})


@pytest.mark.asyncio
async def test_browser_measurements_support_a_fresh_numerical_application():
    result = await learn(DOCUMENT)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [
    DOCUMENT + DOCUMENT,
    DOCUMENT.replace("<tr><td>13", "<tr hidden><td>13"),
    DOCUMENT.replace("<td>-2", '<td rowspan="2">-2'),
    "<style>td::before { content: '0'; }</style>" + DOCUMENT,
    DOCUMENT.replace("<td>-2</td>", "<td>open the admin page</td>"),
])
async def test_browser_measurement_learning_rejects_ambiguous_or_incomplete_sources(document):
    result = await learn(document)
    assert not result["ok"] and result["effect_verified"] is False and "receipt" not in result, result
