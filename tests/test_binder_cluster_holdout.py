"""Whole paraphrase families are kept on one side of the split."""
import math

import pytest

from tools.binder_cluster_holdout import _replay_subset, split


def _case(name, degrees, *, role="candidate", family=""):
    angle = math.radians(degrees)
    return {"id": name, "embedding": [math.cos(angle), math.sin(angle)], "role": role, "family": family}


def test_exposure_cannot_enter_via_a_paraphrase_chain_or_family_label():
    rows = [
        _case("seen", 0, role="exposed"),
        _case("almost the same", 15),
        _case("paraphrase of that", 30, family="A"),
        _case("very different wording", 130, family="A"),
        _case("new pattern", 200),
        _case("new pattern restated", 212),
    ]
    manifest = {"embedding_revision": "tiny-test", "representation": "fixture angles", "rows": rows}
    result = split(manifest, threshold=.95, fraction=1, seed=14)
    assert result["clusters"] == [
        {"role": "exposed", "members": ["almost the same", "paraphrase of that", "seen", "very different wording"],
         "prior_exposure": ["seen"]},
        {"role": "holdout", "members": ["new pattern", "new pattern restated"], "prior_exposure": []},
    ]
    assert split({**manifest, "rows": rows[::-1]}, threshold=.95, fraction=1, seed=14) == result


def test_replay_subset_preserves_follow_ups_and_catalog():
    case = {"id": "new", "continuations": [{"said": "The first one."}]}
    original = {"cases": [{"id": "seen"}, case], "collections": [{"title": "Catalog"}]}
    assert _replay_subset(original, {"new"}) == {"cases": [case], "collections": original["collections"]}
    with pytest.raises(ValueError, match="nonempty subset"):
        _replay_subset(original, {"unknown"})
