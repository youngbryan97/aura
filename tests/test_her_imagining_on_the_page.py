"""Her imagining on her page (F26): what each way and each way of starting has come to, the ideas taking shape, the
last that faded and why, and what she tried against what she foresaw, read from the record her imagining keeps."""
from __future__ import annotations

import re
from pathlib import Path

from core.agency import what_she_imagines as imagining
from core.agency.what_she_imagines import Imagined
from interface import what_the_panels_show as show

ROOT = Path(__file__).resolve().parents[1]
RECORD = {
    "times": 10,
    "ways": {"remembered": [3, 4], "otherwise": [1, 5]},
    "borne": {"remembered": [1, 2]},
    "starts": {"what she is doing": [2, 3]},
    "ideas": {
        "weak": {"spark": ["source", "core.a"], "ways": ["otherwise"], "reached": [1], "holds": 0.2, "chance": 0.3},
        "strong": {"spark": ["knowledge", "n1"], "ways": ["remembered"], "reached": [9, 10], "holds": 0.8,
                   "chance": 0.3, "began": ["what she is doing"]},
    },
    "faded": [{"idea": "old", "spark": ["board", "b/1"], "ways": ["like it"], "strength": 0.1, "times": 4},
              {"idea": "older", "spark": ["knowledge", "n2"], "ways": ["remembered"], "strength": 0.2, "times": 7}],
    "trials": [{"idea": "strong", "spark": ["knowledge", "n1"], "foresaw": {"beyond chance": True},
                "came": {"rank": 0.75, "borne out": True}, "seconds": 2.0},
               {"idea": "weak", "spark": ["source", "core.a"], "foresaw": {"beyond chance": False},
                "came": {"unknown": "no time left to try it"}}],
}


def test_the_page_reads_each_way_each_start_and_each_idea_from_her_record():
    page = show.imagining(RECORD, {"n1": "tidal pool", "n2": "sea anemone"})
    assert page["times"] == 10
    assert page["ways"] == [
        {"way": "otherwise", "held": 1, "tried": 5, "borne_out": 0, "tried_out": 0},
        {"way": "remembered", "held": 3, "tried": 4, "borne_out": 1, "tried_out": 2}]
    assert page["starts"] == [{"start": "what she is doing", "held": 2, "tried": 3}]
    # The idea reached most often and latest is the strongest, and is listed first.
    assert [i["key"] for i in page["taking_shape"]] == ["n1", "core.a"]
    assert page["taking_shape"][0]["words"] == "tidal pool" and page["taking_shape"][1]["words"] == ""
    assert page["taking_shape"][0]["began"] == ["what she is doing"]
    assert [(f["key"], f["after"]) for f in page["faded"]] == [("n2", 7), ("b/1", 4)]
    assert page["tried"][0]["unknown"] == "no time left to try it" and page["tried"][0]["rank"] is None
    assert (page["tried"][1]["rank"], page["tried"][1]["foresaw"], page["tried"][1]["borne_out"]) == (0.75, True, True)


def test_with_no_record_the_page_shows_nothing_rather_than_something_else():
    assert show.imagining(None) == {"times": 0, "ways": [], "starts": [], "taking_shape": [], "faded": [], "tried": []}


def test_what_faded_is_kept_with_how_strong_it_was_and_only_as_much_as_there_is_room_for():
    imagined = Imagined(times=6, ideas={f"i{n}": {"spark": ["source", f"m{n}"], "ways": ["remembered"], "reached": [n]}
                                        for n in range(1, 6)})
    imagined.fade(2)
    assert sorted(imagined.ideas) == ["i4", "i5"]
    assert [(f["idea"], f["times"]) for f in imagined.faded] == [("i2", 6), ("i1", 6)]
    assert imagined.faded[0]["strength"] == round(1.0 / (1.0 + 6 - 2), 6)
    imagined.ideas["i6"] = {"spark": ["source", "m6"], "ways": [], "reached": [6]}
    imagined.fade(2)
    assert len(imagined.faded) == 2 and imagined.faded[-1]["idea"] == "i4"


def test_the_words_of_a_spark_from_her_knowledge_are_read_only_where_they_may_be(tmp_path, monkeypatch):
    monkeypatch.setattr(imagining, "_record_path", lambda: tmp_path / "imagined.json")
    assert imagining.for_the_page() is None
    (tmp_path / "imagined.json").write_text(__import__("json").dumps(RECORD))
    asked = []
    monkeypatch.setattr(imagining, "_times", lambda: ((1.0, 2.0),))
    monkeypatch.setattr(imagining, "_knowledge_words", lambda keys, times: asked.append((sorted(keys), times)) or {})
    record, words, _ = imagining.for_the_page()
    assert asked == [(["n1", "n2"], ((1.0, 2.0),))] and words == {}
    assert record["times"] == 10 and record["faded"][0]["idea"] == "old"

    from core.runtime.what_is_not_to_be_read import CannotTellError

    def cannot_tell():
        raise CannotTellError("no record of what is not to be read")

    monkeypatch.setattr(imagining, "_times", cannot_tell)
    assert imagining.for_the_page()[1] == {}


def test_the_words_of_her_knowledge_are_the_owners_to_read_on_the_health_route():
    from interface.routes.system import _runtime_revision_response_projection

    page = show.imagining(RECORD, {"n1": "tidal pool"})
    payload = {"panels": {"imagining": page}}
    public = _runtime_revision_response_projection(payload, include_diagnostics=False)["panels"]["imagining"]
    assert all(item["words"] == "" and item.get("felt") is None
               for key in ("taking_shape", "faded", "tried") for item in public[key])
    assert public["ways"] == page["ways"] and public["times"] == 10
    assert _runtime_revision_response_projection(payload, include_diagnostics=True) is payload


def test_the_page_has_a_place_for_her_imagining_and_draws_it_as_text():
    html = (ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<div class="reading[^"]*" id="imagining-reading">', html)
    js = (ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    drawer = js[js.index("function drawImagining("): js.index("function renderPlainPanels(")]
    assert "innerHTML" not in drawer and "drawReading('imagining-reading'" in drawer
    assert "drawImagining(p.imagining);" in js[js.index("function renderPlainPanels("):]
