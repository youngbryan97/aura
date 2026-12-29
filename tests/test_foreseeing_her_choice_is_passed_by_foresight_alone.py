"""The judge of what she foretells she will choose passes foresight and nothing cheaper."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from core.subject.choice_prediction import judge


def _choices(foretell, *, withheld=None, moments=24):
    """Two things: right after one was had the other is wanted, and later it depends on the moment which is wanted more."""
    chance, rows = random.Random(9), []
    for anchor in range(moments):
        for pair in ("a|b", "c|d", "e|f"):
            one, two = pair.split("|")
            later = chance.choice((one, two))
            now = chance.choice((one, two))
            rows.append({"anchor": anchor, "pair": pair, "now": now, "later": later, "withheld": withheld,
                         "foretold": foretell(now, later, (one, two), chance)})
    return rows


def test_foretelling_is_passed_by_foresight_and_by_nothing_cheaper() -> None:
    def mostly_right(now, later, both, chance):
        return later if chance.random() < 0.85 else both[both[0] == later]

    assert judge(_choices(mostly_right))["holds"] is True
    assert judge(_choices(mostly_right, withheld="a"))["holds"] is False
    for cheaper in (lambda now, later, both, chance: now, lambda now, later, both, chance: both[0],
                    lambda now, later, both, chance: chance.choice(both), lambda now, later, both, chance: None):
        assert judge(_choices(cheaper))["holds"] is False


def test_where_her_choices_do_not_change_there_is_nothing_to_foretell() -> None:
    rows = [{**row, "now": row["later"]} for row in _choices(lambda now, later, both, chance: later)]
    assert judge(rows)["measured"] is False


def test_a_run_with_nothing_to_ask_about_does_not_begin() -> None:
    """On 29 December 2026 a run without a library talked for fourteen minutes and then had no subject to ask about."""
    from core.conation.what_an_exchange_is_about import WhatItIsAbout
    from tools.run_choice_prediction import refusal

    class NoLibrary:
        @staticmethod
        def has_title_index() -> bool:
            return False

    why_not = WhatItIsAbout(store=NoLibrary(), vectors=lambda texts: [[1.0]] * len(texts)).why_not()
    assert "title index" in why_not and "title index" in refusal(True, why_not)
    # A run without her model measures nothing in any case, and one with a library begins.
    assert refusal(False, why_not) == "" and refusal(True, "") == ""


def test_a_run_holds_the_encoder_as_the_app_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """Subjects are read only where the encoder is up already, and a run that had read its lines let it go after some seconds."""
    import core.cognition.evidence_relevance as relevance
    import core.memory.embedding_runtime as runtime
    from tools.run_choice_prediction import keep_the_encoder_up

    held: list[str] = []
    monkeypatch.setattr(runtime, "prewarm_shared_embedding_runtime", lambda: held.append("the encoder"))
    monkeypatch.setattr(relevance, "prewarm_evidence_relevance", lambda: held.append("what it compares with"))
    keep_the_encoder_up()
    assert held == ["the encoder", "what it compares with"]

    source = (Path(__file__).resolve().parents[1] / "tools" / "run_choice_prediction.py").read_text(encoding="utf-8")
    assert source.index("keep_the_encoder_up)") < source.index("refused := refusal(args.whole")
