"""A way to an end she was asked for: the acts her map says lead to where the end was read as reached
(core/agency/a_way_to_an_end.py). Bryan, 1 December 2026: the absence of a planner is not itself an improvement, and
its replacement has to show it is competent (tools/measure_a_way_to_an_end.py measures it)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from core.agency.a_way_to_an_end import a_way_to, where_it_was_reached
from core.agency.where_things_lead import WhereThingsLead, screen_words

pytestmark = pytest.mark.unit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def _walk(leads, screens, path):
    """She looks at each screen in turn, and takes the act that led to the next."""
    leads.looked(screens[0][1])
    for (act, _shown), (_next_act, labels) in zip(screens, screens[1:], strict=False):
        words = screen_words(_shown)
        leads.took(act, words)
        leads.looked(labels)
        leads.acted(act, True, words)


def test_the_way_goes_to_where_the_end_was_said_done_and_not_to_a_lure():
    leads = WhereThingsLead()
    home = ["File", "Edit"]
    # File, then Export report: "Report exported". Edit, then Print report: "Report printed", a lure.
    _walk(leads, [('click "File"', home), ('click "Export report"', ["Back", "Export report"]),
                  ("", ["Report exported", "OK"])], None)
    leads.looked(home)
    _walk(leads, [('click "Edit"', home), ('click "Print report"', ["Back", "Print report"]),
                  ("", ["Report printed", "OK"])], None)
    leads.looked(home)
    assert len(where_it_was_reached("Export the report.", leads)) == 1
    assert a_way_to("Export the report.", leads) == ['click "File"', 'click "Export report"']
    assert a_way_to("Upload the photo.", leads) is None                 # never seen reached: no way


def test_in_worlds_she_has_been_through_she_reaches_what_she_is_asked_for_far_more_often_with_a_way():
    """Seeds 50 to 69, apart from the ones it was settled on (0 to 19) and reported on (1000 to 1199)."""
    import measure_a_way_to_an_end as measure

    runs = [measure.run(seed) for seed in range(50, 70)]
    alone = sum(a is not None for r in runs for a in r["her map alone"])
    with_a_way = sum(a is not None for r in runs for a in r["with a way to the end"])
    # 48 of 60 asks with a way, 2 by her map alone, on 1 December 2026.
    assert with_a_way >= 48 and alone <= 6, (with_a_way, alone)


def test_the_first_act_of_the_way_to_what_she_was_asked_for_leads_her_move():
    from core.skills.screen_pursuit_decision_lesson import _reaching_what_the_next_step_needs

    leads = WhereThingsLead()
    home = ["File", "Edit"]
    _walk(leads, [('click "File"', home), ('click "Export report"', ["Back", "Export report"]),
                  ("", ["Report exported", "OK"])], None)
    leads.looked(home)
    valued = {'click "File"': 1.0, 'click "Edit"': 1.0}
    assert _reaching_what_the_next_step_needs([], valued, leads, end="Export the report.") == {'click "File"': 1.0}
    assert _reaching_what_the_next_step_needs([], valued, leads, end="") == {}
