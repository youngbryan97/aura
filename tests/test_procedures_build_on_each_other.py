"""What she has learned lets her learn what she could not learn before."""
from tools.check_procedures_build_on_each_other import TRIES, counted, one_ladder


def test_a_chain_out_of_reach_is_learned_from_the_shorter_ones():
    row = one_ladder(2, height=5)
    top, alone = row["ladder"][-1], row["alone"][-1]
    assert all(told["kept"] for told in row["single"])
    assert top["kept"] and top["joined"] and top["right"] == TRIES
    assert not alone["kept"], "this chain is one that six examples alone do not teach her"


def test_a_ladder_is_counted_by_what_it_answers():
    told = {"height": 2, "kept": True, "joined": True}
    rows = [{"ladder": [{**told, "right": TRIES}], "alone": [{**told, "right": TRIES - 1}]},
            {"ladder": [{**told, "right": TRIES}], "alone": [{"height": 2, "kept": False, "joined": False}]}]
    assert counted(rows) == [{"height": 2, "chains": 2, "alone_right": 0, "alone_wrong": 1, "ladder_right": 2, "ladder_wrong": 0}]
