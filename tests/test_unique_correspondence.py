"""Compare the forced assignments against every small bijection."""

from itertools import permutations, product

from core.learning.paired_roles import unique_correspondence


def test_all_bipartite_graphs_through_three_by_three():
    for size in (1, 2, 3):
        names = tuple("abc"[:size])
        slots = tuple("xyz"[:size])
        for graph in product((True, False), repeat=size**2):
            choices = {slot: {name for j, name in enumerate(names) if graph[i * size + j]}
                       for i, slot in enumerate(slots)}
            solutions = [dict(zip(slots, perm, strict=True)) for perm in permutations(names)
                         if all(value in choices[key] for key, value in zip(slots, perm, strict=True))]
            assert unique_correspondence(set(names), choices) == (solutions[0] if len(solutions) == 1 else None)


def test_unrelated_or_partial_slots_do_not_choose_a_schema():
    assert unique_correspondence({"a"}, {"x": {"b"}}) is None
    assert unique_correspondence({"a", "b"}, {"x": {"a"}}) is None
    assert unique_correspondence(set(), {}) is None
