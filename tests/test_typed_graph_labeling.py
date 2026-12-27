from itertools import permutations
from random import Random

from core.reasoning.typed_graph_labeling import canonical_typed_relations


def test_canonicalization_preserves_the_exhaustive_minimum_with_loops_and_repeats():
    random = Random(27)
    size = 6
    for _ in range(12):
        kinds = tuple(random.choice(("a", "b")) for _ in range(size))
        sampled = tuple((random.choice(("near", "uses")), random.randrange(size), random.randrange(size))
                        for _ in range(15))
        edges = sampled + sampled[:2]
        expected = []
        for order in permutations(range(size)):
            positions = {old: new for new, old in enumerate(order)}
            expected.append((tuple(kinds[i] for i in order),
                             tuple(sorted((kind, positions[left], positions[right]) for kind, left, right in edges))))
        assert canonical_typed_relations(kinds, edges) == min(expected)


def test_canonicalization_preserves_symmetric_roles_and_checks_a_large_cycle():
    size = 22
    kinds = ("part",) * size
    fan = tuple(("reaches", size - 1, i) for i in range(size - 1))
    assert canonical_typed_relations(kinds, fan + fan)[1] == tuple(
        ("reaches", 0, i) for i in range(1, size) for _ in range(2))

    circuit = tuple(("leads", j, (j - 1) % size) for j in reversed(range(size)))
    assert canonical_typed_relations(kinds, circuit)[1] == tuple(
        ("leads", i, (i + 1) % size) for i in range(size))
