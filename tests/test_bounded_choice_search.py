from dataclasses import dataclass

from core.cognition.bounded_choice_search import search_choices


def test_an_unfinished_pass_cannot_replace_the_completed_decision():
    edges = {"start": ("stable", "unproven"), "stable": ("low",), "unproven": ("high",)}
    values = {"stable": 2, "unproven": 1, "low": -5, "high": 10}

    def run(nodes):
        return search_choices(
            "start", legal=edges.__getitem__, follow=lambda _, edge: edge, maximizing=lambda _: True,
            evaluate=lambda state, depth: values[state] if depth == 0 or state not in edges else None,
            maximum_depth=2, node_limit=nodes,
        )

    assert (run(5).action, run(5).depth) == ("stable", 1)
    assert (run(6).action, run(6).depth) == ("unproven", 2)
    assert run(0).action is None


@dataclass(frozen=True)
class Work:
    left: int
    capacity: int
    interventions: int


def test_shared_work_states_preserve_exact_values_across_cutoffs():
    def after(state, assigned):
        return Work(state.left - 1, state.capacity - assigned, state.interventions + int(assigned != 0))

    def legal(state):
        return range(min(state.capacity, 3) + 1)

    def maximizing(state):
        return state.left % 3 != 0

    def evaluation(state, depth):
        if state.left == 0:
            return 2**80 + state.capacity**2 - 4 * state.interventions
        assert depth > 0
        return None

    def brute(state):
        terminal = evaluation(state, state.left)
        if terminal is not None:
            return terminal
        choose = max if maximizing(state) else min
        return choose(brute(after(state, action)) for action in legal(state))

    start = Work(8, 9, 0)
    settings = {
        "legal": legal, "follow": after, "maximizing": maximizing, "evaluate": evaluation,
        "maximum_depth": start.left, "initial_depth": start.left,
    }
    fresh = search_choices(start, **settings, cache_entries=0)
    reused = search_choices(start, **settings)
    assert reused.value == fresh.value == brute(start)
    assert brute(after(start, reused.action)) == reused.value
    assert reused.reused > 0
    assert reused.visited < fresh.visited


def test_cancellation_preserves_the_scope_of_the_action_set():
    result = search_choices(
        "start", legal=lambda state: ("one", "two"), follow=lambda _, edge: edge, maximizing=lambda _: True,
        evaluate=lambda _state, _depth: 10,
        maximum_depth=12, stop_requested=lambda: True, root_actions=("two",),
    )
    assert result.action is None and result.visited == 0


def test_unavailable_custom_keys_leave_distinct_values_uncached():
    result = search_choices(
        "root", legal=lambda _state: ("low", "high"), follow=lambda _state, action: action,
        maximizing=lambda _state: True, evaluate=lambda state, _depth: {"low": 1, "high": 2}[state],
        maximum_depth=1, value_key=lambda _state: None,
    )
    assert (result.value, result.action) == (2, "high")
    assert result.reused == 0
