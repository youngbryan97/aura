"""Read declared resource contention between distinct active goals."""
from collections.abc import Iterable, Mapping


def declared_goal_contention(goals: Iterable[object]) -> dict[str, tuple[str, ...]]:
    """Identify active goals that name the same resource."""
    resources: dict[str, set[str]] = {}
    for goal in goals:
        if not isinstance(goal, Mapping):
            continue
        resource = goal.get("resource")
        if not isinstance(resource, str) or not (resource := resource.strip()) or resource == "general":
            continue
        label = goal.get("objective") or goal.get("goal") or goal.get("name") or goal.get("description")
        if isinstance(label, str) and (label := " ".join(label.split())):
            resources.setdefault(resource, set()).add(label)
    return {resource: tuple(sorted(group)) for resource, group in sorted(resources.items()) if len(group) > 1}
