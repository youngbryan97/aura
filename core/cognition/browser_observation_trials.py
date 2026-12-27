"""Acquire and replay a bounded, isolated browser task from its visible controls.

The host supplies a fresh offline trial context and a loader for one trial
document. The task is to reach a host-requested observable condition. The
page supplies no goal, selectors, script, text input or URLs.
Coverage includes native buttons, checkboxes, radio controls and single-select controls on one surface.
A separate instrument proposes trial locations from viewport pixels alone.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from typing import Any, Literal

from core.cognition.browser_surface_observation import READ_SURFACE
from core.cognition.browser_table_observation import ObservedBrowserTable, READ_TABLE, TableGoal, observed_browser_table
from core.cognition.finite_trace_acquisition import (
    PublicHistoryInstrument,
    PublicObservation,
    TraceReadStopped,
    acquire_public_history,
)
from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.observed_route_memory import ObservedRouteMemory, RankedRouteMemory
from core.cognition.pixel_goal import PixelColorGoal, pixel_goal_matches
from core.cognition.procedure import Precondition
from core.cognition.surface_goal import AllSurfaceGoals, ControlStateGoal, SurfaceCondition, SurfaceGoal, VisibleTextGoal
from core.cognition.observed_task_learning import (
    ObservedTask,
    ObservedTaskEvaluation,
    ObservedTaskProjection,
    evaluate_observed_task,
    replay_observed_task,
)
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.lockdep import checked_async_lock
from core.runtime.page_gateway import PageScript, await_browser_call, get_page_gateway

_SOURCE = "cognition.browser_observation_trials"
_ORIGIN = "https://work-experiment.invalid"
_CONTROLS = 'button,input[type="checkbox"],input[type="radio"],select,option'


def _control_for_goal(raw: dict[str, Any], goal: ControlStateGoal) -> int | None:
    matches = [index for index, row in enumerate(raw["rows"]) if row is not None
               and (row[0], row[1], tuple(row[4])) == (goal.role, goal.name, goal.context)]
    return matches[0] if len(matches) == 1 else None


def _surface_condition_matches(raw: dict[str, Any], goal: SurfaceCondition) -> bool:
    """Apply the shared typed precondition semantics to an observed value."""
    if isinstance(goal, VisibleTextGoal):
        seen = any(" ".join(text.split()) == goal.text for text in raw["fields"])
        if not seen and goal.text in raw.get("unconfirmedFields", ()):
            raise TraceReadStopped("visible_text_appearance_unconfirmed", {})
        return Precondition("visible", "boolean", equals=True).satisfied_by({"visible": seen})
    index = _control_for_goal(raw, goal)
    if index is None:
        return False
    state = raw["rows"][index][3]
    if goal.role == "button":
        state = {"true": True, "false": False}.get(state)
    return Precondition("control", "boolean", equals=goal.state).satisfied_by({"control": state})


def _surface_goal_matches(raw: dict[str, Any], goal: SurfaceGoal) -> bool:
    conditions = goal.conditions if isinstance(goal, AllSurfaceGoals) else (goal,)
    return all(_surface_condition_matches(raw, condition) for condition in conditions)


def _inventory(result: dict[str, Any]) -> tuple[str, dict[str, int | tuple[int, int]]]:
    """Translate observed choices to opaque identities, never to executable strings."""
    if reason := result.get("reason"):
        raise TraceReadStopped(reason, {})
    controls = {}
    actions = {}
    for index, row in enumerate(result["rows"]):
        if row is None:
            continue
        role, name, disabled, state, context, *parent = row
        if not name or len(name) > 128:
            raise TraceReadStopped("invalid_control_name", {})
        if len(context) > 8 or any(not group or len(group) > 128 for group in context):
            raise TraceReadStopped("unsupported_control_scope", {})
        identity = [role, name, context] if context else [role, name]
        key = canonical_request_hash(identity)
        if key in controls:
            raise TraceReadStopped("ambiguous_control", {})
        controls[key] = [disabled, state]
        if not disabled and role != "combobox":
            actions[key] = (parent[0], index) if parent else index
    reading = json.dumps({
        "text": canonical_request_hash(result["fields"]),
        **({"unconfirmed_text": canonical_request_hash(result["unconfirmedFields"])}
           if result.get("unconfirmedFields") else {}),
        "controls": canonical_request_hash(controls),
        "available": len(actions),
    }, separators=(",", ":"))
    return reading, actions


@dataclass(frozen=True, slots=True)
class _PixelPoint:
    x: int
    y: int


_Target = int | tuple[int, int] | _PixelPoint


class _Episode:
    def __init__(
        self, context_factory: Callable[[], AbstractAsyncContextManager[Any]],
        load: Callable[[Any], Awaitable[Any]], key: str | None, value: str | None,
        *, surface_goal: SurfaceGoal | PixelColorGoal | TableGoal | None = None,
    ) -> None:
        self.factory, self.load = context_factory, load
        self.key, self.value = key, value
        self.surface_goal = surface_goal
        self.table: ObservedBrowserTable | None = None
        self.resources = AsyncExitStack()
        self.actions: dict[str, _Target] = {}
        self.crop_classes: dict[str, dict[str, str]] = {}
        self.palette_classes: dict[str, dict[str, str]] = {}
        self.context: Any = None
        self.page: Any = None
        self.changed = False
        self.reached = False

    async def matches_stored_goal(self) -> bool:
        # Browser storage is independent of DOM assertions. A read after
        # page closure also catches a write undone by a pagehide handler.
        storage = await self.context.storage_state()
        return any(
            row["name"] == self.key and row["value"] == self.value
            for site in storage["origins"] if site["origin"] == _ORIGIN
            for row in site["localStorage"]
        )

    def _changed(self, *_: Any) -> None:
        self.changed = True

    async def open(self) -> None:
        await self.resources.aclose()
        self.context = await self.resources.enter_async_context(self.factory())
        if self.context.pages:
            raise TraceReadStopped("trial_context_in_use", {})
        await self.context.set_offline(True)
        self.page = await get_page_gateway().new_page(self.context, source=_SOURCE)
        self.changed = False
        self.context.on("page", self._changed)
        self.page.on("pageerror", self._changed)
        response = await self.load(self.page)
        if not response or not response.ok or not response.url.startswith(_ORIGIN + "/"):
            raise TraceReadStopped("outside_trial_document", {})
        self.address = response.url
        self.page.on("framenavigated", self._changed)

    async def reset(self) -> PublicObservation:
        await self.open()
        sample = await self.observe()
        if sample.reading.terminal == 1:
            raise TraceReadStopped("goal_already_present", {})
        return sample

    def check_scope(self) -> None:
        if (self.changed or self.page.url != self.address or self.context.pages != [self.page]
                or len(self.page.frames) != 1):
            raise TraceReadStopped("trial_surface_changed", {})

    async def _observe_controls(self) -> None:
        if await self.page.locator(_CONTROLS).count() > 32:
            raise TraceReadStopped("too_many_controls", {})
        self.elements = await self.page.query_selector_all(_CONTROLS)
        if len(self.elements) > 32:
            raise TraceReadStopped("too_many_controls", {})

    async def read_snapshot(self, script: PageScript, arguments: Any) -> Any:
        self.check_scope()
        raw = await get_page_gateway().read(self.page, script, arguments, source=_SOURCE)
        self.check_scope()
        return raw

    async def read_table(self, goal: TableGoal, max_rows: int, max_columns: int) -> ObservedBrowserTable | None:
        raw = await self.read_snapshot(
            READ_TABLE, {"caption": goal.caption, "column": goal.column, "maxRows": max_rows, "maxColumns": max_columns},
        )
        if isinstance(raw, dict) and raw.get("busy") is True:
            raise TraceReadStopped("surface_busy", {})
        if isinstance(raw, dict) and raw.get("ambiguous") is True:
            raise TraceReadStopped("ambiguous_table_column", {})
        return observed_browser_table(raw, max_rows=max_rows, max_columns=max_columns, column=goal.column)

    async def read(self, *, text_only: bool = False) -> tuple[str, dict[str, _Target], bool]:
        raw = await self.read_snapshot(READ_SURFACE, None if text_only else self.elements)
        if reason := raw.get("reason"):
            raise TraceReadStopped(reason, {})
        if isinstance(self.surface_goal, TableGoal):
            from core.learning.observed_procedure import MAX_ROWS
            from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS

            reading, actions = (canonical_request_hash(raw), {}) if text_only else _inventory(raw)
            self.table = await self.read_table(self.surface_goal, MAX_ROWS * 2, MAX_SEMANTIC_PROGRAM_INPUTS + 1)
            if self.table is not None:
                # Both instruments stop at precisely the same observation.
                return "table:" + canonical_request_hash(self.table.cells()), {}, True
            return reading, actions, False
        if text_only:
            if self.surface_goal is None:
                raise TraceReadStopped("missing_surface_goal", {})
            return canonical_request_hash(raw), {}, _surface_goal_matches(raw, self.surface_goal)
        reading, actions = _inventory(raw)
        reached = (_surface_goal_matches(raw, self.surface_goal) if self.surface_goal is not None
                   else await self.matches_stored_goal())
        self.check_scope()
        return reading, actions, reached

    async def _wait_for_render[T](self, sample: Callable[[], Awaitable[T]]) -> T:
        """Read a declared pending update without sending another action."""
        deadline = asyncio.get_running_loop().time() + 1.25
        while True:
            try:
                self.check_scope()
                return await sample()
            except TraceReadStopped as exc:
                remaining = deadline - asyncio.get_running_loop().time()
                if str(exc) != "surface_busy" or remaining <= 0:
                    raise
            await asyncio.sleep(min(0.06, remaining))

    async def _settled_control_read(self) -> tuple[str, dict[str, _Target], bool]:
        async def sample() -> tuple[str, dict[str, _Target], bool]:
            await self._observe_controls()
            return await self.read()

        return await self._wait_for_render(sample)

    async def observe(self) -> PublicObservation:
        self.reading, self.actions, self.reached = await self._settled_control_read()
        return self._control_observation()

    def _control_observation(self) -> PublicObservation:
        terminal = 1 if self.reached else -1 if not self.actions else None
        return PublicObservation(StateObservation(
            observation=self.reading, legal_actions=sorted(self.actions) if terminal is None else [], terminal=terminal,
        ))

    async def _check_current(self) -> None:
        if await self.read() != (self.reading, self.actions, self.reached):
            raise TraceReadStopped("stale_control", {})

    async def attempt(self, action: str) -> tuple[bool, PublicObservation]:
        if self.reached or action not in self.actions:
            raise TraceReadStopped("stale_control", {})
        await self._check_current()
        target = self.actions[action]
        if isinstance(target, tuple):
            select, choice = target
            await get_page_gateway().select_option(self.elements[select], element=self.elements[choice],
                                             source=_SOURCE, timeout=1500)
        else:
            if isinstance(target, _PixelPoint):
                receiver, args, options = self.page.mouse, (target.x, target.y), {"after_move": self._check_current}
            else:
                receiver, args, options = self.elements[target], (), {"timeout": 1500}
            await get_page_gateway().click(receiver, *args, source=_SOURCE, **options)
        return True, await self.observe()

    async def confirm(self) -> bool:
        self.check_scope()
        if self.surface_goal is not None:
            # Read the replay's current surface in one browser evaluation.
            # The replay's terminal flag does not supply the verification.
            return self.reached and await self.read() == (self.reading, self.actions, self.reached)
        await self.page.close()
        return not self.changed and await self.matches_stored_goal()


async def observe_trial_table(
    context_factory: Callable[[], AbstractAsyncContextManager[Any]],
    load: Callable[[Any], Awaitable[Any]],
    caption: str | None, *, max_rows: int, max_columns: int, column: str | None = None,
) -> ObservedBrowserTable | None:
    """Read a table inside the same owned document boundary as workflow trials."""
    episode = _Episode(context_factory, load, None, None)
    async with episode.resources:
        try:
            await episode.open()
            goal = TableGoal(caption=caption, column=column)
            return await episode._wait_for_render(lambda: episode.read_table(goal, max_rows, max_columns))
        except TraceReadStopped as exc:
            if str(exc) == "ambiguous_table_column":
                raise ValueError("More than one visible table has that outcome. Name the table.") from exc
            return None


class _PixelEpisode(_Episode):
    """A screenshot can suggest experiments, never an exhaustive inventory."""

    def action_classes(self, reading: StateObservation) -> dict[str, str] | None:
        return self.crop_classes.get(reading.observation.removeprefix("pixels:"))

    def palette_action_classes(self, reading: StateObservation) -> dict[str, str] | None:
        return self.palette_classes.get(reading.observation.removeprefix("pixels:"))

    def palette_projection(self, reading: StateObservation) -> str | None:
        if reading.terminal is None and self.palette_action_classes(reading) is None:
            return None
        return self.project(reading)

    @staticmethod
    def project(reading: StateObservation) -> str | None:
        # A terminal hypothesis only predicts that the independent goal was reached.
        if reading.terminal is not None:
            return "terminal"
        return reading.observation.partition(":")[2] or None

    async def read(self) -> tuple[str, dict[str, _Target], bool]:
        from core.cognition.visual_probes import visual_probes

        self.check_scope()
        viewport = self.page.viewport_size
        if not viewport or viewport["width"] * viewport["height"] > 2_100_000:
            raise TraceReadStopped("unbounded_viewport", {})
        image = await self.page.screenshot(type="png", scale="css", timeout=2000)
        try:
            frame = await asyncio.to_thread(visual_probes, image, (viewport["width"], viewport["height"]))
        except (OSError, ValueError) as exc:
            raise TraceReadStopped("unconfirmed_pixel_frame", {}) from exc
        # This map never leaves the experiment. No saved coordinates can
        # be supplied as actions to a fresh page.
        fingerprint = frame.fingerprint
        if frame.centers and len(set(frame.appearances)) == len(frame.centers):
            # The appearance of each target identifies it uniquely in this frame.
            # Movement across experiments may preserve the set. Dispatch still
            # requires an exact second capture within this particular experiment.
            proposals = dict(zip(frame.appearances, frame.centers, strict=True))
            fingerprint += ":" + canonical_request_hash(sorted(proposals))
            if frame.disjoint and len(set(frame.scale_classes)) == len(proposals):
                self.crop_classes[fingerprint] = dict(zip(frame.appearances, frame.scale_classes, strict=True))
            if frame.disjoint and all(frame.palette_classes) and len(set(frame.palette_classes)) == len(proposals):
                self.palette_classes[fingerprint] = dict(zip(frame.appearances, frame.palette_classes, strict=True))
        else:
            proposals = {canonical_request_hash(["region", x, y]): (x, y) for x, y in frame.centers}
        if self.surface_goal is None:
            reached = await self.matches_stored_goal()
        elif isinstance(self.surface_goal, PixelColorGoal):
            try:
                reached = await asyncio.to_thread(
                    pixel_goal_matches, image, (viewport["width"], viewport["height"]), self.surface_goal,
                )
            except (OSError, ValueError) as exc:
                raise TraceReadStopped("unconfirmed_pixel_goal", {}) from exc
        else:
            reading, _, reached = await super().read(text_only=True)
            if reached and isinstance(self.surface_goal, TableGoal):
                return reading, {}, True
        self.check_scope()
        return fingerprint, {name: _PixelPoint(*point) for name, point in proposals.items()}, reached

    async def _observation_read(self) -> tuple[str, dict[str, _Target], bool]:
        return await self.read()

    async def observe(self) -> PublicObservation:
        self.reading, self.actions, self.reached = await self._observation_read()
        # Keep a complete native inventory when the measurement trial has
        # one. Screenshot proposals below remain an open set of hints.
        if isinstance(self.surface_goal, TableGoal) and (self.reached or self.reading.startswith("controls:")):
            return self._control_observation()
        return PublicObservation(
            StateObservation(observation=self.reading, terminal=1 if self.reached else None),
            () if self.reached else tuple(sorted(self.actions)),
        )


class _AdaptiveEpisode(_PixelEpisode):
    """Test the native representation on each new surface, retaining an open inventory."""

    async def _observation_read(self) -> tuple[str, dict[str, _Target], bool]:
        return await self._settled_control_read()

    async def read(self) -> tuple[str, dict[str, _Target], bool]:
        try:
            reading, actions, reached = await _Episode.read(self)
        except TraceReadStopped as exc:
            if str(exc) not in {"unsupported_surface", "incomplete_control_inventory"}:
                raise
        else:
            if reached and isinstance(self.surface_goal, TableGoal):
                return reading, {}, True
            if reached or actions or isinstance(self.surface_goal, TableGoal):
                return "controls:" + canonical_request_hash(reading), actions, reached
        # Scope errors, changed handles, ambiguous labels and unsupported
        # paint never license a retry. The pixel path checks scope again.
        frame, actions, reached = await super().read()
        if reached and isinstance(self.surface_goal, TableGoal):
            return frame, {}, True
        return "pixels:" + frame, actions, reached

    @staticmethod
    def project(reading: StateObservation) -> str | None:
        if reading.terminal is not None:
            return "terminal"
        method, _, body = reading.observation.partition(":")
        if method == "controls":
            return reading.observation
        crops = body.partition(":")[2]
        return "pixels:" + crops if crops else None


def _replay_success(
    trace: FiniteTraceSpec, acquisition: dict[str, Any],
    port: PublicHistoryInstrument, confirm: Callable[[], bool], max_actions: int,
) -> dict[str, Any]:
    """Repeat a measured route without treating unvisited branches as solved."""
    route = tuple(acquisition["replayed_success"]["actions"])
    executed = []
    observations = []

    def finish(reason: str) -> dict[str, Any]:
        result = {
            "status": "verified" if reason == "goal_confirmed" else "unresolved",
            "reason": reason, "actions": executed, "observations": observations,
            "basis": "repeated_route", "acquisition_sha256": acquisition["receipt_sha256"],
        }
        return {**result, "receipt_sha256": canonical_request_hash(result)}

    if not 1 <= len(route) <= max_actions:
        return finish("no_bounded_winning_policy")
    sample = port.reset()
    for length in range(len(route) + 1):
        expected = trace.states.get(canonical_request_hash(route[:length]))
        reading = sample.reading
        observations.append(reading.model_dump(mode="json"))
        if reading != expected:
            return finish("public_reading_changed")
        if length == len(route):
            return finish("goal_confirmed" if reading.terminal == 1 and confirm() else "independent_goal_unconfirmed")
        action = route[length]
        available = reading.legal_actions
        if available is None:
            available = sorted(sample.action_hints)
            if available != trace.action_hints.get(canonical_request_hash(route[:length])):
                return finish("public_reading_changed")
        if reading.terminal is not None or reading.owner != "hers" or action not in available:
            return finish("stale_control")
        accepted, sample = port.attempt(action)
        if accepted is not True:
            return finish("unconfirmed_action_trial")
        executed.append(action)
    raise AssertionError("bounded replay must terminate")


async def run_browser_observation_trial(
    context_factory: Callable[[], AbstractAsyncContextManager[Any]],
    load: Callable[[Any], Awaitable[Any]],
    *, storage_key: str | None = None, expected_value: str | None = None,
    surface_goal: SurfaceGoal | PixelColorGoal | TableGoal | None = None, observation_budget: int = 24,
    transition_budget: int = 64, history_depth: int = 4, close_inventory: bool = False,
    memory: FiniteOutcomeMemory | None = None,
    observation: Literal["controls", "pixels", "adaptive"] = "controls",
) -> dict[str, Any]:
    """Use trial_context(ExperimentBrowser(...)) and open_trial as host ports.

    The loader takes only the newly created page and returns the trial response.
    Each reset disposes the entire old context, including during policy replay.
    The receipt attests to the host-requested observation in the isolated trial.
    Goal states are terminal for the task, even if the application permits more actions.
    """
    from playwright.async_api import Error as PlaywrightError

    if type(close_inventory) is not bool:
        raise ValueError("expected a Boolean inventory requirement")

    for budget, limit in ((observation_budget, 128), (transition_budget, 512), (history_depth, 16)):
        if type(budget) is not int or not 1 <= budget <= limit:
            raise ValueError("browser trial budgets must be positive and bounded")
    if surface_goal is None:
        if (not isinstance(storage_key, str) or not 1 <= len(storage_key) <= 256
                or not isinstance(expected_value, str) or len(expected_value) > 65536):
            raise ValueError("expected a bounded storage record")
        goal_identity = [storage_key, expected_value]
    else:
        if (storage_key is not None or expected_value is not None
                or not isinstance(surface_goal, (VisibleTextGoal, ControlStateGoal, AllSurfaceGoals, PixelColorGoal, TableGoal))):
            raise ValueError("expected one admitted surface goal")
        goal_identity = surface_goal.model_dump(mode="json")
    if observation not in ("controls", "pixels", "adaptive"):
        raise ValueError("unknown observation instrument")
    if isinstance(surface_goal, PixelColorGoal) and observation != "pixels":
        raise ValueError("a pixel goal requires the screenshot instrument")
    if observation == "pixels" and (close_inventory or (surface_goal is not None and not isinstance(surface_goal, PixelColorGoal))):
        raise ValueError("pixel trials require an independent stored or pixel goal and an open inventory")
    if observation == "adaptive":
        conditions = surface_goal.conditions if isinstance(surface_goal, AllSurfaceGoals) else (surface_goal,)
        if close_inventory or not all(isinstance(goal, (VisibleTextGoal, TableGoal)) for goal in conditions):
            raise ValueError("adaptive trials require visible text or a table and an open inventory")
    episode_type = {"controls": _Episode, "pixels": _PixelEpisode, "adaptive": _AdaptiveEpisode}[observation]
    episode = episode_type(context_factory, load, storage_key, expected_value, surface_goal=surface_goal)
    loop = asyncio.get_running_loop()
    gate = checked_async_lock("cognition.browser_observation_trial")
    stopped = False

    async def operate(method: Callable[..., Awaitable[Any]], *args: Any) -> Any:
        async with gate:
            if stopped:
                raise TraceReadStopped("trial_stopped", {})
            try:
                return await await_browser_call(method(*args), timeout=8)
            except (PlaywrightError, TimeoutError) as exc:
                raise TraceReadStopped("browser_read_or_action_failed", {"error": type(exc).__name__}) from exc

    def call(method: Callable[..., Awaitable[Any]], *args: Any) -> Any:
        # The learner is synchronous. Keep every browser operation on the
        # browser's owning loop and allow only one in flight at a time.
        return asyncio.run_coroutine_threadsafe(operate(method, *args), loop).result(timeout=12)

    def learn() -> dict[str, Any]:
        port = PublicHistoryInstrument(lambda: call(episode.reset), lambda action: call(episode.attempt, action))
        instrument = "isolated_browser.v1" if observation == "controls" else f"isolated_browser_{observation}.v1"
        goal = canonical_request_hash(goal_identity)
        primary = memory.routes(
            instrument=instrument, goal=goal,
            projection=episode.project if isinstance(episode, _PixelEpisode) else None,
            action_classes=episode.action_classes if isinstance(episode, _PixelEpisode) else None,
        ) if memory else None
        routes: ObservedRouteMemory | RankedRouteMemory | None = primary
        if primary is not None and memory is not None and isinstance(episode, _PixelEpisode):
            palette = memory.routes(
                instrument=instrument + ".palette", goal=goal, projection=episode.palette_projection,
                action_classes=episode.palette_action_classes, projection_only=True,
            )
            if palette is not None:
                routes = RankedRouteMemory(primary, palette)
        acquisition = acquire_public_history(
            instrument=port, observation_budget=observation_budget,
            transition_budget=transition_budget, history_depth=history_depth,
            stop_at_success=not close_inventory, route_memory=routes,
        )
        if acquisition["status"] != "proved":
            return {"status": "unresolved", "reason": acquisition["termination"], "acquisition": acquisition}
        trace = FiniteTraceSpec.model_validate(acquisition["trace"])

        def confirm() -> bool:
            return call(episode.confirm)

        task = None
        try:
            if acquisition["model"]["status"] == "proved":
                task = ObservedTask.from_trace(trace, memory=memory, retain_outcomes=False)
                replay = replay_observed_task(task, port, confirm, max_actions=history_depth)
            else:
                replay = _replay_success(trace, acquisition, port, confirm, history_depth)
        except TraceReadStopped as exc:
            return {"status": "unresolved", "reason": str(exc), "acquisition": acquisition}
        outcome = {"status": replay["status"], "reason": replay["reason"], "acquisition": acquisition, "replay": replay}
        if routes is not None:
            outcome["route_retained"] = routes.keep(trace, replay)
        if memory is not None and task is not None:
            if replay["status"] == "verified" and replay["reason"] == "goal_confirmed":
                memory.keep(task.world, task.certificate)
            outcome["outcome_memory"] = {"retained": memory.retained, "reused_decisions": memory.reused_decisions}
        return outcome

    try:
        async with asyncio.timeout(60):
            result = await asyncio.to_thread(learn)
    except TimeoutError:
        result = {"status": "unresolved", "reason": "browser_trial_timeout"}
    finally:
        stopped = True
        async with gate:
            await episode.resources.aclose()
    result["goal_sha256"] = canonical_request_hash(goal_identity)
    if surface_goal is not None:
        result["goal_observation"] = surface_goal.kind
    if isinstance(surface_goal, TableGoal) and result["status"] == "verified" and episode.table is not None:
        result["observed_table"] = episode.table.cells()
    if observation == "pixels":
        result["instrument"] = "viewport_pixels"
    elif observation == "adaptive":
        result["instrument"] = "adaptive"
        replay = result.get("replay", {})
        result["action_instruments"] = [
            row["observation"].partition(":")[0]
            for row in replay.get("observations", [])[:len(replay.get("actions", []))]
        ]
    result["require_closed_inventory"] = close_inventory
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def compare_browser_trial_outcomes(
    training: dict[str, Any], later: dict[str, Any], *, feature_fields: list[list[str]] | None = None,
    additional_training: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Score an outcome estimate on readings from a second browser trial.

    The adapter must have acquired a closed inventory and verified a fresh
    replay for each trial. The evaluator rechecks the finite models and
    fits its features only on the training trials. Its scores cannot certify
    dispatch or substitute for the browser's independent storage check.
    """
    def checked_trace(trial: dict[str, Any]) -> FiniteTraceSpec:
        body = {key: value for key, value in trial.items() if key != "receipt_sha256"}
        if (trial.get("receipt_sha256") != canonical_request_hash(body)
                or trial.get("status") != "verified"
                or trial.get("require_closed_inventory") is not True
                or trial.get("acquisition", {}).get("model", {}).get("status") != "proved"
                or trial.get("replay", {}).get("reason") != "goal_confirmed"):
            raise ValueError("outcome comparison requires a closed trial with verified replay")
        return FiniteTraceSpec.model_validate(trial["acquisition"]["trace"])

    if len(additional_training) > 3 or (additional_training and feature_fields is not None):
        raise ValueError("additional trials require field discovery and at most four training trials")
    source = checked_trace(training)
    extra = [checked_trace(trial) for trial in additional_training]
    holdout = checked_trace(later)
    evaluation = evaluate_observed_task(ObservedTaskEvaluation(
        trace=source, holdout=ObservedTaskProjection(trace=holdout),
        feature_fields=feature_fields, discover_feature_fields=feature_fields is None,
        additional_training=extra or None,
    ))
    result = {
        "schema": "aura.browser_trial_outcome_transfer.v1",
        "training_trial": training["receipt_sha256"], "evaluation_trial": later["receipt_sha256"],
        "evaluation": evaluation,
    }
    if additional_training:
        result["additional_training_trials"] = [trial["receipt_sha256"] for trial in additional_training]
    return {**result, "receipt_sha256": canonical_request_hash(result)}
