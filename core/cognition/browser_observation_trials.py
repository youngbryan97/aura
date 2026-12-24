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
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from typing import Any, Literal

from core.cognition.finite_trace_acquisition import (
    PublicHistoryInstrument,
    PublicObservation,
    TraceReadStopped,
    acquire_public_history,
)
from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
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
from core.runtime.page_gateway import await_browser_call, get_page_gateway, page_script

_SOURCE = "cognition.browser_observation_trials"
_ORIGIN = "https://work-experiment.invalid"
_CONTROLS = 'button,input[type="checkbox"],input[type="radio"],select,option'
# Retain element handles across the decision. Replacing a button with a
# lookalike must not redirect a click to the replacement.
_READ = page_script(r"""nodes => {
    const fail = reason => ({reason});
    const all = document.querySelectorAll('*');
    if (all.length > 2048) return fail('surface_too_large');
    const selector = 'button,input[type="checkbox"],input[type="radio"],select,option';
    const controls = Array.from(document.querySelectorAll(selector));
    if (nodes.length !== controls.length || nodes.some((n, i) => controls[i] !== n))
        return fail('control_replaced');
    const role = e => e.matches('button') ? 'button' : e.matches('select') ? 'combobox' :
        e.matches('option') ? 'option' : e.type;
    const visible = e => e.getClientRects().length && e.checkVisibility({opacityProperty: true,
        visibilityProperty: true}) && !e.closest('[hidden],[inert],[aria-hidden="true"]');
    for (const e of all) {
        if (e.shadowRoot || e.matches('iframe,frame,object,embed,canvas'))
            return fail('unsupported_surface');
        if (!visible(e)) continue;
        if (e.matches('select') && (e.multiple || e.size > 1)) return fail('unsupported_select');
        if (e.matches(selector)) {
            if (e.hasAttribute('role') && e.getAttribute('role') !== role(e))
                return fail('unsupported_role');
            continue;
        }
        if (e.tabIndex >= 0 || e.isContentEditable || e.onclick || e.matches(
            'input,select,textarea,a[href],summary,audio[controls],video[controls],[draggable="true"],' +
            '[role]:not([role="status"],[role="alert"],[role="heading"],[role="main"],[role="group"],[role="region"])'))
            return fail('incomplete_control_inventory');
    }
    const normalized = text => (text || '').trim().replace(/\s+/g, ' ');
    const fields = [], unconfirmedFields = [];
    let phrase = '', unconfirmed = false, count = 0, characters = 0;
    const range = document.createRange();
    const finishPhrase = () => {
        const value = normalized(phrase);
        if (value) (unconfirmed ? unconfirmedFields : fields).push(value);
        phrase = '';
        unconfirmed = false;
    };
    const transparent = color => color === 'transparent'
        || /(?:^rgba\([^)]*,|\/)\s*0(?:\.0+)?%?\)$/.test(color);
    const hasEffect = (value, neutral = 'none') => !!value && value !== neutral;
    const hasGeneratedContent = (element, pseudo) => {
        const content = getComputedStyle(element, pseudo).content;
        return !!content && !['none', 'normal', '""', "''"].includes(content);
    };
    const clipsOverflow = /^(?:auto|scroll|hidden|clip)$/;
    const clipped = (rect, clips) => clips.some(({x, y, left, top, right, bottom}) =>
        (x && (rect.left < left - 0.5 || rect.right > right + 0.5))
        || (y && (rect.top < top - 0.5 || rect.bottom > bottom + 0.5)));
    const readText = (node, inherited, depth = 0) => {
        if (++count > 4096 || depth > 96) return false;
        if (node.nodeType === Node.TEXT_NODE) {
            const value = node.data;
            let unsupported = false;
            if (value.trim()) {
                range.selectNodeContents(node);
                const boxes = Array.from(range.getClientRects()).filter(rect => rect.width > 0 && rect.height > 0);
                if (!boxes.length) return true;
                unsupported = inherited.unsupported || inherited.unconfirmedColor
                    || boxes.some(rect => clipped(rect, inherited.clips));
            }
            characters += value.length;
            if (characters > 8192) return false;
            const lines = inherited.keepLines ? value.split(/\r\n|\n|\r/) : [value];
            lines.forEach((line, index) => {
                if (index) finishPhrase();
                unconfirmed ||= unsupported && !!line.trim();
                phrase += line;
            });
            return true;
        }
        if (!(node instanceof Element)) return true;
        if (node.matches('script,style,template,noscript,title,desc,defs,[hidden],[inert],[aria-hidden="true"]'))
            return true;
        const style = getComputedStyle(node);
        if (style.display === 'none' || style.visibility !== 'visible' || Number(style.opacity) === 0
            || style.contentVisibility === 'hidden') return true;
        if (node.matches('br,hr,button,input,select')) {
            finishPhrase();
            return true;
        }
        // Formatting a word does not create another field. Block boundaries,
        // controls and explicit line breaks cannot create text by adjacency.
        const separate = node.matches('svg,math') || (style.display !== 'inline' && style.display !== 'contents');
        if (separate) finishPhrase();
        const before = hasGeneratedContent(node, '::before')
            || (style.display === 'list-item' && hasGeneratedContent(node, '::marker'));
        const after = hasGeneratedContent(node, '::after');
        const unsupportedPaint = hasEffect(style.clip, 'auto') || [
            style.clipPath, style.webkitClipPath, style.maskImage, style.webkitMaskImage,
            style.filter, style.webkitFilter, style.textTransform,
        ].some(value => hasEffect(value));
        const unsupported = inherited.unsupported || before || after || unsupportedPaint;
        const x = separate && clipsOverflow.test(style.overflowX);
        const y = separate && clipsOverflow.test(style.overflowY);
        let clips = inherited.clips;
        if (x || y) {
            const bounds = node.getBoundingClientRect();
            const left = bounds.left + node.clientLeft, top = bounds.top + node.clientTop;
            clips = [...clips, {x, y, left, top, right: left + node.clientWidth, bottom: top + node.clientHeight}];
        }
        const textStyle = {
            unsupported, clips, keepLines: /^(?:pre|break-spaces)/.test(style.whiteSpace),
            unconfirmedColor: transparent(style.webkitTextFillColor || style.color),
        };
        // Generated inline content affects its neighbors, even without DOM text.
        unconfirmed ||= before;
        for (const child of node.childNodes) {
            if (!readText(child, textStyle, depth + 1)) return false;
        }
        unconfirmed ||= after;
        if (separate) finishPhrase();
        return true;
    };
    if (!readText(document.body, {clips: [], unsupported: false})) return fail('surface_too_large');
    finishPhrase();
    if ([...fields, ...unconfirmedFields].join(' ').length > 4096) return fail('surface_too_large');
    const ids = new Map();
    for (const e of all) {
        if (e.id) ids.set(e.id, ids.has(e.id) ? null : e);
    }
    let invalidReference = false;
    const referencedName = element => {
        if (!element.hasAttribute('aria-labelledby')) return null;
        const names = normalized(element.getAttribute('aria-labelledby')).split(' ');
        const targets = names.map(id => ids.get(id));
        if (names.length > 8 || new Set(names).size !== names.length || targets.some(node =>
            !node || node === element || !visible(node) || node.hasAttribute('aria-labelledby'))) {
            invalidReference = true;
            return '';
        }
        const terms = targets.map(node => labelText(node, true));
        if (terms.some(text => !text)) invalidReference = true;
        return normalized(terms.join(' '));
    };
    const context = element => {
        const path = [];
        for (let group = element.parentElement; group && group !== document.body; group = group.parentElement) {
            if (!group.matches('fieldset,section,[role="group"],[role="region"]')) continue;
            const legend = group.matches('fieldset') && group.querySelector(':scope > legend');
            const name = referencedName(group) ??
                normalized(group.getAttribute('aria-label') || (legend && visible(legend) && legend.innerText));
            if (name) path.unshift(name);
        }
        return path;
    };
    const labelText = (label, insideControl = false) => {
        const words = [];
        const walk = document.createTreeWalker(label, NodeFilter.SHOW_TEXT);
        while (walk.nextNode()) {
            const parent = walk.currentNode.parentElement;
            if (visible(parent) && !parent.closest('input,select,script,style')
                    && (insideControl || !parent.closest('button')))
                words.push(walk.currentNode.textContent);
        }
        return normalized(words.join(' '));
    };
    const controlName = e => referencedName(e) ?? normalized(e.getAttribute('aria-label') || (
        e.matches('input,select') ? Array.from(e.labels).map(labelText).join(' ') : e.innerText));
    const disabled = e => e.matches(':disabled') || !!e.closest('[aria-disabled="true"]');
    const rows = nodes.map(e => {
        if (e.matches('option')) {
            const select = e.closest('select');
            if (!select || !visible(select) || e.closest('[hidden],[inert],[aria-hidden="true"]')
                    || getComputedStyle(e).display === 'none' || getComputedStyle(e).visibility === 'hidden') return null;
            const group = e.closest('optgroup');
            const path = [...context(select), controlName(select)];
            if (group) path.push(normalized(group.label));
            return [role(e), referencedName(e) ?? normalized(e.label), disabled(select) || disabled(e),
                    e.selected, path, nodes.indexOf(select)];
        }
        if (!visible(e)) return null;
        return [role(e), controlName(e), disabled(e),
                e.matches('input') ? e.checked : e.getAttribute('aria-pressed'), context(e)];
    });
    return invalidReference ? fail('unresolved_control_label') : {fields, unconfirmedFields, rows};
}""")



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
        *, surface_goal: SurfaceGoal | None = None,
    ) -> None:
        self.factory, self.load = context_factory, load
        self.key, self.value = key, value
        self.surface_goal = surface_goal
        self.resources = AsyncExitStack()
        self.actions: dict[str, _Target] = {}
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

    async def reset(self) -> PublicObservation:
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
        sample = await self.observe()
        if sample.reading.terminal == 1:
            raise TraceReadStopped("goal_already_present", {})
        return sample

    def check_scope(self) -> None:
        if (self.changed or self.page.url != self.address or self.context.pages != [self.page]
                or len(self.page.frames) != 1):
            raise TraceReadStopped("trial_surface_changed", {})

    async def read(self) -> tuple[str, dict[str, _Target], bool]:
        self.check_scope()
        raw = await get_page_gateway().read(self.page, _READ, self.elements, source=_SOURCE)
        self.check_scope()
        reading, actions = _inventory(raw)
        reached = (_surface_goal_matches(raw, self.surface_goal) if self.surface_goal is not None
                   else await self.matches_stored_goal())
        self.check_scope()
        return reading, actions, reached

    async def observe(self) -> PublicObservation:
        if await self.page.locator(_CONTROLS).count() > 32:
            raise TraceReadStopped("too_many_controls", {})
        self.elements = await self.page.query_selector_all(_CONTROLS)
        self.reading, self.actions, self.reached = await self.read()
        terminal = 1 if self.reached else -1 if not self.actions else None
        return PublicObservation(StateObservation(
            observation=self.reading, legal_actions=sorted(self.actions) if terminal is None else [], terminal=terminal,
        ))

    async def attempt(self, action: str) -> tuple[bool, PublicObservation]:
        if self.reached or action not in self.actions or await self.read() != (self.reading, self.actions, self.reached):
            raise TraceReadStopped("stale_control", {})
        target = self.actions[action]
        if isinstance(target, tuple):
            select, choice = target
            await get_page_gateway().select_option(self.elements[select], element=self.elements[choice],
                                             source=_SOURCE, timeout=1500)
        else:
            if isinstance(target, _PixelPoint):
                receiver, args, options = self.page.mouse, (target.x, target.y), {}
            else:
                receiver, args, options = self.elements[target], (), {"timeout": 1500}
            await get_page_gateway().click(receiver, *args, source=_SOURCE, **options)
        return True, await self.observe()

    async def confirm(self) -> bool:
        self.check_scope()
        if self.surface_goal is not None:
            # Read the replay's current surface in one browser evaluation.
            # The replay's terminal flag does not supply the verification.
            _, _, reached = await self.read()
            return reached
        await self.page.close()
        return not self.changed and await self.matches_stored_goal()


class _PixelEpisode(_Episode):
    """A screenshot can suggest experiments, never an exhaustive inventory."""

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
        else:
            proposals = {canonical_request_hash(["region", x, y]): (x, y) for x, y in frame.centers}
        reached = await self.matches_stored_goal()
        self.check_scope()
        return fingerprint, {name: _PixelPoint(*point) for name, point in proposals.items()}, reached

    async def observe(self) -> PublicObservation:
        self.reading, self.actions, self.reached = await self.read()
        return PublicObservation(
            StateObservation(observation=self.reading, terminal=1 if self.reached else None),
            () if self.reached else tuple(sorted(self.actions)),
        )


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
    surface_goal: SurfaceGoal | None = None, observation_budget: int = 24,
    transition_budget: int = 64, history_depth: int = 4, close_inventory: bool = False,
    memory: FiniteOutcomeMemory | None = None,
    observation: Literal["controls", "pixels"] = "controls",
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
                or not isinstance(surface_goal, (VisibleTextGoal, ControlStateGoal, AllSurfaceGoals))):
            raise ValueError("expected one admitted surface goal")
        goal_identity = surface_goal.model_dump(mode="json")
    if observation not in ("controls", "pixels"):
        raise ValueError("unknown observation instrument")
    if observation == "pixels" and (close_inventory or surface_goal is not None):
        raise ValueError("pixel trials need an independent storage goal and an open inventory")
    episode_type = _PixelEpisode if observation == "pixels" else _Episode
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
        instrument = "isolated_browser_pixels.v1" if observation == "pixels" else "isolated_browser.v1"
        routes = memory.routes(
            instrument=instrument, goal=canonical_request_hash(goal_identity),
            projection=_PixelEpisode.project if observation == "pixels" else None,
        ) if memory else None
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
    if observation == "pixels":
        result["instrument"] = "viewport_pixels"
    result["require_closed_inventory"] = close_inventory
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def compare_browser_trial_outcomes(
    training: dict[str, Any], later: dict[str, Any], *, feature_fields: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Score an outcome estimate on readings from a second browser trial.

    The adapter must have acquired a closed inventory and verified a fresh
    replay for each trial. The evaluator rechecks both finite models and
    fits its features only on the training trial. Its scores cannot certify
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

    source = checked_trace(training)
    holdout = checked_trace(later)
    evaluation = evaluate_observed_task(ObservedTaskEvaluation(
        trace=source, holdout=ObservedTaskProjection(trace=holdout),
        feature_fields=feature_fields, discover_feature_fields=feature_fields is None,
    ))
    result = {
        "schema": "aura.browser_trial_outcome_transfer.v1",
        "training_trial": training["receipt_sha256"], "evaluation_trial": later["receipt_sha256"],
        "evaluation": evaluation,
    }
    return {**result, "receipt_sha256": canonical_request_hash(result)}
