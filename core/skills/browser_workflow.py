"""Learn an explicitly supplied offline workflow through measured controls."""

from __future__ import annotations

import re
from hashlib import sha256
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from core.cognition.pixel_goal import PixelColorGoal, read_pixel_goal
from core.cognition.surface_goal import AllSurfaceGoals, SurfaceGoal, VisibleTextGoal, read_surface_goal
from core.cognition.structured_operation_arguments import read_json_literal
from core.runtime.argument_types import ArgumentType, LocatedAction
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.skills.base_skill import BaseSkill


class _BrowserTrialDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    document: str = Field(min_length=1, max_length=30_000)
    history_depth: int = Field(default=4, ge=1, le=8)
    observation_budget: int = Field(default=24, ge=1, le=64)
    transition_budget: int = Field(default=64, ge=1, le=128)
    close_inventory: bool = False

    @field_validator("document")
    @classmethod
    def bounded_document(cls, value: str) -> str:
        if "\x00" in value or len(value.encode("utf-8")) > 60_000:
            raise ValueError("The supplied document exceeds the trial source bounds.")
        return value


class BrowserTrialSpec(_BrowserTrialDocument):
    storage_key: str = Field(min_length=1, max_length=256)
    expected_value: str = Field(max_length=4096)


class BrowserPixelTrialSpec(BrowserTrialSpec):
    observation: Literal["pixels"]

    @field_validator("close_inventory")
    @classmethod
    def open_inventory(cls, value: bool) -> bool:
        if value:
            raise ValueError("Pixel observations cannot certify a complete control inventory.")
        return value


class BrowserSurfaceTrialSpec(_BrowserTrialDocument):
    surface_goal: SurfaceGoal

    @field_validator("surface_goal", mode="before")
    @classmethod
    def read_goal_words(cls, value: Any) -> Any:
        return read_surface_goal(value) if isinstance(value, str) else value


def _text_only(goal: SurfaceGoal) -> bool:
    conditions = goal.conditions if isinstance(goal, AllSurfaceGoals) else (goal,)
    return all(isinstance(item, VisibleTextGoal) for item in conditions)


class BrowserAdaptiveTrialSpec(BrowserSurfaceTrialSpec):
    observation: Literal["adaptive"]
    close_inventory: Literal[False] = False

    @field_validator("surface_goal")
    @classmethod
    def text_only(cls, value: SurfaceGoal) -> SurfaceGoal:
        if not _text_only(value):
            raise ValueError("The adaptive instrument requires a visible text goal.")
        return value


class BrowserPixelSurfaceTrialSpec(_BrowserTrialDocument):
    observation: Literal["pixels"]
    surface_goal: PixelColorGoal
    close_inventory: Literal[False] = False

    @field_validator("surface_goal", mode="before")
    @classmethod
    def read_goal_words(cls, value: Any) -> Any:
        return read_pixel_goal(value) if isinstance(value, str) else value


class BrowserMeasurementSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    observation: Literal["table", "find_table"]
    document: str = Field(min_length=1, max_length=30_000)
    caption: str | None = Field(default=None, min_length=1, max_length=96)
    outcome: str = Field(min_length=1, max_length=96)

    @classmethod
    def from_trial(cls, source: str) -> BrowserMeasurementSpec:
        return cls.model_validate(_trial_source(source))

    @field_validator("document")
    @classmethod
    def bounded_document(cls, value: str) -> str:
        return _BrowserTrialDocument.bounded_document(value)


_TRIAL = TypeAdapter(BrowserTrialSpec | BrowserSurfaceTrialSpec | BrowserPixelTrialSpec
                     | BrowserAdaptiveTrialSpec | BrowserPixelSurfaceTrialSpec | BrowserMeasurementSpec)


def _measurement_goal(words: str) -> dict[str, str] | None:
    """Only an explicit discovery request can activate controls. Labels are opaque."""
    from core.language.typography import quotation_spans

    if not 0 < len(words) <= 512:
        return None
    quotes = list(quotation_spans(words))
    if len(quotes) == 1:
        (a, b), = quotes
        command = " ".join(words[:a].casefold().split())
        mode = {"learn": "table", "read and learn": "table", "find and learn": "find_table"}.get(command)
        if mode and words[b:].strip() in {"", "."}:
            return {"observation": mode, "outcome": words[a + 1:b - 1]}
        return None
    if len(quotes) != 2:
        return None
    (a, b), (c, d) = quotes
    command = " ".join(words[:a].casefold().split())
    mode = {"read the table": "table", "read table": "table",
            "find the table": "find_table", "find table": "find_table"}.get(command)
    if (mode is None or not re.fullmatch(r",?\s+(?:and\s+|then\s+)learn\s+", words[b:c], re.I)
            or words[d:].strip() not in {"", "."}):
        return None
    return {"observation": mode, "caption": words[a + 1:b - 1], "outcome": words[c + 1:d - 1]}


def _trial_source(value: str) -> dict[str, Any]:
    """One owner goal line followed by the untouched trial document, or a typed JSON object."""
    if value.lstrip().startswith("{"):
        return read_json_literal(value)
    words, separator, document = value.partition("\n")
    if not separator or not document.lstrip().startswith("<"):
        raise ValueError("Supply a goal line followed by an offline HTML document.")
    if measurement := _measurement_goal(words):
        return {**measurement, "document": document}
    try:
        goal = read_surface_goal(words)
    except ValueError:
        read_pixel_goal(words)
        return {"surface_goal": words, "document": document, "observation": "pixels"}
    return {"surface_goal": words, "document": document, **({"observation": "adaptive"} if _text_only(goal) else {})}


class BrowserWorkflowInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    trial: Annotated[str, LocatedAction("learn", "in", "browser", "learn", ArgumentType.QUOTED_TEXT)] = Field(
        ..., min_length=1, max_length=60_000,
        description="A visible goal line followed by offline HTML, or JSON containing document and either "
                    "surface_goal or a storage_key and expected_value, with optional trial bounds. "
                    "For observation=table, name the outcome column and optionally the caption. Use find_table to allow "
                    "control trials inside the offline document to reach the table.",
    )

    @field_validator("trial")
    @classmethod
    def complete_trial(cls, value: str) -> str:
        _TRIAL.validate_python(_trial_source(value))
        return value


class BrowserWorkflowSkill(BaseSkill):
    name = "browser_workflow"
    description = ("Learn the controls and state transitions of a supplied offline browser document. "
                   "Discover a route to an explicitly supplied stored record, visible surface state or measured "
                   "pixel region and verify it in a fresh isolated context. "
                   "A named measurement table can supply examples for a checked numerical procedure.")
    input_model = BrowserWorkflowInput
    effect_scope = "sandboxed_compute"
    timeout_seconds = 150.0
    metabolic_cost = 2
    result_schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "effect_verified": {"type": "boolean"},
            "receipt": {"type": "object"},
        },
        "required": ["ok", "effect_verified"],
        "additionalProperties": True,
    }

    async def execute(self, params: BrowserWorkflowInput, context: dict[str, Any]) -> dict[str, Any]:
        from core.cognition.browser_observation_trials import run_browser_observation_trial
        from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
        from core.making.experiment_browser import open_experiment_browser, open_trial_document, trial_context
        from playwright.async_api import Error as PlaywrightError

        params = BrowserWorkflowInput.model_validate(params)
        supplied = _trial_source(params.trial)
        spec = _TRIAL.validate_python(supplied)
        if isinstance(spec, BrowserMeasurementSpec):
            from core.skills.browser_measurements import learn_browser_measurements

            return await learn_browser_measurements(
                spec.document, spec.caption, spec.outcome, discover=spec.observation == "find_table",
                measurements_only=context.get("browser_measurements_only") is True,
            )
        instrument = None
        if isinstance(spec, BrowserTrialSpec):
            goal_args = {"storage_key": spec.storage_key, "expected_value": spec.expected_value}
            goal_identity = [spec.storage_key, spec.expected_value]
            completion = "the requested stored record"
            if isinstance(spec, BrowserPixelTrialSpec):
                goal_args["observation"] = spec.observation
                instrument = "viewport_pixels"
        else:
            goal_args = {"surface_goal": spec.surface_goal}
            completion = "the requested visible surface state"
            if isinstance(spec, BrowserAdaptiveTrialSpec):
                goal_args["observation"] = spec.observation
                instrument = "adaptive"
            elif isinstance(spec, BrowserPixelSurfaceTrialSpec):
                goal_args["observation"] = spec.observation
                instrument = "viewport_pixels"
                completion = "the requested connected color region"
            goal_identity = spec.surface_goal.model_dump(mode="json")
        try:
            async with open_experiment_browser() as browser:
                async def load(page: Any) -> Any:
                    return await open_trial_document(browser, page, spec.document, source="skills.browser_workflow")

                receipt = await run_browser_observation_trial(
                    lambda: trial_context(browser), load, **goal_args, history_depth=spec.history_depth,
                    observation_budget=spec.observation_budget, transition_budget=spec.transition_budget,
                    close_inventory=spec.close_inventory, memory=FiniteOutcomeMemory.for_conversation(),
                )
        except (OSError, PlaywrightError, TimeoutError) as exc:
            return {"ok": False, "effect_verified": False, "error": f"Browser trial unavailable ({type(exc).__name__})."}
        trial_digest = canonical_request_hash(spec.model_dump(mode="json"))
        result = {"schema": "aura.browser_workflow_receipt.v1", "trial_sha256": trial_digest, "trial": receipt}
        if isinstance(goal_words := supplied.get("surface_goal"), str):
            result["surface_goal_reading"] = {
                "source_sha256": sha256(goal_words.encode()).hexdigest(),
                "condition_sha256": canonical_request_hash(goal_identity),
            }
        result["receipt_sha256"] = canonical_request_hash(result)
        if receipt.get("receipt_sha256") != canonical_request_hash(
            {name: value for name, value in receipt.items() if name != "receipt_sha256"}
        ) or receipt.get("goal_sha256") != canonical_request_hash(goal_identity) or (
            receipt.get("instrument") != instrument
            or receipt.get("require_closed_inventory") is not spec.close_inventory
        ):
            return {"ok": False, "effect_verified": False, "error": "The returned trial receipt failed custody checks."}
        verified = receipt.get("status") == "verified" and receipt.get("replay", {}).get("reason") == "goal_confirmed"
        if not verified:
            return {"ok": False, "effect_verified": False, "receipt": result,
                    "error": f"The trial remains open ({receipt.get('reason', 'unknown result')})."}
        actions = receipt["replay"]["actions"]
        text = (f"Learned a {len(actions)}-action workflow and confirmed {completion} "
                "after replay in a fresh browser context.")
        if receipt.get("instrument") == "viewport_pixels":
            text += " I found the trial locations in screenshots. Other controls may exist."
        elif receipt.get("instrument") == "adaptive":
            methods = receipt["action_instruments"]
            if "pixels" in methods:
                text += f" I located {methods.count('pixels')} of the {len(methods)} targets in screenshots."
        probes = receipt["acquisition"].get("route_search", {})
        if probes.get("proposed"):
            text += f" An earlier route guided {probes['proposed']} of the new trials."
        if probes.get("refuted"):
            text += " The new readings ruled out an earlier route."
        if receipt.get("route_retained"):
            text += " Saved the checked route for later trials."
        memory = receipt.get("outcome_memory", {})
        if memory.get("reused_decisions"):
            text += f" Reused {memory['reused_decisions']} checked decision classes from earlier tasks."
        if memory.get("retained"):
            text += " Saved the verified outcome classes for future tasks."
        return {"ok": True, "effect_verified": True, "receipt": result,
                "message": f"{text} Receipt {result['receipt_sha256']}."}
