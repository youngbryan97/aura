"""Local computation capabilities reserved for the binder transfer measurement."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from core.engineering.units import QuantityInput
from core.runtime.argument_types import (
    ArgumentRole,
    ArgumentType,
    ClauseContent,
    OperationField,
    OperationInput,
    OperationPayload,
    PrepositionalOperand,
)

NamedOperand = Annotated[str, ArgumentType.QUOTED_TEXT, ClauseContent.DIRECT_OPERAND]


class MaterialCut(OperationInput):
    foreground_operation_binding = True
    action: Literal["trim", "measure"]
    panel: NamedOperand
    margin_mm: Annotated[
        float | None, QuantityInput("mm"), ArgumentRole("margin"), PrepositionalOperand("with", anchor="panel"),
        OperationField("action", frozenset({"trim"}), frozenset({"trim"})),
    ] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_operands(self):
        return self.validate_operation("action")


class EnergyProjection(OperationInput):
    foreground_operation_binding = True
    command: Literal["estimate", "survey"]
    device: NamedOperand
    interval_s: Annotated[
        float | None, QuantityInput("s"), ArgumentRole("duration"), PrepositionalOperand("with", anchor="device"),
        OperationField("command", frozenset({"estimate"}), frozenset({"estimate"})),
    ] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_operands(self):
        return self.validate_operation("command")


class Sample(BaseModel):
    name: str
    readings: list[int]


class SampleSet(BaseModel):
    samples: list[Sample]


class Aggregate(OperationInput):
    foreground_operation_binding = True
    verb: Literal["summarize", "count"]
    batch: NamedOperand
    samples: Annotated[
        SampleSet | None, OperationPayload("JSON", "for", envelope="body"),
        OperationField("verb", frozenset({"summarize"}), frozenset({"summarize"})),
    ] = None

    @model_validator(mode="after")
    def require_operands(self):
        return self.validate_operation("verb")


def _observed_result(**measurements):
    return {"ok": True, "effect_verified": True, "message": json.dumps(measurements, sort_keys=True)}


class PanelGeometry:
    name = "transfer_panel_geometry"
    description = "Measure a named panel or calculate its remaining width after trimming both sides."
    input_model = MaterialCut
    effect_scope = "pure_compute"
    ACTION_EFFECT_SCOPES = {"trim": "pure_compute", "measure": "read_only"}

    async def execute(self, args: MaterialCut, _context):
        width = {"birch panel": 500, "maple panel": 600, "cedar panel": 400}.get(args.panel)
        if width is None:
            return {"ok": False, "error": "The named panel is unavailable."}
        if args.action == "measure":
            return _observed_result(width_mm=width)
        assert args.margin_mm is not None
        width -= 2 * args.margin_mm
        return _observed_result(width_mm=width) if width > 0 else {"ok": False, "error": "The trim removes the panel."}


class DeviceEnergy:
    name = "transfer_device_energy"
    description = "Read a device's rated power or compute energy at that rating over an interval."
    input_model = EnergyProjection
    effect_scope = "pure_compute"
    ACTION_EFFECT_SCOPES = {"estimate": "pure_compute", "survey": "read_only"}

    async def execute(self, args: EnergyProjection, _context):
        watts = {"kiln": 1200, "lamp": 20, "pump": 80}.get(args.device)
        if watts is None:
            return {"ok": False, "error": "The named device is unavailable."}
        if args.command == "survey":
            return _observed_result(watts=watts)
        assert args.interval_s is not None
        return _observed_result(joules=watts * args.interval_s)


class SampleStatistics:
    name = "transfer_sample_statistics"
    description = "Read a stored sample count or sum measurements in a supplied structured sample batch."
    input_model = Aggregate
    effect_scope = "pure_compute"
    ACTION_EFFECT_SCOPES = {"summarize": "pure_compute", "count": "read_only"}

    async def execute(self, args: Aggregate, _context):
        if args.verb == "count":
            count = {"west transect": 8, "north transect": 12}.get(args.batch)
            return _observed_result(samples=count) if count is not None else {
                "ok": False, "error": "The named batch is unavailable.",
            }
        assert args.samples is not None
        readings = [value for sample in args.samples.samples for value in sample.readings]
        return _observed_result(batch=args.batch, readings=len(readings), total=sum(readings))


CAPABILITIES = (PanelGeometry(), DeviceEnergy(), SampleStatistics())
