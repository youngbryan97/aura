import asyncio
import logging
from typing import Annotated, Any, Dict

from pydantic import BaseModel, Field, field_validator

from core.container import ServiceContainer
from core.runtime.argument_types import ArgumentType, LocatedAction
from core.runtime.errors import record_degradation
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger(__name__)

class VisualContextInput(BaseModel):
    prompt: str = Field("Describe what is currently happening on the screen.",
                        description="What to find out about what is on the screen or in front of the camera.")
    measurement: Annotated[
        str | None, LocatedAction("measure", "in", "view", "measure", ArgumentType.QUOTED_TEXT),
    ] = Field(default=None, description="A connected color condition over a recent screen or camera frame.", max_length=500)

    @field_validator("measurement")
    @classmethod
    def checked_condition(cls, words: str | None) -> str | None:
        if words is not None:
            from core.perception.visual_frame_measurement import read_frame_goal

            read_frame_goal(words)
        return words


class VisualContextSkill(BaseSkill):
    """
    Skill that allows Aura to query her rolling visual buffer for real-time spatial awareness.
    Provides 'Gemini Live' style screen-awareness.
    """
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    
    name = "query_visual_context"
    effect_scope = "read_only"
    input_model = VisualContextInput
    description = "Analyze the current rolling visual buffer (last 3 frames of screen/camera) to understand visual context."
    
    async def execute(self, params: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        admitted = self.given(params)
        prompt = admitted.prompt
        
        vision = ServiceContainer.get("continuous_vision", default=None)
        if not vision:
            return {"ok": False, "error": "Visual Sensory Buffer is offline."}
            
        if admitted.measurement is not None:
            return await self._measure(vision, admitted.measurement)

        brain = ServiceContainer.get("cognitive_engine", default=None)
        if not brain:
            return {"ok": False, "error": "Cognitive Engine is unavailable for visual reasoning."}
            
        try:
            # Query the buffer
            from core.brain.types import ThinkingMode
            analysis = await vision.query_visual_context(prompt=prompt, brain=brain, mode=ThinkingMode.FAST)
            return {
                "ok": True,
                "analysis": analysis,
                "message": f"I've analyzed my visual field: {analysis}"
            }
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('visual_context_skill', e)
            logger.error("VisualContextSkill failed: %s", e)
            return {"ok": False, "error": str(e)}

    @staticmethod
    async def _measure(vision: Any, words: str) -> dict[str, Any]:
        from core.perception.visual_frame_measurement import measure_captured_frame, read_frame_goal

        goal = read_frame_goal(words)
        if not callable(recent := getattr(vision, "recent_measured_frame", None)):
            return {"ok": False, "effect_verified": False, "error": "No verified visual frame source is available."}
        frame = await recent(goal.source)
        if frame is None:
            return {"ok": False, "effect_verified": False, "error": "No recent admitted frame from that source is available."}
        try:
            receipt = await asyncio.to_thread(measure_captured_frame, frame, goal, words)
        except (OSError, ValueError):
            return {"ok": False, "effect_verified": False, "error": "The frame could not be measured within its limits."}
        if await recent(goal.source, pinned=frame) is not frame:
            return {"ok": False, "effect_verified": False, "error": "The source changed or its frame expired during measurement."}
        pixels = receipt["largest_connected_pixels"]
        threshold = goal.condition.minimum_pixels
        subject = "screen frame" if goal.source == "screen" else "camera frame"
        message = (f"In the captured {subject}, the largest connected {goal.condition.color} region contains "
                   f"{pixels:,} pixels. The requested minimum is {threshold:,}.")
        return {"ok": True, "effect_verified": True, "message": message, "receipt": receipt}
