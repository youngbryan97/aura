import logging
from typing import Any, Dict

from pydantic import BaseModel, Field

from core.container import ServiceContainer
from core.runtime.errors import record_degradation
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger(__name__)

class VisualContextInput(BaseModel):
    prompt: str = Field("Describe what is currently happening on the screen.",
                        description="What to find out about what is on the screen or in front of the camera.")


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
        prompt = self.given(params).prompt
        
        vision = ServiceContainer.get("continuous_vision", default=None)
        if not vision:
            return {"ok": False, "error": "Visual Sensory Buffer is offline."}
            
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
