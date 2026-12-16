"""What an execution plan is: its tool calls, their schemas, and a cache of plans.

The Planner that once stood here sent her model a prompt to decompose a goal
into tool calls, and another to revise a plan that failed. Nothing built it:
no service registered one, and only tests made one. It went on 15 December
2026 (F06), with its prompts. What is left are the types the strategic
synthesizer and the critic still read.
"""

import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("Kernel.Planner")


class ToolType(Enum):
    """Supported tool types with validation schemas."""

    WEB_SEARCH = "web_search"
    BROWSER_ACTION = "browser_action"
    CODING = "coding"
    FILE_OPERATION = "file_operation"
    DATA_ANALYSIS = "data_analysis"
    NATIVE_CHAT = "native_chat"
    INTERACTIVE_SEARCH = "interactive_search"


@dataclass
class ToolSchema:
    """Tool schema definition for validation."""

    name: str
    description: str
    required_params: list[str]
    optional_params: list[str] = field(default_factory=list)
    param_schemas: dict[str, Any] = field(default_factory=dict)

# ─── 1. CONSTRAINED DECODING SCHEMAS ─────────────────────────────────────────

class ToolCallSchema(BaseModel):
    """Pydantic model for LLM-generated tool calls."""
    tool: str = Field(..., description="The exact name of the tool from available schema.")
    params: dict[str, Any] = Field(default_factory=dict, description="Arguments required by tool.")
    output_var: str | None = Field(None, description="Variable name to store result.")

class PlanSchema(BaseModel):
    """Pydantic model for LLM-generated execution plans."""
    plan_steps: list[str] = Field(..., description="High-level reasoning steps.")
    tool_calls: list[ToolCallSchema] = Field(..., description="Sequential tool executions.")


@dataclass
class ToolCall:
    """Structured tool call with validation."""

    tool: str
    params: dict[str, Any]
    output_var: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate tool call structure."""
        if not self.tool or not isinstance(self.tool, str):
            raise ValueError("Tool name must be a non-empty string")
        
        if not isinstance(self.params, dict):
            raise ValueError("Params must be a dictionary")
        
        if self.output_var and not isinstance(self.output_var, str):
            raise ValueError("Output variable must be a string")
    
    def get_param(self, key: str, default: Any = None) -> Any:
        """Safely get parameter value."""
        return self.params.get(key, default)
    
    def validate(self, available_tools: dict[str, ToolSchema]) -> list[str]:
        """Validate tool call against schema."""
        errors = []
        
        if self.tool not in available_tools:
            errors.append(f"Unknown tool: {self.tool}")
            return errors
        
        schema = available_tools[self.tool]
        
        # Check required parameters
        for param in schema.required_params:
            if param not in self.params:
                errors.append(f"Missing required parameter: {param}")
        
        # Validate parameter types if schemas provided
        for param, value in self.params.items():
            if param in schema.param_schemas:
                param_type = schema.param_schemas[param]
                if not isinstance(value, param_type):
                    errors.append(f"Parameter '{param}' should be {param_type}, got {type(value)}")
        
        return errors


@dataclass
class ExecutionPlan:
    """Complete execution plan with metadata."""

    goal: str
    plan_steps: list[str]
    tool_calls: list[ToolCall]
    replan_budget: int = 3
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=lambda: time.time())
    plan_hash: str = None
    
    def __post_init__(self):
        """Generate plan hash for deduplication."""
        if self.plan_hash is None:
            self.plan_hash = self._generate_hash()
    
    def _generate_hash(self) -> str:
        """Generate hash for plan deduplication."""
        plan_data = {
            "goal": self.goal,
            "plan_steps": self.plan_steps,
            "tool_calls": [
                {"tool": tc.tool, "params": tc.params}
                for tc in self.tool_calls
            ]
        }
        plan_str = json.dumps(plan_data, sort_keys=True)
        return hashlib.sha256(plan_str.encode()).hexdigest()
    
    def is_valid(self) -> tuple[bool, list[str]]:
        """Validate plan structure."""
        errors = []
        
        if not self.goal or not isinstance(self.goal, str):
            errors.append("Goal must be a non-empty string")
        
        if not isinstance(self.plan_steps, list):
            errors.append("Plan steps must be a list")
        elif not all(isinstance(step, str) for step in self.plan_steps):
            errors.append("All plan steps must be strings")
        
        if not isinstance(self.tool_calls, list):
            errors.append("Tool calls must be a list")
        elif not all(isinstance(tc, ToolCall) for tc in self.tool_calls):
            errors.append("All tool calls must be ToolCall instances")
        
        return len(errors) == 0, errors
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "goal": self.goal,
            "plan": self.plan_steps,
            "tool_calls": [
                {
                    "tool": tc.tool,
                    "params": tc.params,
                    "output_var": tc.output_var,
                    "metadata": tc.metadata
                }
                for tc in self.tool_calls
            ],
            "metadata": self.metadata,
            "created_at": self.created_at,
            "plan_hash": self.plan_hash
        }


class PlanCache:
    """O(1) LRU cache for execution plans using OrderedDict."""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache: OrderedDict[str, ExecutionPlan] = OrderedDict()
    
    def get(self, goal_hash: str) -> ExecutionPlan | None:
        """Get plan from cache, moving it to most-recent position."""
        if goal_hash in self.cache:
            self.cache.move_to_end(goal_hash)
            return self.cache[goal_hash]
        return None
    
    def put(self, goal_hash: str, plan: ExecutionPlan) -> None:
        """Add plan to cache with O(1) LRU eviction."""
        if goal_hash in self.cache:
            self.cache.move_to_end(goal_hash)
        else:
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)  # O(1) evict oldest
            self.cache[goal_hash] = plan
    
    def clear(self) -> None:
        """Clear cache."""
        self.cache.clear()
