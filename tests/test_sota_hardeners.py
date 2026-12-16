import pytest
import time
from pydantic import BaseModel, Field
from typing import Optional, List, Dict

# Import the code to test
from core.capability_engine import SkillMetadata, _coerce_and_harmonize_params
from research.protocols.resource_quotas import ComputeGovernor, QuotaExceededError


# 1. TEST REACT PARSER & JSON RECONSTRUCTION


# 2. TEST PARAMETER COERCION & SCHEMA HARMONIZATION
class HardenedTestSchema(BaseModel):
    name: str
    limit: int
    temperature: float
    debug: bool
    tags: Optional[List[str]] = Field(default_factory=lambda: ["aura", "cortex"])
    options: Optional[Dict[str, int]] = None
    default_val: int = 100


def test_coerce_and_harmonize_params():
    # Case A: Basic type coercion (string to int, float, bool)
    input_params = {
        "name": "Sovereign_Cortex",
        "limit": "42",
        "temperature": "0.7",
        "debug": "yes"
    }
    healed = _coerce_and_harmonize_params(input_params, HardenedTestSchema)
    
    assert healed["name"] == "Sovereign_Cortex"
    assert healed["limit"] == 42
    assert healed["temperature"] == 0.7
    assert healed["debug"] is True
    # Verify default values were successfully injected
    assert healed["default_val"] == 100
    assert healed["tags"] == ["aura", "cortex"]

    # Case B: Boolean coercion variants ("false", "no", "0")
    input_params_bools = {
        "name": "TestBools",
        "limit": 10,
        "temperature": 0.5,
        "debug": "0"
    }
    healed_bools = _coerce_and_harmonize_params(input_params_bools, HardenedTestSchema)
    assert healed_bools["debug"] is False

    # Case C: Comma separated string list parsing for generic List[str] type
    input_params_list = {
        "name": "TestList",
        "limit": 5,
        "temperature": 0.1,
        "debug": "true",
        "tags": "first, second, third"
    }
    healed_list = _coerce_and_harmonize_params(input_params_list, HardenedTestSchema)
    assert healed_list["tags"] == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_extract_and_validate_args_resilience():
    # Build metadata
    meta = SkillMetadata(
        name="test_resilient_skill",
        description="A skill to verify input validations.",
        input_model=HardenedTestSchema
    )

    # Valid payload but with type mismatches
    raw_payload = '{"name": "Aura", "limit": "500", "temperature": "0.95", "debug": "true"}'
    validated = await meta.extract_and_validate_args(raw_payload, None)
    
    assert validated is not None
    assert validated.get("name") == "Aura"
    assert validated.get("limit") == 500
    assert validated.get("temperature") == 0.95
    assert validated.get("debug") is True
    assert validated.get("default_val") == 100

    # Highly invalid/corrupted payload (satisfies non-destructive fallback)
    raw_corrupted = '{"name": "Aura", "limit": "not_an_int", "temperature": "0.1", "debug": "yes"}'
    validated_fallback = await meta.extract_and_validate_args(raw_corrupted, None)
    
    # Since limit is not_an_int and cannot be coerced, pydantic validation will fail.
    # The non-destructive fallback should cleanly return a fallback dict containing matches with an _error marker.
    assert "_error" in validated_fallback
    assert validated_fallback.get("name") == "Aura"
    # Note: temperature is coerced to float 0.1 successfully
    assert validated_fallback.get("temperature") == 0.1


# 3. TEST GOVERNANCE QUOTAS
def test_compute_governor_quotas():
    gov = ComputeGovernor()
    
    # Force state to lower tier limits
    gov.state.update({
        "current_tier": "TIER_1_LOCAL_ONLY",
        "max_tokens_per_hour": 1000,
        "max_concurrent_sims": 2,
        "internet_access": False
    })
    gov.token_usage_hourly = 0
    gov.last_reset_time = time.time()

    # Case A: Consuming within quota boundaries
    gov.enforce_quota("tokens", 400)
    assert gov.token_usage_hourly == 400
    
    gov.enforce_quota("tokens", 500)
    assert gov.token_usage_hourly == 900

    # Case B: Exceeding token hourly quota
    with pytest.raises(QuotaExceededError) as exc_info:
        gov.enforce_quota("tokens", 200)
    assert "Quota exceeded" in str(exc_info.value)
    assert "Token limit" in str(exc_info.value)

    # Case C: Active simulations count within boundary
    gov.enforce_quota("simulations", 2)

    # Case D: Active simulations exceeding boundary
    with pytest.raises(QuotaExceededError) as exc_info_sim:
        gov.enforce_quota("simulations", 3)
    assert "concurrent simulations" in str(exc_info_sim.value)


# 4. TEST STATEFUL SIMULATION & THROTTLE METRICS
def test_compute_governor_stateful_simulations():
    from research.protocols.resource_quotas import get_compute_governor
    gov = get_compute_governor()
    
    # Reset quota state
    gov.state.update({
        "max_tokens_per_hour": 100000,
        "max_concurrent_sims": 2
    })
    gov.token_usage_hourly = 0
    gov.active_simulations.clear()

    # Verify initial throttle factor is 1.0
    assert gov.get_throttle_factor() == 1.0

    # Start simulation within quota
    gov.start_simulation("sim_1")
    assert "sim_1" in gov.active_simulations
    
    gov.start_simulation("sim_2")
    assert "sim_2" in gov.active_simulations

    # Exceed simulations quota statefully
    with pytest.raises(QuotaExceededError):
        gov.start_simulation("sim_3")

    # Complete simulation
    gov.end_simulation("sim_1")
    assert "sim_1" not in gov.active_simulations

    # Start another simulation now that slot is open
    gov.start_simulation("sim_3")
    assert "sim_3" in gov.active_simulations

    # Test dynamic throttle factors
    gov.token_usage_hourly = 85000  # 85% usage
    assert gov.get_throttle_factor() == 0.5

    gov.token_usage_hourly = 96000  # 96% usage
    assert gov.get_throttle_factor() == 0.2

    gov.token_usage_hourly = 100000 # 100% usage
    assert gov.get_throttle_factor() == 0.0

    # Cleanup
    gov.active_simulations.clear()
    gov.token_usage_hourly = 0


# 5. TEST SOMATIC THROTTLE INTEGRATION WITH GOVERNOR
def test_somatic_throttle_governance():
    from core.brain.llm.somatic_throttle import SomaticComputeSentinel
    from research.protocols.resource_quotas import get_compute_governor
    
    sentinel = SomaticComputeSentinel()
    gov = get_compute_governor()

    # Case A: Nominal state (no throttle)
    gov.state["max_tokens_per_hour"] = 100000
    gov.token_usage_hourly = 0
    
    opts = {"max_tokens": 512, "temperature": 0.7}
    adjusted = sentinel.adjust_generation_options(opts.copy())
    assert adjusted["max_tokens"] == 512
    assert adjusted["temperature"] == 0.7

    # Case B: Stressed state (85% tokens consumed)
    gov.token_usage_hourly = 85000
    adjusted_stressed = sentinel.adjust_generation_options(opts.copy())
    assert adjusted_stressed["max_tokens"] <= 256
    assert adjusted_stressed["temperature"] == 0.3

    # Case C: Critical state (96% tokens consumed)
    gov.token_usage_hourly = 96000
    adjusted_critical = sentinel.adjust_generation_options(opts.copy())
    assert adjusted_critical["max_tokens"] <= 128
    assert adjusted_critical["temperature"] == 0.15

    # Case D: Exhausted state (100% tokens consumed)
    gov.token_usage_hourly = 100000
    adjusted_exhausted = sentinel.adjust_generation_options(opts.copy())
    assert adjusted_exhausted["max_tokens"] <= 8
    assert adjusted_exhausted["temperature"] == 0.05

    # Cleanup
    gov.token_usage_hourly = 0


# 6. TEST CAPABILITY ENGINE EXECUTE PYDANTIC RECOVERY
@pytest.mark.asyncio
async def test_capability_engine_execute_pydantic_recovery(monkeypatch):
    from core.capability_engine import CapabilityEngine, SkillMetadata
    from pydantic import BaseModel
    import logging

    class EchoSchema(BaseModel):
        required_field: str
        optional_field: int = 42

    # A real BaseSkill subclass. The engine refuses anything else at
    # implementation_contract, and that refusal is load-bearing — an
    # implementation it cannot verify cannot be governed, timed out or
    # receipted. The kwargs signature is the point of this test (pydantic
    # coercion and the recovery loop), so it is kept exactly as it was; only
    # the base class and the required abstract surface are added.
    from core.skills.base_skill import BaseSkill

    class EchoSkill(BaseSkill):
        name = "echo_skill"
        inputs = {"required_field": "A required test field"}
        # Declared on the CLASS, which is where the runtime looks. The catalog
        # entry carries it too; preflight now keeps a catalog model when the
        # class declares none, rather than erasing it.
        input_model = EchoSchema

        async def execute(self, params, context=None):
            # The canonical signature. The engine passes the VALIDATED params
            # as one mapping — that is the contract, and a kwargs-shaped skill
            # silently received the whole dict as its first positional
            # argument, so the coercion this test measures was landing
            # correctly and being read wrongly.
            # Validated params arrive as the pydantic model when input_model
            # is declared, and as a mapping otherwise. Read both rather than
            # assuming one — assuming was how this test previously received
            # the entire params dict as its first positional argument and
            # reported the coercion as broken.
            if hasattr(params, "model_dump"):
                data = params.model_dump()
            elif isinstance(params, dict):
                data = params
            else:
                data = {}
            return {
                "ok": True,
                "required": data.get("required_field"),
                "optional": data.get("optional_field"),
            }

    # Same stale-assumption as the token-issuance tests (see
    # approval_overlay_off in tests/test_forensic_audit_regressions.py): these
    # used to pass by inheriting the developer's live
    # governance.approval_mode. Once test runs stopped reading live ~/.aura
    # state it resolves to its real default of "destructive", and a probe
    # skill's effect scope is "unknown", which is in the destructive set — so
    # the gateway correctly requires confirmation. This test is about the
    # pydantic input coercion, not the confirmation overlay, so it declares the mode it needs
    # instead of measuring the machine's configuration.
    monkeypatch.setattr(
        "core.runtime.runtime_settings.runtime_approval_mode", lambda: "none"
    )
    engine = CapabilityEngine()
    engine.logger = logging.getLogger("Test")
    
    meta = SkillMetadata(
        name="echo_skill",
        description="An echo test skill.",
        input_model=EchoSchema,
        skill_class=EchoSkill,
        enabled=True
    )
    engine.skills["echo_skill"] = meta
    engine.instances["echo_skill"] = EchoSkill()

    # Case A: Execute with type mismatches that can be coerced
    result = await engine.execute("echo_skill", {"required_field": 12345, "optional_field": "99"}, {"origin": "desktop"})
    assert result.get("ok") is True
    assert result.get("required") == "12345"  # coerced to str
    assert result.get("optional") == 99        # coerced to int

    # Case B: Execute with missing required field (should trigger self-healing recovery loop)
    # The recovery loop will try minimal subset, and if it completely fails, fall back gracefully
    # with an _error marker without crashing the executor loop.
    result_fail = await engine.execute("echo_skill", {"optional_field": "100"}, {"origin": "desktop"})
    assert result_fail.get("ok") is False
    assert "echo" in result_fail.get("error", "").lower() or "validation" in result_fail.get("error", "").lower()
