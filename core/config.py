"""core/config.py
Hardened Configuration System for Aura.
2026 Standards: Pydantic Settings V2, Strict Validation, and Mycelial Observability.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root

try:
    import yaml
# not a failure: the module is optional here, and its absence is the answer.
except ImportError:
    yaml = None

logger = logging.getLogger("Aura.Config")


class Environment(StrEnum):
    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


class SomaConfig(BaseModel):
    fps: int = 20
    enabled: bool = True

class FeatureToggles(BaseModel):
    voice_enabled: bool = True
    # Keep the in-process webcam disabled by default on macOS.
    # OpenCV + PyAV/Whisper can collide through AVFoundation during desktop boot.
    camera_enabled: bool = False
    mycelium_visualizer: bool = True
    autonomous_impulses: bool = True



class Paths(BaseModel):
    """
    Centralized path configuration with platform-aware resolution.
    ISSUE #78: Note that @property fields are intentionally excluded from Pydantic serialization.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    _runtime_home_cache: ClassVar[tuple[Path, Path] | None] = None

    #: Set explicitly by a caller that wants a particular world. Left unset,
    #: `home_dir` below resolves the same way `data_dir` and `log_dir` do.
    home_dir_override: Path | None = Field(default=None, alias="home_dir")

    @property
    def home_dir(self) -> Path:
        """Where this runtime keeps its state.

        `data_dir` and `log_dir` have always resolved through
        `_effective_home_dir()`, so they land in the right world for a test or
        bench run. This was the raw field beneath them, fixed at construction
        and defaulting to the real `~/.aura` — and thirty-seven call sites read
        it directly: the engram store, the episodic database, the key
        directory, the tool-learning file. Each of those wrote at the live root
        whatever profile the process was running under. The write gateway
        refuses them, which is the guard working, and the subsystem is then
        degraded for the whole run rather than redirected — the engram store
        was blocked on every turn of every battery run for exactly that reason.

        Resolved at access rather than at import, because a run that chooses
        its own root does so after this module is imported, and a home fixed at
        import disagrees with the `data_dir` beneath it.
        """
        if self.home_dir_override is not None:
            return Path(self.home_dir_override)
        return self._effective_home_dir()

    def _effective_home_dir(self) -> Path:
        """Where THIS runtime keeps its state.

        Resolved through ``state_root()`` rather than ``home_dir``, so the
        separation between live, test and bench state is structural instead
        of a convention each subsystem has to observe. For a live runtime
        the answer is unchanged — the real ``~/.aura``. For a test or bench
        run it is a sibling directory.

        This is the fix for tests writing into the live instance: the guard
        in the write gateway catches a stray path, but a store that resolves
        its own root from ``Path.home()`` would simply be blocked rather
        than redirected, and a blocked test is not a working one. Here it
        gets its own world instead.
        """
        candidate = state_root()
        # Kept per state root, not once. A process that asked where home was
        # and then gave itself a root kept the first answer: after
        # `isolate_state`, `data_dir` was still the live `~/.aura/data`.
        cached = self.__class__._runtime_home_cache
        if cached is not None and cached[0] == candidate:
            return cached[1]

        try:
            candidate.mkdir(parents=True, exist_ok=True)
            from core.runtime.atomic_writer import atomic_write_text
            probe = candidate / ".aura_write_probe"
            # durable=False. The question is whether this directory can be
            # written to, not whether the answer survives a crash — the file
            # is deleted on the next line. It defaulted to durable, so asking
            # it fsynced the file and then the directory, and this runs at
            # import of core.config: whatever holds a lock when some other
            # module first reaches for `config` pays for two fsyncs while
            # holding it. Lockdep caught it under
            # core.language.desktop_actuation, which imports config to find
            # the intention database.
            atomic_write_text(probe, "ok", encoding="utf-8", durable=False)
            probe.unlink(missing_ok=True)
            self.__class__._runtime_home_cache = (candidate, candidate)
            return candidate
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            record_degradation('config', exc)
            fallback = self.project_root / ".aura_runtime"
            fallback.mkdir(parents=True, exist_ok=True)
            self.__class__._runtime_home_cache = (candidate, fallback)
            logger.warning(
                "Paths.home_dir unavailable (%s). Falling back to %s",
                exc,
                fallback,
            )
            return fallback

    @property
    def project_root(self) -> Path:
        aura_root = os.environ.get("AURA_ROOT")
        if aura_root:
            return Path(aura_root).resolve()
        return Path(__file__).resolve().parent.parent

    @property
    def base_dir(self) -> Path:
        """Alias for project_root used by legacy subsystems."""
        return self.project_root

    @property
    def data_dir(self) -> Path:
        return self._effective_home_dir() / "data"

    @property
    def log_dir(self) -> Path:
        return self._effective_home_dir() / "logs"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "generated_images"

    @property
    def generated_dir(self) -> Path:
        """Where code Aura writes goes.

        Separate from ``project_root`` on purpose: a synthesised program that
        lands in the source tree is indistinguishable from a source file, and
        program synthesis already declares that separation as one of its own
        invariants.
        """
        return self.data_dir / "generated_programs"

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memory"

    @property
    def knowledge_graph_db(self) -> Path:
        return self.data_dir / "knowledge_graph" / "knowledge.db"

    @property
    def brain_dir(self) -> Path:
        """Alias for home_dir used by Volition and audit logs."""
        return self._effective_home_dir() / "brain"

    @property
    def pid_file(self) -> Path:
        """The runtime's PID file, anchored to the home directory.

        It was a bare relative "aura.pid" in both the immune audit that reads
        it and the repair that deletes it, so which file either touched
        depended on the cwd the process happened to launch in. A health check
        that signals whatever pid it finds in the current directory can signal
        the wrong runtime entirely.
        """
        return self._effective_home_dir() / "aura.pid"

    def create_directories(self) -> None:
        root = self._effective_home_dir()
        for d in [root, self.data_dir, self.log_dir, self.uploads_dir, self.images_dir, self.memory_dir, self.brain_dir]:
            d.mkdir(parents=True, exist_ok=True)


class SecurityConfig(BaseModel):
    """Security and autonomy configuration for the Aura runtime.

    Key fields documented for audit clarity:

    - ``security_profile``: Named posture for the local deployment. The tracked
      repo defaults to ``"owner_autonomous"`` to match the intended single-owner,
      self-directed operating mode for this workspace.
    - ``internal_only_mode``: When True, only this machine may connect to her.
      It stops no connection of her own; ``allow_network_access`` does that.
    - ``allow_network_access``: When False, the network gateway refuses her
      requests, and she cannot send her browser to an address off this machine.
      A library that opens its own connection is not stopped by it.
    - ``auto_fix_enabled``: Requests self-repair capability. Live runtime
      mutation is proposal-only by default. Source-code promotion requires the
      SafeSelfModification quarantine pipeline, a clean git branch, validated
      evidence, and explicit supervised override for any no-branch promotion.
    - ``aura_full_autonomy``: Enables autonomous initiative generation
      (background goals, boredom impulses, self-directed exploration).
      When False, Aura only acts in response to user messages.
    - ``max_modifications_per_day``: Hard cap on self-modification operations
      per 24-hour window. Prevents runaway self-repair loops.
    - ``enable_stealth_mode``: **UI presentation mode only.** When True, the
      frontend suppresses non-essential system notifications (health pulses,
      background task completions, subsystem status changes) from the chat
      panel to keep the conversation clean. Internal errors are ALWAYS logged
      regardless of this setting — SilentFailover v13 guarantees error
      transparency in logs. This flag does NOT hide errors, suppress audit
      trails, or affect governance decisions. It only controls whether
      routine system telemetry is shown in the user-facing chat UI.
    - ``force_unity_on``: Forces all consciousness subsystems to synchronize
      on every tick even when some are dormant.
    """
    security_profile: str = "owner_autonomous"
    internal_only_mode: bool = False
    auto_fix_enabled: bool = True
    aura_full_autonomy: bool = True
    # Ceiling is derived, not chosen: a day holds 86,400 seconds, so a cap
    # above that cannot rate-limit anything — it is the absence of a limit
    # wearing a number. ge=0 because zero is a meaningful setting ("no
    # self-modification today") while a negative cap is a config error that
    # previously read as "unlimited" wherever the value was compared.
    max_modifications_per_day: int = Field(default=100, ge=0, le=86_400)
    allow_network_access: bool = True
    allowed_domains: list[str] = Field(default_factory=lambda: ["*"])
    enable_stealth_mode: bool = True
    force_unity_on: bool = False


#: The names INSTALL.md and docker-compose.yml give the security settings, and the field each one sets.
SECURITY_BY_DOCUMENTED_NAME = {
    "AURA_SECURITY_PROFILE": "security_profile",
    "AURA_INTERNAL_ONLY": "internal_only_mode",
    "AURA_ALLOW_NETWORK_ACCESS": "allow_network_access",
}


class DynamicScalingConfig(BaseModel):
    """Scaling intervals, constrained so the scaler cannot be configured mute.

    CP126: "Intervals, retries, action limits, and modification limits are
    plain numeric fields without positive, finite, or maximum constraints.
    Negative, NaN, infinite, or extreme values can produce tight loops,
    disabled work, or unsafe resource use."

    NaN is the one worth naming. Every comparison against NaN is False, so
    a NaN interval does not fail a bounds check — it passes every one of
    them, and then `elapsed >= interval` is False forever and the scaled
    work silently never runs. ``allow_inf_nan=False`` rejects it at
    construction, where there is still a config file to point at.
    """

    min_interval: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    max_interval: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    adjustment_step: float = Field(default=0.1, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _intervals_are_ordered(self) -> DynamicScalingConfig:
        # Relations that genuinely exist, rather than invented ceilings.
        if self.min_interval > self.max_interval:
            raise ValueError(
                f"min_interval ({self.min_interval}) exceeds max_interval "
                f"({self.max_interval}); the scaler has no range to move in"
            )
        span = self.max_interval - self.min_interval
        if span > 0 and self.adjustment_step > span:
            raise ValueError(
                f"adjustment_step ({self.adjustment_step}) exceeds the whole "
                f"scaling range ({span}); every adjustment would overshoot"
            )
        return self

class AegisConfig(BaseModel):
    enabled: bool = True
    sentinel_interval: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    auto_heal: bool = True
    scaling: DynamicScalingConfig = Field(default_factory=DynamicScalingConfig)

class SafeModificationConfig(BaseModel):
    # SELF-MODIFICATION POLICY (2026-04-28 hardening pass)
    #
    # Philosophy: Aura should be able to modify anything that would
    # genuinely improve her.  The ultimate endgoal is recursive safe
    # self-improvement.  But the governance spine — the paths that
    # control *how* she modifies herself — must be constitutionally
    # immutable at runtime.  Changes to those go through proposal →
    # sandbox → human review → restart.
    #
    # What she CAN modify at runtime:
    #   - Her own cognitive modules (core/ minus protected paths)
    #   - Skills and plugins (generated or hand-written)
    #   - Interface and API routes
    #   - Tests (to improve coverage)
    #   - Patches and proposals (staging area)
    #   - Scratch work
    #
    # What she CANNOT modify at runtime:
    #   - The governance spine (will, executive, authority gateway)
    #   - Runtime infrastructure (gateways, executors, conformance)
    #   - Memory and state gateways (the write authorities)
    #   - Security modules (guardians, constitution, directives)
    #   - Configuration itself
    #   - LLM routing (to prevent self-lobotomy)
    #   - The self-modification engine itself (recursive safety)
    allowed_paths: list[str] = Field(default_factory=lambda: [
        "core/",
        "skills/",
        "plugins/",
        "interface/",
        "tests/",
        "patches/proposals/",
        "scratch/",
    ])
    protected_paths: list[str] = Field(default_factory=lambda: [
        # Governance spine — cannot be modified at runtime
        "core/will.py",
        "core/governance_context.py",
        "core/governance/constitutional_amendment.py",
        "core/executive/authority_gateway.py",
        "core/executive/executive_core.py",
        # Runtime infrastructure
        "core/runtime/gateways.py",
        "core/runtime/will_transaction.py",
        "core/runtime/effect_boundary.py",
        "core/runtime/security.py",
        "core/runtime/conformance.py",
        "core/runtime/executors.py",
        "core/runtime/errors.py",
        "core/runtime/receipts.py",
        "core/runtime/atomic_writer.py",
        "core/runtime/boot_safety.py",
        "core/runtime/shutdown_coordinator.py",
        "core/runtime/capability_tokens.py",
        "core/runtime/causal_trace.py",
        "core/runtime/consequential_primitives.py",
        "core/runtime/autonomy_conductor.py",
        "core/runtime/activation_audit.py",
        # Memory and state write authorities
        "core/memory/memory_write_gateway.py",
        "core/memory/scar_formation.py",
        "core/memory/scar_court.py",
        "core/state/state_gateway.py",
        "core/state/state_repository.py",
        # Concurrency and substrate invariants
        "core/bus/actor_bus.py",
        "core/bus/shared_mem_bus.py",
        "core/bus/local_pipe_bus.py",
        "core/consciousness/phi_core.py",
        "core/consciousness/hierarchical_phi.py",
        # Security modules
        "core/security/",
        "core/guardians/",
        "core/values/prime_directives.py",
        "core/constitution.py",
        # Configuration
        "core/config.py",
        # Self-modification engine (recursive safety)
        "core/self_modification/safe_modification.py",
        "core/self_modification/safe_pipeline.py",
        "core/self_modification/self_modification_engine.py",
        "core/self_modification/engine.py",
        "core/self_modification/boot_validator.py",
        "core/self_modification/formal_verifier.py",
        "core/self_modification/mutation_safety.py",
        "core/self_modification/mutation_tiers.py",
        "core/self_modification/fault_pipeline.py",
        "core/self_modification/repair_approval.py",
        "core/self_modification/repair_calibration.py",
        "core/self_modification/patch_genealogy.py",
        # LLM routing (prevent self-lobotomy)
        "core/brain/llm/llm_router.py",
        "core/brain/llm/model_registry.py",
        # Entry point
        "aura_main.py",
    ])
    max_risk_level: int = 6
    max_lines_changed: int = 200
    backup_max_age_days: int = 7
    auto_commit: bool = True


class RedisConfig(BaseModel):
    url: str = Field(default_factory=lambda: os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    # Desktop/consumer default: OFF. A consumer product must not require a local
    # Redis server — a missing/crashed/firewalled broker would hang background
    # tasks. When off, task dispatch runs in-process and events use the local
    # bus, so no daemon is needed. Operators of distributed/server deployments
    # opt in via AURA_REDIS_ENABLED=1 (and install the `distributed` extra).
    enabled: bool = Field(
        default_factory=lambda: os.environ.get("AURA_REDIS_ENABLED", "0")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"}
    )
    use_for_events: bool = Field(
        default_factory=lambda: os.environ.get("AURA_REDIS_USE_FOR_EVENTS", "0")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"}
    )
    required_for_events: bool = Field(
        default_factory=lambda: os.environ.get("AURA_REDIS_REQUIRED_FOR_EVENTS", "0")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"}
    )

    @property
    def broker_url(self) -> str:
        if os.environ.get("AURA_REDIS_ENABLED") == "0":
            return "memory://"
        return self.url

    @property
    def result_backend(self) -> str:
        if os.environ.get("AURA_REDIS_ENABLED") == "0":
            return "cache+memory://"
        return self.url


class LLMConfig(BaseModel):
    provider: str = "local_runtime"

    # Tri-Cameral Architecture (Phase 16) — Tuned for M5 Pro 64 GB
    # Tier 1: Brainstem (Heartbeat, telemetry, background tasks). The
    # registry's flag is the authority for the lane; this default matches it.
    chat_model: str = "Ternary-Bonsai-2.5-27B-mlx-2bit"

    # Tier 2: Cortex. The registry binds this stable role to one exact artifact.
    fast_model: str = "Aura-Cortex"
    fast_max_tokens: int = Field(default=8192, gt=0)
    # 2.0 is this interface's sampling ceiling. Higher temperatures do not
    # universally imply a uniform distribution; the logits still matter.
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, allow_inf_nan=False)

    # Deep work stays on the resident systems-intelligence path unless a
    # distinct local specialist is explicitly configured and admitted.
    deep_model: str = "Aura-Cortex"
    deep_max_tokens: int = Field(default=8192, gt=0)
    deep_temperature: float = Field(default=0.4, ge=0.0, le=2.0, allow_inf_nan=False)

    vision_model: str = "Aura-Cortex"
    whisper_model: str = "small.en"
    embedding_model: str = "nomic-embed-text"
    local_cortex_path: str | None = None
    local_solver_path: str | None = None
    local_brainstem_path: str | None = None

    @property
    def model(self) -> str:
        return self.fast_model

    @property
    def max_tokens(self) -> int:
        return self.fast_max_tokens

    @property
    def mlx_model_path(self) -> str | None:
        return self.local_cortex_path

    @property
    def mlx_deep_model_path(self) -> str | None:
        return self.local_solver_path

    @property
    def mlx_brainstem_path(self) -> str | None:
        return self.local_brainstem_path



class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    file_output: bool = True
    json_output: bool = True
    max_file_size_mb: int = Field(default=100, gt=0)
    backup_count: int = Field(default=5, ge=0)


class CognitiveConfig(BaseModel):
    skill_keywords: list[str] = Field(default_factory=lambda: [
        "generate", "image", "picture", "draw", "visualize", "creative",
        "search", "web", "google", "lookup", "find", "url",
        "terminal", "shell", "command", "bash", "run", "execute",
        "file", "read", "write", "code", "save", "load",
        "network", "ping", "ip", "connect", "scan",
        "skill", "ability", "capabilities", "activate",
        "status", "health", "system", "resources", "cpu", "ram",
        "weather", "browse", "open", "download", "install", "delete",
        "remember", "memorize", "forget", "recall",
        "look", "screenshot", "screen", "camera", "see", "watch",
        "speak", "say", "listen", "hear", "mute", "unmute",
        "repair", "fix", "diagnose", "heal",
        "evolve", "improve", "upgrade", "optimize", "train",
        "dream", "sleep", "research", "explore", "investigate",
        "malware", "security", "audit", "threat",
        "propagate", "deploy", "manifest",
        "what time", "what date", "clock",
        "belief", "opinion", "think about",
    ])
    classification_cache_size: int = Field(default=100, ge=0)
    baseline_volition: float = Field(default=40.0, ge=0.0, le=100.0, allow_inf_nan=False)
    # Modulates threshold shift based on energy.
    volition_sensitivity: float = Field(default=0.5, ge=0.0, allow_inf_nan=False)


class AuraConfig(BaseSettings):
    """
    Aura Zenith Sovereign Configuration.
    Loads from AURA_* environment variables or .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="AURA_",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False
    )

    env: Environment = Environment.DEV
    version: str = Field(default="unknown")
    api_token: str | None = Field(default=None)

    # Feature flags
    features: FeatureToggles = Field(default_factory=FeatureToggles)

    # Sub-configs
    paths: Paths = Field(default_factory=Paths)
    cognitive: CognitiveConfig = Field(default_factory=CognitiveConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    modification: SafeModificationConfig = Field(default_factory=SafeModificationConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    aegis: AegisConfig = Field(default_factory=AegisConfig)
    soma: SomaConfig = Field(default_factory=SomaConfig)

    # Hardening & Autonomous Limits
    # Every numeric below is finite-and-signed by construction. Where a
    # ceiling follows from a fact it is stated; where it does not, none is
    # invented — a made-up maximum is a future outage with a plausible
    # comment on it. See DynamicScalingConfig for why NaN is the case that
    # actually bites.
    llm_request_timeout_s: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=3, ge=0)
    max_conversation_turns_in_context: int = Field(default=100, gt=0)  # 64GB — deeper context
    # A fraction of a vault, so [0, 1] is the domain, not a preference.
    vault_eviction_target_pct: float = Field(default=0.80, ge=0.0, le=1.0, allow_inf_nan=False)
    autonomous_thought_interval_s: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    autonomous_thought_max_duration_s: float = Field(default=180.0, gt=0, allow_inf_nan=False)
    # An hour holds 3,600 seconds; a cap above that cannot limit a rate.
    max_autonomous_actions_per_hour: int = Field(default=60, ge=0, le=3_600)
    recover_last_session_on_start: bool = Field(default=True)
    skeletal_mode: bool = Field(default=False)

    # Remove __new__ as it conflicts with Pydantic V2 BaseSettings
    # Use module-level instance at the end of the file instead.

    @model_validator(mode='before')
    @classmethod
    def security_by_its_documented_names(cls, given: Any) -> Any:
        """The security settings under the names the install guide gives them.

        Nested settings load as AURA_SECURITY__<FIELD>. INSTALL.md, the README and docker-compose.yml name
        AURA_INTERNAL_ONLY and its two companions, which nothing read: the mirror below then wrote "0" over a
        person's "1", and a runtime asked to stay on localhost listened on every interface. The nested name wins
        where both are given.
        """
        if not isinstance(given, dict):
            return given
        security = given.get("security") or {}
        if not isinstance(security, dict):
            return given
        named = {field: os.environ[name] for name, field in SECURITY_BY_DOCUMENTED_NAME.items() if os.environ.get(name)}
        return {**given, "security": {**named, **security}} if named else given

    @model_validator(mode='after')
    def setup_infrastructure(self) -> AuraConfig:
        # 1. Set Version
        try:
            from core.runtime.version import VERSION
            self.version = VERSION
        except ImportError as _e:
            logger.debug('Ignored ImportError in config.py: %s', _e)

        # Mirror the effective security posture into the process environment so
        # older boot paths and tests see the same contract as config-backed code.
        os.environ["AURA_SECURITY_PROFILE"] = self.security.security_profile
        os.environ["AURA_INTERNAL_ONLY"] = "1" if self.security.internal_only_mode else "0"
        os.environ["AURA_ALLOW_NETWORK_ACCESS"] = (
            "1" if self.security.allow_network_access else "0"
        )

        # Canonicalize role expectations so config-backed call sites cannot drift
        # away from the managed runtime registry.
        try:
            from core.brain.llm.model_registry import (
                ACTIVE_MODEL,
                BRAINSTEM_MODEL,
                audit_lane_assignments,
                deep_solver_is_distinctly_configured,
                get_deep_model_name,
                get_deep_model_path,
                get_runtime_model_path,
            )

            self.llm.chat_model = BRAINSTEM_MODEL
            self.llm.fast_model = ACTIVE_MODEL
            self.llm.deep_model = get_deep_model_name()
            self.llm.vision_model = ACTIVE_MODEL
            self.llm.local_cortex_path = get_runtime_model_path(ACTIVE_MODEL)
            self.llm.local_solver_path = (
                get_deep_model_path() if deep_solver_is_distinctly_configured() else None
            )
            self.llm.local_brainstem_path = get_runtime_model_path(BRAINSTEM_MODEL)

            audit = audit_lane_assignments()
            if not bool(audit.get("ok", True)):
                logger.warning("LLM lane role audit found issues: %s", audit.get("issues", []))
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('config', exc)
            logger.debug("LLM role canonicalization skipped: %s", exc)

        # 2. Create paths
        self.paths.create_directories()

        # 3. Fail-fast on critical missing infrastructure in PROD
        if self.env == Environment.PROD:
            if not self.api_token:
                logger.critical("CRITICAL ERROR: Missing AURA_API_TOKEN for PROD environment.")
                sys.exit(1)
        return self

    def save(self) -> None:
        """Durable configuration persistence."""
        # ISSUE #29 - AuraConfig.save JSON serializable Path bug
        data = self.model_dump(mode='json')
        file_path = self.paths._effective_home_dir() / "config.yaml"
        try:
            from core.runtime.file_write_gateway import get_file_write_gateway

            gateway = get_file_write_gateway()
            if yaml:
                gateway.write_text(
                    file_path,
                    yaml.dump(data, default_flow_style=False),
                    source="config.save.yaml",
                )
            else:
                gateway.write_text(
                    file_path.with_suffix('.json'),
                    json.dumps(data, indent=4),
                    source="config.save.json",
                )
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('config', e)
            logger.error("config_save_failed: %s", e)

# Singleton implementation
_config: AuraConfig | None = None
_config_lock = threading.RLock()

def get_config() -> AuraConfig:
    global _config
    with _config_lock:
        if _config is None:
            _config = AuraConfig()
    return _config

# Legacy alias
config = get_config()

# Legacy compatibility exports for older boot paths.
PROJECT_ROOT = config.paths.project_root


def __getattr__(name: str) -> Path:
    """`DATA_DIR` and `LOG_DIR`, resolved when they are read.

    They were constants taken at import. A run that gave itself a state root
    afterwards kept reading the first root through every module that imported
    them, and `state_leaks` reported both after `isolate_state`.
    """
    if name == "DATA_DIR":
        return config.paths.data_dir
    if name == "LOG_DIR":
        return config.paths.log_dir
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
