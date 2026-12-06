"""Central model/runtime registry for Aura's local cognition lanes.

This module is the single source of truth for:
  - the logical Aura model lanes (Cortex / Solver / Brainstem / Reflex)
  - local artifact paths for Aura's MLX runtime
  - the active local backend selection, forced to MLX for live Aura
"""
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

# model_paths OWNS the base directory. The name is bound here for the path
# tables below, which are built once at import and frozen — but every read
# that happens at CALL time goes through `model_paths.BASE_DIR`, because a
# second name for one value is how a patched test comes to lie about what
# it patched. Three reads in this file are of that kind.
from core.brain.llm import model_paths  # noqa: F401  (read at call time by the lifted module)
from core.brain.llm.context_window_evidence import (
    ContextWindowEvidence,
    assumed,
    derived,
    measured,
    note_assumption,
)
from core.brain.llm.model_paths import (
    BASE_DIR,
    get_fused_model_root,  # noqa: F401  (read at call time by the lifted module)
    get_models_dir,
)
from core.brain.llm.model_shapes import (
    ActiveCortexSpec,
    CortexBoundArtifactResolution,
    CortexServingLaneLimits,
    CortexServingLimits,
)
from core.brain.llm.model_shapes import (
    canonical_contract_json as _canonical_contract_json,
)
from core.brain.llm.model_shapes import (
    contract_digest as _contract_digest,
)
from core.runtime.errors import record_degradation
from core.runtime.flags import FlagKind as _FlagKind
from core.runtime.flags import declare as _declare_flag
from core.runtime.lockdep import checked_lock
from core.runtime.model_runtime_assignment import (
    ModelRuntimeAssignment,
    canonical_model_locator,
    locator_identity,
    normalize_model_runtime_purpose,
)
from core.runtime.runtime_settings import get_runtime_setting

from .model_registry_deep_solver import (  # noqa: F401  (re-exported: they were defined here)
    _current_specialist_source_commit,  # noqa: F401  (read at call time by the lifted module)
    _deep_specialist_identity_signature,  # noqa: F401  (read at call time by the lifted module)
    _path_stat_signature,  # noqa: F401  (read at call time by the lifted module)
    deep_solver_artifact_is_ready,  # noqa: F401  (read at call time by the lifted module)
    deep_solver_is_distinctly_configured,  # noqa: F401  (read at call time by the lifted module)
    get_deep_solver_admission_status,
    get_deep_specialist_certificate_path,  # noqa: F401  (read at call time by the lifted module)
    get_deep_specialist_trust_root_path,  # noqa: F401  (read at call time by the lifted module)
)
from .model_registry_personality_adapter import (  # noqa: F401  (re-exported: they were defined here)
    _default_personality_lora_enabled,
    _env_truthy,
    _personality_lora_disabled,
    resolve_personality_adapter,
)

# Declared flags (migrated from raw os.environ reads so the knobs are
# inventoried and reportable). STRING kind with the original literal
# default keeps read semantics byte-identical to os.environ.get.
_FLAG_BRAINSTEM_MODEL = _declare_flag(
    "AURA_BRAINSTEM_MODEL",
    kind=_FlagKind.STRING,
    # Qwen3.5-9B replaced Qwen2.5-7B on 12 Aug 2026. Unlike the 1.5B reflex
    # model — which is the speculative draft and contrastive amateur for the
    # cortex and therefore locked to the cortex's own distribution — nothing
    # is keyed to this tier's weights. Verified: no draft/amateur/contrastive
    # path references the brainstem, so the generation gap was free to close.
    #
    # Ternary Bonsai 2 27B replaced the 9B on 20 Sep 2026: Qwen3.5 27B at two
    # bits, 8.6GB, so a 27B-class model in this lane's footprint class. On
    # this host, same harness and budget, it answered 7 of 7 checkable
    # prompts against the 9B's 6 of 7, and finished inside the 160-token
    # budget on 7 of 8 where the 9B finished 0 of 8 — it narrates its
    # thinking until the budget is gone, and this lane runs under a
    # deadline. Three times slower per token; per answer the 9B produced
    # none. docs/evidence/TERNARY_BONSAI_2_27B_2026-09-17.md. The live
    # instance had run it through the .env override since 18 Sep.
    #
    # Ternary Bonsai 2.5 27B replaced it on 24 Nov 2026: the same pack format,
    # footprint and decode rate, the same 7 of 7 on the checkable prompts,
    # and it answered the one where Bonsai 2 looped until its budget ran out.
    # docs/evidence/TERNARY_BONSAI_2_5_27B_2026-11-24.md.
    default="Ternary-Bonsai-2.5-27B-mlx-2bit",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_DEEP_MODEL = _declare_flag(
    "AURA_DEEP_MODEL",
    kind=_FlagKind.STRING,
    default=None,
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_DEEP_SPECIALIST_CERTIFICATE = _declare_flag(
    "AURA_DEEP_SPECIALIST_CERTIFICATE",
    kind=_FlagKind.STRING,
    default=None,
    description="Externally attested comparative-evidence certificate for the optional local specialist.",
    owner="model-registry",
)
_FLAG_DEEP_SPECIALIST_TRUST_ROOT = _declare_flag(
    "AURA_DEEP_SPECIALIST_TRUST_ROOT",
    kind=_FlagKind.STRING,
    default=None,
    description="Pinned Ed25519 public key that may attest optional specialist qualification.",
    owner="model-registry",
)
# Her reflex lane. Qwen2.5-1.5B until 27 November 2026: on her own stream-narration prompt, read blind for twelve
# moments, Qwen3-1.7B, 939 MB beside its 839, wrote the better narrative for eleven, at 1.6 s against 2.4 s, and the
# older leaked Chinese words into one.
_FLAG_FALLBACK_MODEL = _declare_flag(
    "AURA_FALLBACK_MODEL",
    kind=_FlagKind.STRING,
    default="Qwen3-1.7B-4bit",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LANE_AUDIT_CACHE_TTL_S = _declare_flag(
    "AURA_LANE_AUDIT_CACHE_TTL_S",
    kind=_FlagKind.STRING,
    default="30",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LLM__MLX_BRAINSTEM_PATH = _declare_flag(
    "AURA_LLM__MLX_BRAINSTEM_PATH",
    kind=_FlagKind.STRING,
    default=None,
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LLM__MLX_DEEP_MODEL_PATH = _declare_flag(
    "AURA_LLM__MLX_DEEP_MODEL_PATH",
    kind=_FlagKind.STRING,
    default=None,
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LLM__MLX_MODEL_PATH = _declare_flag(
    "AURA_LLM__MLX_MODEL_PATH",
    kind=_FlagKind.STRING,
    default=None,
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LOCAL_BACKEND = _declare_flag(
    "AURA_LOCAL_BACKEND",
    kind=_FlagKind.STRING,
    default="mlx",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LORA_PATH = _declare_flag(
    "AURA_LORA_PATH",
    kind=_FlagKind.STRING,
    default="",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_LORA_TARGET_MODEL = _declare_flag(
    "AURA_LORA_TARGET_MODEL",
    kind=_FlagKind.STRING,
    default="",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_MODEL = _declare_flag(
    "AURA_MODEL",
    kind=_FlagKind.STRING,
    default=None,
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_CORTEX_AUTHORITY_KEY_FILE = _declare_flag(
    "AURA_CORTEX_AUTHORITY_KEY_FILE",
    kind=_FlagKind.STRING,
    default="",
    description="A pinned key for the cortex's promotion evidence; unset means the installation default.",
    owner="core.brain.llm.model_registry",
)

LOCAL_BACKEND = str(_FLAG_LOCAL_BACKEND.value()).strip().lower()


logger = logging.getLogger("Aura.ModelRegistry")

_ACTIVE_CORTEX_SPEC_TTL_S = 5.0
_active_cortex_spec_cache: (
    tuple[float, Path, tuple[int, int, int, int], ActiveCortexSpec | None] | None
) = None
#: One background re-validation at a time. Reading the spec validates the
#: whole migration contract — every component's evidence file opened and
#: hashed — and the loop thread was doing that every five seconds from the
#: stream of being's step: a 5.1s stall on 2026-09-14, on the path that only
#: wanted the resident model's label. On the loop, an unchanged manifest is
#: served from the last validation and the refresh runs on a worker.
_active_cortex_spec_refreshing = False
_active_cortex_spec_lock = checked_lock("model_registry.active_cortex_refresh")
#: How long the last full validation took, and the share of one thread it may take: an unchanged manifest is re-validated
#: no sooner than this cost over this share. LIVE 11 November 2026: in 30 stall captures in a row, two threads at once
#: were inside the validation's path resolution; at a five-second TTL every status read past it validated afresh, and
#: her event loop starved (rate groups of one second taking eight to eleven, her runtime lease lost again and again).
_active_cortex_spec_validation_s = 0.0
_VALIDATION_SHARE = 0.01
_DEEP_SPECIALIST_STATUS_TTL_S = 30.0
_deep_specialist_status_cache: dict[
    str,
    tuple[float, tuple[object, ...], object],
] = {}


def _validate_identity_transition(
    *,
    manifest: Path,
    pointer: dict[str, object],
    active: Path,
    descriptor_sha256: str,
) -> tuple[str, str, bool]:
    transition = pointer.get("identity_transition")
    if transition is None:
        return "", "", False
    required = {
        "schema",
        "kind",
        "previous_pointer_sha256",
        "active_model_path",
        "model_descriptor_sha256",
        "transition_sha256",
    }
    if not isinstance(transition, dict) or set(transition) != required:
        raise ValueError("active_cortex_identity_transition_schema_invalid")
    previous_sha256 = str(transition.get("previous_pointer_sha256") or "")
    transition_sha256 = str(transition.get("transition_sha256") or "")
    if (
        transition.get("schema") != "aura.cortex_upgrade.identity_transition.v1"
        or transition.get("kind") != "model_identity_normalization"
        or not re.fullmatch(r"[0-9a-f]{64}", previous_sha256)
        or not re.fullmatch(r"[0-9a-f]{64}", transition_sha256)
        or transition_sha256
        != _contract_digest(transition, digest_key="transition_sha256")
        or transition.get("active_model_path") != str(active)
        or transition.get("model_descriptor_sha256") != descriptor_sha256
    ):
        raise ValueError("active_cortex_identity_transition_invalid")

    backup = manifest.with_name("active.json.identity-backup")
    if not backup.is_file() or backup.is_symlink() or backup.stat().st_size > 64 * 1024:
        raise ValueError("active_cortex_identity_backup_invalid")
    predecessor_raw = backup.read_bytes()
    if hashlib.sha256(predecessor_raw).hexdigest() != previous_sha256:
        raise ValueError("active_cortex_identity_backup_digest_mismatch")
    predecessor = json.loads(predecessor_raw)
    if not isinstance(predecessor, dict):
        raise ValueError("active_cortex_identity_backup_invalid")
    predecessor_raw_path = str(predecessor.get("active_model_path") or "").strip()
    if not predecessor_raw_path:
        raise ValueError("active_cortex_identity_backup_model_missing")
    predecessor_active = Path(predecessor_raw_path).expanduser().resolve(strict=True)
    if predecessor_active != active:
        raise ValueError("active_cortex_identity_backup_model_mismatch")

    stripped = dict(pointer)
    stripped.pop("artifact_descriptor", None)
    stripped.pop("identity_transition", None)
    stripped["schema_version"] = predecessor.get("schema_version")
    if stripped != predecessor:
        raise ValueError("active_cortex_identity_transition_not_narrow")
    return previous_sha256, transition_sha256, True


def _pointer_failure_is_worth_reporting(exc: BaseException) -> bool:
    """Whether a failure to read the active cortex pointer is an error.

    A run that serves no cortex pins no migration authority key, and the key's
    absence is then the same fact as a missing descriptor: there is no spec to
    read. Every arm of the battery campaign of 29 September logged
    `migration_authority_key_unavailable` at ERROR twice, which is how a log
    teaches its reader to skip errors, and the neural stream is read by hand.

    A key somebody DID pin and that cannot be read stays an error: the registry
    cannot then confirm the cortex it has loaded, and her affective steering
    never attaches (core/learning/cortex_migration_authority.py). So does every
    other way the pointer can be invalid.
    """
    if str(exc) != "migration_authority_key_unavailable":
        return True
    return bool(str(_FLAG_CORTEX_AUTHORITY_KEY_FILE.value() or "").strip())


def _read_active_cortex_spec(
    manifest: Path | None = None,
    *,
    authority_key_path: Path | None = None,
) -> ActiveCortexSpec | None:
    manifest = manifest or (get_fused_model_root() / "active.json")
    try:
        raw = manifest.read_bytes()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("active_cortex_pointer_not_object")
        active_raw = str(payload.get("active_model_path") or "").strip()
        if not active_raw:
            raise ValueError("active_cortex_path_missing")
        active = Path(active_raw).expanduser().resolve(strict=True)
        if not active.is_dir():
            raise ValueError("active_cortex_path_not_directory")

        schema_version = int(payload.get("schema_version") or 0)
        descriptor: dict[str, object] | None = None
        descriptor_sha256 = ""
        repository_id = ""
        revision = ""
        exact_identity = False
        if schema_version >= 3:
            candidate = payload.get("artifact_descriptor")
            if not isinstance(candidate, dict):
                raise ValueError("active_model_descriptor_missing")
            from core.brain.llm.model_artifact_profile import (
                validate_model_artifact_descriptor,
            )

            validate_model_artifact_descriptor(candidate, model_path=active)
            descriptor = copy.deepcopy(candidate)
            descriptor_sha256 = str(descriptor.get("descriptor_sha256") or "")
            repository_id = str(descriptor.get("repository_id") or "")
            revision = str(descriptor.get("revision") or "")
            exact_identity = True

        (
            predecessor_pointer_sha256,
            identity_transition_sha256,
            identity_transition_verified,
        ) = _validate_identity_transition(
            manifest=manifest,
            pointer=payload,
            active=active,
            descriptor_sha256=descriptor_sha256,
        )

        serving = payload.get("serving_profile")
        migration = payload.get("migration_contract")
        evaluation = payload.get("evaluation")
        promotion_qualified = False
        contract_keys = tuple(
            name in payload
            for name in ("serving_profile", "migration_contract", "evaluation")
        )
        contract_presence = tuple(
            isinstance(value, dict) for value in (serving, migration, evaluation)
        )
        if any(contract_keys) and not all(contract_keys):
            raise ValueError("active_cortex_promotion_contract_partial")
        if all(contract_keys) and not all(contract_presence):
            raise ValueError("active_cortex_promotion_contract_invalid")
        if all(isinstance(value, dict) for value in (descriptor, serving, migration, evaluation)):
            assert isinstance(descriptor, dict)
            assert isinstance(serving, dict)
            assert isinstance(migration, dict)
            assert isinstance(evaluation, dict)
            from core.brain.llm.model_artifact_profile import (
                validate_model_serving_profile,
            )
            from core.learning.cortex_generation_upgrade import (
                validate_migration_contract,
                validate_upgrade_evaluation,
            )

            validate_model_serving_profile(serving, descriptor)
            validate_migration_contract(
                migration,
                descriptor,
                authority_key_path=authority_key_path,
            )
            validate_upgrade_evaluation(
                evaluation,
                descriptor_sha256=descriptor_sha256,
            )
            promotion_qualified = True

        return ActiveCortexSpec(
            manifest_path=manifest.resolve(strict=False),
            pointer_sha256=hashlib.sha256(raw).hexdigest(),
            schema_version=schema_version,
            model_path=active,
            base_model=str(payload.get("base_model") or ""),
            tag=str(payload.get("tag") or active.name),
            size_class=str(payload.get("size") or ""),
            descriptor_sha256=descriptor_sha256,
            repository_id=repository_id,
            revision=revision,
            serving_profile_sha256=str(
                serving.get("profile_sha256") if isinstance(serving, dict) else ""
            ),
            migration_contract_sha256=str(
                migration.get("migration_contract_sha256")
                if isinstance(migration, dict)
                else ""
            ),
            evaluation_sha256=str(
                evaluation.get("evaluation_sha256")
                if isinstance(evaluation, dict)
                else ""
            ),
            exact_identity=exact_identity,
            promotion_qualified=promotion_qualified,
            predecessor_pointer_sha256=predecessor_pointer_sha256,
            identity_transition_sha256=identity_transition_sha256,
            identity_transition_verified=identity_transition_verified,
            _artifact_descriptor_json=_canonical_contract_json(descriptor),
            _serving_profile_json=_canonical_contract_json(
                serving if isinstance(serving, dict) else None
            ),
            _migration_contract_json=_canonical_contract_json(
                migration if isinstance(migration, dict) else None
            ),
            _evaluation_json=_canonical_contract_json(
                evaluation if isinstance(evaluation, dict) else None
            ),
        )
    except FileNotFoundError:
        # not a failure: no descriptor on disk means no spec to read, which
        # is what every caller checks None for.
        return None
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        if not _pointer_failure_is_worth_reporting(exc):
            logger.info(
                "No active cortex pointer: nothing pinned a migration authority key."
            )
            return None
        logger.error("Active cortex pointer is invalid: %s", exc)
        return None


def _active_cortex_manifest_signature(manifest: Path) -> tuple[int, int, int, int]:
    try:
        stat = manifest.stat()
    except OSError:
        return (0, 0, 0, 0)
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _active_cortex_refresh_interval() -> float:
    return max(_ACTIVE_CORTEX_SPEC_TTL_S, _active_cortex_spec_validation_s / _VALIDATION_SHARE)


def get_active_cortex_spec(
    *,
    force_refresh: bool = False,
    authority_key_path: Path | None = None,
) -> ActiveCortexSpec | None:
    """Return the single validated active-cortex authority object."""
    global _active_cortex_spec_cache
    manifest = get_fused_model_root() / "active.json"
    if authority_key_path is not None:
        # Explicit custody injection is used by read-only installation alarms
        # whose pytest process owns an isolated state root. Never cache that
        # result into the production default-key lane.
        return _read_active_cortex_spec(
            manifest,
            authority_key_path=authority_key_path,
        )
    signature = _active_cortex_manifest_signature(manifest)
    now = time.monotonic()
    cached = _active_cortex_spec_cache
    same_manifest = cached is not None and cached[1] == manifest and cached[2] == signature
    if not force_refresh and same_manifest and (now - cached[0]) < _active_cortex_refresh_interval():
        return cached[3]
    if not force_refresh and same_manifest and _refresh_active_cortex_spec_off_loop(manifest):
        # The manifest has not moved since the last validation; the loop
        # gets that answer now and a worker re-validates the evidence.
        return cached[3]
    if not force_refresh and same_manifest and _active_cortex_spec_refreshing:
        return cached[3]  # another thread is validating this manifest now, and its answer replaces this one
    observed = _validated_spec(manifest)
    _active_cortex_spec_cache = (now, manifest, signature, observed)
    return observed


def _validated_spec(manifest: Path) -> ActiveCortexSpec | None:
    """One full validation, timed, with every other caller served the last answer while it runs."""
    global _active_cortex_spec_refreshing, _active_cortex_spec_validation_s
    with _active_cortex_spec_lock:
        _active_cortex_spec_refreshing = True
    started = time.monotonic()
    try:
        return _read_active_cortex_spec(manifest)
    finally:
        _active_cortex_spec_validation_s = time.monotonic() - started
        with _active_cortex_spec_lock:
            _active_cortex_spec_refreshing = False


def _refresh_active_cortex_spec_off_loop(manifest: Path | None = None) -> bool:
    """Re-validate on a worker when called from the loop. True if handed off."""
    from core.runtime.which_thread_may_do_this import we_are_on_the_loop

    if not we_are_on_the_loop():
        return False
    global _active_cortex_spec_refreshing
    with _active_cortex_spec_lock:
        if _active_cortex_spec_refreshing:
            return True
        _active_cortex_spec_refreshing = True

    def refresh() -> None:
        global _active_cortex_spec_cache, _active_cortex_spec_refreshing
        global _active_cortex_spec_validation_s
        try:
            path = manifest if manifest is not None else get_fused_model_root() / "active.json"
            started = time.monotonic()
            signature = _active_cortex_manifest_signature(path)
            observed = _read_active_cortex_spec(path)
            unchanged = _active_cortex_manifest_signature(path) == signature
            finished = time.monotonic()
            _active_cortex_spec_validation_s = finished - started
            with _active_cortex_spec_lock:
                cached = _active_cortex_spec_cache
                if unchanged and (cached is None or cached[0] <= started):
                    _active_cortex_spec_cache = (finished, path, signature, observed)
        finally:
            with _active_cortex_spec_lock:
                _active_cortex_spec_refreshing = False

    try:
        import asyncio

        asyncio.get_running_loop().run_in_executor(None, refresh)
    except RuntimeError:
        # not a failure: no running loop on this thread after all, so the
        # validation runs here instead of off it.
        with _active_cortex_spec_lock:
            _active_cortex_spec_refreshing = False
        return False
    return True


def _last_validated_cortex_for_display() -> ActiveCortexSpec | None:
    """Read presentation state without resolving or inspecting files on the loop."""
    from core.runtime.which_thread_may_do_this import we_are_on_the_loop

    if not we_are_on_the_loop():
        return get_active_cortex_spec()
    cached = _active_cortex_spec_cache
    if cached is None or time.monotonic() - cached[0] >= _active_cortex_refresh_interval():
        _refresh_active_cortex_spec_off_loop()
    return cached[3] if cached is not None else None


def get_active_cortex_serving_limits(
    model_path: str | Path | None = None,
    *,
    force_refresh: bool = False,
) -> CortexServingLimits | None:
    """Return the measured serving envelope for the exact active artifact.

    An old active pointer remains observable as ``legacy_unqualified`` but has
    no enforceable lane limits. This preserves its existing runtime behavior
    while making the absence of qualification explicit. A supplied path must
    identify the active artifact exactly; another local checkpoint cannot
    borrow its evidence.
    """

    spec = get_active_cortex_spec(force_refresh=force_refresh)
    if spec is None:
        return None
    active_path = spec.model_path.resolve(strict=False)
    if model_path is not None:
        requested_path = Path(str(model_path)).expanduser().resolve(strict=False)
        if requested_path != active_path:
            return None

    if not spec.promotion_qualified:
        descriptor = spec.artifact_descriptor() or {}
        artifact_profile = descriptor.get("artifact_profile")
        native_context = 0
        if isinstance(artifact_profile, dict):
            try:
                native_context = int(artifact_profile.get("native_context_window") or 0)
            except (TypeError, ValueError, OverflowError):
                # not a failure: a profile without a readable window has
                # none to declare, and zero is how the limits say so.
                native_context = 0
        return CortexServingLimits(
            model_path=active_path,
            descriptor_sha256=spec.descriptor_sha256,
            profile_sha256="",
            source="legacy_unqualified",
            qualified=False,
            served_context_tokens=max(0, native_context),
            prefill_chunk_tokens=0,
            lanes=(),
        )

    profile = spec.serving_profile()
    if not isinstance(profile, dict):
        return None
    raw_lanes = profile.get("lanes")
    if not isinstance(raw_lanes, dict):
        return None
    lanes: list[CortexServingLaneLimits] = []
    for name, raw_limits in sorted(raw_lanes.items()):
        if not isinstance(raw_limits, dict):
            return None
        try:
            lane = CortexServingLaneLimits(
                name=str(name).strip().lower(),
                max_input_tokens=int(raw_limits.get("max_input_tokens") or 0),
                max_output_tokens=int(raw_limits.get("max_output_tokens") or 0),
            )
        except (TypeError, ValueError, OverflowError):
            # not a failure: limits that are not numbers are not limits, and
            # the guard below rejects the same shape when they parse to zero.
            return None
        if not lane.name or lane.max_input_tokens <= 0 or lane.max_output_tokens <= 0:
            return None
        lanes.append(lane)
    try:
        served_context = int(profile.get("served_context_tokens") or 0)
        prefill_chunk = int(profile.get("prefill_chunk_tokens") or 0)
    except (TypeError, ValueError, OverflowError):
        # not a failure: a profile without readable serving numbers declares
        # no limits, which the guard below treats the same way.
        return None
    if served_context <= 0 or prefill_chunk <= 0 or not lanes:
        return None
    return CortexServingLimits(
        model_path=active_path,
        descriptor_sha256=spec.descriptor_sha256,
        profile_sha256=spec.serving_profile_sha256,
        source="qualified_profile",
        qualified=True,
        served_context_tokens=served_context,
        prefill_chunk_tokens=prefill_chunk,
        lanes=tuple(lanes),
    )


def read_active_cortex_spec(
    manifest_path: str | Path, *, authority_key_path: Path | None = None
) -> ActiveCortexSpec | None:
    """Validate one explicit pointer without consulting process-global roots."""

    return _read_active_cortex_spec(
        Path(manifest_path).expanduser(), authority_key_path=authority_key_path
    )


PRIMARY_ENDPOINT = "Cortex"
DEEP_ENDPOINT = "Solver"
BRAINSTEM_ENDPOINT = "Brainstem"
FALLBACK_ENDPOINT = "Reflex"

# Runtime code addresses a stable cognitive role. The active pointer supplies
# the concrete model generation, while this legacy artifact remains only the
# compatibility fallback for installations that have not promoted one yet.
CORTEX_LOGICAL_NAME = "Aura-Cortex"
_LEGACY_CORTEX_ARTIFACT_NAME = "Qwen2.5-32B-Instruct-8bit"
_LEGACY_CORTEX_REPOSITORY_ID = "mlx-community/Qwen2.5-32B-Instruct-8bit"

# ── Recurrent Depth: Mythos-inspired layer looping per lane ──────────────
# Controls how many times the middle transformer layers loop before output.
# Higher loops = more "thinking" time in latent space before committing.
# This is the core architectural change: the model iterates on its hidden
# representation instead of doing a single pass through all layers.
RECURRENT_DEPTH_DEFAULTS = {
    PRIMARY_ENDPOINT:   2,   # Resident cortex; serving qualification owns the live ceiling.
    DEEP_ENDPOINT:      1,   # Optional specialist starts conservative until measured.
    BRAINSTEM_ENDPOINT: 1,   # Background lane; standard pass is the latency contract.
    FALLBACK_ENDPOINT:  1,   # Emergency lane; speed and availability take priority.
}

LEGACY_ENDPOINT_ALIASES = {
    "Local-MLX": PRIMARY_ENDPOINT,
    "MLX-Cortex": PRIMARY_ENDPOINT,
    "MLX-Solver": DEEP_ENDPOINT,
    "MLX-Brainstem": BRAINSTEM_ENDPOINT,
    "Reflex-CPU": FALLBACK_ENDPOINT,
}


_EXTERNAL_CORTEX_QUERIED = False


def external_llama_cortex_allowed() -> bool:
    """External server Cortex is retired for live Aura.

    Normal Aura desktop/runtime operation uses the in-process MLX lane so the
    substrate, affect, steering, memory, and response gates can act on the same
    live model path.  Keep the public function for compatibility, but make the
    answer permanently false — and leave a breadcrumb if anything still asks,
    so a lingering caller of the retired lane is visible instead of silent.
    """

    global _EXTERNAL_CORTEX_QUERIED
    if not _EXTERNAL_CORTEX_QUERIED:
        _EXTERNAL_CORTEX_QUERIED = True
        logging.getLogger("Aura.ModelRegistry").debug(
            "external_llama_cortex_allowed() queried; the external server Cortex "
            "lane is retired and permanently disabled."
        )
    return False


def _effective_local_backend() -> str:
    # MLX is the only supported local backend; any configured value coerces to
    # it so retired backends can never be resurrected through env/config drift.
    return "mlx"


def _normalize_backend_name(value: str | None) -> str:
    del value  # every backend name normalizes to the sole supported lane
    return "mlx"


def normalize_runtime_model_name(model_name: str | None, *, backend: str | None = None) -> str:
    """Map backend-incompatible logical names onto runnable local artifacts."""
    name = str(model_name or "").strip()
    if not name:
        return name

    normalized_backend = _normalize_backend_name(backend)
    if normalized_backend == "mlx":
        return {
            # Retired Q4 alias; the MLX runtime uses the 4-bit artifact/layout.
            "Qwen2.5-72B-Instruct-Q4": "Qwen2.5-72B-Instruct-4bit",
        }.get(name, name)
    return name


def _default_deep_model_name(*, backend: str | None = None) -> str:
    _normalize_backend_name(backend)
    # Deep reasoning is a cognition contract, not a parameter-count tier. The
    # resident cortex and Aura's reasoning systems own it unless an operator
    # deliberately configures a distinct local specialist.
    return str(_FLAG_MODEL.value() or CORTEX_LOGICAL_NAME)


# The logical name remains stable while the promoted artifact pointer changes.
# Deep reasoning defaults to this same resident model; a separate specialist is
# opt-in and must have a distinct model or artifact identity.
ACTIVE_MODEL = normalize_runtime_model_name(
    str(_FLAG_MODEL.value() or CORTEX_LOGICAL_NAME)
)
DEEP_MODEL = normalize_runtime_model_name(
    _FLAG_DEEP_MODEL.value() or _default_deep_model_name()
)
BRAINSTEM_MODEL = _FLAG_BRAINSTEM_MODEL.value()
FALLBACK_MODEL = _FLAG_FALLBACK_MODEL.value()

# Env-override for the primary (Cortex), solver, and brainstem model paths so
# a .env swap actually takes effect.  This is how we point Aura at the fused
# weight artifact from training/fused-model/ after a LoRA fuse — previously
# the hard-coded dict below made AURA_LLM__MLX_MODEL_PATH a no-op.
def _resolve_active_fused_model() -> str | None:
    """Read training/fused-model/active.json if present.

    The train_and_fuse pipeline writes this manifest after every successful
    fuse so Aura picks up the newest weights on next boot without anyone
    editing .env. An explicit AURA_LLM__MLX_MODEL_PATH still wins, so
    operators can pin a specific build for diagnostics.
    """
    spec = get_active_cortex_spec()
    return str(spec.model_path) if spec is not None else None


def resolve_cortex_bound_artifact(
    model_path: str | Path | None = None,
) -> CortexBoundArtifactResolution:
    """Classify a loaded model for active-cortex-bound neural tissue.

    This resolver is intentionally non-alarming. A caller may be loading a
    valid non-cortex lane, and only the caller knows whether that is expected.
    ``get_active_model_artifact_descriptor`` retains strict diagnostics for
    callers that assert they already own the cortex lane.
    """

    spec = get_active_cortex_spec()
    if spec is None:
        return CortexBoundArtifactResolution(
            "identity_unavailable",
            reason="active_cortex_absent",
        )
    if not spec.exact_identity:
        return CortexBoundArtifactResolution(
            "identity_unavailable",
            model_path=spec.model_path,
            reason="active_cortex_exact_identity_unavailable",
        )
    try:
        requested = Path(model_path or spec.model_path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return CortexBoundArtifactResolution(
            "path_unavailable",
            reason=f"{type(exc).__name__}:{exc}",
        )
    if requested != spec.model_path:
        return CortexBoundArtifactResolution(
            "non_cortex_model",
            model_path=requested,
            reason="loaded_model_is_not_active_cortex",
        )
    descriptor = spec.artifact_descriptor()
    if not isinstance(descriptor, dict):
        return CortexBoundArtifactResolution(
            "identity_unavailable",
            model_path=requested,
            reason="active_cortex_descriptor_unavailable",
        )
    return CortexBoundArtifactResolution(
        "matched",
        model_path=requested,
        descriptor=descriptor,
    )


def get_active_model_artifact_descriptor(
    model_path: str | Path | None = None,
) -> dict[str, object] | None:
    """Return the exact identity bound to the asserted active cortex.

    Schema-v2 pointers predate exact basis identity and honestly return None.
    Schema-v3 pointers must validate and must name the model the caller has
    actually loaded; a same-width but different checkpoint is not compatible.
    """

    resolution = resolve_cortex_bound_artifact(model_path)
    if resolution.status == "non_cortex_model":
        logger.error(
            "Active cortex artifact descriptor path mismatch: %s",
            resolution.model_path,
        )
    return resolution.descriptor if resolution.matched else None


_CORTEX_NAME = CORTEX_LOGICAL_NAME
_CORTEX_MANIFEST_TTL_S = 5.0
_cortex_path_cache: tuple[float, Path] | None = None

HF_FALLBACKS = {
    "Qwen3-1.7B-4bit": "mlx-community/Qwen3-1.7B-4bit",
    "Qwen2.5-1.5B-Instruct-4bit": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "Qwen3.5-9B-4bit": "mlx-community/Qwen3.5-9B-4bit",
    "Qwen2.5-7B-Instruct-4bit": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    _LEGACY_CORTEX_ARTIFACT_NAME: _LEGACY_CORTEX_REPOSITORY_ID,
    "Qwen2.5-32B-Instruct-4bit": "mlx-community/Qwen2.5-32B-Instruct-4bit",
    "Qwen2.5-72B-Instruct-4bit": "mlx-community/Qwen2.5-72B-Instruct-4bit",
    "Qwen2.5-72B-Instruct-Q4": "mlx-community/Qwen2.5-72B-Instruct-4bit",
    "QwQ-32B-4bit": "mlx-community/QwQ-32B-4bit",
    "DeepSeek-R1-Distill-Qwen-32B-4bit": (
        "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit"
    ),
    "DeepSeek-R1-Distill-Qwen-32B-8bit": (
        "mlx-community/DeepSeek-R1-Distill-Qwen-32B-MLX-8Bit"
    ),
}
_KNOWN_MODEL_REPOSITORY_IDS = frozenset(HF_FALLBACKS.values())


def is_model_repository_id(value: str | Path | None) -> bool:
    """Return whether *value* is a governed remote artifact identifier.

    This deliberately recognizes only registry-owned repositories.  Treating
    every relative ``owner/name`` string as remote would turn malformed local
    paths into implicit network fetches.
    """

    return str(value or "").strip() in _KNOWN_MODEL_REPOSITORY_IDS


def _current_cortex_path() -> Path:
    """Resolve the cortex artifact FRESH: env pin > fused manifest > default.

    The import-time constant this replaces froze the fused-model manifest at
    boot, so a weight promotion (training/fused-model/active.json) reached
    only the lane it was hot-swapped into — any later worker respawn
    re-resolved the stale path and silently resurrected the previous
    generation's weights. Model identity is a runtime decision; a short TTL
    keeps spawn paths cheap without letting them lag a promotion.
    """
    global _cortex_path_cache
    now = time.monotonic()
    if _cortex_path_cache is not None and (now - _cortex_path_cache[0]) < _CORTEX_MANIFEST_TTL_S:
        return _cortex_path_cache[1]
    resolved = Path(
        _FLAG_LLM__MLX_MODEL_PATH.value()
        or _resolve_active_fused_model()
        or str(get_models_dir() / _LEGACY_CORTEX_ARTIFACT_NAME)
    )
    _cortex_path_cache = (now, resolved)
    return resolved


_CORTEX_PATH = _current_cortex_path()  # legacy import-time view; do not add consumers
_SOLVER_PATH = Path(
    _FLAG_LLM__MLX_DEEP_MODEL_PATH.value()
    or str(get_models_dir() / "Qwen2.5-72B-Instruct-4bit")
)
_BRAINSTEM_PATH = Path(
    _FLAG_LLM__MLX_BRAINSTEM_PATH.value()
    or str(get_models_dir() / "Ternary-Bonsai-2.5-27B-mlx-2bit")
)

MODEL_PATHS = {
    "Qwen3-1.7B-4bit":            BASE_DIR / "models" / "Qwen3-1.7B-4bit",  # her reflex since 2026-11-27
    "Qwen2.5-1.5B-Instruct-4bit": BASE_DIR / "models" / "Qwen2.5-1.5B-Instruct-4bit",
    "Qwen3.5-9B-4bit":            BASE_DIR / "models" / "Qwen3.5-9B-4bit",  # brainstem until 2026-09-20
    "Qwen2.5-7B-Instruct-4bit":   BASE_DIR / "models" / "Qwen2.5-7B-Instruct-4bit",  # legacy
    "Qwen2.5-14B-Instruct-4bit":  BASE_DIR / "models" / "Qwen2.5-14B-Instruct-4bit",
    _LEGACY_CORTEX_ARTIFACT_NAME: get_models_dir() / _LEGACY_CORTEX_ARTIFACT_NAME,
    "Qwen2.5-32B-Instruct-4bit":  BASE_DIR / "models" / "Qwen2.5-32B-Instruct-4bit",  # legacy
    "Qwen2.5-72B-Instruct-4bit":  _SOLVER_PATH,
    "QwQ-32B-4bit":               BASE_DIR / "models" / "QwQ-32B-4bit",
    "DeepSeek-R1-Distill-Qwen-32B-4bit": BASE_DIR / "models" / "DeepSeek-R1-Distill-Qwen-32B-4bit",
    "DeepSeek-R1-Distill-Qwen-32B-8bit": BASE_DIR / "models" / "DeepSeek-R1-Distill-Qwen-32B-8bit",
    "Qwen3-72B-Instruct":         BASE_DIR / "models" / "Qwen3-72B-Instruct",
    "Qwen2.5-72B-Instruct-Q4":    BASE_DIR / "models" / "Qwen2.5-72B-Instruct-Q4",
    # Qwen3.5 27B at two bits with the outlier rotation folded in: a
    # 27B-class model in the brainstem's footprint class, the brainstem from
    # 2026-09-20 as Bonsai 2 and from 2026-11-24 as Bonsai 2.5. Loaded through
    # core/brain/llm/prism_hadamard.py, which mlx_worker routes to.
    "Ternary-Bonsai-2.5-27B-mlx-2bit": _BRAINSTEM_PATH,
}

#: Where MODEL_PATHS was baked. The table above is built once at import, so a
#: models directory configured or resolved afterwards would never reach it --
#: which is why patching BASE_DIR alone never moved a lookup. Entries that sit
#: under this directory are rebased at call time; entries pointing elsewhere
#: came from explicit configuration and are left exactly where they were put.
_IMPORT_MODELS_DIR = BASE_DIR / "models"


def _configured_model_location(name: str) -> Any:
    """Where this model lives, honouring a models directory set after import."""
    baked = MODEL_PATHS.get(name)
    if baked is None:
        return get_models_dir() / name
    if isinstance(baked, Path) and baked.parent == _IMPORT_MODELS_DIR:
        return get_models_dir() / baked.name
    return baked


ADAPTER_PATH = BASE_DIR / "data" / "adapters"


# Tokenizer sentinel values (1e30) and corrupt metadata can advertise an
# impossible allocation; a too-small value would break every request. The
# registry bounds what an artifact is allowed to claim about itself.
_MIN_CONTEXT_WINDOW = 2048
_MAX_CONTEXT_WINDOW = 262144

#: Used only when nothing about the artifact is readable. It is a GUESS and
#: is always labelled WindowSource.ASSUMED so no caller can mistake it for a
#: measurement — the previous bare ``return 32768`` was indistinguishable
#: from a 32,768 read off config.json.
_DEFAULT_CONTEXT_WINDOW = 32768


def bounded_context_window(value: Any) -> int:
    """Clamp any claimed context window into the range this runtime will serve.

    Public because the registry is the only place that gets to say what a
    legal context window is. Callers that read an operator override — the
    inference gate's foreground budget, for one — were clamping the minimum
    and leaving the maximum open, so an environment typo could hand a prompt
    budget of a billion tokens to the compactor.
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = _DEFAULT_CONTEXT_WINDOW
    return max(_MIN_CONTEXT_WINDOW, min(number, _MAX_CONTEXT_WINDOW))


#: Retained name for the registry's own internal call sites.
_bounded_context_window = bounded_context_window


def _safe_positive_int(value: Any) -> int:
    """Non-negative int from arbitrary JSON, never raising."""
    try:
        parsed = int(value or 0)
    except (TypeError, ValueError, OverflowError):
        # not a failure: the docstring says non-negative from arbitrary JSON,
        # never raising, and zero is what arbitrary JSON is worth.
        return 0
    return parsed if parsed > 0 else 0


def _context_config_value(payload: dict[str, Any], key: str) -> Any:
    """Read a text-model setting from flat or multimodal config layouts."""

    text_config = payload.get("text_config")
    if isinstance(text_config, dict) and key in text_config:
        return text_config.get(key)
    return payload.get(key)


def _coerce_bool(value: Any) -> bool:
    """Interpret JSON booleans AND their string spellings.

    bool("false") is True, so a string-valued config flag silently enabled
    behavior the artifact declared OFF.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _normalize_model_identity(value: str | None) -> str:
    text = os.path.basename(str(value or "").strip()).lower()
    if text.endswith(".gguf"):
        text = text[:-5]
    return text


def _model_identity_variants(value: str | None) -> set[str]:
    normalized = _normalize_model_identity(value)
    if not normalized:
        return set()

    variants = {normalized}
    # Packaging may change while the underlying base checkpoint remains the
    # same. Strip only complete, known packaging suffixes. Parameter count is
    # deliberately absent: QwQ-32B and Qwen2.5-32B have equal width but
    # different weights and representational geometry.
    family = re.sub(
        r"-(?:(?:mlx-)?[248]bit|[248]bit-mlx|q\d(?:_[a-z0-9]+)*|bf16|fp16|f16)$",
        "",
        normalized,
    )
    if family:
        variants.add(family)

    return {item for item in variants if item}


def model_identities_compatible(expected_model: str | None, candidate_model: str | None) -> bool:
    """Return whether two names identify one base checkpoint family.

    This is a packaging-compatibility predicate for adapters, not proof of
    weight identity. Scientific lanes compare measured artifact fingerprints.
    """

    expected = _model_identity_variants(expected_model)
    candidate = _model_identity_variants(candidate_model)
    if not expected or not candidate:
        return False
    return bool(expected.intersection(candidate))


def _read_adapter_target_model(adapter_dir: Path) -> str:
    config_path = Path(adapter_dir) / "adapter_config.json"
    if not config_path.exists():
        return ""
    try:
        payload = json.loads(config_path.read_text())
    except (json.JSONDecodeError, TypeError, ValueError):
        return ""
    return str(payload.get("model") or "").strip()


def _no_remote_fallback(name: str, looked_in: Path) -> None:
    """Say once that an artifact is missing, rather than fetching it.

    Recorded rather than raised: a caller asking where a model is has a right to
    an answer it can print, and every one of them already handles a path that
    does not exist. What none of them handled was being handed a repository id
    and passing it to a loader that downloads.
    """
    record_degradation(
        "model_registry",
        FileNotFoundError(f"{name} is not at {looked_in}"),
        severity="warning",
        action=(
            "answered the local path rather than a repository id, so serving "
            "cannot turn into a download"
        ),
    )


def get_model_path(model_name: str | None = None) -> str:
    """Resolve the local path for a model. Never a remote identifier.

    This is the serving resolver: every lane, every worker respawn, the live
    learner and the optimizer ask it where the weights are. It used to answer a
    Hugging Face repository id when the artifact was missing locally — for any
    model through `HF_FALLBACKS`, and for the cortex itself through
    `_LEGACY_CORTEX_REPOSITORY_ID` — and that id goes to `mlx_lm.load`, which
    calls `snapshot_download`. So a missing local file turned into a network
    fetch inside the path that answers a person, and with no network the resolver
    blocked on DNS, the lane never reached `ready`, and routing had no lane to
    send the turn to: she could not reply at all because a file was not where she
    looked.

    Nothing she thinks with may depend on the internet. A missing
    artifact is a missing artifact: this returns the path it looked in, says so
    once, and leaves fetching to `core.brain.llm.model_lifecycle`, which is the
    explicit, governed operation for it. `HF_FALLBACKS` stays as the table that
    names what a download would fetch.
    """
    raw_name = str(model_name or ACTIVE_MODEL).strip() or ACTIVE_MODEL
    if is_model_repository_id(raw_name):
        return raw_name
    explicit_path = Path(raw_name).expanduser()
    if explicit_path.is_absolute() or explicit_path.exists():
        return str(explicit_path.resolve() if explicit_path.exists() else explicit_path)

    name = normalize_runtime_model_name(raw_name)

    # The cortex lane resolves FRESH so a promoted fused artifact serves
    # every consumer (including worker respawns), not just the hot-swapped
    # client. See _current_cortex_path.
    if name == _CORTEX_NAME:
        cortex = _current_cortex_path().expanduser()
        if cortex.exists():
            return str(cortex.resolve())
        _no_remote_fallback(name, cortex)
        return str(cortex)

    # The cortex asked for by its own directory name rather than the lane
    # alias: her worker does, and the name has no folder under the
    # repository's models directory, so the lookup below recorded her own
    # cortex as missing and answered a path that does not exist (her desktop
    # log, 23 October).
    cortex = _current_cortex_path().expanduser()
    if cortex.name == name and cortex.exists():
        return str(cortex.resolve())

    local_path = _configured_model_location(name)

    # If it's a Path object, check if it exists
    if isinstance(local_path, Path):
        local_path = local_path.expanduser()
        if local_path.exists():
            return str(local_path.resolve())
        shared_path = get_models_dir() / name
        if shared_path != local_path and shared_path.exists():
            return str(shared_path.resolve())
        from core.brain.llm.a_model_in_the_local_cache import model_in_local_cache

        cached = model_in_local_cache(raw_name)
        if cached is not None:
            return str(cached)
        # And not the repository id it used to answer here. See the docstring.
        _no_remote_fallback(name, local_path)
        return str(local_path)

    return str(local_path)


def get_local_backend() -> str:
    """Return Aura's effective local backend.

    This is intentionally dynamic.  Older builds captured ``AURA_LOCAL_BACKEND``
    at module import time, so stale launch environments could route live
    conversation into a generic external server. Treat every non-MLX value as
    MLX.
    """

    return _effective_local_backend()


def local_backend_is_mlx() -> bool:
    return get_local_backend() == "mlx"


def normalize_endpoint_name(endpoint_name: str | None) -> str | None:
    if endpoint_name is None:
        return None
    normalized = str(endpoint_name).strip()
    if not normalized:
        return normalized
    return LEGACY_ENDPOINT_ALIASES.get(normalized, normalized)


def _extract_size_tag(value: str | None) -> str:
    match = re.search(r"(\d+\.?\d*b)", str(value or "").lower())
    return match.group(1) if match else ""


def get_lane_model_name(endpoint_name: str | None) -> str:
    normalized = normalize_endpoint_name(endpoint_name) or PRIMARY_ENDPOINT
    if normalized == PRIMARY_ENDPOINT:
        return ACTIVE_MODEL
    if normalized == DEEP_ENDPOINT:
        return get_deep_model_name()
    if normalized == BRAINSTEM_ENDPOINT:
        return BRAINSTEM_MODEL
    return FALLBACK_MODEL


def _configured_deep_model_name() -> str:
    return normalize_runtime_model_name(str(_FLAG_DEEP_MODEL.value() or "").strip())


def _configured_deep_model_path() -> str:
    configured = str(_FLAG_LLM__MLX_DEEP_MODEL_PATH.value() or "").strip()
    if not configured:
        configured = str(get_runtime_setting("model.deep_path", "") or "").strip()
    return configured


def get_deep_model_name() -> str:
    """Return the distinct specialist name, or the resident model role.

    The old registry always returned a 72B name, which made lifecycle and
    health code treat that optional 38GB artifact as part of every Aura
    installation. An absent specialist now means resident deep reasoning.
    """

    configured_name = _configured_deep_model_name()
    if configured_name:
        return configured_name
    configured_path = _configured_deep_model_path()
    if configured_path:
        return Path(configured_path).name or ACTIVE_MODEL
    return ACTIVE_MODEL


def _canonical_model_locator(value: str | Path | None) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    expanded = os.path.expanduser(text)
    if os.path.isabs(expanded) or text.startswith(("~/", "./", "../")):
        # Role resolution runs on model status and admission paths. Lexical
        # normalization avoids realpath/stat work on those hot reads; clients
        # receive resolved artifact paths from this registry at construction.
        return os.path.normcase(os.path.abspath(expanded))
    return text.lower().rstrip("/")


def reset_deep_solver_admission_cache() -> None:
    _deep_specialist_status_cache.clear()


def get_lane_runtime_model_path(endpoint_name: str | None) -> str:
    return get_runtime_model_path(get_lane_model_name(endpoint_name))


def get_model_lane_role(model_path: str | Path | None) -> str | None:
    """Return the configured serving role for an exact model locator.

    Parameter count describes resource cost, not competence or authority.
    Only the registry can assign a serving artifact to Cortex, Solver,
    Brainstem, or Reflex. An unregistered artifact therefore has no semantic
    role even when its directory name contains one of those words.
    """

    candidate = _canonical_model_locator(model_path)
    if not candidate:
        return None
    assignments = (
        (PRIMARY_ENDPOINT, "cortex", True),
        (DEEP_ENDPOINT, "solver", deep_solver_is_distinctly_configured()),
        (BRAINSTEM_ENDPOINT, "brainstem", True),
        (FALLBACK_ENDPOINT, "reflex", True),
    )
    for endpoint, role, active in assignments:
        if not active:
            continue
        assigned = _canonical_model_locator(get_lane_runtime_model_path(endpoint))
        if assigned and candidate == assigned:
            return role
    return None


def get_model_runtime_assignment(
    model_path: str | Path | None = None,
    *,
    purpose: str = "serve",
) -> ModelRuntimeAssignment:
    """Issue the immutable semantic/resource contract for one model runtime.

    A serving role comes only from this registry's exact locator assignment.
    Artifact shape and parameter count remain resource evidence; they never
    confer Cortex or specialist authority. The active promoted Cortex carries
    its full descriptor identity. Other measured artifacts carry the cheaper
    profile fingerprint and explicitly state that it is not a full weight
    identity.
    """

    resolved = (
        get_runtime_model_path()
        if model_path is None
        else get_model_path(str(model_path))
    )
    locator = canonical_model_locator(resolved)
    normalized_purpose = normalize_model_runtime_purpose(purpose)
    serving = normalized_purpose == "serve"
    role = get_model_lane_role(locator) if serving else "trainer"
    role = str(role or "auxiliary")

    artifact_identity = ""
    artifact_identity_kind = ""
    artifact_identity_exact = False
    evidence_receipt_id = ""
    authority_source = "model_registry" if role != "auxiliary" else "unassigned_artifact"

    active = get_active_cortex_spec()
    if (
        active is not None
        and active.exact_identity
        and active.descriptor_sha256
        and canonical_model_locator(active.model_path) == locator
    ):
        artifact_identity = active.descriptor_sha256
        artifact_identity_kind = "model_descriptor_sha256"
        artifact_identity_exact = True
        evidence_receipt_id = active.pointer_sha256
        authority_source = "active_cortex_pointer"
    else:
        try:
            from core.brain.llm.model_artifact_profile import get_model_artifact_profile

            profile = get_model_artifact_profile(locator)
            if profile.measured and profile.fingerprint:
                artifact_identity = profile.fingerprint
                artifact_identity_kind = "artifact_profile_fingerprint"
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            # The identity is what the health surface reports the cortex AS.
            # An empty one falls through to the weaker locator below, and
            # nothing else would say the measured fingerprint was available
            # and could not be read.
            logger.warning("Artifact fingerprint unavailable for %s: %s", locator, exc)
            artifact_identity = ""
    if not artifact_identity:
        artifact_identity = locator_identity(locator)
        artifact_identity_kind = "canonical_locator_sha256"

    return ModelRuntimeAssignment.issue(
        model_path=locator,
        artifact_identity=artifact_identity,
        artifact_identity_kind=artifact_identity_kind,
        artifact_identity_exact=artifact_identity_exact,
        role=role,
        purpose=normalized_purpose,
        authority_source=authority_source,
        evidence_receipt_id=evidence_receipt_id,
    )


def _artifact_signature(model_path: Path) -> tuple:
    """Cheap identity of the on-disk artifact for cache invalidation.

    The context-window cache used to key on the LOGICAL model name alone, so
    promoting a new fused artifact under the same name kept serving the old
    limit for the life of the process. Including the config/tokenizer
    mtime+size means a promotion invalidates the entry naturally.
    """
    signature: list[Any] = [str(model_path)]
    for child in ("config.json", "tokenizer_config.json"):
        try:
            stat = (model_path / child).stat()
            signature.append((child, stat.st_mtime_ns, stat.st_size))
        except OSError:
            signature.append((child, 0, 0))
    return tuple(signature)


def get_model_context_window(model_name: str | None = None) -> int:
    """Return the effective context window for a local model.

    Prefer the model's true architectural limit from ``config.json``.
    Some tokenizers advertise larger theoretical windows in
    ``tokenizer_config.json`` that require explicit rope/scaling settings to
    be enabled; those should not silently become Aura's live runtime budget.
    """
    return int(get_context_window_evidence(model_name).tokens)


def get_context_window_evidence(model_name: str | None = None) -> ContextWindowEvidence:
    """The window, with the provenance of the number attached.

    Three dead ends in this resolution return the same default, and the
    caller could not tell any of them from a 32,768 that was actually read
    off the artifact. Sizing the whole prompt budget from a number nobody
    measured is the shape of the indefinite-coherence defect; this makes
    the difference legible.
    """
    name = normalize_runtime_model_name(model_name or ACTIVE_MODEL)
    resolved = get_runtime_model_path(name)
    if is_model_repository_id(resolved):
        return note_assumption(
            assumed(
                _DEFAULT_CONTEXT_WINDOW,
                model=name,
                detail="model artifact is remote and has no local config evidence",
            )
        )
    model_path = Path(resolved).expanduser()
    if not model_path.is_absolute() and not model_path.exists():
        return note_assumption(
            assumed(
                _DEFAULT_CONTEXT_WINDOW,
                model=name,
                detail="model path is not a local filesystem artifact",
            )
        )
    return _context_window_evidence_for_artifact(name, _artifact_signature(model_path))


@lru_cache(maxsize=32)
def _context_window_for_artifact_cached(name: str, signature: tuple) -> ContextWindowEvidence:
    model_path = Path(signature[0])

    config_path = model_path / "config.json"
    tokenizer_config_path = model_path / "tokenizer_config.json"

    max_position_embeddings = 0
    sliding_window = 0
    use_sliding_window = False
    tokenizer_model_max = 0

    try:
        if config_path.exists():
            config_payload = json.loads(config_path.read_text())
            if not isinstance(config_payload, dict):
                raise ValueError("model config.json is not an object")
            max_position_embeddings = _safe_positive_int(
                _context_config_value(config_payload, "max_position_embeddings")
            )
            sliding_window = _safe_positive_int(
                _context_config_value(config_payload, "sliding_window")
            )
            # JSON carries these as real booleans OR as strings. bool("false")
            # is True, so a string-valued flag silently ENABLED sliding-window
            # expansion and the registry then advertised the larger window.
            use_sliding_window = _coerce_bool(
                _context_config_value(config_payload, "use_sliding_window")
            )
    except (
        OSError,
        ConnectionError,
        TimeoutError,
        # A partial or malformed artifact raises these, and they used to
        # escape context resolution entirely instead of degrading to the
        # documented default.
        json.JSONDecodeError,
        UnicodeDecodeError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning("Unreadable model config at %s: %s", config_path, exc)
        max_position_embeddings = 0
        sliding_window = 0
        use_sliding_window = False

    try:
        if tokenizer_config_path.exists():
            tokenizer_payload = json.loads(tokenizer_config_path.read_text())
            if not isinstance(tokenizer_payload, dict):
                raise ValueError("tokenizer_config.json is not an object")
            tokenizer_model_max = _safe_positive_int(
                tokenizer_payload.get("model_max_length")
            )
    except (
        OSError,
        ConnectionError,
        TimeoutError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning(
            "Unreadable tokenizer config at %s: %s", tokenizer_config_path, exc
        )
        tokenizer_model_max = 0

    if max_position_embeddings > 0:
        # Respect the on-disk config unless sliding/YaRN is explicitly enabled.
        if use_sliding_window and sliding_window > max_position_embeddings:
            return derived(
                _bounded_context_window(max(sliding_window, max_position_embeddings)),
                model=name,
                detail="sliding_window explicitly enabled and larger than max_position_embeddings",
            )
        return measured(
            _bounded_context_window(max_position_embeddings), model=name
        )

    if sliding_window > 0 and use_sliding_window:
        return derived(
            _bounded_context_window(sliding_window),
            model=name,
            detail="sliding_window only; config.json carried no max_position_embeddings",
        )

    if tokenizer_model_max > 0:
        return derived(
            _bounded_context_window(tokenizer_model_max),
            model=name,
            detail="tokenizer_config.json model_max_length; may require rope scaling",
        )

    return note_assumption(
        assumed(
            _DEFAULT_CONTEXT_WINDOW,
            model=name,
            detail="no readable max_position_embeddings, sliding_window or tokenizer maximum",
        )
    )


def _context_window_evidence_for_artifact(name: str, signature: tuple) -> ContextWindowEvidence:
    """Artifact-keyed context resolution (thin wrapper over the LRU)."""
    return _context_window_for_artifact_cached(name, signature)


def _context_window_for_artifact(name: str, signature: tuple) -> int:
    return int(_context_window_for_artifact_cached(name, signature).tokens)


# get_model_context_window is a public entry point that callers (and this
# module's own test-reset helper) invalidate via .cache_clear(). The cache now
# lives on the artifact-keyed inner function, so the attribute is re-exposed
# here to keep that contract intact.
get_model_context_window.cache_clear = _context_window_for_artifact_cached.cache_clear
get_model_context_window.cache_info = _context_window_for_artifact_cached.cache_info


def get_lane_context_window(endpoint_name: str | None) -> int:
    architectural = get_model_context_window(get_lane_model_name(endpoint_name))
    if (normalize_endpoint_name(endpoint_name) or PRIMARY_ENDPOINT) != PRIMARY_ENDPOINT:
        return architectural
    limits = get_active_cortex_serving_limits()
    if limits is None or not limits.qualified:
        return architectural
    return min(architectural, limits.served_context_tokens)


def guard_solver_request(
    prefer_endpoint: str | None,
    *,
    deep_handoff: bool,
) -> dict[str, Any]:
    normalized = normalize_endpoint_name(prefer_endpoint)
    if normalized != DEEP_ENDPOINT or deep_handoff:
        return {
            "endpoint": normalized,
            "redirected": False,
            "reason": "",
        }
    return {
        "endpoint": PRIMARY_ENDPOINT,
        "redirected": True,
        "reason": "solver_redirected_without_explicit_deep_handoff",
    }


def get_endpoint_name_for_model(model_name: str | None) -> str:
    """Map an exact configured model identity to its logical lane.

    Unknown identities stay on the primary lane so a directory name or model
    width cannot confer specialist, brainstem, or fallback authority.
    """
    name = str(model_name or ACTIVE_MODEL)
    lowered = name.lower()

    # Exact identity wins. Size alone is not a role: two unrelated checkpoints
    # can have the same parameter count, and a newer smaller resident can be
    # more useful than an older larger specialist.
    active_lower = ACTIVE_MODEL.lower()
    deep_name = get_deep_model_name()
    deep_lower = deep_name.lower()
    brainstem_lower = BRAINSTEM_MODEL.lower()
    fallback_lower = FALLBACK_MODEL.lower()

    if lowered == active_lower:
        return PRIMARY_ENDPOINT
    if deep_solver_is_distinctly_configured() and lowered == deep_lower:
        return DEEP_ENDPOINT
    if lowered == brainstem_lower:
        return BRAINSTEM_ENDPOINT
    if lowered == fallback_lower:
        return FALLBACK_ENDPOINT

    return PRIMARY_ENDPOINT


def _user_model_path_override(name: str) -> str | None:
    """Honor a user-set explicit model path (model.local_path / model.deep_path).

    Returns the configured path ONLY when it is set and exists on disk, so a
    blank or stale setting safely falls through to normal resolution. Maps the
    primary cortex lane to ``model.local_path`` and the deep solver lane to
    ``model.deep_path`` (docs/SETTINGS_WIRING_AUDIT.md).
    """
    if name == ACTIVE_MODEL:
        key = "model.local_path"
    elif deep_solver_is_distinctly_configured() and name == get_deep_model_name():
        key = "model.deep_path"
    else:
        return None
    value = str(get_runtime_setting(key, "") or "").strip()
    if value.lower().endswith(".gguf"):
        return None
    if value and Path(value).exists():
        return value
    return None


def get_runtime_model_path(model_name: str | None = None) -> str:
    """Resolve the active MLX runtime artifact for a lane."""
    name = model_name or ACTIVE_MODEL
    override = _user_model_path_override(name)
    if override:
        return override
    return get_model_path(name)


def runtime_model_measurement_key(model_name_or_path: str | Path | None = None) -> str:
    """Return the checkpoint identity shared by runtime measurement producers.

    ``ACTIVE_MODEL`` is a stable lane alias. It deliberately does not change
    when the promoted checkpoint changes, which makes it unsuitable as a
    throughput key. Resolve that alias to the exact runtime artifact; preserve
    explicit specialist names and paths so independent lanes do not borrow the
    resident cortex's measurements.
    """

    raw = str(model_name_or_path or ACTIVE_MODEL).strip() or ACTIVE_MODEL
    if raw == ACTIVE_MODEL:
        raw = get_runtime_model_path(ACTIVE_MODEL)
    path = Path(raw).expanduser()
    if path.name and (path.is_absolute() or "/" in raw or "\\" in raw):
        return path.name
    return raw


def get_runtime_download_target(model_name: str | None = None) -> dict[str, str]:
    _ = model_name
    return {}


def get_brainstem_path() -> str:
    """Resolve path for the brainstem (small/fast) model."""
    return get_runtime_model_path(BRAINSTEM_MODEL)


def get_deep_model_path() -> str:
    """Resolve a distinct specialist, or return the resident cortex path."""

    configured_path = _configured_deep_model_path()
    if configured_path:
        path = Path(configured_path).expanduser()
        return str(path.resolve()) if path.exists() else str(path)
    configured_name = _configured_deep_model_name()
    if configured_name:
        return get_runtime_model_path(configured_name)
    return get_runtime_model_path(ACTIVE_MODEL)


def get_fallback_path() -> str:
    """Resolve path for the emergency fallback (1.5B) model."""
    return get_runtime_model_path(FALLBACK_MODEL)


def get_active_model() -> str:
    """Return the name of the currently active cortex model."""
    return ACTIVE_MODEL


_LANE_AUDIT_CACHE_LOCK = threading.Lock()
_LANE_AUDIT_CACHE: dict[str, Any] = {"key": None, "at": 0.0, "result": None}


def reset_model_registry_caches_for_test() -> None:
    global _EXTERNAL_CORTEX_QUERIED, _active_cortex_spec_cache, _cortex_path_cache
    _EXTERNAL_CORTEX_QUERIED = False
    _active_cortex_spec_cache = None
    _cortex_path_cache = None
    get_model_context_window.cache_clear()
    with _LANE_AUDIT_CACHE_LOCK:
        _LANE_AUDIT_CACHE.update(key=None, at=0.0, result=None)


def _lane_audit_cache_ttl_s() -> float:
    try:
        return max(0.0, float(_FLAG_LANE_AUDIT_CACHE_TTL_S.value() or 30))
    except (TypeError, ValueError):
        return 30.0


def _served_cortex_window() -> int | None:
    """What window the promoted cortex was qualified for, or None."""
    try:
        limits = get_active_cortex_serving_limits()
    except Exception as exc:  # noqa: BLE001 - an unknown window is reported as unknown
        record_degradation(
            "model_registry",
            exc,
            severity="info",
            action="reported no served window because the cortex limits could not be read",
        )
        return None
    served = getattr(limits, "served_context_tokens", None)
    return served if isinstance(served, int) and served > 0 else None


def resident_model_label(*, default: str = "Cortex") -> str:
    """A display name for the resident cortex, derived from what is loaded.

    ``size_class`` is a *resource* bucket, not a product name: its token list
    maps 27b onto "32b" on purpose, because the two cost the host the same
    class of memory and the eviction policy keys on that. Reading it as a label
    is how a 27B resident came to announce itself as a 32B.

    The parameter count comes from the last validated artifact descriptor.
    The display can briefly show that observation while a worker validates
    a changed pointer.
    """
    try:
        spec = _last_validated_cortex_for_display()
    except Exception as exc:  # noqa: BLE001 - a name is never worth an exception here
        record_degradation(
            "model_registry",
            exc,
            severity="info",
            action=f"used the default label {default!r} because the cortex spec could not be read",
        )
        return default
    if spec is None:
        return default
    profile = (spec.artifact_descriptor() or {}).get("artifact_profile")
    parameters = (profile or {}).get("total_parameters")
    if isinstance(parameters, (int, float)) and parameters > 0:
        billions = float(parameters) / 1e9
        rendered = f"{billions:.0f}B" if billions >= 1 else f"{billions * 1000:.0f}M"
        return rendered
    tag = str(getattr(spec, "tag", "") or "").strip()
    return tag or default


#: How a lane's declared model name renders when the lane is not the cortex.
#: These names are registry declarations, not guesses -- the registry is what
#: assigns "Qwen2.5-72B-Instruct-4bit" to the Solver lane -- so reading the
#: size out of the declared name states what was configured. The cortex is
#: excluded because it has a signed descriptor, which beats a name.
_LANE_SIZE_PATTERN = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", re.I)


def _declared_lane_size(model_name: str) -> str:
    match = _LANE_SIZE_PATTERN.search(str(model_name or ""))
    return f"{match.group(1).upper()}B" if match else ""


def lane_display_label(endpoint_name: str | None) -> str:
    """What to call one lane, derived rather than matched.

    The chat surface built this by lowercasing every lane field it had and
    looking for the substring "32b". That could not match a 27B at all, and
    the "cortex" token it fell back on was wired to the literal "Cortex (32B)"
    -- so the label named a checkpoint that had been replaced, on a lane whose
    signed descriptor was sitting right there.

    The cortex reads from that descriptor. Every other lane reads the size out
    of the model name the registry assigned it, which is a declaration rather
    than a guess. A lane with neither renders as its own name.
    """
    endpoint = normalize_endpoint_name(endpoint_name) or PRIMARY_ENDPOINT
    assigned = get_lane_model_name(endpoint)
    # A lane pointed at the cortex logical name IS the cortex, whatever it is
    # called here -- the deep lane is served that way when no separate solver
    # is resident -- so it gets the signed label rather than an absent size.
    if endpoint == PRIMARY_ENDPOINT or assigned == CORTEX_LOGICAL_NAME:
        label = resident_model_label(default="")
        return f"{endpoint} ({label})" if label else endpoint
    size = _declared_lane_size(assigned)
    return f"{endpoint} ({size})" if size else endpoint


def resident_model_identity() -> dict[str, Any]:
    """What the runtime should say about the model it is actually serving.

    Every label surface asked its own question and answered from a constant.
    This is the one answer, read from the active pointer and the signed
    descriptor, so health, logs, and the UI cannot disagree with each other or
    with the checkpoint on disk.
    """
    label = resident_model_label()
    try:
        spec = get_active_cortex_spec()
    except Exception as exc:  # noqa: BLE001 - see resident_model_label
        # This report is what health, logs and the UI all read. A spec that
        # could not be loaded leaves them agreeing on nothing.
        logger.warning("No active cortex spec for the runtime report: %s", exc)
        spec = None
    profile = {}
    if spec is not None:
        try:
            profile = (spec.artifact_descriptor() or {}).get("artifact_profile") or {}
        except Exception as exc:  # noqa: BLE001
            logger.debug("No artifact profile for the runtime report: %s", exc)
            profile = {}
    try:
        limits = get_active_cortex_serving_limits()
    except Exception as exc:  # noqa: BLE001
        logger.debug("No serving limits for the runtime report: %s", exc)
        limits = None
    return {
        "label": label,
        "lane": f"{PRIMARY_ENDPOINT} ({label})",
        "tag": str(getattr(spec, "tag", "") or ""),
        "model_type": str(profile.get("model_type") or ""),
        "total_parameters": profile.get("total_parameters"),
        # The coarse memory bucket, kept and named as such so nothing has to
        # reach for it when it wants a name.
        "resource_class": str(getattr(spec, "size_class", "") or ""),
        "native_context_window": profile.get("native_context_window"),
        "served_context_tokens": (
            limits.served_context_tokens if limits is not None else None
        ),
        "descriptor_sha256": str(getattr(spec, "descriptor_sha256", "") or ""),
    }


def _active_cortex_pointer_digest() -> str:
    """The promoted cortex pointer, or empty when there is none.

    Read through the registry's own short-TTL spec cache, so asking costs a
    stat rather than a directory walk.
    """
    try:
        spec = get_active_cortex_spec()
    except (OSError, ValueError, RuntimeError):
        return ""
    return spec.pointer_sha256 if spec is not None else ""


def audit_lane_assignments(*, force_refresh: bool = False) -> dict[str, Any]:
    """Detect role drift so callers can surface it in health before runtime churn begins.

    The audit result is cached for a short TTL keyed by the lane→model
    assignment. Health probes call this on every is_ready()/UI bootstrap,
    and the uncached path does directory globs plus realpath per lane —
    blocking disk work that takes seconds exactly when the host is
    swapping (observed in stall dumps during the 110GB incident).
    """
    # The key must be cheaper than the work it guards. Resolving each lane's
    # runtime PATH here did a realpath per lane on every call, cache hit
    # included -- the same blocking disk work the cache exists to avoid. It
    # went unnoticed because it only costs anything when the model directories
    # are actually present. Lane NAMES are flag lookups, and the active cortex
    # pointer digest already carries any promotion that would move a path.
    cache_key = "|".join(
        [
            *(
                f"{endpoint}={get_lane_model_name(endpoint)}"
                for endpoint in (
                    PRIMARY_ENDPOINT,
                    DEEP_ENDPOINT,
                    BRAINSTEM_ENDPOINT,
                    FALLBACK_ENDPOINT,
                )
            ),
            f"cortex={_active_cortex_pointer_digest()}",
        ]
    )
    ttl = _lane_audit_cache_ttl_s()
    now = time.monotonic()
    if not force_refresh and ttl > 0:
        with _LANE_AUDIT_CACHE_LOCK:
            cached = _LANE_AUDIT_CACHE
            if (
                cached["result"] is not None
                and cached["key"] == cache_key
                and (now - float(cached["at"])) < ttl
            ):
                return copy.deepcopy(cached["result"])

    result = _audit_lane_assignments_uncached()
    with _LANE_AUDIT_CACHE_LOCK:
        _LANE_AUDIT_CACHE.update(key=cache_key, at=now, result=copy.deepcopy(result))
    return result


def _audit_lane_assignments_uncached() -> dict[str, Any]:
    def _artifact_key(value: str) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        return os.path.realpath(text) if text.startswith("/") else text.lower()

    lanes: dict[str, dict[str, Any]] = {}
    for endpoint_name in (
        PRIMARY_ENDPOINT,
        DEEP_ENDPOINT,
        BRAINSTEM_ENDPOINT,
        FALLBACK_ENDPOINT,
    ):
        model_name = get_lane_model_name(endpoint_name)
        runtime_path = get_lane_runtime_model_path(endpoint_name)
        active = endpoint_name != DEEP_ENDPOINT or deep_solver_is_distinctly_configured()
        lanes[endpoint_name] = {
            "model": model_name,
            "runtime_path": runtime_path,
            "size_tag": _extract_size_tag(model_name),
            "active": active,
            "role_mode": (
                "distinct_specialist"
                if endpoint_name == DEEP_ENDPOINT and active
                else "resident_systems"
                if endpoint_name == DEEP_ENDPOINT
                else "model_lane"
            ),
        }

    issues: list[dict[str, Any]] = []
    seen_models: dict[str, str] = {}
    seen_paths: dict[str, str] = {}

    for endpoint_name, payload in lanes.items():
        if not bool(payload.get("active", True)):
            continue
        model_key = str(payload["model"]).strip().lower()
        if model_key:
            other_lane = seen_models.get(model_key)
            if other_lane and other_lane != endpoint_name:
                issues.append(
                    {
                        "kind": "duplicate_model_assignment",
                        "lanes": [other_lane, endpoint_name],
                        "detail": f"{payload['model']} is assigned to multiple lanes.",
                    }
                )
            else:
                seen_models[model_key] = endpoint_name

        path_key = _artifact_key(str(payload["runtime_path"]))
        if path_key:
            other_lane = seen_paths.get(path_key)
            if other_lane and other_lane != endpoint_name:
                issues.append(
                    {
                        "kind": "duplicate_runtime_path",
                        "lanes": [other_lane, endpoint_name],
                        "detail": f"{payload['runtime_path']} is serving multiple lanes.",
                    }
                )
            else:
                seen_paths[path_key] = endpoint_name

    cortex_size = str(lanes[PRIMARY_ENDPOINT].get("size_tag") or "")
    solver_size = str(lanes[DEEP_ENDPOINT].get("size_tag") or "")
    if (
        bool(lanes[DEEP_ENDPOINT].get("active", False))
        and cortex_size
        and solver_size
        and cortex_size == solver_size
    ):
        issues.append(
            {
                "kind": "cortex_solver_size_collision",
                "lanes": [PRIMARY_ENDPOINT, DEEP_ENDPOINT],
                "detail": f"Cortex and Solver are both configured as {cortex_size}.",
            }
        )

    return {
        "ok": not issues,
        "lanes": lanes,
        "issues": issues,
    }


def get_adapter_path() -> Path:
    """Return the LoRA adapter directory."""
    return ADAPTER_PATH
