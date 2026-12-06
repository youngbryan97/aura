"""What a subprocess is allowed to be, checked before it exists.

Lifted whole out of `subprocess_gateway`, which imports them straight back: every
caller and every patch that names them there still finds them. What they
take from that module is imported at CALL time, for the same reason.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence


def _validate_read_only_source(source: str) -> None:
    if not isinstance(source, str) or source.strip() in {"", "unknown"}:
        raise ValueError("read-only subprocess probes require a specific source label")
    if "\n" in source or "\r" in source:
        raise ValueError("subprocess source label must be single-line")


def _truthy_env_value(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _effective_env_value(env: Mapping[str, str] | None, key: str) -> str | None:
    if env is not None:
        value = env.get(key)
        return str(value) if value is not None else None
    return os.getenv(key)


def _desktop_safe_mode_requested(env: Mapping[str, str] | None) -> bool:
    from .subprocess_gateway import (
        _effective_env_value,
        _truthy_env_value,
    )

    return _truthy_env_value(_effective_env_value(env, "AURA_DESKTOP_RESOURCE_GUARD")) or _truthy_env_value(
        _effective_env_value(env, "AURA_SAFE_BOOT_DESKTOP")
    ) or _truthy_env_value(
        _effective_env_value(env, "AURA_LAUNCHED_FROM_APP")
    )


def _desktop_longrun_override(env: Mapping[str, str] | None) -> bool:
    from .subprocess_gateway import (
        _effective_env_value,
        _truthy_env_value,
    )

    return _truthy_env_value(_effective_env_value(env, "AURA_ALLOW_DESKTOP_LONGRUNS")) or _truthy_env_value(
        _effective_env_value(env, "AURA_ALLOW_DESKTOP_NETHACK")
    )


def _validate_delegated_governance_environment(
    env: Mapping[str, str] | None,
    *,
    source: str,
) -> None:
    """Bind delegated child provenance to the active in-process receipt."""
    from .subprocess_gateway import (
        _DELEGATED_GOVERNANCE_ENV_KEYS,
        GovernanceViolation,
        _effective_env_value,
        _governance_context,
    )

    mode = str(_effective_env_value(env, "AURA_GOVERNANCE_MODE") or "").strip()
    values = {
        key: str(_effective_env_value(env, key) or "").strip()
        for key in _DELEGATED_GOVERNANCE_ENV_KEYS
    }
    if mode != "delegated_subprocess" and not any(values.values()):
        return
    if mode != "delegated_subprocess" or not all(values.values()):
        raise GovernanceViolation("incomplete delegated governance environment")
    if values["AURA_DELEGATED_GOVERNANCE_PARENT_PID"] != str(os.getpid()):
        raise GovernanceViolation("delegated governance parent PID mismatch")

    token = _governance_context.get_active_governance()
    constraints = dict(getattr(token, "constraints", ()) or ()) if token else {}
    expected_source = values["AURA_DELEGATED_GOVERNANCE_SOURCE"]
    if (
        token is None
        or token.receipt_id != values["AURA_DELEGATED_GOVERNANCE_RECEIPT_ID"]
        or token.domain != values["AURA_DELEGATED_GOVERNANCE_DOMAIN"]
        or token.source != expected_source
        or constraints.get("executive_intent_id")
        != values["AURA_DELEGATED_AUTHORITY_INTENT_ID"]
        or not (source == expected_source or source.startswith(f"{expected_source}:"))
    ):
        raise GovernanceViolation("delegated governance receipt does not match active scope")


def _validate_desktop_safe_subprocess(
    command: Sequence[str] | str,
    *,
    env: Mapping[str, str] | None,
    source: str,
    operation: str,
) -> None:
    """Prevent desktop boot/chat sessions from launching proof-scale child jobs.

    Long environment batteries are valid proof tooling, but they are not part of
    the live user desktop lane. They can exceed desktop memory budgets when they
    are started by a stale shell, launch agent, or task handoff. An explicit
    operator opt-in keeps proof work possible while making false "normal desktop"
    launches fail closed.
    """
    from .subprocess_gateway import (
        _DESKTOP_LONGRUN_COMMAND_MARKERS,
        GovernanceViolation,
        _desktop_longrun_override,
        _desktop_safe_mode_requested,
    )

    if not _desktop_safe_mode_requested(env) or _desktop_longrun_override(env):
        return
    if isinstance(command, str):
        normalized = command
    else:
        normalized = " ".join(str(part) for part in command)
    lowered = normalized.lower()
    if any(marker in lowered for marker in _DESKTOP_LONGRUN_COMMAND_MARKERS):
        raise GovernanceViolation(
            f"{operation}:{source} denied desktop-safe long-run subprocess; "
            "set AURA_ALLOW_DESKTOP_LONGRUNS=1 for an intentional proof run"
        )


_BASE_CHILD_ENV = frozenset({
    "HOME", "LANG", "LC_ALL", "LC_CTYPE", "PATH", "TMPDIR", "TMP", "TEMP",
    "SYSTEMROOT", "WINDIR", "PATHEXT",
})


def _enforce_process_privilege(
    *,
    env: Mapping[str, str] | None,
    source: str,
    operation: str,
) -> Mapping[str, str] | None:
    """Give identified low-trust children an explicit environment."""
    from core.runtime.process_privilege import Privilege, ProcessRole, check_spawn, role_for_source

    from .subprocess_gateway import GovernanceViolation, logger

    role = role_for_source(source)
    if role is None or role > ProcessRole.UNTRUSTED_CODE:
        return env
    if env is None:
        return {key: os.environ[key] for key in _BASE_CHILD_ENV if key in os.environ}

    try:
        from core.security.structural_redaction import is_sensitive_key
    except Exception as exc:  # noqa: BLE001 — security dependency must fail closed
        logger.error(
            "Refusing low-trust subprocess because secret-key classification failed: %s",
            exc,
        )
        raise GovernanceViolation(
            f"{operation}:{source} denied: secret-key classification unavailable"
        ) from exc

    leaked = sorted(str(key) for key in env if is_sensitive_key(key))
    if leaked:
        decision = check_spawn(source, {Privilege.SECRETS}, role=role)
        if not decision.allowed:
            raise GovernanceViolation(
                f"{operation}:{source} denied: {decision.reason}; environment carries {', '.join(leaked)}"
            )
    return env


def _validate_offline_tooling_bypass(
    *,
    offline_tooling: bool,
    source: str,
    command: Sequence[str],
) -> bool:
    """Allow named repo tooling to launch child processes outside live Aura.

    This is intentionally not a general governance bypass. It exists for CLI
    proof, certification, benchmark, maintenance, and training wrappers that
    orchestrate Aura from outside her live runtime. If live/strict governance is
    active, the bypass fails closed except for proof/certification harnesses
    running under AURA_TEST_MODE.
    """
    from .subprocess_gateway import (
        _OFFLINE_TOOLING_SOURCE_PREFIXES,
        _TEST_MODE_GOVERNANCE_BYPASS_PREFIXES,
        GovernanceViolation,
        governance_runtime_active,
        logger,
    )

    if not offline_tooling:
        return False
    if not any(source.startswith(prefix) for prefix in _OFFLINE_TOOLING_SOURCE_PREFIXES):
        raise ValueError(
            "offline subprocess tooling requires a source prefix of "
            f"{', '.join(_OFFLINE_TOOLING_SOURCE_PREFIXES)}"
        )
    if governance_runtime_active():
        is_certification_harness = any(
            source.startswith(prefix) for prefix in _TEST_MODE_GOVERNANCE_BYPASS_PREFIXES
        )
        process_test_mode = os.getenv("AURA_TEST_MODE", "") == "1"
        if is_certification_harness and process_test_mode:
            logger.info(
                "offline subprocess tooling bypass (test-mode) source=%s argv0=%s argc=%s",
                source,
                command[0] if command else "",
                len(command),
            )
            return True
        raise GovernanceViolation(
            f"offline subprocess tooling bypass denied while live governance is active: {source}"
        )
    logger.info(
        "offline subprocess tooling bypass source=%s argv0=%s argc=%s",
        source,
        command[0] if command else "",
        len(command),
    )
    return True


def _require_effect_governance(operation: str) -> None:
    from .subprocess_gateway import (
        _EFFECT_DOMAINS,
        GovernanceViolation,
        governance_runtime_active,
        require_governance,
    )

    should_fail_closed = governance_runtime_active()
    token = require_governance(
        operation,
        strict=True,
        allowed_domains=_EFFECT_DOMAINS,
    )
    # `token.authorizes` rather than a hand-rolled domain string. This
    # checked only "degraded" and so missed the OTHER non-authority token —
    # domain "ungoverned", receipt "VIOLATION", handed back when a call is
    # made outside a governed context. Both record the ABSENCE of the
    # boundary; only one was being caught here.
    if should_fail_closed and (token is None or not getattr(token, "authorizes", False)):
        raise GovernanceViolation(f"{operation} called outside governed context")


