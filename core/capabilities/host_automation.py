"""core/capabilities/host_automation.py — Generalized OS Automation Provider
=============================================================================
The single abstraction that gives Aura arbitrary OS manipulation through
governed primitives — NO hardcoded app-specific logic.

Routes through the most reliable adapter automatically:
    1. Direct API (file ops, system settings) — safest
    2. AppleScript / System Events — reliable for app control
    3. Accessibility API — for UI element interaction
    4. PyAutoGUI — fallback for generic screen control

Every call produces a ToolExecutionReceipt and goes through
CapabilityEngine + UnifiedWill. No action bypasses governance.

Usage:
    provider = get_host_automation()
    result = await provider.launch_app("Notes")
    result = await provider.get_frontmost_app()
    result = await provider.execute_applescript(script)  # AST-guarded
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.container import ServiceContainer
from core.runtime.action_executor import ActionExecutor  # noqa: F401
from core.runtime.errors import record_degradation
from core.runtime.proof_policy import proof_run_active
from core.runtime.state_ownership import state_root
from core.runtime.subprocess_gateway import get_subprocess_gateway
from core.runtime.wall_clock import monotonic_time, wall_time
from core.security.execution_authority import (
    KIND_SHELL,
    authorize_execution,
    release_execution,
)

from .host_automation_screen import _ReadsTheScreen

logger = logging.getLogger("Aura.HostAutomation")


def _as_applescript_string(value: Any) -> str:
    """Encode an arbitrary value as a safe quoted AppleScript string literal.

    App names and menu-path components are caller-controlled and were
    interpolated raw inside "..." in AppleScript source — a quote/backslash
    could break out of the literal and inject script. This escapes backslashes
    and quotes, strips control characters, and bounds the length so the value
    can only ever be data inside its own string literal.
    """
    text = "".join(ch for ch in str(value or "") if ch == " " or ord(ch) >= 32)[:256]
    text = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _resolve_screenshot_path_policy(save_path: str) -> tuple[Path | None, tuple[Path, ...]]:
    """Resolve a requested capture path and its allowed roots off the event loop."""
    try:
        resolved = Path(save_path).expanduser().resolve()
    # not a failure: a path that will not resolve cannot be authorized, and None
    # refuses rather than acting on an unresolved one.
    except (OSError, RuntimeError, ValueError):
        resolved = None
    roots = (
        (Path(state_root()) / "data").resolve(),
        (Path.home() / "Desktop" / "Aura").resolve(),
        (Path.home() / "Documents" / "Aura").resolve(),
    )
    return resolved, roots


_HOST_AUTOMATION_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    AttributeError,
    TypeError,
    ValueError,
    asyncio.TimeoutError,
)


def _pointer_stops() -> tuple[type[BaseException], ...]:
    """What PyAutoGUI raises when the person throws the pointer into a corner.

    That is its fail-safe, and it means stop. Uncaught, it ended a whole run
    rather than the one scroll it interrupted, so a person parking the pointer
    in a corner took her out of what she was doing mid-move.
    """
    module = sys.modules.get("pyautogui")
    stop = getattr(module, "FailSafeException", None)
    return (stop,) if isinstance(stop, type) and issubclass(stop, BaseException) else ()


def _pointer_faults() -> tuple[type[BaseException], ...]:
    """Everything a pointer move may raise, including the person's stop.

    Built as one tuple rather than unpacked into the except clause. The
    unpacked form is correct and mypy cannot see through it — "Exception type
    must be derived from BaseException" against a `tuple[type[BaseException],
    ...]` that is exactly that.
    """
    return (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        TypeError,
        ValueError,
        *_pointer_stops(),
    )


def _what_stopped_it(error: BaseException) -> str:
    """The receipt's reason, saying so plainly when the person said stop."""
    if _pointer_stops() and isinstance(error, _pointer_stops()):
        return "stopped_by_person: the pointer was put in a corner of the screen"
    return str(error)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AutomationReceipt:
    """Immutable receipt for every host automation action."""
    action: str
    target: str
    adapter: str                    # "applescript", "accessibility", "pyautogui", "direct_api"
    success: bool
    result: Any = None
    error: str = ""
    duration_ms: float = 0.0
    script_hash: str = ""           # SHA256 of any executed script
    timestamp: float = field(default_factory=lambda: time.time())
    receipt_id: str = ""
    #: Where the recognized text actually sat, for perception actions that
    #: read a screen. `result` is the words in reading order; this is the same
    #: reading with its geometry intact, which is the difference between
    #: knowing a screen says "2048" and knowing where on the screen it says it.
    layout: list[dict[str, Any]] = field(default_factory=list)
    #: Machine-readable evidence carried across composed automation actions.
    #: Human error strings are presentation, not a stable control interface.
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.receipt_id:
            payload = f"{self.timestamp}|{self.action}|{self.target}|{self.success}"
            self.receipt_id = hashlib.sha256(payload.encode()).hexdigest()[:16]


#: How long an application asked to quit is given to end. Most end within a second; one that asks about unsaved work
#: is waiting for a person, and is said to be still open.
_AN_APP_TAKES_TO_CLOSE_S = 8.0


# ---------------------------------------------------------------------------
# Script Safety Guard
# ---------------------------------------------------------------------------

class ScriptASTGuard:
    """Validates AppleScript and shell commands before execution.

    Blocks destructive patterns while allowing standard app control.
    This is the safety boundary for dynamic script compilation.
    """

    # Patterns that are ALWAYS blocked in AppleScript
    BLOCKED_APPLESCRIPT_PATTERNS = [
        r'\bdo\s+shell\s+script\s+.*\brm\s+(-[rRf]+\s+)?/',   # rm -rf from AppleScript
        r'\bdo\s+shell\s+script\s+.*\bsudo\b',                  # sudo from AppleScript
        r'\bdo\s+shell\s+script\s+.*\bcurl\s+.*\|\s*sh\b',      # curl | sh
        r'\bdo\s+shell\s+script\s+.*\bwget\s+.*\|\s*sh\b',      # wget | sh
        r'\bdo\s+shell\s+script\s+.*\bmkfs\b',                  # filesystem format
        r'\bdo\s+shell\s+script\s+.*\bdd\s+if=',                # disk duplicate
        r'\bdo\s+shell\s+script\s+.*\bformat\b',                # disk format
        r'\bdo\s+shell\s+script\s+.*\bshutdown\b',              # system shutdown
        r'\bdo\s+shell\s+script\s+.*\breboot\b',                # system reboot
        r'\bdo\s+shell\s+script\s+.*\blaunchctl\s+unload\b',    # service unload
        r'\bdo\s+shell\s+script\s+.*\bkillall\b',               # mass kill
        r'\bdelete\s+every\s+',                                  # mass delete in apps
        r'\bdo\s+shell\s+script\s+.*\bsecurity\s+delete\b',     # keychain delete
    ]

    # Patterns that are ALWAYS allowed
    ALLOWED_APPLESCRIPT_COMMANDS = {
        "tell application", "activate", "set", "get", "click",
        "keystroke", "key code", "delay", "return", "end tell",
        "name of", "title of", "window", "menu item", "menu bar",
        "open location", "make new", "set value", "frontmost",
        "bounds of", "size of", "position of", "count",
        "properties of", "exists", "close", "save",
    }

    @classmethod
    def validate_applescript(cls, script: str) -> tuple[bool, str]:
        """Validate an AppleScript for safety.

        Returns (is_safe, reason).
        """
        if not script or not script.strip():
            return False, "Empty script"

        script_lower = script.lower()

        # Check blocked patterns
        for pattern in cls.BLOCKED_APPLESCRIPT_PATTERNS:
            if re.search(pattern, script_lower, re.IGNORECASE):
                return False, f"Blocked pattern detected: {pattern[:60]}"

        # Check for `do shell script` — allowed only with safe commands
        if "do shell script" in script_lower:
            # Extract the shell command
            shell_match = re.findall(
                r'do\s+shell\s+script\s+["\'](.+?)["\']',
                script, re.IGNORECASE | re.DOTALL,
            )
            for cmd in shell_match:
                if not cls._is_safe_shell_command(cmd):
                    return False, f"Unsafe shell command: {cmd[:100]}"

        # Length limit
        if len(script) > 10000:
            return False, f"Script too long ({len(script)} chars, max 10000)"

        return True, "safe"

    @classmethod
    def _is_safe_shell_command(cls, cmd: str) -> bool:
        """Check if a shell command embedded in AppleScript is safe."""
        cmd_lower = cmd.strip().lower()
        # Whitelist of safe shell commands
        safe_prefixes = [
            "open ", "pbcopy", "pbpaste", "screencapture",
            "osascript", "defaults read", "echo ", "cat ",
            "ls ", "pwd", "whoami", "date", "sw_vers",
            "system_profiler", "pmset -g", "ioreg",
            "desktoppr",  # wallpaper tool
        ]
        return any(cmd_lower.startswith(prefix) for prefix in safe_prefixes)

    @classmethod
    def validate_shell_command(cls, command: str) -> tuple[bool, str]:
        """Validate a direct shell command for safety."""
        if not command or not command.strip():
            return False, "Empty command"

        cmd_lower = command.strip().lower()

        # Block destructive commands
        blocked = [
            "rm -rf /", "rm -rf ~", "rm -rf /*", "sudo rm",
            "mkfs", "dd if=", "format", "shutdown", "reboot",
            "killall", "launchctl unload", "> /dev/sd",
            "chmod -R 777 /", "chown -R",
        ]
        for pattern in blocked:
            if pattern in cmd_lower:
                return False, f"Blocked: {pattern}"

        return True, "safe"


# ---------------------------------------------------------------------------
# AppleScript Runner
# ---------------------------------------------------------------------------

class AppleScriptRunner:
    """Runs validated AppleScript with proper error handling and receipts."""

    @staticmethod
    async def run(  # noqa: ASYNC109 - public API accepts an explicit bounded timeout.
        script: str,
        timeout: float = 10.0,  # noqa: ASYNC109
        *,
        read_only: bool = False,
        arguments: tuple[str, ...] = (),
        source: str = "host_automation.applescript",
    ) -> AutomationReceipt:
        """Execute an AppleScript after AST validation."""
        start = time.time()

        # Validate
        is_safe, reason = ScriptASTGuard.validate_applescript(script)
        if not is_safe:
            return AutomationReceipt(
                action="execute_applescript",
                target=script[:200],
                adapter="applescript",
                success=False,
                error=f"Script blocked by ASTGuard: {reason}",
                duration_ms=(time.time() - start) * 1000,
                script_hash=hashlib.sha256(script.encode()).hexdigest()[:16],
                evidence={"input_dispatched": False, "retryable": False},
            )

        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        refusal = await asyncio.to_thread(_refuse_if_untrusted_context, "run_applescript", source)
        if refusal is not None:
            return AutomationReceipt(
                action="execute_applescript", target=source, adapter="applescript", success=False,
                error=refusal["stderr"], duration_ms=(time.time() - start) * 1000,
                script_hash=hashlib.sha256(script.encode()).hexdigest()[:16],
                evidence={"refused": refusal["refused"], "input_dispatched": False, "retryable": False},
            )

        # Values sent to the script are data in its run handler.
        command = ["osascript", "-e", script]
        if arguments:
            command.extend(("--", *arguments))
        try:
            from core.governance_context import local_internal_governed_scope
            with local_internal_governed_scope(source, domain="tool_execution"):
                completed = await get_subprocess_gateway().run_async(
                    command,
                    timeout=timeout,
                    read_only=read_only,
                    capture_output=True,
                    source=source,
                    accelerator_capability="none",
                )
            success = completed.returncode == 0
            result = str(completed.stdout or "").strip()
            error = str(completed.stderr or "").strip() if not success else ""

            return AutomationReceipt(
                action="execute_applescript",
                target=script[:200],
                adapter="applescript",
                success=success,
                result=result,
                error=error,
                duration_ms=(time.time() - start) * 1000,
                script_hash=hashlib.sha256(script.encode()).hexdigest()[:16],
                evidence={"input_dispatched": True},
            )
        except (TimeoutError, subprocess.TimeoutExpired):
            return AutomationReceipt(
                action="execute_applescript",
                target=script[:200],
                adapter="applescript",
                success=False,
                error=f"AppleScript timed out after {timeout}s",
                duration_ms=(time.time() - start) * 1000,
                script_hash=hashlib.sha256(script.encode()).hexdigest()[:16],
            )
        except (OSError, RuntimeError, ValueError) as e:
            return AutomationReceipt(
                action="execute_applescript",
                target=script[:200],
                adapter="applescript",
                success=False,
                error=str(e),
                duration_ms=(time.time() - start) * 1000,
                script_hash=hashlib.sha256(script.encode()).hexdigest()[:16],
            )


# ---------------------------------------------------------------------------
# The Provider
# ---------------------------------------------------------------------------

#: Where macOS keeps applications. Bounded and explicit rather than a
#: filesystem walk: an app that is not in one of these is not something a
#: person means when they say "open X".
_APPLICATION_DIRECTORIES: tuple[str, ...] = (
    "/Applications",
    "/Applications/Utilities",
    "/System/Applications",
    "/System/Applications/Utilities",
    str(Path.home() / "Applications"),
)

_INSTALLED_APPS_CACHE: tuple[float, tuple[str, ...]] | None = None
_INSTALLED_APPS_TTL_S = 60.0

#: What each application calls itself, mapped to a name that can start it.
#:
#: An application has more than one name and they are not interchangeable. The
#: bundle on disk is 2048.app; the process it runs as calls itself "2048
#: Game"; the window server reports the second. So she watches a game, learns
#: it is called "2048 Game", writes that down, and can never start it again —
#: the resolver only ever knew the names of directories.
#:
#: LIVE 2026-09-05, asked to open the game and play it: she found the app,
#: recalled everything she had learned about it, and got "'2048 Game' would
#: not come to the front and would not start", after nought moves. The
#: operating system's own answer was "Unable to find application named '2048
#: Game'" — for an application sitting in /Applications.
_APP_ALIASES_CACHE: tuple[float, dict[str, str]] | None = None

#: The keys in a bundle's own description that name it.
_WHAT_A_BUNDLE_CALLS_ITSELF = ("CFBundleName", "CFBundleDisplayName")


def _normalize_app_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").lower())


def installed_application_names(*, refresh: bool = False) -> tuple[str, ...]:
    """Applications actually present on this machine.

    Cached briefly — an app list does not change between two steps of one
    task, and stat-ing five directories per launch attempt is waste.
    """
    global _INSTALLED_APPS_CACHE
    now = time.monotonic()
    if (
        not refresh
        and _INSTALLED_APPS_CACHE is not None
        and now - _INSTALLED_APPS_CACHE[0] < _INSTALLED_APPS_TTL_S
    ):
        return _INSTALLED_APPS_CACHE[1]

    found: list[str] = []
    aliases: dict[str, str] = {}
    for directory in _APPLICATION_DIRECTORIES:
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        for entry in entries:
            if not entry.endswith(".app"):
                continue
            bundle = entry[: -len(".app")]
            found.append(bundle)
            aliases[_normalize_app_name(bundle)] = bundle
            for said in _what_this_bundle_calls_itself(Path(directory) / entry):
                # The directory name wins where they collide: it is the one
                # that can always be opened.
                aliases.setdefault(_normalize_app_name(said), bundle)
    names = tuple(sorted(set(found)))
    _INSTALLED_APPS_CACHE = (now, names)
    global _APP_ALIASES_CACHE
    _APP_ALIASES_CACHE = (now, aliases)
    return names


def _what_this_bundle_calls_itself(bundle: Path) -> tuple[str, ...]:
    """The names inside an application, besides the one on its folder."""
    try:
        import plistlib  # noqa: PLC0415

        with open(bundle / "Contents" / "Info.plist", "rb") as described_in:
            described = plistlib.load(described_in)
    except (OSError, ValueError, TypeError, ImportError):
        return ()
    said = []
    for key in _WHAT_A_BUNDLE_CALLS_ITSELF:
        value = str(described.get(key) or "").strip()
        if value:
            said.append(value)
    return tuple(said)


def what_can_start(app_name: str, *, refresh: bool = False) -> str:
    """The name that starts the application somebody named, or empty.

    Every name an application answers to, resolved to the one the machine can
    act on. Asked for a name nothing on this machine uses, it says so rather
    than guessing.
    """
    installed_application_names(refresh=refresh)
    held = _APP_ALIASES_CACHE[1] if _APP_ALIASES_CACHE else {}
    return held.get(_normalize_app_name(app_name), "")


@dataclass(frozen=True)
class AppNameResolution:
    """What the requested app name actually refers to, if anything."""

    requested: str
    resolved: str | None
    basis: str
    candidates: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return bool(self.resolved)

    def failure_detail(self) -> str:
        """A refusal a person can act on.

        The live 2026-07-30 demo failed with "Unable to find application named
        'Note'" while Notes.app sat in /System/Applications. A name that does
        not resolve should say what IS there, not just that this is not.
        """
        if self.candidates:
            return (
                f"no application named {self.requested!r}; "
                f"closest installed: {', '.join(self.candidates[:5])}"
            )
        return f"no application named {self.requested!r} is installed"


def resolve_application_name(app_name: str) -> AppNameResolution:
    """Map what a person said onto an app that exists.

    "Note app" means Notes. "chrome" means Google Chrome. Passing the raw
    string to AppleScript makes the difference between doing the task and
    refusing it a matter of whether the person typed the exact bundle name,
    which is not a thing anyone knows.

    Resolution is tiered and only auto-selects when the tier yields exactly
    ONE candidate. Two plausible matches is an ambiguity to report, not a
    coin to flip — opening the wrong application is worse than asking.
    """
    requested = str(app_name or "").strip()
    if not requested:
        return AppNameResolution(requested, None, "empty")

    installed = installed_application_names()
    if not installed:
        # Cannot enumerate: let AppleScript try the literal name rather than
        # refusing on the strength of a directory listing that did not work.
        return AppNameResolution(requested, requested, "unverified_passthrough")

    # "the Notes app" is how people say it. Strip a TRAILING app/application
    # only, so "App Store" is untouched.
    spoken = re.sub(r"^\s*the\s+", "", requested, flags=re.IGNORECASE).strip()
    spoken = (
        re.sub(
            r"^(.*?)\s*(?:app|application)\s*$", r"\1", spoken, flags=re.IGNORECASE
        ).strip()
        or spoken
        or requested
    )

    wanted = _normalize_app_name(spoken)
    by_normal: dict[str, list[str]] = {}
    for name in installed:
        by_normal.setdefault(_normalize_app_name(name), []).append(name)

    if wanted in by_normal and len(by_normal[wanted]) == 1:
        return AppNameResolution(requested, by_normal[wanted][0], "exact")

    # What it calls itself, before anything is matched loosely.
    #
    # An application has more than one name. The bundle on disk is 2048.app;
    # the process it runs as calls itself "2048 Game"; the window server
    # reports the second, so that is the name she watches it under and writes
    # down. Only the folder names were ever known here, so she could see the
    # application and never start it — the machine's own answer being "unable
    # to find application named '2048 Game'" for one sitting in /Applications.
    #
    # After the exact tier so a folder name still resolves as exactly that,
    # and before the loose ones because this is not a guess.
    starts_it = what_can_start(spoken) or what_can_start(requested)
    if starts_it:
        return AppNameResolution(requested, starts_it, "named_in_its_own_bundle")

    # "note" -> "notes", "notes" -> "note"
    for variant in (wanted + "s", wanted.rstrip("s")):
        if variant and variant != wanted and len(by_normal.get(variant, ())) == 1:
            return AppNameResolution(requested, by_normal[variant][0], "plural_form")

    # "chrome" -> "Google Chrome"; unique substring only.
    contains = [name for name in installed if wanted and wanted in _normalize_app_name(name)]
    if len(contains) == 1:
        return AppNameResolution(requested, contains[0], "substring")

    prefixed = [
        name for name in installed if wanted and _normalize_app_name(name).startswith(wanted)
    ]
    if len(prefixed) == 1:
        return AppNameResolution(requested, prefixed[0], "prefix")

    candidates = tuple(sorted(set(contains + prefixed)))
    return AppNameResolution(requested, None, "ambiguous" if candidates else "absent", candidates)



# The screen half uses it, and tests patch ActionExecutor.execute through
# this module's name for it. A class patch reaches every reference, but
# only if there is a name here to reach.


# The base is Any to mypy because the ratchet runs --follow-imports=skip,
# so host_automation_screen is never read. The base is a real class there.
#: The actions of hers that the launcher shows as hers on the desktop, and what each is called there
#: (core/capabilities/her_hand_on_the_desktop.py).
_HER_HAND = {"click": "click", "click_element": "click", "scroll": "scroll", "hotkey": "keys", "hotkeys": "keys",
             "type_text": "type", "menu_select": "choose", "drag": "drag"}


class HostAutomationProvider(_ReadsTheScreen):  # type: ignore[misc]
    """Generalized OS automation through governed primitives.

    Every method:
    1. Validates input through ScriptASTGuard
    2. Executes through the most reliable adapter
    3. Produces an AutomationReceipt
    4. Logs to LifeTrace

    This is how Aura manipulates the OS without hardcoded app-specific code.
    The LLM + TaskDecomposer decides WHAT to do; this layer executes HOW.
    """

    def __init__(self) -> None:
        self._receipts: list[AutomationReceipt] = []
        self._max_receipts = 500
        self._started = False
        #: The application her last action was for, where it was named: what her mark on the desktop says she is using.
        self._acting_in = ""

    def _mark_her_hand(self, receipt: AutomationReceipt) -> None:
        """An action of hers on the desktop, done: the launcher is told, so it shows her neuron where her pointer is,
        her hue at the screen's edges and her name with what she is using, as her browser does on its pages. Bryan,
        22 November 2026: "helps denote what she is doing vs what im doing", for all of her computer use. Told in
        the background, so her clock pays nothing for it; an action the launcher made itself it already shows."""
        if not receipt.success or receipt.action not in _HER_HAND:
            return
        # The hardware counts what she posts as someone using the machine: noted as hers, so the time since a person
        # touched it is not reset by her own hands (window_server.seconds_since_someone_touched_it).
        from core.capabilities import window_server

        window_server.her_hands_posted()
        if receipt.adapter == "resident_native_bridge":
            return
        from core.capabilities.her_hand_on_the_desktop import shown

        shown(_HER_HAND[receipt.action], "completed", using=self._acting_in)

    async def start(self) -> None:
        if self._started:
            return
        ServiceContainer.register_instance("host_automation", self, required=False)
        self._started = True
        logger.info("HostAutomationProvider ONLINE — generalized OS automation ready")

    def _log_receipt(self, receipt: AutomationReceipt) -> None:
        """Log receipt to internal buffer and LifeTrace."""
        self._mark_her_hand(receipt)
        self._receipts.append(receipt)
        if len(self._receipts) > self._max_receipts:
            self._receipts = self._receipts[-self._max_receipts:]

        # Log to LifeTrace
        try:
            from core.runtime.life_trace import get_life_trace
            get_life_trace().record(
                event_type="action_executed",
                origin="host_automation",
                action_taken={
                    "action": receipt.action,
                    "target": str(receipt.target)[:200],
                    "adapter": receipt.adapter,
                    "success": receipt.success,
                },
                result={
                    "result": str(receipt.result)[:500] if receipt.result else "",
                    "error": receipt.error[:200] if receipt.error else "",
                    "duration_ms": receipt.duration_ms,
                    "receipt_id": receipt.receipt_id,
                },
            )
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation("host_automation.life_trace", e)

    @staticmethod
    def _action_completed(result: dict[str, Any]) -> bool:
        return bool(
            result.get("ok")
            and result.get("effect_verified")
            and result.get("receipt_persisted")
            and result.get("post_action_receipt_id")
        )

    # ------------------------------------------------------------------
    # App control primitives
    # ------------------------------------------------------------------

    async def launch_app(self, app_name: str) -> AutomationReceipt:
        """Launch an application by name. Uses AppleScript 'activate'.

        The name is resolved against what is installed first (CP: the
        2026-07-30 demo refused "Note" while Notes.app was present), so a
        person can say what they mean instead of the exact bundle name.
        """
        resolution = await asyncio.to_thread(resolve_application_name, app_name)
        resolved_name = str(resolution.resolved or "").strip()
        if not resolution.ok or not resolved_name:
            receipt = AutomationReceipt(
                action="launch_app",
                target=app_name,
                adapter="applescript",
                success=False,
                error=resolution.failure_detail(),
            )
            self._log_receipt(receipt)
            return receipt
        if resolved_name != app_name:
            logger.info(
                "Resolved requested app %r to %r (%s).",
                app_name,
                resolved_name,
                resolution.basis,
            )
        app_name = resolved_name
        script = f'tell application {_as_applescript_string(app_name)} to activate'
        receipt = await AppleScriptRunner.run(script, timeout=10.0)
        receipt.action = "launch_app"
        receipt.target = app_name

        # Verify it actually launched
        if receipt.success:
            await asyncio.sleep(0.5)
            frontmost = await self.get_frontmost_app()
            if frontmost.result and app_name.lower() in str(frontmost.result).lower():
                receipt.result = f"{app_name} is now frontmost"
            else:
                receipt.result = f"{app_name} launched (may not be frontmost yet)"

        self._log_receipt(receipt)
        return receipt

    async def focus_app(self, app_name: str) -> AutomationReceipt:
        """Bring an already-running application to front."""
        script = f'''
            tell application "System Events"
                set frontProcess to first process whose name is {_as_applescript_string(app_name)}
                set frontmost of frontProcess to true
            end tell
        '''
        receipt = await AppleScriptRunner.run(script, timeout=5.0)
        receipt.action = "focus_app"
        receipt.target = app_name
        self._log_receipt(receipt)
        return receipt

    async def hide_app(self, app_name: str) -> AutomationReceipt:
        """Put an application's windows out of the way without stopping it.

        Hers is the one this is for. Asked to act on something else, her own
        window is in front of it — drawn above everything by design — and the
        screen she reads is therefore her own interface rather than the thing.
        Hiding is what a person does with their own window when it is over
        their work: nothing closes, nothing stops, and the window comes back
        the moment it is wanted.
        """
        script = f'''
            tell application "System Events"
                set visible of (first process whose name is {_as_applescript_string(app_name)}) to false
            end tell
        '''
        receipt = await AppleScriptRunner.run(script, timeout=5.0)
        receipt.action = "hide_app"
        receipt.target = app_name
        self._log_receipt(receipt)
        return receipt

    async def get_frontmost_app(self) -> AutomationReceipt:
        """Get the name of the currently frontmost application."""
        script = 'tell application "System Events" to get name of first application process whose frontmost is true'
        receipt = await AppleScriptRunner.run(
            script,
            timeout=3.0,
            read_only=True,
            source="host_automation.frontmost_app",
        )
        receipt.action = "get_frontmost_app"
        receipt.target = ""
        # Don't log this one to LifeTrace (it's a read, not an action)
        return receipt

    async def get_window_title(self, app_name: str = "") -> AutomationReceipt:
        """Get the title of the frontmost window of an app (or the frontmost app)."""
        if app_name:
            script = f'tell application "System Events" to get name of front window of process {_as_applescript_string(app_name)}'
        else:
            script = '''
                tell application "System Events"
                    set frontApp to name of first application process whose frontmost is true
                    set winTitle to name of front window of process frontApp
                end tell
                return winTitle
            '''
        receipt = await AppleScriptRunner.run(
            script,
            timeout=3.0,
            read_only=True,
            source="host_automation.window_title",
        )
        receipt.action = "get_window_title"
        receipt.target = app_name
        return receipt

    async def get_frontmost_window_context(self) -> AutomationReceipt:
        """Read frontmost app and window title in one atomic OS observation.

        Reading them in separate AppleScript calls allows focus to change
        between the two results. That is particularly unsafe for privacy
        admission: a public app name paired with a newly private title can make
        the capture decision describe no window that ever existed.
        """
        # The process that owns the window comes back after a unit separator, which no title carries, and goes in
        # the receipt's evidence: whose window is in front is a fact about processes, not about names.
        script = '''
            tell application "System Events"
                set frontProc to first application process whose frontmost is true
                set frontApp to name of frontProc
                set frontPid to unix id of frontProc
                set winTitle to ""
                try
                    set winTitle to name of front window of frontProc
                end try
            end tell
            return frontApp & "|" & winTitle & (character id 31) & (frontPid as text)
        '''
        from core.runtime.desktop_action_gateway import refused_in_this_context

        if await asyncio.to_thread(refused_in_this_context):
            # This context read untrusted content, and the provenance policy refuses AppleScript from it. The resident
            # bridge's read below is asked straight away. LIVE 8 December 2026 her ambient loop asked AppleScript first
            # on every tick: 3,228 refusals in one day's log, each followed by the bridge, which answered.
            receipt = AutomationReceipt(
                action="get_frontmost_window_context", target="frontmost_window", adapter="applescript",
                success=False, error="the provenance policy refuses AppleScript in this context",
                evidence={"refused": "untrusted_context", "input_dispatched": False, "retryable": False},
            )
        else:
            receipt = await AppleScriptRunner.run(
                script,
                timeout=3.0,
                read_only=True,
                source="host_automation.frontmost_window_context",
            )
        receipt.action = "get_frontmost_window_context"
        receipt.target = "frontmost_window"
        said, separated, owner = str(receipt.result or "").rpartition("\x1f")
        if separated:
            receipt.result = said
            if owner.strip().isdigit():
                receipt.evidence = {**dict(receipt.evidence or {}), "owner_pid": int(owner.strip())}
        if receipt.success and str(receipt.result or "").strip("|").strip():
            return receipt

        # System Events can be unavailable to the Python child even while the
        # signed resident Aura.app has the correct desktop identity. Use the
        # resident bridge's NSWorkspace + CoreGraphics observation before
        # declaring the foreground unknowable. This is metadata only; pixels
        # remain behind the independent capture-admission gate.
        try:
            from core.security.native_desktop_bridge import (
                invoke_native_desktop_bridge,
            )

            native = await asyncio.to_thread(
                invoke_native_desktop_bridge,
                "frontmost_window_context",
                read_only=True,
                timeout=1.0,
                allow_one_shot=False,
            )
        except (ImportError, OSError, RuntimeError, TimeoutError, TypeError, ValueError):
            native = {}
        if native.get("ok") and native.get("bridge_transport") == "resident_ipc":
            app = str(native.get("app") or "").strip()
            title = str(native.get("title") or "").strip()
            owner_pid = native.get("owner_pid")
            if app or title:
                return AutomationReceipt(
                    action="get_frontmost_window_context",
                    target="frontmost_window",
                    adapter="resident_native_bridge",
                    success=True,
                    result=f"{app}|{title}",
                    duration_ms=receipt.duration_ms,
                    evidence={"owner_pid": owner_pid} if type(owner_pid) is int and owner_pid > 0 else {},
                )
        admission = native.get("capture_admission")
        if (
            native.get("error") == "screen_capture_refused"
            and isinstance(admission, dict)
            and not bool(admission.get("allowed", True))
        ):
            # A private foreground is a successful privacy decision. Return no
            # metadata and let ambient perception treat the surface as absent.
            return AutomationReceipt(
                action="get_frontmost_window_context",
                target="frontmost_window",
                adapter="resident_native_bridge",
                success=True,
                result="",
                duration_ms=receipt.duration_ms,
            )
        return receipt

    @staticmethod
    def _main_screen_visible_frame() -> tuple[int, int, int, int]:
        """Return the primary usable display in System Events coordinates."""
        from AppKit import NSScreen

        screen = NSScreen.mainScreen()
        if screen is None:
            raise RuntimeError("macOS did not report a primary screen")
        full = screen.frame()
        visible = screen.visibleFrame()
        x = int(round(float(visible.origin.x)))
        y = int(
            round(
                float(full.origin.y + full.size.height)
                - float(visible.origin.y + visible.size.height)
            )
        )
        width = int(round(float(visible.size.width)))
        height = int(round(float(visible.size.height)))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"invalid primary screen frame: {x},{y},{width},{height}")
        return x, y, width, height

    async def get_desktop_frame(self) -> AutomationReceipt:
        """Read the primary usable desktop frame without launching Finder."""
        start = time.time()
        try:
            frame = await asyncio.to_thread(self._main_screen_visible_frame)
            return AutomationReceipt(
                action="get_desktop_frame",
                target="primary_screen",
                adapter="appkit",
                success=True,
                result=frame,
                duration_ms=(time.time() - start) * 1000,
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return AutomationReceipt(
                action="get_desktop_frame",
                target="primary_screen",
                adapter="appkit",
                success=False,
                error=str(exc),
                duration_ms=(time.time() - start) * 1000,
            )

    async def close_app(self, app_name: str) -> AutomationReceipt:
        """Ask an application to quit, and see that it has: it is closed when its process has ended.

        The request came back as done whether or not the application went. One with unsaved work asks what to do with
        it and stays, and one that was not running was started by being told to quit."""
        from core.runtime.app_target_resolution import (
            exact_installed_app,
            processes_of_installed_app,
        )

        app = await asyncio.to_thread(exact_installed_app, app_name)
        running = await asyncio.to_thread(processes_of_installed_app, app) if app is not None else None
        if running is not None and not running:
            receipt = AutomationReceipt(action="close_app", target=app_name, adapter="process_table", success=False,
                                        error=f"{app_name} was not open.", evidence={"running_before": False})
            self._log_receipt(receipt)
            return receipt
        script = f'tell application {_as_applescript_string(app.name if app is not None else app_name)} to quit'
        receipt = await AppleScriptRunner.run(script, timeout=5.0)
        receipt.action = "close_app"
        receipt.target = app_name
        if running:
            until = monotonic_time() + _AN_APP_TAKES_TO_CLOSE_S
            left = running
            while left and monotonic_time() < until:
                await asyncio.sleep(0.1)
                now = await asyncio.to_thread(processes_of_installed_app, app)
                left = tuple(pid for pid in running if now is None or pid in now)
            receipt.success = not left
            receipt.error = "" if receipt.success else (
                f"{app_name} was asked to close and is still open" + (f": {receipt.error}" if receipt.error else "."))
            receipt.evidence = {**receipt.evidence, "running_before": True, "ended": receipt.success}
        self._log_receipt(receipt)
        return receipt

    async def get_running_apps(self) -> AutomationReceipt:
        """List all running GUI applications."""
        script = 'tell application "System Events" to get name of every application process whose background only is false'
        receipt = await AppleScriptRunner.run(
            script,
            timeout=5.0,
            read_only=True,
            source="host_automation.running_apps",
        )
        receipt.action = "get_running_apps"
        if receipt.success and receipt.result:
            # Parse comma-separated list
            apps = [a.strip() for a in str(receipt.result).split(",") if a.strip()]
            receipt.result = apps
        return receipt

    # ------------------------------------------------------------------
    # UI interaction primitives
    # ------------------------------------------------------------------

    async def menu_select(self, app_name: str, menu_path: list[str]) -> AutomationReceipt:
        """Click a menu item by path. E.g., menu_path=["File", "Export as PDF..."]."""
        if not menu_path:
            return AutomationReceipt(
                action="menu_select", target=app_name,
                adapter="applescript", success=False, error="Empty menu path",
            )

        # Actually need to navigate the menu hierarchy
        if len(menu_path) == 1:
            script = f'''
                tell application "System Events"
                    tell process {_as_applescript_string(app_name)}
                        click menu item {_as_applescript_string(menu_path[0])} of menu bar 1
                    end tell
                end tell
            '''
        elif len(menu_path) == 2:
            script = f'''
                tell application "System Events"
                    tell process {_as_applescript_string(app_name)}
                        click menu item {_as_applescript_string(menu_path[1])} of menu 1 of menu bar item {_as_applescript_string(menu_path[0])} of menu bar 1
                    end tell
                end tell
            '''
        elif len(menu_path) == 3:
            script = f'''
                tell application "System Events"
                    tell process {_as_applescript_string(app_name)}
                        click menu item {_as_applescript_string(menu_path[2])} of menu 1 of menu item {_as_applescript_string(menu_path[1])} of menu 1 of menu bar item {_as_applescript_string(menu_path[0])} of menu bar 1
                    end tell
                end tell
            '''
        else:
            return AutomationReceipt(
                action="menu_select", target=f"{app_name}: {' > '.join(menu_path)}",
                adapter="applescript", success=False, error="Menu path too deep (max 3 levels)",
            )

        receipt = await AppleScriptRunner.run(script, timeout=5.0)
        receipt.action = "menu_select"
        receipt.target = f"{app_name}: {' > '.join(menu_path)}"
        self._log_receipt(receipt)
        return receipt

    async def menu_items(self, app_name: str) -> AutomationReceipt:
        """The items of an application's menu bar menus, as (menu, item) pairs in the order shown; separators left
        out. A read: nothing is pressed."""
        script = f'''
            tell application "System Events"
                tell process {_as_applescript_string(app_name)}
                    set out to ""
                    repeat with m in menu bar items of menu bar 1
                        set menuName to name of m
                        try
                            repeat with i in menu items of menu 1 of m
                                set itemName to name of i
                                if itemName is not missing value then set out to out & menuName & tab & itemName & linefeed
                            end repeat
                        end try
                    end repeat
                    return out
                end tell
            end tell
        '''
        receipt = await AppleScriptRunner.run(script, timeout=5.0, read_only=True, source="host_automation.menu_items")
        receipt.action = "menu_items"
        receipt.target = app_name
        if receipt.success:
            pairs = [line.split("\t", 1) for line in str(receipt.result or "").splitlines() if "\t" in line]
            receipt.result = [(menu.strip(), item.strip()) for menu, item in pairs if menu.strip() and item.strip()]
        return receipt

    async def type_text(
        self, text: str, use_clipboard: bool = True, *, expect_app: str = ""
    ) -> AutomationReceipt:
        """Type text into the currently focused application.

        For text longer than 50 chars, uses clipboard paste (faster, more reliable).
        For short text, uses keystroke (more natural).

        `expect_app` names the application the text is FOR, and the same focus
        guard applies as for hotkey. It matters more here: an arrow key sent to
        the wrong window is noise, while a sentence typed into the wrong window
        is content in someone's document, chat or terminal. "Currently focused"
        is a description of where it will land, never a check that it is the
        right place.
        """
        refusal = await self._ensure_input_target(expect_app, "type_text")
        if refusal is not None:
            self._log_receipt(refusal)
            return refusal
        start = time.time()
        if use_clipboard and len(text) > 50:
            # Clipboard paste method — faster and more reliable
            try:
                # Save current clipboard
                save_proc = await get_subprocess_gateway().spawn_async(
                    ["pbpaste"],
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    read_only=True,
                    source="host_automation.clipboard_read",
                    accelerator_capability="none",
                )
                old_clipboard, _ = await asyncio.wait_for(save_proc.communicate(), timeout=2.0)

                # Set new clipboard content
                set_proc = await get_subprocess_gateway().spawn_async(
                    ["pbcopy"],
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    source="host_automation.clipboard_write",
                    accelerator_capability="none",
                )
                await asyncio.wait_for(
                    set_proc.communicate(input=text.encode("utf-8")),
                    timeout=2.0,
                )
                # From here the outbound text is on the clipboard and MUST be
                # cleared/restored on every exit path — including paste failure.
                clipboard_dirtied = True

                try:
                    # Paste
                    paste_script = '''
                        tell application "System Events"
                            keystroke "v" using command down
                        end tell
                    '''
                    receipt = await AppleScriptRunner.run(paste_script, timeout=3.0)
                    receipt.action = "type_text"
                    receipt.target = f"[clipboard paste, {len(text)} chars]"
                    receipt.adapter = "clipboard+applescript"
                    await asyncio.sleep(0.3)
                    self._log_receipt(receipt)
                    return receipt
                finally:
                    if clipboard_dirtied:
                        # Restore the prior clipboard — or CLEAR it when the
                        # user's clipboard was empty, so the outbound text never
                        # lingers for other apps / clipboard history.
                        try:
                            restore_proc = await get_subprocess_gateway().spawn_async(
                                ["pbcopy"],
                                stdin=asyncio.subprocess.PIPE,
                                source="host_automation.clipboard_restore",
                                accelerator_capability="none",
                            )
                            await asyncio.wait_for(
                                restore_proc.communicate(input=old_clipboard or b""),
                                timeout=2.0,
                            )
                        except (TimeoutError, OSError) as restore_exc:
                            record_degradation("host_automation", restore_exc)
                            logger.warning("Clipboard restore failed; outbound text may remain: %s", restore_exc)

            except (TimeoutError, OSError) as e:
                logger.debug("Clipboard paste failed, falling back to keystroke: %s", e)
                # Fall through to keystroke method

        # Keystroke method — for short text or when clipboard fails. Typed from
        # her own process first, where no key held on the keyboard joins what
        # she types (window_server.post_text).
        from core.capabilities import window_server

        if await asyncio.to_thread(window_server.post_text, text):
            await asyncio.sleep(0.05)
            receipt = AutomationReceipt(action="type_text", target=f"[keystroke, {len(text)} chars]", adapter="quartz",
                                        success=True, duration_ms=(time.time() - start) * 1000)
            self._log_receipt(receipt)
            return receipt

        # Where that cannot be done, through System Events. Chunk the RAW text; _as_applescript_string() below does the escaping (a manual
        # pre-escape here would double-escape backslashes/quotes).
        chunk_size = 200
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        success = True
        errors = []
        for chunk in chunks:
            script = f'''
                tell application "System Events"
                    keystroke {_as_applescript_string(chunk)}
                end tell
            '''
            result = await AppleScriptRunner.run(script, timeout=5.0)
            if not result.success:
                success = False
                errors.append(result.error)
                break
            await asyncio.sleep(0.05)  # Small delay between chunks

        receipt = AutomationReceipt(
            action="type_text",
            target=f"[keystroke, {len(text)} chars]",
            adapter="applescript",
            success=success,
            error="; ".join(errors) if errors else "",
            duration_ms=(time.time() - start) * 1000,
        )
        self._log_receipt(receipt)
        return receipt

    async def _refuse_if_not_frontmost(
        self, expect_app: str, action: str
    ) -> AutomationReceipt | None:
        """None when `expect_app` is in front, a refusal receipt when it is not.

        The application named is also what her mark on the desktop says she is using (_mark_her_hand).

        LIVE DEFECT, 2026-08-18. Playing 2048 in a browser: her own browser
        controller opened play2048.co, her own screen read found the board, and
        `hotkey("left")` returned success=True while nothing on the board moved.
        The frontmost application was Claude. The arrow key went there.

        A keystroke has no address. AppleScript delivers it to whatever is in
        front at that instant, so every keyboard-driven task is silently
        aimed at whichever window the person last touched — and the receipt
        says success, because the key WAS delivered. The loop then sees no
        change and concludes the task failed, which is the wrong lesson from
        the wrong evidence.

        Perception already knows what is in front. Actuation never asked. This
        is that question, asked at the moment of the keystroke rather than
        earlier, because focus can change between deciding and acting.

        Substring match, case-insensitive, because the frontmost reading is
        "Google Chrome|<page title>" and a caller means the application.
        """
        if str(expect_app or "").strip():
            self._acting_in = str(expect_app).strip()
        wanted = " ".join(str(expect_app or "").split()).lower()
        if not wanted:
            return None
        # What the window server shows in front says yes in about two milliseconds; asking System Events took 143 ms
        # (measured 22 November 2026), and it was asked before every click and every key: two clicks a move and one
        # for every piece picked up, in a game on a three-minute clock. Anything but a plain yes is still asked of
        # System Events, so nothing is refused that was not refused before.
        shown = (await asyncio.to_thread(_owner_of_the_front_window)).lower()
        if shown and (wanted in shown or shown in wanted):
            return None
        context = await self.get_frontmost_window_context()
        observed = str(getattr(context, "result", "") or "")
        # Keep the name as the OS spelled it for the message, and compare on a
        # folded copy. A refusal that says 'claude' when the app is called
        # Claude reads like a different program.
        app_as_named = observed.split("|", 1)[0].strip()
        app = app_as_named.lower()
        if not getattr(context, "success", False) or not app:
            # Unable to tell is not permission to fire blind: a keystroke aimed
            # at an unknown window is exactly what this exists to prevent.
            return AutomationReceipt(
                action=action, target=expect_app, adapter="focus_guard",
                success=False,
                error=(
                    "refused: could not read the frontmost window, so the "
                    "target application could not be confirmed"
                ),
            )
        if wanted in app or app in wanted:
            return None
        return AutomationReceipt(
            action=action, target=expect_app, adapter="focus_guard",
            success=False,
            error=(
                f"refused: {expect_app!r} is not frontmost ({app_as_named!r} is), "
                f"so the keystroke would have gone to the wrong application"
            ),
        )

    async def _activate_input_target(self, expect_app: str) -> AutomationReceipt:
        """Bring a named input target forward through the signed native bridge.

        Focus loss is recoverable state, not an automatic task failure. The
        bridge verifies the observed foreground after activation and reports a
        locked login session distinctly from a missing application or failed
        activation. AppleScript remains a compatibility fallback only when the
        resident signed bridge itself is unavailable.
        """
        start = time.time()
        native: dict[str, Any] = {}
        try:
            from core.security.native_desktop_bridge import (
                invoke_native_desktop_bridge,
            )

            native = await asyncio.to_thread(
                invoke_native_desktop_bridge,
                "activate_application",
                read_only=False,
                timeout=3.0,
                allow_one_shot=False,
                app=expect_app,
            )
        except (
            ImportError,
            OSError,
            RuntimeError,
            TimeoutError,
            TypeError,
            ValueError,
        ) as exc:
            native = {"ok": False, "error": f"native_activation_error:{exc}"}

        if native.get("ok") and native.get("bridge_transport") == "resident_ipc":
            return AutomationReceipt(
                action="focus_app",
                target=expect_app,
                adapter="resident_native_bridge",
                success=True,
                result=native,
                duration_ms=(time.time() - start) * 1000,
            )

        error = str(native.get("error") or "")
        if error == "application_activation_not_observed" and not native.get("session_locked"):
            # Since macOS 14 an application asked to activate by one that is not
            # itself in front may be refused it: activation is the front
            # application's to give. LIVE 2026-12-07, a game she was asked to
            # play lost every move while Claude or Safari was in front. Setting
            # the process frontmost through the accessibility API is the other
            # way the window system offers, and the caller checks what is in
            # front afterwards either way.
            fallback = await self.focus_app(expect_app)
            fallback.duration_ms = (time.time() - start) * 1000
            if not fallback.success:
                fallback.error = f"{error}; {fallback.error or 'accessibility activation failed'}"
            return fallback
        if error not in {
            "resident_bridge_unavailable",
            "native_desktop_bridge_unavailable",
        }:
            return AutomationReceipt(
                action="focus_app",
                target=expect_app,
                adapter="resident_native_bridge",
                success=False,
                result=native,
                error=error or "native activation was not verified",
                duration_ms=(time.time() - start) * 1000,
            )

        fallback = await self.focus_app(expect_app)
        fallback.duration_ms = (time.time() - start) * 1000
        return fallback

    async def _ensure_input_target(
        self, expect_app: str, action: str
    ) -> AutomationReceipt | None:
        """Recover target focus, then prove ownership before an input effect."""
        refusal = await self._refuse_if_not_frontmost(expect_app, action)
        if refusal is None or not str(expect_app or "").strip():
            return refusal

        activation = await self._activate_input_target(expect_app)
        if activation.success:
            refusal_after_activation = await self._refuse_if_not_frontmost(
                expect_app,
                action,
            )
            if refusal_after_activation is None:
                self._log_receipt(activation)
                return None
            refusal = refusal_after_activation

        activation_error = str(activation.error or "activation was not verified")
        refusal.error = f"{refusal.error}; focus recovery failed: {activation_error}"
        return refusal

    async def hotkey(self, *keys: str, expect_app: str = "") -> AutomationReceipt:
        """Press a keyboard shortcut. E.g., hotkey("command", "s").

        `expect_app` names the application the keystroke is FOR. Given, the
        press is refused unless that application is frontmost at the moment of
        sending — see _refuse_if_not_frontmost for the live defect this closes.
        """
        refusal = await self._ensure_input_target(expect_app, "hotkey")
        if refusal is not None:
            self._log_receipt(refusal)
            return refusal
        modifiers = {
            "command": "command down",
            "cmd": "command down",
            "shift": "shift down",
            "option": "option down",
            "alt": "option down",
            "control": "control down",
            "ctrl": "control down",
        }

        key_parts = list(keys)
        if not key_parts:
            return AutomationReceipt(
                action="hotkey", target="", adapter="applescript",
                success=False, error="No keys specified",
            )

        # Separate modifiers from the main key
        mods = []
        main_key = ""
        for k in key_parts:
            k_lower = k.lower().strip()
            if k_lower in modifiers:
                mods.append(modifiers[k_lower])
            else:
                main_key = k_lower

        if not main_key:
            return AutomationReceipt(
                action="hotkey", target="+".join(keys),
                adapter="applescript", success=False, error="No main key specified",
            )

        # From her own process first, where the press carries the keys named here and none held on the keyboard.
        from core.capabilities import window_server

        began = time.time()
        held = [k.lower().strip() for k in key_parts if k.lower().strip() in modifiers]
        if await asyncio.to_thread(window_server.post_chord, main_key, held):
            await asyncio.sleep(0.05)
            receipt = AutomationReceipt(action="hotkey", target="+".join(keys), adapter="quartz", success=True,
                                        duration_ms=(time.time() - began) * 1000)
            self._log_receipt(receipt)
            return receipt

        mod_str = " using {" + ", ".join(mods) + "}" if mods else ""
        # Handle special keys
        special_keys = {
            "return": 'key code 36', "enter": 'key code 36',
            "tab": 'key code 48', "escape": 'key code 53', "esc": 'key code 53',
            "delete": 'key code 51', "backspace": 'key code 51',
            "space": 'key code 49',
            "up": 'key code 126', "down": 'key code 125',
            "left": 'key code 123', "right": 'key code 124',
        }

        if main_key in special_keys:
            script = f'''
                tell application "System Events"
                    {special_keys[main_key]}{mod_str}
                end tell
            '''
        else:
            script = f'''
                tell application "System Events"
                    keystroke "{main_key}"{mod_str}
                end tell
            '''

        receipt = await AppleScriptRunner.run(script, timeout=3.0)
        receipt.action = "hotkey"
        receipt.target = "+".join(keys)
        self._log_receipt(receipt)
        return receipt

    async def hotkeys(self, keys: Sequence[str], *, expect_app: str = "") -> AutomationReceipt:
        """Send several plain keys in one go, in order.

        One AppleScript, not one per key. Spawning the process costs about a
        third of a second whatever it carries, so a loop pressing one key at a
        time pays that on every move — measured live, four moves cost 1.28s of
        pure process overhead before anything was decided or read.

        Plain keys only, deliberately: this exists for a run that has decided
        on a short sequence, and a modifier combination is not that. The focus
        guard runs once for the batch, because the batch is one action as far
        as the window is concerned.
        """
        wanted = [str(key or "").strip().lower() for key in keys]
        wanted = [key for key in wanted if key]
        if not wanted:
            return AutomationReceipt(
                action="hotkeys", target="", adapter="applescript",
                success=False, error="no keys given",
            )

        refusal = await self._ensure_input_target(expect_app, "hotkeys")
        if refusal is not None:
            return refusal

        codes = {
            "return": "key code 36", "enter": "key code 36",
            "tab": "key code 48", "escape": "key code 53", "esc": "key code 53",
            "delete": "key code 51", "backspace": "key code 51",
            "space": "key code 49",
            "up": "key code 126", "down": "key code 125",
            "left": "key code 123", "right": "key code 124",
        }
        unknown = [key for key in wanted if key not in codes]
        if unknown:
            return AutomationReceipt(
                action="hotkeys",
                target=" ".join(wanted),
                adapter="applescript",
                success=False,
                error=f"not plain keys: {', '.join(unknown)}",
            )

        # From her own process first, each key carrying nothing held on the keyboard.
        from core.capabilities import window_server

        began, sent = time.time(), 0
        for key in wanted:
            if sent and await self._refuse_if_not_frontmost(expect_app, "hotkeys") is not None:
                break
            if not await asyncio.to_thread(window_server.post_chord, key):
                break
            sent += 1
        if sent:
            short = "" if sent == len(wanted) else (
                f"only {sent} of {len(wanted)} keys reached {expect_app or 'the window'}")
            receipt = AutomationReceipt(action="hotkeys", target=" ".join(wanted), adapter="quartz",
                                        success=not short, error=short, duration_ms=(time.time() - began) * 1000,
                                        evidence={"keys_sent": sent, "keys_asked": len(wanted)})
            self._log_receipt(receipt)
            return receipt

        # Each key is counted as it is sent, and the window is checked before
        # each one.
        #
        # The batch reports how many keys really landed rather than one flag
        # for the lot. A caller that says what it did — narrating a move as it
        # happens — would otherwise describe four moves from one success, and
        # if focus moved after the second key two of those never happened. The
        # count is the evidence that keeps what she says equal to what her
        # body did.
        guard = _as_applescript_string(str(expect_app or "").strip())
        steps = []
        for key in wanted:
            steps.append(
                f'''if hasFocus is "" or hasFocus is {guard} or {guard} is "" then
                        {codes[key]}
                        set sent to sent + 1
                    end if'''
            )
        body = "\n                    ".join(steps)
        # `front` is AppleScript's own word (front window), so a variable of
        # that name makes the whole script a syntax error at runtime — and a
        # script that never runs sends no keys while reporting nothing useful.
        # Measured live: every batched keystroke silently failed and she
        # narrated "Left did not land" over and over with the game untouched.
        script = f'''
                set sent to 0
                tell application "System Events"
                    set hasFocus to name of first application process whose frontmost is true
                    {body}
                end tell
                return sent
            '''
        receipt = await AppleScriptRunner.run(script, timeout=5.0)
        receipt.action = "hotkeys"
        receipt.target = " ".join(wanted)
        landed = 0
        try:
            landed = int(str(receipt.result or "0").strip())
        except (TypeError, ValueError):
            landed = len(wanted) if receipt.success else 0
        receipt.evidence = {**dict(receipt.evidence or {}), "keys_sent": landed, "keys_asked": len(wanted)}
        if landed < len(wanted):
            receipt.success = False
            receipt.error = receipt.error or f"only {landed} of {len(wanted)} keys reached {expect_app or 'the window'}"
        self._log_receipt(receipt)
        return receipt

    async def click_element(
        self,
        reference: str,
        *,
        app: str = "",
        button: str = "left",
    ) -> AutomationReceipt:
        """Click a NAMED control, or refuse — never a guessed coordinate.

        `click_at` takes two numbers and nothing checks that they mean
        anything. This reads the frontmost window's controls into an inventory
        (core/perception/element_inventory.py), resolves the reference against
        it, and clicks the centre of the element it actually found.

        Refusing is the feature. An agent that always produces a coordinate
        will click SOMETHING when it recognised nothing, and a wrong click is
        not a smaller version of the right one — it is a different action taken
        on the person's machine. The refusal names the candidates so the next
        turn can disambiguate instead of guessing again.
        """
        start = time.time()
        try:
            from core.perception.element_inventory import resolved_in_view
        except ImportError as exc:
            return AutomationReceipt(
                action="click_element", target=str(reference), adapter="element_inventory",
                success=False, error=f"element inventory unavailable: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )

        target_app = str(app or "").strip()
        if not target_app:
            try:
                from core.perception.frontmost_app import frontmost_app_name_fast

                target_app = str(frontmost_app_name_fast() or "").strip()
            # not a failure: no frontmost app reader, so the target is chosen below instead.
            except (ImportError, OSError, RuntimeError, TypeError, ValueError):
                target_app = ""
        if not target_app:
            return AutomationReceipt(
                action="click_element", target=str(reference), adapter="element_inventory",
                success=False, error="no frontmost app to read controls from",
                duration_ms=(time.time() - start) * 1000,
            )

        # Read off the event loop, and brought into view first where the window holds it out of view: a press aimed at
        # where a control scrolled out of its panel is drawn lands on whatever is drawn there instead.
        _inventory, resolution = await asyncio.to_thread(resolved_in_view, target_app, reference)
        if not resolution.resolved or resolution.element is None:
            return AutomationReceipt(
                action="click_element", target=str(reference), adapter="element_inventory",
                success=False, error=resolution.reason,
                duration_ms=(time.time() - start) * 1000,
            )

        element = resolution.element
        centre_x, centre_y = element.centre
        receipt = await self.click_at(int(centre_x), int(centre_y), button)
        # The receipt names WHAT was clicked, not only where. A coordinate in a
        # log cannot be audited after the screen has moved on.
        receipt.action = "click_element"
        receipt.target = f"{element.element_id} ({element.function()})"
        return receipt

    async def click_at(self, x: int, y: int, button: str = "left") -> AutomationReceipt:
        """Click at screen coordinates: posted from her own process where Quartz takes it, else by cliclick, else by
        PyAutoGUI."""
        start = time.time()
        from core.capabilities import window_server
        from core.capabilities.her_hand_on_the_desktop import shown

        shown("click", "started", at=(x, y), using=self._acting_in)
        if window_server.post_click(x, y, button):
            receipt = AutomationReceipt(action="click", target=f"{x},{y}", adapter="quartz", success=True,
                                        duration_ms=(time.time() - start) * 1000)
            self._log_receipt(receipt)
            return receipt
        try:
            click_type = "c" if button == "left" else "rc"
            proc = await get_subprocess_gateway().spawn_async(
                ["cliclick", f"{click_type}:{window_server.cliclick_point((x, y))}"],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                source="host_automation.click",
                accelerator_capability="none",
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=3.0)
            success = proc.returncode == 0
            receipt = AutomationReceipt(
                action="click", target=f"{x},{y}",
                adapter="cliclick", success=success,
                error=stderr.decode().strip() if stderr and not success else "",
                duration_ms=(time.time() - start) * 1000,
            )
        except (FileNotFoundError, OSError):
            # Fallback to PyAutoGUI, with the pause it makes after each click: an application drawing what the click
            # did is given that moment before anything looks or clicks again. LIVE 23 November 2026 the pause was
            # taken out, and in game 24 against Stockfish her moves took 3.4 s to be seen made instead of 1, and one
            # was not taken at all; the pause had been part of every wait tuned after a click.
            try:
                import pyautogui
                if button == "right":
                    pyautogui.rightClick(x, y)
                else:
                    pyautogui.click(x, y)
                receipt = AutomationReceipt(
                    action="click", target=f"{x},{y}",
                    adapter="pyautogui", success=True,
                    duration_ms=(time.time() - start) * 1000,
                )
            except _pointer_faults() as e:
                receipt = AutomationReceipt(
                    action="click", target=f"{x},{y}",
                    adapter="pyautogui", success=False,
                    error=_what_stopped_it(e),
                    duration_ms=(time.time() - start) * 1000,
                )
        except TimeoutError:
            receipt = AutomationReceipt(
                action="click", target=f"{x},{y}",
                adapter="cliclick", success=False,
                error="Click timed out",
                duration_ms=(time.time() - start) * 1000,
            )

        self._log_receipt(receipt)
        return receipt

    def drag_with_the_pointer(self, start: tuple[int, int], end: tuple[int, int]) -> AutomationReceipt:
        """A drag of the pointer through PyAutoGUI, down, through the middle and up, without its pause after every
        call: for where cliclick is not on the machine (23 November 2026 it was not, and no drag of hers could be
        made). Blocks; run it in a thread."""
        from core.capabilities.window_server import drag_waypoints

        began = time.time()
        try:
            import pyautogui

            last = start
            try:
                pyautogui.mouseDown(*start, _pause=False)
                for point in drag_waypoints(start, end):
                    pyautogui.moveTo(*point, duration=0.02, _pause=False)
                    last = point
            finally:
                pyautogui.mouseUp(*last, _pause=False)
            receipt = AutomationReceipt(action="drag", target=f"{start}->{end}", adapter="pyautogui", success=True,
                                        duration_ms=(time.time() - began) * 1000)
        except (ImportError, *_pointer_faults()) as e:
            receipt = AutomationReceipt(action="drag", target=f"{start}->{end}", adapter="pyautogui", success=False,
                                        error=_what_stopped_it(e), duration_ms=(time.time() - began) * 1000)
        self._log_receipt(receipt)
        return receipt

    async def scroll(self, dx: int = 0, dy: int = 0, *, at: tuple[int, int] | None = None,
                     pixels: bool = False) -> AutomationReceipt:
        """Scroll by ``dx`` and ``dy`` lines of a scroll wheel, or pixels where ``pixels`` says so: where the pointer
        is, or, given ``at``, at that point of the screen, the pointer taken there to scroll what is under it, as a
        hand reaching for a scroll wheel would. Positive ``dy`` brings what is above into view.

        Posted as a hand scrolls and shown as hers (her_hand_on_the_desktop.scrolled), a line as many pixels as the
        system's own wheel takes it to be; through PyAutoGUI, a line at a time, where Quartz will not take it.

        Refused under a proof run, because this one moves the person's own
        screen. Measured 2026-09-09: two offline tests of the stuck-detector
        drove six real scrolls each — every other input in the run was
        substituted and this one was not, so a test suite was scrolling the
        machine it was running on, and pyautogui's own pauses made a cycle
        four seconds long, which is why those tests ran out of time before
        they reached what they were testing.
        """
        start = time.time()
        target = f"dx={dx},dy={dy}" + (" px" if pixels else "")
        if proof_run_active():
            receipt = AutomationReceipt(
                action="scroll",
                target=target,
                adapter="refused",
                success=False,
                error="scroll_refused_under_proof_run",
                duration_ms=(time.time() - start) * 1000,
            )
            self._log_receipt(receipt)
            return receipt
        from core.capabilities import window_server
        from core.capabilities.her_hand_on_the_desktop import scrolled

        per_line = window_server.pixels_per_line()
        across, down = (dx, dy) if pixels else (dx * per_line, dy * per_line)
        if (pixels or per_line) and await asyncio.to_thread(scrolled, at, across, down, using=self._acting_in):
            receipt = AutomationReceipt(action="scroll", target=target, adapter="quartz", success=True,
                                        duration_ms=(time.time() - start) * 1000)
            self._log_receipt(receipt)
            return receipt
        try:
            import pyautogui

            lines_down, lines_across = (round(dy / per_line), round(dx / per_line)) if pixels and per_line else (dy, dx)
            where = {"x": int(at[0]), "y": int(at[1])} if at is not None else {}
            pyautogui.scroll(lines_down, _pause=False, **where)
            if lines_across:
                pyautogui.hscroll(lines_across, _pause=False)
            receipt = AutomationReceipt(
                action="scroll", target=target,
                adapter="pyautogui", success=True,
                duration_ms=(time.time() - start) * 1000,
            )
        except _pointer_faults() as e:
            receipt = AutomationReceipt(
                action="scroll", target=target,
                adapter="pyautogui", success=False,
                error=_what_stopped_it(e),
                duration_ms=(time.time() - start) * 1000,
            )
        self._log_receipt(receipt)
        return receipt

    # ------------------------------------------------------------------
    # Screen capture primitives
    # ------------------------------------------------------------------








    # ------------------------------------------------------------------
    # AppleScript execution (the general-purpose primitive)
    # ------------------------------------------------------------------

    async def execute_applescript(self, script: str) -> AutomationReceipt:
        """Execute arbitrary AppleScript after safety validation.

        This is the general-purpose primitive. The LLM/TaskDecomposer can
        compile any macOS automation into AppleScript, and this method
        executes it safely.

        The script passes through ScriptASTGuard before execution.
        """
        receipt = await AppleScriptRunner.run(script, timeout=15.0)
        self._log_receipt(receipt)
        return receipt

    async def inspect_applescript(
        self,
        script: str,
        *,
        timeout_s: float = 5.0,
        source: str = "host_automation.applescript_inspection",
    ) -> AutomationReceipt:
        """Run a read-only AppleScript probe without recording an action event.

        Desktop verification needs current UI state, but those observations are
        not host mutations and must not be mislabeled as executed actions. The
        subprocess gateway receives ``read_only=True`` so policy can enforce the
        same distinction below this provider boundary.
        """
        receipt = await AppleScriptRunner.run(
            script,
            timeout=max(0.5, min(float(timeout_s), 15.0)),
            read_only=True,
            source=source,
        )
        receipt.action = "inspect_applescript"
        return receipt

    # ------------------------------------------------------------------
    # Shell command execution (governed)
    # ------------------------------------------------------------------

    async def run_command(  # noqa: ASYNC109 - public API accepts an explicit bounded timeout.
        self,
        command: str,
        timeout: float = 15.0,  # noqa: ASYNC109
    ) -> AutomationReceipt:
        """Run a shell command after authorization and safety validation.

        The section header above said "(governed)" while the only check was
        `ScriptASTGuard` — a syntactic guard, not a governance decision. This
        method is reachable from `mission_state` with a plan-supplied string,
        so it is Aura executing an arbitrary command of her own devising, and
        it must ask the Will exactly like the terminal skill does.
        """
        start = time.time()

        verdict = await authorize_execution(
            KIND_SHELL,
            command,
            source="tool_execution:host_automation.shell_command",
            extra={"timeout_s": float(timeout)},
        )
        if not verdict.approved:
            receipt = AutomationReceipt(
                action="run_command", target=str(command)[:200],
                adapter="shell", success=False,
                error=verdict.reason,
                duration_ms=(time.time() - start) * 1000,
            )
            self._log_receipt(receipt)
            return receipt

        is_safe, reason = ScriptASTGuard.validate_shell_command(command)
        if not is_safe:
            release_execution(
                verdict,
                source="host_automation.shell_command",
                success=False,
                error=reason,
            )
            receipt = AutomationReceipt(
                action="run_command", target=command[:200],
                adapter="shell", success=False,
                error=f"Command blocked: {reason}",
                duration_ms=(time.time() - start) * 1000,
            )
            self._log_receipt(receipt)
            return receipt

        try:
            proc = await get_subprocess_gateway().spawn_shell_async(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(Path.home()),
                source="host_automation.shell_command",
                accelerator_capability="auto",
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            success = proc.returncode == 0
            receipt = AutomationReceipt(
                action="run_command", target=command[:200],
                adapter="shell", success=success,
                result=stdout.decode("utf-8", errors="replace").strip()[:2000] if stdout else "",
                error=stderr.decode("utf-8", errors="replace").strip()[:500] if stderr and not success else "",
                duration_ms=(time.time() - start) * 1000,
            )
        except TimeoutError:
            receipt = AutomationReceipt(
                action="run_command", target=command[:200],
                adapter="shell", success=False,
                error=f"Command timed out after {timeout}s",
                duration_ms=(time.time() - start) * 1000,
            )
        except OSError as e:
            receipt = AutomationReceipt(
                action="run_command", target=command[:200],
                adapter="shell", success=False,
                error=str(e),
                duration_ms=(time.time() - start) * 1000,
            )

        release_execution(
            verdict,
            source="host_automation.shell_command",
            success=bool(receipt.success),
            error=str(receipt.error or ""),
        )
        self._log_receipt(receipt)
        return receipt

    # ------------------------------------------------------------------
    # Wait / condition primitives
    # ------------------------------------------------------------------

    async def wait_for_condition(  # noqa: ASYNC109 - bounded polling API.
        self,
        predicate_name: str,
        predicate_args: dict[str, Any],
        timeout: float = 10.0,  # noqa: ASYNC109
        poll_interval: float = 0.5,
    ) -> AutomationReceipt:
        """Wait until a condition is true or timeout.

        Supported predicates:
            app_is_frontmost(name) — check if app is the frontmost
            file_exists(path) — check if file exists
            window_title_contains(text) — check window title
        """
        start = wall_time()
        while (wall_time() - start) < timeout:
            try:
                result = await self._check_predicate(predicate_name, predicate_args)
                if result:
                    return AutomationReceipt(
                        action="wait_for_condition",
                        target=f"{predicate_name}({predicate_args})",
                        adapter="poll", success=True,
                        result=f"Condition met after {(wall_time()-start)*1000:.0f}ms",
                        duration_ms=(wall_time() - start) * 1000,
                    )
            except (OSError, RuntimeError) as e:
                logger.debug("Predicate check failed: %s", e)
            await asyncio.sleep(poll_interval)

        return AutomationReceipt(
            action="wait_for_condition",
            target=f"{predicate_name}({predicate_args})",
            adapter="poll", success=False,
            error=f"Condition not met within {timeout}s",
            duration_ms=(wall_time() - start) * 1000,
        )

    async def _check_predicate(self, name: str, args: dict[str, Any]) -> bool:
        """Evaluate a single predicate."""
        if name == "app_is_frontmost":
            receipt = await self.get_frontmost_app()
            return bool(
                receipt.success and receipt.result
                and str(args.get("name", "")).lower() in str(receipt.result).lower()
            )
        elif name == "file_exists":
            return await asyncio.to_thread(Path(str(args.get("path", ""))).exists)
        elif name == "window_title_contains":
            receipt = await self.get_window_title(args.get("app", ""))
            return bool(
                receipt.success and receipt.result
                and str(args.get("text", "")).lower() in str(receipt.result).lower()
            )
        return False

    # ------------------------------------------------------------------
    # Status / Audit
    # ------------------------------------------------------------------

    def get_recent_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent automation receipts for audit."""
        return [
            {
                "action": r.action,
                "target": r.target[:100],
                "adapter": r.adapter,
                "success": r.success,
                "error": r.error[:100] if r.error else "",
                "duration_ms": round(r.duration_ms, 1),
                "receipt_id": r.receipt_id,
                "timestamp": r.timestamp,
            }
            for r in self._receipts[-limit:]
        ]

    def get_status(self) -> dict[str, Any]:
        """Provider status for dashboards."""
        total = len(self._receipts)
        successes = sum(1 for r in self._receipts if r.success)
        return {
            "started": self._started,
            "total_actions": total,
            "success_rate": round(successes / max(1, total), 3),
            "recent_actions": self.get_recent_receipts(5),
        }


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: HostAutomationProvider | None = None


def _owner_of_the_front_window() -> str:
    """The application whose ordinary window the window server shows in front of every other, or "" where it cannot
    say. Read from the window list, front to back, which is what is drawn where; System Events is not asked."""
    try:
        from core.capabilities import window_server

        return str(window_server.front_owner() or "")
    # not a failure: without the window server's list the guard asks System Events, as it always did.
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return ""


def get_host_automation() -> HostAutomationProvider:
    global _instance
    if _instance is None:
        _instance = HostAutomationProvider()
    return _instance


__all__ = [
    "HostAutomationProvider",
    "AutomationReceipt",
    "ScriptASTGuard",
    "AppleScriptRunner",
    "get_host_automation",
]
