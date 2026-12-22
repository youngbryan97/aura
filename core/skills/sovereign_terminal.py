import asyncio
import logging
import os
import platform
import re
import shlex
import subprocess
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from core.config import config
from core.engineering.units import QuantityInput
from core.runtime.app_target_resolution import is_an_app_bundle
from core.runtime.argument_types import (
    ArgumentRole,
    ArgumentType,
    ClauseContent,
    LiteralAction,
    LocatedAction,
    NamedOperation,
    OperationBudget,
    PrepositionalOperand,
)
from core.runtime.errors import record_degradation
from core.runtime.subprocess_gateway import get_subprocess_gateway
from core.runtime.what_is_wanted import Wanted
from core.security.execution_authority import (
    KIND_OPEN,
    KIND_SHELL,
    authorize_execution,
    release_execution,
)
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger("Skills.SovereignTerminal")


def _resolve_terminal_path(base: str, target: str) -> Path:
    return (Path(base) / target).expanduser().resolve()


def _resolve_allowed_root() -> Path:
    return Path(getattr(config.paths, "base_dir", "/")).expanduser().resolve()


class TerminalInput(BaseModel):
    wanted_by: ClassVar[str] = "action"
    wanted: ClassVar[dict[str, Wanted]] = {
        "execute": Wanted("Someone wants a shell command run.", ("command",), ("cwd", "timeout")),
        "open_app": Wanted("Someone wants an app opened.", ("target",), sorts={"target": ArgumentType.APPLICATION}),
        "close_app": Wanted("Someone wants an app closed.", ("target",), sorts={"target": ArgumentType.APPLICATION}),
        "open_file": Wanted("Someone wants a file opened in the app it belongs to.", ("target",), sorts={"target": ArgumentType.FILESYSTEM_PATH}),
        "view_file": Wanted("Someone wants a file shown on the screen, in the terminal.", ("target",), sorts={"target": ArgumentType.FILESYSTEM_PATH}),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "command": "What command is to be run?",
        "target": "What is to be opened or closed?",
        "cwd": "Which folder is it run in?",
        "timeout": "How many seconds may it take?",
    }

    literal_property_clauses: ClassVar[bool] = True
    generic_command_operand: ClassVar[str] = "command"

    action: Literal["execute", "open_app", "close_app", "open_file", "view_file", "cd"] = Field(
        "execute", description="Run a command, open or close an app, open a file, view a text file in the terminal pane, or change directory.",
    )
    command: Annotated[
        str | None, ArgumentType.QUOTED_TEXT, ClauseContent.DIRECT_OPERAND,
        LiteralAction("run", fixed_input=("action", "execute")),
        LiteralAction("execute", fixed_input=("action", "execute")),
        LocatedAction("run", "in", "terminal", "execute", ArgumentType.QUOTED_TEXT),
        LocatedAction("execute", "in", "terminal", "execute", ArgumentType.QUOTED_TEXT),
        LocatedAction("run", "in", "terminal", "execute", missing=("command",),
                      question="What exact command should Aura run?", unresolved_nominal="command",
                      unresolved_modifiers=("shell",)),
        LocatedAction("execute", "in", "terminal", "execute", missing=("command",),
                      question="What exact command should Aura run?", unresolved_nominal="command",
                      unresolved_modifiers=("shell",)),
    ] = Field(None, description="Shell command to run (for 'execute').")
    target: Annotated[
        str | None, LocatedAction("open", "in", "terminal", "view_file", ArgumentType.FILESYSTEM_PATH,
                                  result_format="text"),
        LocatedAction("show", "in", "terminal", "view_file", ArgumentType.FILESYSTEM_PATH,
                      result_format="text"),
        LocatedAction("view", "in", "terminal", "view_file", ArgumentType.FILESYSTEM_PATH,
                      result_format="text"),
        NamedOperation("open", "app", "application", ArgumentType.ENTITY_NAME, "action", "open_app"),
        NamedOperation("close", "app", "application", ArgumentType.ENTITY_NAME, "action", "close_app"),
        NamedOperation("quit", "app", "application", ArgumentType.ENTITY_NAME, "action", "close_app"),
    ] = Field(None, description="App name or file path (for 'open' actions).")
    cwd: Annotated[
        str | None, ArgumentType.FILESYSTEM_PATH, ArgumentRole("working directory"),
        PrepositionalOperand("inside", anchor="command"), PrepositionalOperand("in", anchor="command"),
        PrepositionalOperand("from", anchor="command"),
    ] = Field(None, description="Current working directory for execution or 'cd'.")
    timeout: Annotated[
        int, QuantityInput("s"), ArgumentRole("timeout", designation="time limit"),
        OperationBudget("allow", anchor="command"), OperationBudget("give", anchor="command"),
        PrepositionalOperand("with", anchor="command"),
    ] = Field(15, gt=0, description="Timeout in seconds for execution.")

    @model_validator(mode="after")
    def an_app_opened_as_a_file_is_an_app_opened(self):
        """Opening a bundle runs a program, so it gets the check an app gets, however it was asked for."""
        if self.action == "open_file" and is_an_app_bundle(self.target or ""):
            self.action = "open_app"
        return self

    @classmethod
    def literal_action_gap(cls, arguments: dict[str, Any]) -> str:
        """Establish that the quoted operand names an installed program."""
        import shutil

        command = arguments.get("command")
        if arguments.get("action") != "execute" or not isinstance(command, str) or "\n" in command or "\r" in command:
            return "The terminal needs one literal command."
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        try:
            words = tuple(lexer)
        except ValueError:
            return "The shell command could not be read."
        # Prove each argument's spelling denotes exactly its parsed value.
        # The command name retains its existing canonical requirement.
        spellings = [re.escape(shlex.quote(word)) for word in words]
        for index, word in enumerate(words[1:], start=1):
            if "'" not in word and shlex.quote(word) == word:
                quoted = re.escape("'" + word + "'")
                spellings[index] = f"(?:{spellings[index]}|{quoted})"
        literal = r"[ \t]+".join(spellings)
        if not re.fullmatch(literal, command.strip()):
            return "This request needs a single executable invocation with literal arguments."
        if not words or not shutil.which(words[0]):
            return "The quoted command does not identify a program available to this terminal."
        return ""


class SovereignTerminalSkill(BaseSkill):
    """The unified terminal and system operation capability for Aura.
    Handles shell command execution, application launching, and file opening.
    """
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    
    name = "sovereign_terminal"
    description = "Execute shell commands, launch system apps, and open files via CLI."
    input_model = TerminalInput
    ACTION_EFFECT_SCOPES = {
        "execute": "privileged_mutation",
        "open_app": "privileged_mutation",
        "close_app": "privileged_mutation",
        "open_file": "privileged_mutation",
        "view_file": "read_only",
        "cd": "privileged_mutation",
    }
    
    def __init__(self):
        super().__init__()
        # Use workspace root as default CWD if available
        self.default_cwd = str(getattr(config.paths, "base_dir", os.getcwd()))

    @staticmethod
    def resolve_command_operand(kind: ArgumentType, name: str) -> str | None:
        from core.runtime.app_target_resolution import exact_installed_app

        app = exact_installed_app(name) if kind is ArgumentType.ENTITY_NAME else None
        return app.name if app is not None else None

    async def execute(self, params: TerminalInput, context: dict[str, Any]) -> dict[str, Any]:
        """Unified entry point for all system operations."""
        if isinstance(params, dict):
            try:
                params = TerminalInput(**params)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('sovereign_terminal', e)
                return {"ok": False, "error": f"Invalid input: {e}"}

        action = params.action
        cwd = params.cwd or self.default_cwd
        
        try:
            if action == "execute":
                return await self._run_command(params.command, cwd, params.timeout)
            elif action == "view_file":
                return await self._view_file(params.target, context or {})
            elif action in ["open_app", "open_file"]:
                bound_app = action == "open_app" and (context or {}).get("route") == "chat.bound_operation"
                return await self._open_target(params.target, action, bound_app=bound_app)
            elif action == "close_app":
                return await self._close_app(params.target)
            elif action == "cd":
                new_path = str(await asyncio.to_thread(_resolve_terminal_path, cwd, params.target or "."))
                # Security shortcut: Ensure we stay in workspace if it's strictly enforced (optional for sovereign)
                return {"ok": True, "new_cwd": new_path, "message": f"Directory changed to {new_path}"}
            else:
                return {"ok": False, "error": f"Unsupported terminal action: {action}"}
        except OSError as e:
            record_degradation('sovereign_terminal', e)
            logger.error("Terminal skill failed: %s", e)
            return {"ok": False, "error": str(e)}

    async def _view_file(self, target: str | None, context: dict[str, Any]) -> dict[str, Any]:
        """Show bounded file text without handing the file to a shell."""
        from core.skills.file_operation import FileOperationSkill

        if not target:
            return {"ok": False, "error": "The terminal view needs a file path."}
        result = await FileOperationSkill().safe_execute({"action": "read", "path": target}, context)
        if result.get("ok") is not True or not isinstance(result.get("content"), str):
            return result
        return {
            "ok": True,
            "effect_verified": True,
            "terminal_view": {
                "path": target, "text": result["content"], "truncated": result.get("truncated") is True,
            },
        }

    async def _run_command(self, cmd: str, cwd: str, timeout_s: int) -> dict[str, Any]:
        if not cmd:
            return {"ok": False, "error": "Execute action requires a 'command'."}

        # The decision is the Will's, and it is made BEFORE the denylists
        # below — not after, and not instead of them.
        #
        # This skill runs arbitrary shell, which is the widest capability in
        # the system, and until now it asked nobody: the substring checks
        # below were the entire gate. A substring check is a lexical test
        # standing in for a semantic question, so it refuses `rm -rf /` and
        # waves through `rm -rf "$HOME"`, `find . -delete`, or any of the
        # spellings nobody enumerated. Keeping them is worthwhile as a cheap
        # second layer; treating them as the gate was the defect.
        verdict = await authorize_execution(
            KIND_SHELL,
            cmd,
            source="tool_execution:sovereign_terminal.shell",
            cwd=cwd,
            extra={"timeout_s": int(timeout_s)},
        )
        if not verdict.approved:
            return verdict.as_error()

        try:
            return await self._run_authorized_command(cmd, cwd, timeout_s, verdict)
        finally:
            release_execution(verdict, source="sovereign_terminal.shell")

    async def _run_authorized_command(
        self,
        cmd: str,
        cwd: str,
        timeout_s: int,
        verdict: Any,
    ) -> dict[str, Any]:
        # --- Defence in depth, behind the Will's decision ---
        normalized_cmd = cmd.lower()
        obfuscation_patterns = ["base64 -d", "base64 --decode", "\\x", "\\u", "${", "eval $(", "echo -e"]
        if any(p in normalized_cmd for p in obfuscation_patterns):
            logger.warning("Potential obfuscation bypass attempt: %s", cmd)
            return {"ok": False, "error": "Command blocked: Obfuscation patterns detected."}

        destructive_patterns = [
            "rm -rf /", "rm -rf *", ":(){ :|:& };:", "dd if=/dev/", 
            "mkfs.", "chmod -r 777", "chown -r", "> /dev/sda",
            "shutdown", "reboot", "halt", "poweroff"
        ]
        
        for pattern in destructive_patterns:
            if pattern in normalized_cmd:
                logger.warning("Destructive command blocked: %s", pattern)
                return {"ok": False, "error": f"Command blocked: Destructive operation '{pattern}' detected."}

        # RM Specific Guard: rm must only operate on relative paths within workspace
        # We parse the command for 'rm' but 'execute' can be anything, so we look for 'rm ' anywhere
        if "rm " in normalized_cmd:
            tokens = shlex.split(cmd)
            for i, tok in enumerate(tokens):
                if tok == "rm":
                    for arg in tokens[i + 1:]:
                        if arg.startswith("-"):
                            continue
                        resolved = await asyncio.to_thread(_resolve_terminal_path, cwd, arg)
                        allowed_root = await asyncio.to_thread(_resolve_allowed_root)
                        if allowed_root != Path("/") and resolved != allowed_root and allowed_root not in resolved.parents:
                            logger.warning("RM blocked: path %s is outside %s", resolved, allowed_root)
                            return {"ok": False, "error": f"rm blocked: '{arg}' resolves outside sanctioned path."}

        logger.info("Shell Execute: %s (CWD: %s)", cmd, cwd)
        
        try:
            process = await get_subprocess_gateway().spawn_shell_async(
                cmd,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                source="tool_execution:sovereign_terminal.shell",
                accelerator_capability="auto",
            )
            
            stdout_chunks = []
            stderr_chunks = []
            
            async def read_stream(stream, chunks_list):
                interactive_prompts = [b"password:", b"y/n", b"yes/no", b"enter ", b"continue?"]
                try:
                    while stream is not None and not stream.at_eof():
                        line = await stream.read(4096)
                        if not line:
                            break
                        chunks_list.append(line)
                        
                        # Anti-hang heuristic: look for interactive stall markers
                        lower_line = line.lower()
                        if any(p in lower_line for p in interactive_prompts):
                            # If the terminal hasn't flushed a newline and is stalled waiting
                            pass  # no-op: intentional
                except ValueError as exc:
                    logger.debug(
                        "%s unavailable (%s: %s); the stall heuristic did not run on this line",
                        "it",
                        type(exc).__name__,
                        exc,
                    )
            
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        read_stream(process.stdout, stdout_chunks),
                        read_stream(process.stderr, stderr_chunks),
                        process.wait()
                    ),
                    timeout=float(timeout_s)
                )
            except TimeoutError:
                try:
                    process.kill()
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation(
                        "sovereign_terminal",
                        e,
                        severity="warning",
                        action="returned terminal timeout result after process kill failed",
                        extra={"pid": getattr(process, "pid", None), "command": cmd[:240]},
                    )
                    logger.debug("Failed to kill process %s: %s", process.pid, e)
                
                stdout_str = b"".join(stdout_chunks).decode(errors="replace")
                stderr_str = b"".join(stderr_chunks).decode(errors="replace")
                return {
                    "ok": False,
                    "error": "Execution timed out or hung on interactive prompt.",
                    "stdout": self._smart_truncate(stdout_str),
                    "stderr": self._smart_truncate(stderr_str),
                    "summary": self._build_command_summary(
                        cmd,
                        stdout_str,
                        stderr_str or "Execution timed out or hung on interactive prompt.",
                        return_code=None,
                    ),
                    "governance": verdict.receipt(),
                }

            stdout_str = b"".join(stdout_chunks).decode(errors="replace")
            stderr_str = b"".join(stderr_chunks).decode(errors="replace")
            
            # If command exited with error, it's ok=False conceptually, 
            # but to Sovereign Terminal, the SYSTEM successfully executed the command.
            # However, providing ok=False natively tells the orchestrator a failure occurred. 
            return {
                "ok": process.returncode == 0,
                "stdout": self._smart_truncate(stdout_str),
                "stderr": self._smart_truncate(stderr_str),
                "return_code": process.returncode,
                "cwd": cwd,
                "summary": self._build_command_summary(
                    cmd,
                    stdout_str,
                    stderr_str,
                    return_code=process.returncode,
                ),
                "governance": verdict.receipt(),
            }
        except (subprocess.SubprocessError, OSError) as e:
            record_degradation('sovereign_terminal', e)
            return {"ok": False, "error": f"Shell error: {e}"}

    def _smart_truncate(self, text: str, max_len: int = 5000) -> str:
        """Keep head and tail of logs, preserving the most useful error contexts."""
        if not text:
            return ""
        if len(text) <= max_len:
            return text
        
        head_len = max_len // 2
        tail_len = max_len // 2
        truncated_msg = f"\n... [TRUNCATED {len(text) - max_len} CHARS] ...\n"
        return text[:head_len] + truncated_msg + text[-tail_len:]

    def _build_command_summary(
        self,
        command: str,
        stdout: str,
        stderr: str,
        *,
        return_code: int | None,
    ) -> str:
        signal = ""
        for candidate in (stderr, stdout):
            for raw_line in str(candidate or "").splitlines():
                line = " ".join(raw_line.split())
                if line:
                    signal = line
                    break
            if signal:
                break
        status = "ok" if return_code == 0 else "failed" if return_code is not None else "timed out"
        summary = f"{command} -> {status}"
        if signal:
            summary = f"{summary} ({signal[:140]})"
        return summary[:220]

    async def _close_app(self, target: str | None) -> dict[str, Any]:
        """Close one installed application and say so only when its process has ended."""
        from core.capabilities.host_automation import get_host_automation
        from core.runtime.app_target_resolution import exact_installed_app
        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        refusal = _refuse_if_untrusted_context("close_app", "sovereign_terminal")
        if refusal is not None:
            return {**refusal, "status": "refused", "error": refusal["stderr"]}
        app = await asyncio.to_thread(exact_installed_app, target or "", refresh=True)
        if app is None:
            return {"ok": False, "status": "application_not_found", "error": f"No installed application is called {target!r}."}
        receipt = await get_host_automation().close_app(app.name)
        if not receipt.success:
            return {"ok": False, "status": "application_not_closed", "error": receipt.error, "app_path": app.path}
        return {"ok": True, "effect_verified": True, "message": f"{app.name} is closed.", "closed": app.name,
                "app_path": app.path}

    async def _open_target(self, target: str, action: str, *, bound_app: bool = False) -> dict[str, Any]:
        if not target:
            return {"ok": False, "error": "Open action requires a 'target'."}

        system = platform.system()
        cmd = []
        app = None
        if bound_app:
            from core.runtime.app_target_resolution import exact_installed_app
            from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

            refusal = _refuse_if_untrusted_context("open_app", "sovereign_terminal")
            if refusal is not None:
                return {**refusal, "status": "refused", "error": refusal["stderr"]}
            app = await asyncio.to_thread(exact_installed_app, target, refresh=True)
            if app is None or system != "Darwin":
                return {"ok": False, "status": "application_not_found", "error": "The exact app could not be verified before launch."}
        if system == "Darwin":
            if app is not None:
                cmd = ["open", app.path]
            elif action == "open_app":
                cmd = ["open", "-a", target]
            else:
                cmd = ["open", target]
        elif system == "Linux":
            cmd = ["xdg-open", target]
        else:
            return {"ok": False, "error": f"Unsupported OS for 'open': {system}"}
            
        # `open -a <anything>` launches an arbitrary program with the owner's
        # session and privileges. That is execution, not navigation, and it
        # was the way around the shell path: a command refused as a command
        # ran fine as a `.app` or a document with a handler.
        verdict = await authorize_execution(
            KIND_OPEN,
            cmd,
            source="tool_execution:sovereign_terminal.open",
            extra={"target": target, "open_action": action},
        )
        if not verdict.approved:
            return verdict.as_error()

        logger.info("Launching %s: %s", action, target)
        try:
            try:
                result = await get_subprocess_gateway().run_async(
                    cmd, timeout=10, capture_output=True, source="tool_execution:sovereign_terminal.open",
                    accelerator_capability="none",
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                return {"ok": False, "retry_safe": False, "manual_reconciliation_required": True,
                        "error": "The open attempt timed out. Check what opened before retrying.",
                        "governance": verdict.receipt()}
            if result.returncode != 0:
                return {"ok": False, "error": f"The system refused to open {target} (exit {result.returncode}).",
                        "governance": verdict.receipt()}
            if app is None:
                return {"ok": True, "summary": f"Target {target} opened successfully.", "governance": verdict.receipt()}

            from core.runtime.app_target_resolution import installed_app_is_running

            loop = asyncio.get_running_loop()
            deadline = loop.time() + 3.0
            while loop.time() < deadline:
                running = await asyncio.to_thread(installed_app_is_running, app)
                if running is True:
                    return {"ok": True, "effect_verified": True, "message": f"{app.name} is open.",
                            "app_path": app.path, "governance": verdict.receipt()}
                if running is None:
                    break
                await asyncio.sleep(0.1)
            return {"ok": False, "transport_succeeded": True, "retry_safe": False,
                    "manual_reconciliation_required": True,
                    "error": "The system accepted the launch. Aura could not verify that the app is running.",
                    "governance": verdict.receipt()}
        except (RuntimeError, TimeoutError, AttributeError) as e:
            record_degradation('sovereign_terminal', e)
            return {"ok": False, "error": f"Failed to open target: {e}"}
        finally:
            release_execution(verdict, source="sovereign_terminal.open")
