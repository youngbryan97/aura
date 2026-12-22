"""Install Package Skill
Allows Aura to install Python packages into the Sovereign Sandbox.
Essential for upgrading the "Body" (Perception libraries).
"""
import inspect
import logging
import sys
from typing import Annotated, Any, ClassVar, Dict

from pydantic import BaseModel, Field

from core.runtime.argument_types import ArgumentRole, ArgumentType, CommandOperand, CommandOutcome, PythonDistribution
from core.runtime.errors import record_degradation
from core.runtime.what_is_wanted import Wanted
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

from .active_coding import get_sandbox

logger = logging.getLogger("Skills.InstallPackage")

class InstallPackageParams(BaseModel):
    wanted: ClassVar[dict[str, Wanted]] = {
        "": Wanted("Someone wants a Python package installed.", ("package_name",)),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "package_name": "What is the package called?",
    }

    package_name: Annotated[
        PythonDistribution, ArgumentRole("package", designation="distribution", requires_identity=True, direct_operand=True),
        CommandOperand(("pip", "install"), module_launcher="python"),
        CommandOutcome("set", "up", "get", environment=("for", "python")),
        CommandOutcome("install", "", "get", environment=("for", "python")),
        CommandOutcome("install", "", "need", owner_requirement=True),
    ] = Field(
        ..., description="The name of the Python package to install via pip.",
    )

class InstallPackageSkill(BaseSkill):
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    name = "install_package"
    description = "Installs Python packages into the Sandbox using pip."
    input_model = InstallPackageParams

    @staticmethod
    def resolve_command_operand(kind: ArgumentType, name: str) -> str | None:
        """Confirm one installed distribution and return its normalized package identity."""
        from importlib.metadata import PackageNotFoundError, distribution

        from packaging.utils import InvalidName, canonicalize_name

        if kind is not ArgumentType.PYTHON_DISTRIBUTION:
            return None
        try:
            identity = canonicalize_name(name, validate=True)
            observed = distribution(identity).metadata["Name"]
            if observed and canonicalize_name(observed, validate=True) == identity:
                return identity
        except (PackageNotFoundError, InvalidName):
            return None
        return None

    @staticmethod
    def verify_command_operand_description(kind: ArgumentType, name: str, description: tuple[str, ...]) -> bool:
        """Verify that a named distribution actually supplies the stated import namespace."""
        from importlib.metadata import PackageNotFoundError, distribution

        if kind is not ArgumentType.PYTHON_DISTRIBUTION or len(description) != 1:
            return False
        try:
            installed = distribution(name)
            top_level = (installed.read_text("top_level.txt") or "").splitlines()
            namespaces = {module for module in top_level if module.isidentifier()}
            if not namespaces:
                namespaces = {
                    parts[0] if len(parts) > 1 else entry.stem
                    for entry in installed.files or () if (parts := entry.parts)
                    and ((len(parts) == 2 and parts[-1] == "__init__.py" and parts[0].isidentifier())
                         or (len(parts) == 1 and entry.suffix == ".py" and entry.stem.isidentifier()))
                }
            return sum(module.casefold() == description[0].casefold() for module in namespaces) == 1
        except PackageNotFoundError:
            return False
    
    def __init__(self):
        super().__init__()

        
    async def execute(self, params: InstallPackageParams, context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the package installation.
        """
        # Legacy support
        if isinstance(params, dict):
            try:
                params = InstallPackageParams(**params)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('install_package', e)
                return {"ok": False, "error": f"Invalid input: {e}"}

        package_name = params.package_name
        
        if not package_name:
            return {"ok": False, "error": "No package_name provided"}
            
        import re
        if not re.match(r"^[a-zA-Z0-9_\-\.\[\]]+$", package_name):
            logger.warning("Blocked suspicious package name: %s", package_name)
            return {"ok": False, "error": f"Invalid package name: {package_name}"}
            
        try:
            sandbox = get_sandbox()
            logger.info("Installing %s in sandbox...", package_name)
            
            import shlex
            safe_package = shlex.quote(package_name)
            # Run pip install
            result = sandbox.run_command(
                f"{shlex.quote(sys.executable)} -m pip install {safe_package}",
                timeout=300,
            )
            if inspect.isawaitable(result):
                result = await result

            return {
                "ok": result.exit_code == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.exit_code,
                "message": f"Installed {package_name}" if result.exit_code == 0 else f"Failed to install {package_name}"
            }
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('install_package', e)
            return {"ok": False, "error": str(e)}
