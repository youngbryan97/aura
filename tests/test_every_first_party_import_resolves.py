"""Every name imported from her own code exists where it is imported from.

tests/test_boot_imports_resolve.py held aura_main.py to this. The rest of the tree imports lazily, inside functions and
inside try blocks, so a name that moved fails only when its path runs, and usually as a degradation. LIVE 4 December
2026: every unitary turn that fetched a page failed its reply, because core/phases/response_generation_unitary_
fetched_content.py imported stamp_grounding from a module that stopped carrying it on 2 December. The same scan found
sixteen more, among them a watchdog that never recorded a critical stall, a streaming lane that never streamed and a
thermal check that never read the heat.

This resolves names statically, as the boot test does: it parses each module rather than importing it, so it is quick
and import side effects cannot fool it. A name counts as bound if the module binds it anywhere at its top level,
conditionally or not, or re-exports it with ``import *``; a module with ``__getattr__`` or ``globals().update`` is taken
at its word.
"""
from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIRST_PARTY_ROOTS = ("core", "interface", "skills", "infrastructure")


def _bind(target: ast.AST, names: set[str]) -> None:
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, ast.Tuple | ast.List):
        for element in target.elts:
            _bind(element, names)
    elif isinstance(target, ast.Starred):
        _bind(target.value, names)


def _source_of(module: str, root: Path) -> Path | None:
    as_file = root.joinpath(*module.split(".")).with_suffix(".py")
    if as_file.exists():
        return as_file
    as_package = root.joinpath(*module.split("."), "__init__.py")
    return as_package if as_package.exists() else None


def _absolute(importer: Path, node: ast.ImportFrom, root: Path) -> str:
    if not node.level:
        return node.module or ""
    package = list(importer.relative_to(root).parent.parts)
    base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
    return ".".join(base + ([node.module] if node.module else []))


class _Bindings:
    """What each first-party module binds at its top level, read once."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._read: dict[str, tuple[set[str], bool] | None] = {}

    def of(self, module: str, reading: tuple[str, ...] = ()) -> tuple[set[str], bool] | None:
        """(names, open) for a module, or None when it does not exist. ``open`` means it may bind more at run time."""
        if module in self._read:
            return self._read[module]
        path = _source_of(module, self.root)
        if path is None:
            self._read[module] = None
            return None
        names: set[str] = set()
        is_open = False
        stack = list(ast.parse(path.read_text(encoding="utf-8")).body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(node.name)
                continue
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    _bind(target, names)
            elif isinstance(node, ast.TypeAlias):
                _bind(node.name, names)
            elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.For | ast.AsyncFor):
                _bind(node.target, names)
            elif isinstance(node, ast.With | ast.AsyncWith):
                for item in node.items:
                    if item.optional_vars is not None:
                        _bind(item.optional_vars, names)
            elif isinstance(node, ast.Import):
                names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        names.add(alias.asname or alias.name)
                        continue
                    source = _absolute(path, node, self.root)
                    found = None
                    if source.startswith(FIRST_PARTY_ROOTS) and source != module and source not in reading:
                        found = self.of(source, (*reading, module))
                    if found is None or found[1]:
                        is_open = True
                    else:
                        names |= found[0]
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                called = node.value.func
                if (isinstance(called, ast.Attribute) and isinstance(called.value, ast.Call)
                        and getattr(called.value.func, "id", "") == "globals"):
                    is_open = True
            for field in ("body", "orelse", "finalbody"):
                stack.extend(getattr(node, field, None) or ())
            for handler in getattr(node, "handlers", None) or ():
                stack.extend(handler.body)
        self._read[module] = (names, is_open or "__getattr__" in names)
        return self._read[module]


def unresolved_imports(files: list[Path], root: Path = PROJECT_ROOT) -> tuple[int, list[str]]:
    """(how many first-party names were checked, the ones that do not resolve) across ``files``."""
    bindings = _Bindings(root)
    checked = 0
    missing: list[str] = []
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = _absolute(path, node, root)
            if not module.startswith(FIRST_PARTY_ROOTS):
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                checked += 1
                if _source_of(f"{module}.{alias.name}", root) is not None:
                    continue
                found = bindings.of(module)
                where = f"{path.relative_to(root)}:{node.lineno}"
                if found is None:
                    missing.append(f"{where} imports from {module}, which does not exist")
                elif alias.name not in found[0] and not found[1]:
                    missing.append(f"{where} imports {alias.name} from {module}, which does not bind it")
    return checked, missing


def _her_files() -> list[Path]:
    files = [PROJECT_ROOT / "aura_main.py"]
    for root in FIRST_PARTY_ROOTS:
        files.extend(sorted((PROJECT_ROOT / root).rglob("*.py")))
    return files


def test_every_name_imported_from_her_own_code_exists():
    checked, missing = unresolved_imports(_her_files())
    assert checked > 30_000, f"only {checked} first-party imports were found; the scan is not reading the tree"
    assert not missing, (
        "These imports name something their module does not bind. A lazy import fails only when its path runs, "
        "and the except round it usually turns that into a degradation:\n  " + "\n  ".join(missing)
    )


def test_the_scan_finds_a_name_that_moved_and_follows_what_is_re_exported(tmp_path):
    package = tmp_path / "core" / "somewhere"
    package.mkdir(parents=True)
    (tmp_path / "core" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "kept.py").write_text("A, B = 1, 2\ntype C = int\ntry:\n    D = 1\nexcept ImportError:\n    pass\n")
    (package / "again.py").write_text("from .kept import *\n")
    (package / "user.py").write_text(
        "def later():\n"
        "    from .kept import A, B, C, D\n"
        "    from core.somewhere.again import A\n"
        "    from .kept import gone\n"
        "    from .nowhere import thing\n"
    )
    checked, missing = unresolved_imports([package / "user.py"], root=tmp_path)
    assert checked == 7
    assert missing == [
        "core/somewhere/user.py:4 imports gone from core.somewhere.kept, which does not bind it",
        "core/somewhere/user.py:5 imports from core.somewhere.nowhere, which does not exist",
    ]
