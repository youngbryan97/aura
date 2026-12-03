#!/usr/bin/env python3
"""Report unconditional loops with no exit or cancellation point in their syntax tree."""

import ast
from pathlib import Path

if __package__:
    from tools.aura_enterprise_ast_scan import loop_can_end
else:
    from aura_enterprise_ast_scan import loop_can_end

SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".venv", "venv"}


def find_python_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name.startswith("test_"):
            continue
        files.append(path)
    return sorted(files)


def check_file(filepath: Path) -> list[dict[str, object]]:
    try:
        source = filepath.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(filepath))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return []

    lines = source.splitlines()
    loops = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.While)
         and isinstance(node.test, ast.Constant) and node.test.value is True),
        key=lambda node: node.lineno,
    )
    return [{"line": loop.lineno, "guarded": loop_can_end(loop), "context": lines[loop.lineno - 1].lstrip()}
            for loop in loops]


def main():
    root = Path(__file__).resolve().parents[1]
    search_dirs = [root / "core", root / "skills"]
    all_files = []
    for d in search_dirs:
        if d.exists():
            all_files.extend(find_python_files(d))

    unguarded = 0
    guarded = 0

    for filepath in all_files:
        rel = filepath.relative_to(root)
        findings = check_file(filepath)
        for f in findings:
            if f["guarded"]:
                guarded += 1
            else:
                print(f"   UNGUARDED: {rel}:{f['line']}")
                unguarded += 1

    print(f"\nTotal: {guarded + unguarded} while-True loops ({guarded} guarded, {unguarded} UNGUARDED)")


if __name__ == "__main__":
    main()
