"""Current structural observations for source references found in recalled records."""

from __future__ import annotations

import ast
import asyncio
import re
import stat
from collections.abc import Iterator
from typing import Any

from core.runtime.file_observation import observe_regular_file

_MAX_SOURCE_BYTES = 2_000_000
_DECLARATIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _declarations(tree: ast.AST, owners: tuple[str, ...] = ()) -> Iterator[tuple[str, int]]:
    """Collect Python declarations with their actual lexical owners."""
    for node in ast.iter_child_nodes(tree):
        scope = owners
        if isinstance(node, _DECLARATIONS):
            scope = (*owners, node.name)
            yield ".".join(scope), node.lineno
        yield from _declarations(node, scope)


class _ChecksMemoriesAboutCode:
    """Observe source references without giving the recalled account present-day authority."""

    FILE_METADATA_KEYS = (
        "file_path", "path", "source_file", "source_path",
        "repo_path", "relative_path", "target_file",
    )
    SIGNATURE_METADATA_KEYS = (
        "target_signature", "signature", "symbol", "function",
        "class_name", "method", "api_name",
    )
    FILE_REFERENCE_RE = re.compile(
        r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.(?:py|tsx?|jsx?|json|md|ya?ml|toml|sh|go|rs|java|c|cpp|h))"
        r"(?:[:#]\d+)?(?![\w.-])"
    )

    def _observe_source_reference(self, raw_path: str, symbol: str) -> tuple[str, dict[str, Any]]:
        cleaned = re.sub(r"[:#]\d+$", "", raw_path.strip().strip("`\"'"))
        try:
            root = self._repo_root.resolve()
            target = (root / cleaned).resolve()
            path = target.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            return "unverified", {"status": "outside_source_scope"}

        try:
            if not stat.S_ISREG(target.stat(follow_symlinks=False).st_mode):
                return "unverified", {"status": "not_a_regular_file", "path": path.as_posix()}
        except FileNotFoundError:
            return "missing", {"status": "file_missing", "path": path.as_posix()}
        except OSError:
            return "unverified", {"status": "file_unreadable", "path": path.as_posix()}

        reference = {"path": path.as_posix(), "status": "file_observed"}
        if not symbol:
            return "unverified", reference
        if not all(part.isidentifier() for part in symbol.split(".")):
            return "unverified", {**reference, "status": "unsupported_symbol_reference"}
        if path.suffix != ".py":
            return "unverified", {**reference, "status": "symbol_reader_unavailable"}

        data = bytearray()
        try:
            observation = observe_regular_file(target, max_bytes=_MAX_SOURCE_BYTES, consume=data.extend)
            tree = ast.parse(bytes(data), filename=path.as_posix())
            declared = tuple(_declarations(tree))
        except (OSError, SyntaxError, ValueError, RecursionError):
            return "unverified", {**reference, "status": "declarations_unreadable"}

        parts = path.with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        candidates = [
            (name, line) for name, line in declared
            if symbol in {name, f"{module}.{name}"}
            or ("." not in symbol and symbol == name.rsplit(".", 1)[-1])
        ]
        measured = {**reference, "sha256": observation.sha256, "requested_symbol": symbol}
        if len(candidates) > 1:
            return "unverified", {**measured, "status": "ambiguous_declaration"}
        if not candidates:
            return "stale", {**measured, "status": "declaration_missing"}
        name, line = candidates[0]
        return "unverified", {**measured, "status": "declaration_observed", "qualified_name": name, "line": line}

    async def _verify_memory_result(self, item: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(item)
        metadata = dict(self._safe_metadata(normalized.get("metadata")))
        for key in ("verification_state", "verification_evidence", "resolved_path", "source_reference"):
            metadata.pop(key, None)
        content = str(normalized.get("content") or normalized.get("text") or "").strip()
        paths = {
            value.strip()
            for key in self.FILE_METADATA_KEYS
            if isinstance(value := metadata.get(key), str) and value.strip()
        } or set(self.FILE_REFERENCE_RE.findall(content))
        symbols = {
            value.strip()
            for key in self.SIGNATURE_METADATA_KEYS
            if isinstance(value := metadata.get(key), str) and value.strip()
        }

        if len(paths) == 1:
            symbol = next(iter(symbols)) if len(symbols) == 1 else ""
            state, reference = await asyncio.to_thread(self._observe_source_reference, next(iter(paths)), symbol)
            metadata["source_reference"] = reference
        else:
            state = "unverified" if paths or symbols else "not_applicable"

        metadata["verification_state"] = state
        normalized["metadata"] = metadata
        return normalized
