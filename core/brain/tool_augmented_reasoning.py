"""Tool-augmented reasoning — offload exact subproblems to the prover / CAS.

The single biggest jump in raw correctness for a base model is not more parameters — it
is *not guessing at things that can be computed exactly*. Frontier models lean on tools;
Aura already has the tools (``SymbolicBridge`` → sympy / z3 / the natural-deduction
prover). This module detects the parts of a question that are exactly solvable —
arithmetic, equations, logical entailment — and answers them from the **exact engine**
instead of trusting a sampled token sequence.

It is conservative: it only fires when it can recognise a genuinely formal computation,
so ordinary language is left to the model. When it does fire, the answer is exact and
carries near-certain confidence — and it is wired into ``ReasoningStrategies.execute`` so
a computational turn is grounded in the tool, not a guess.
"""
from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from typing import Any

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.ToolReasoning")

_CALC_RE = re.compile(
    r"^\s*(?:what(?:'s| is| was| are)?|calculate|compute|evaluate|how much is|what does)\s+(.+?)\s*(?:equal|=)?\s*\??\s*$",
    re.IGNORECASE,
)
_SOLVE_RE = re.compile(r"^\s*solve\s+(?:for\s+(\w+)\s+(?:in|when|where)?\s*)?(.+?)(?:\s+for\s+(\w+))?\s*\??\s*$", re.IGNORECASE)
_BARE_ARITH_RE = re.compile(r"^[\s\d+\-*/().^%]+=?\s*\??$")
_HAS_OP_RE = re.compile(r"[\d)]\s*[-+*/^%]\s*[\d(]")


@dataclass
class ToolResult:
    ok: bool
    answer: str
    method: str
    expression: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "answer": self.answer, "method": self.method, "expression": self.expression}


def _normalize_expr(expr: str) -> str:
    return expr.replace("^", "**").strip().rstrip("?= ").strip()


def looks_computational(query: str) -> bool:
    """Conservative: does this query reduce to an exact computation?"""
    q = str(query or "").strip()
    if not q or len(q) > 200:
        return False
    if _SOLVE_RE.match(q) and ("=" in q or _HAS_OP_RE.search(q)):
        return True
    if _BARE_ARITH_RE.match(q) and _HAS_OP_RE.search(q):
        return True
    m = _CALC_RE.match(q)
    if m and _HAS_OP_RE.search(m.group(1)):
        return True
    return False


def read_equation_request(query: str) -> tuple[str, str] | None:
    """Read a directed equation request and its declared or implied unknown."""
    text = str(query or "").strip().rstrip(".!?").rstrip()
    if not 0 < len(text) <= 200:
        return None
    match = _SOLVE_RE.fullmatch(text)
    if match is None or ("=" not in text and not _HAS_OP_RE.search(text)):
        return None
    before, written, after = match.groups()
    if before and after and before != after:
        return None
    return _bind_equation(written, unknown=before or after)


def read_observed_equation(text: str) -> tuple[str, str] | None:
    """Read a complete equality when a separate request already asks to solve it."""
    if (requested := read_equation_request(text)) is not None:
        return requested
    written = text.strip()
    if len(written) <= 200 and written.count("=") == 1:
        return _bind_equation(written, require_single_unknown=True)
    return None


def _bind_equation(
    written: str, *, unknown: str | None = None, require_single_unknown: bool = False,
) -> tuple[str, str] | None:
    equation = written.replace("^", "**").strip()
    if "#" in equation:
        return None
    # Admitting the clause must account for its whole text. The worker still
    # validates the mathematical language, domain and solution.
    try:
        terms = [ast.parse(side.strip(), mode="eval") for side in equation.split("=")]
    except (SyntaxError, ValueError):
        return None
    nodes = [node for term in terms for node in ast.walk(term)]
    if len(terms) > 2 or any(not isinstance(node, (
        ast.Expression, ast.Name, ast.Load, ast.Constant, ast.UnaryOp, ast.unaryop, ast.BinOp, ast.operator, ast.Call,
    )) or isinstance(node, ast.Constant) and type(node.value) not in (int, float) for node in nodes):
        return None
    functions = {node.func for node in nodes if isinstance(node, ast.Call)}
    names = {node.id for node in nodes if isinstance(node, ast.Name) and node not in functions} - {"pi", "E", "I", "oo"}
    if require_single_unknown and len(names) != 1:
        return None
    if unknown is None and len(names) > 1:
        return None
    return equation, unknown or next(iter(names), "x")


def solve_exact(query: str) -> ToolResult:
    """Solve a computational query exactly via SymbolicBridge. ToolResult.ok=False if not."""
    q = str(query or "").strip()
    try:
        from core.reasoning.symbolic_bridge import SymbolicBridge

        bridge = SymbolicBridge()
    except (ImportError, RuntimeError) as exc:
        record_degradation("tool_augmented_reasoning", exc)
        return ToolResult(False, "", "none", "")

    # Equation solving: "solve x^2 - 5x + 6 = 0 [for x]"
    if (bound := read_equation_request(q)) is not None:
        eq, sym = bound
        res = bridge.solve_equation(eq, sym)
        if res.ok and not res.provisional:
            return ToolResult(True, str(res.result), "solve_equation", eq, res.proof_trace)

    # Arithmetic evaluation: "what is 47 * 89" / "47*89"
    expr = None
    mc = _CALC_RE.match(q)
    if mc and _HAS_OP_RE.search(mc.group(1)):
        expr = mc.group(1)
    elif _BARE_ARITH_RE.match(q) and _HAS_OP_RE.search(q):
        expr = q
    if expr:
        res = bridge.evaluate(_normalize_expr(expr))
        if res.ok:
            return ToolResult(True, str(res.result), "evaluate", _normalize_expr(expr), res.proof_trace)

    return ToolResult(False, "", "none", "")


def tool_augmented_answer(query: str) -> ToolResult | None:
    """Return an exact tool answer for a computational query, or None to defer to the model."""
    if not looks_computational(query):
        return None
    result = solve_exact(query)
    if result.ok:
        logger.info("[ToolReasoning] '%s' solved exactly via %s → %s", query[:50], result.method, result.answer)
        return result
    return None
