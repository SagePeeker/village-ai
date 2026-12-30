"""Pluggable Zero-Cost Deterministic Tool Registry (`$0` LLM offload).

Intercepts exact deterministic queries BEFORE calling an expensive LLM:
1. `safe_math`       -> AST-whitelisted calculator & percentage solver (NO `eval()`, injection-safe)
2. `dataset_filter`  -> Exact JSON-backed multi-step checklist filter (swap apples for real SQL/ERP exports!)
3. Custom tools      -> Register any Python matcher/handler via `registry.register(...)`
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .checklist import run_checklist

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
}


@dataclass
class ToolHit:
    tool_name: str
    content: str
    data: dict[str, Any]


@dataclass
class RegisteredTool:
    name: str
    description: str
    handler: Callable[[str], ToolHit | None]


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError("Keyword arguments not allowed")
        args = [_eval_ast(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def safe_math_eval(expr: str) -> float:
    """Safely evaluate arithmetic expressions with strict AST whitelisting (no `eval`)."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr.strip()).replace("×", "*").replace("÷", "/")
    if len(cleaned) > 160:
        raise ValueError("Expression too long")
    tree = ast.parse(cleaned, mode="eval")
    val = _eval_ast(tree)
    if not math.isfinite(val):
        raise ValueError("Non-finite result")
    return val


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val)):,}"
    return f"{val:,.6f}".rstrip("0").rstrip(".")


_PCT_RE = re.compile(
    r"^\s*(?:calculate|compute|what\s+is|find)?\s*(\d+(?:\.\d+)?)\s*%\s+of\s+\$?([\d,]+(?:\.\d+)?)\s*\??\s*$",
    re.IGNORECASE,
)
_CALC_RE = re.compile(
    r"^\s*(?:calculate|compute|eval|what\s+is|solve)?\s*[:=]?\s*([0-9\s.+\-*/()%^,×÷a-zA-Z_]+?)\s*\??\s*$",
    re.IGNORECASE,
)
_STRICT_EXPR_RE = re.compile(r"^[0-9\s.+\-*/(),×÷]+$|^(?:abs|round|min|max|sqrt|ceil|floor)\s*\(", re.IGNORECASE)


def try_safe_math_tool(prompt: str) -> ToolHit | None:
    """Match pure arithmetic or percentage questions and compute exact results deterministically."""
    pct = _PCT_RE.match(prompt)
    if pct:
        rate = float(pct.group(1))
        base = float(pct.group(2).replace(",", ""))
        res = (rate / 100.0) * base
        return ToolHit(
            tool_name="safe_math",
            content=f"{_format_num(rate)}% of {_format_num(base)} = {_format_num(res)}",
            data={"expression": f"{rate}% * {base}", "result": res},
        )

    m = _CALC_RE.match(prompt)
    if not m:
        return None
    expr = m.group(1).strip()
    # Avoid swallowing plain numbers, dates, or normal prose without operators/safe funcs.
    if not _STRICT_EXPR_RE.search(expr):
        return None
    if not any(op in expr for op in ("+", "-", "*", "/", "×", "÷", "(")):
        return None
    if any(ch.isalpha() for ch in expr) and not re.search(r"\b(?:abs|round|min|max|sqrt|ceil|floor)\s*\(", expr, re.I):
        return None
    # Guard against bare words/identifiers sneaking past AST parse
    try:
        res = safe_math_eval(expr)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return ToolHit(
        tool_name="safe_math",
        content=f"{expr} = {_format_num(res)}",
        data={"expression": expr, "result": res},
    )


def build_json_dataset_tool(
    records: list[dict[str, Any]],
    dataset_name: str = "records",
) -> RegisteredTool:
    """Create a generic deterministic filter tool over any list of JSON dict records.

    Supports prompts like:
    - "count records where status=open and priority>=3"
    - "find 5 records where region=india and amount>=500"
    """
    pat = re.compile(
        rf"\b(?:count|find|list|show|filter)\b.*?\b{re.escape(dataset_name)}\b(?:\s+where\s+(.+))?",
        re.IGNORECASE,
    )
    clause_re = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(>=|<=|>|<|=)\s*([^\s,]+)")
    pick_re = re.compile(r"\b(?:find|list|show)\s+(\d+)\b", re.IGNORECASE)

    def handler(prompt: str) -> ToolHit | None:
        m = pat.search(prompt)
        if not m:
            return None
        where = (m.group(1) or "").strip()
        if not where:
            return None
        filters: list[tuple[str, Any]] = []
        for field_name, op, raw_val in clause_re.findall(where):
            val: Any = raw_val.strip("\"'")
            try:
                val = int(val) if val.isdigit() else float(val)
            except ValueError:
                pass
            key = field_name if op == "=" else f"{field_name}{op}"
            filters.append((key, val))
        if not filters:
            return None
        pm = pick_re.search(prompt)
        pick_n = int(pm.group(1)) if pm else (None if re.search(r"\ball\b", prompt, re.I) else 5)
        res = run_checklist(records, filters, pick_n=pick_n)
        return ToolHit(
            tool_name=f"dataset:{dataset_name}",
            content=f"Checklist result: {res.summary}\nPicked: {json.dumps(res.picked)}",
            data={"summary": res.summary, "picked": res.picked},
        )

    return RegisteredTool(
        name=f"dataset:{dataset_name}",
        description=f"Exact deterministic filter/count over {len(records)} '{dataset_name}' JSON records.",
        handler=handler,
    )


class ToolRegistry:
    """Ordered registry of zero-cost deterministic offload tools."""

    def __init__(self) -> None:
        self._tools: list[RegisteredTool] = []

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[[str], ToolHit | None],
    ) -> None:
        self._tools = [t for t in self._tools if t.name != name]
        self._tools.append(RegisteredTool(name=name, description=description, handler=handler))

    def register_tool(self, tool: RegisteredTool) -> None:
        self.register(tool.name, tool.description, tool.handler)

    def load_json_dataset(self, path: str, dataset_name: str | None = None) -> int:
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
            raise ValueError(f"Tool dataset '{path}' must be a JSON list of objects")
        name = dataset_name or p.stem
        self.register_tool(build_json_dataset_tool(payload, dataset_name=name))
        return len(payload)

    def list_tools(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools]

    def match(self, prompt: str) -> ToolHit | None:
        for tool in self._tools:
            hit = tool.handler(prompt)
            if hit is not None:
                return hit
        return None


def build_default_tool_registry(tools_data_path: str | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        name="safe_math",
        description="Exact AST-whitelisted arithmetic and percentage calculator ($0 LLM cost, no eval).",
        handler=try_safe_math_tool,
    )
    if tools_data_path:
        reg.load_json_dataset(tools_data_path)
    return reg
