"""Markdown DSL parser for multi-level custom ops and fused kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Union

from .dtypes import normalize_dtype


@dataclass(frozen=True)
class VarExpr:
    name: str


@dataclass(frozen=True)
class ConstExpr:
    value: float


@dataclass(frozen=True)
class CallExpr:
    op: str
    args: tuple[Expr, ...]
    kwargs: dict[str, str] = field(default_factory=dict)


Expr = Union[VarExpr, ConstExpr, CallExpr]


@dataclass(frozen=True)
class AssignmentStmt:
    targets: tuple[str, ...]
    expr: Expr
    line_no: int


@dataclass(frozen=True)
class TensorArg:
    name: str
    dtype: str
    dims: tuple[str, ...]

    @property
    def rank(self) -> int:
        return len(self.dims)


@dataclass(frozen=True)
class ParamArg:
    name: str
    dtype: str
    default: float | int


@dataclass(frozen=True)
class CustomOpDef:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    params: tuple[ParamArg, ...]
    body: tuple[AssignmentStmt, ...]
    description: str = ""
    source_file: str = ""
    compute_unit: str | None = None
    is_hardware_unit: bool = False


@dataclass(frozen=True)
class FusedKernelDef:
    name: str
    inputs: tuple[TensorArg, ...]
    outputs: tuple[TensorArg, ...]
    params: tuple[ParamArg, ...]
    body: tuple[AssignmentStmt, ...]
    parallel_axes: tuple[str, ...] = ()
    vector_axis: str = "N"
    description: str = ""
    source_file: str = ""
    mode: str | None = None
    batch_axes: tuple[str, ...] = ()


@dataclass
class ParsedModule:
    custom_ops: dict[str, CustomOpDef]
    kernels: dict[str, FusedKernelDef]
    imports: list[Path]


class MarkdownParseError(ValueError):
    """Raised when a Markdown kernel specification contains a syntax error."""


class _ExprParser:
    """Recursive-descent parser for kernel assignment RHS expressions."""

    _TOKEN_RE = re.compile(
        r"\s*(?:(?P<NUM>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
        r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
        r"|(?P<PUNCT>[(),=]))"
    )

    def __init__(self, text: str, line_no: int) -> None:
        self.text = text
        self.line_no = line_no
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            m = self._TOKEN_RE.match(text, pos)
            if not m:
                raise MarkdownParseError(f"Line {line_no}: unexpected token near {text[pos:]!r}")
            kind = m.lastgroup
            assert kind is not None
            self.tokens.append((kind, m.group(kind)))
            pos = m.end()
        self.idx = 0

    def _peek(self, offset: int = 0) -> tuple[str, str] | None:
        if self.idx + offset < len(self.tokens):
            return self.tokens[self.idx + offset]
        return None

    def _consume(self, expected_val: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise MarkdownParseError(f"Line {self.line_no}: unexpected end of expression {self.text!r}")
        if expected_val is not None and tok[1] != expected_val:
            raise MarkdownParseError(f"Line {self.line_no}: expected {expected_val!r}, got {tok[1]!r}")
        self.idx += 1
        return tok

    def parse(self) -> Expr:
        expr = self._parse_expr()
        if self._peek() is not None:
            raise MarkdownParseError(f"Line {self.line_no}: trailing tokens in {self.text!r}")
        return expr

    def _parse_expr(self) -> Expr:
        tok = self._peek()
        if tok is None:
            raise MarkdownParseError(f"Line {self.line_no}: empty expression")
        kind, val = tok
        if kind == "NUM":
            self._consume()
            return ConstExpr(float(val))
        if kind == "IDENT":
            nxt = self._peek(1)
            if nxt is not None and nxt[1] == "(":
                op_name = self._consume()[1]
                self._consume("(")
                args: list[Expr] = []
                kwargs: dict[str, str] = {}
                if self._peek() is not None and self._peek()[1] != ")":  # type: ignore[index]
                    while True:
                        t0 = self._peek()
                        t1 = self._peek(1)
                        if t0 and t0[0] == "IDENT" and t1 and t1[1] == "=":
                            k = self._consume()[1]
                            self._consume("=")
                            v_tok = self._consume()
                            kwargs[k] = v_tok[1]
                        else:
                            args.append(self._parse_expr())
                        if self._peek() is not None and self._peek()[1] == ",":  # type: ignore[index]
                            self._consume(",")
                        else:
                            break
                self._consume(")")
                return CallExpr(op=op_name, args=tuple(args), kwargs=kwargs)
            self._consume()
            return VarExpr(val)
        raise MarkdownParseError(f"Line {self.line_no}: unexpected token {val!r}")


def _strip_backticks(s: str) -> str:
    s = s.strip()
    if s.startswith("`") and s.endswith("`") and len(s) >= 2:
        return s[1:-1].strip()
    return s


def _parse_tensor_arg(raw: str) -> TensorArg:
    s = _strip_backticks(raw)
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)\s*\[\s*([^\]]+)\s*\]", s)
    if not m:
        raise MarkdownParseError(f"Invalid tensor signature {raw!r}; expected `name: f32[N]` or `name: f32[M, N]`")
    name, dtype_raw, dims_str = m.groups()
    try:
        dtype = normalize_dtype(dtype_raw)
    except ValueError as exc:
        raise MarkdownParseError(str(exc)) from exc
    dims = tuple(d.strip() for d in dims_str.split(",") if d.strip())
    return TensorArg(name=name, dtype=dtype, dims=dims)


def _parse_param_arg(raw: str, default_dtype: str = "f32") -> ParamArg:
    s = _strip_backticks(raw)
    m = re.fullmatch(
        r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*([A-Za-z0-9_]+))?\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)",
        s,
    )
    if not m:
        raise MarkdownParseError(f"Invalid param signature {raw!r}; expected `alpha: f32 = 1.0`")
    name, dtype_raw, val_str = m.groups()
    try:
        dtype = normalize_dtype(dtype_raw or default_dtype)
    except ValueError as exc:
        raise MarkdownParseError(str(exc)) from exc
    val: float | int = int(float(val_str)) if dtype in ("int8", "int32", "int64") else float(val_str)
    return ParamArg(name=name, dtype=dtype, default=val)


def _parse_body_lines(lines: list[tuple[int, str]]) -> tuple[AssignmentStmt, ...]:
    stmts: list[AssignmentStmt] = []
    for line_no, raw in lines:
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        if "=" not in stripped:
            raise MarkdownParseError(f"Line {line_no}: expected assignment `lhs = op(...)`, got {raw!r}")
        lhs, rhs = stripped.split("=", 1)
        targets = tuple(t.strip() for t in lhs.split(",") if t.strip())
        if not targets:
            raise MarkdownParseError(f"Line {line_no}: missing LHS target in {raw!r}")
        expr = _ExprParser(rhs.strip(), line_no).parse()
        stmts.append(AssignmentStmt(targets=targets, expr=expr, line_no=line_no))
    return tuple(stmts)


def _split_csv_items(text: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                items.append(item)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def parse_markdown_file(path: str | Path, _visited: set[Path] | None = None) -> ParsedModule:
    """Parse a Markdown file (and any transitive `- **Imports**:` files) into custom ops and fused kernels."""
    p = Path(path).resolve()
    visited = set() if _visited is None else _visited
    if p in visited:
        return ParsedModule(custom_ops={}, kernels={}, imports=[])
    visited.add(p)

    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()

    custom_ops: dict[str, CustomOpDef] = {}
    kernels: dict[str, FusedKernelDef] = {}
    imports: list[Path] = []

    current_kind: str | None = None
    current_name: str = ""
    meta: dict[str, str] = {}
    code_lines: list[tuple[int, str]] = []
    in_code = False
    code_lang = ""

    def flush_section() -> None:
        nonlocal current_kind, current_name, meta, code_lines
        if current_kind is None:
            return
        body = _parse_body_lines(code_lines)

        raw_params = meta.get("params", "")
        desc = meta.get("description", "")

        if current_kind == "custom_op":
            unit_raw = (
                meta.get("hardware unit")
                or meta.get("compute unit")
                or meta.get("custom unit")
            )
            is_hw_unit = False
            compute_unit: str | None = None
            if unit_raw is not None:
                cleaned_unit = _strip_backticks(unit_raw).strip()
                lowered = cleaned_unit.lower()
                if lowered in ("true", "yes", "1"):
                    is_hw_unit = True
                elif lowered not in ("false", "no", "0", "none", ""):
                    is_hw_unit = True
                    compute_unit = cleaned_unit
            if not body and not is_hw_unit:
                raise MarkdownParseError(
                    f"{p.name}: section `custom_op: {current_name}` has no ```kernel code block "
                    "(or mark it as `- **Hardware Unit**: true` / `<unit_name>`)"
                )
            params = tuple(_parse_param_arg(x) for x in _split_csv_items(raw_params)) if raw_params else ()
            inputs = tuple(_strip_backticks(x) for x in _split_csv_items(meta.get("inputs", "")))
            outputs = tuple(_strip_backticks(x) for x in _split_csv_items(meta.get("outputs", "")))
            if not inputs or not outputs:
                raise MarkdownParseError(f"{p.name}: Custom Op `{current_name}` requires Inputs and Outputs")
            custom_ops[current_name] = CustomOpDef(
                name=current_name,
                inputs=inputs,
                outputs=outputs,
                params=params,
                body=body,
                description=desc,
                source_file=str(p),
                compute_unit=compute_unit,
                is_hardware_unit=is_hw_unit,
            )
        elif current_kind == "fused_kernel":
            if not body:
                raise MarkdownParseError(f"{p.name}: section `fused_kernel: {current_name}` has no ```kernel code block")
            inputs = tuple(_parse_tensor_arg(x) for x in _split_csv_items(meta.get("inputs", "")))
            outputs = tuple(_parse_tensor_arg(x) for x in _split_csv_items(meta.get("outputs", "")))
            if not inputs or not outputs:
                raise MarkdownParseError(f"{p.name}: Fused Kernel `{current_name}` requires Inputs and Outputs")
            params = (
                tuple(_parse_param_arg(x, default_dtype=inputs[0].dtype) for x in _split_csv_items(raw_params))
                if raw_params
                else ()
            )
            axes_raw = meta.get("axes", "")
            batch_axes: list[str] = []
            parallel_axes: list[str] = []
            vector_axis = inputs[0].dims[-1]
            if axes_raw:
                for item in _split_csv_items(axes_raw):
                    clean_item = _strip_backticks(item)
                    clean = _strip_backticks(clean_item.split("(")[0].strip())
                    if "batch" in clean_item.lower() or "head" in clean_item.lower():
                        batch_axes.append(clean)
                    elif "parallel" in clean_item.lower():
                        parallel_axes.append(clean)
                    elif "vector" in clean_item.lower():
                        vector_axis = clean
            elif inputs[0].rank > 1:
                if inputs[0].rank >= 3:
                    batch_axes = [inputs[0].dims[0]]
                    parallel_axes = list(inputs[0].dims[1:-1])
                else:
                    parallel_axes = list(inputs[0].dims[:-1])
                vector_axis = inputs[0].dims[-1]

            mode_raw = _strip_backticks(meta["mode"]).lower() if "mode" in meta else None
            kernels[current_name] = FusedKernelDef(
                name=current_name,
                inputs=inputs,
                outputs=outputs,
                params=params,
                body=body,
                parallel_axes=tuple(parallel_axes),
                vector_axis=vector_axis,
                description=desc,
                source_file=str(p),
                mode=mode_raw,
                batch_axes=tuple(batch_axes),
            )

        current_kind = None
        current_name = ""
        meta = {}
        code_lines = []

    meta_re = re.compile(r"^\s*[-*]\s*\*\*([A-Za-z_ ]+)\*\*\s*:\s*(.+)$")
    header_re = re.compile(r"^(#{2,3})\s+(Custom Op|Fused Kernel)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")

    for idx, line in enumerate(lines, start=1):
        fence = re.match(r"^\s*```([A-Za-z0-9_-]*)\s*$", line)
        if fence:
            if not in_code:
                in_code = True
                code_lang = fence.group(1).strip().lower()
            else:
                in_code = False
                code_lang = ""
            continue

        if in_code:
            if current_kind is not None and code_lang in ("kernel", "dsl", ""):
                code_lines.append((idx, line))
            continue

        hm = header_re.match(line.strip())
        if hm:
            flush_section()
            kind_label = hm.group(2)
            current_kind = "custom_op" if kind_label == "Custom Op" else "fused_kernel"
            current_name = hm.group(3)
            continue

        mm = meta_re.match(line)
        if mm:
            key = mm.group(1).strip().lower()
            val = mm.group(2).strip()
            if current_kind is None and key == "imports":
                for imp in _split_csv_items(val):
                    imp_path = (p.parent / _strip_backticks(imp)).resolve()
                    if not imp_path.exists():
                        raise MarkdownParseError(f"{p.name}:{idx}: imported file not found: {imp_path}")
                    imports.append(imp_path)
                    sub = parse_markdown_file(imp_path, visited)
                    custom_ops.update(sub.custom_ops)
                    kernels.update(sub.kernels)
            elif current_kind is not None:
                meta[key] = val

    flush_section()
    return ParsedModule(custom_ops=custom_ops, kernels=kernels, imports=imports)
