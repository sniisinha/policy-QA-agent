"""CSV tools. Arithmetic and edits happen here, in code, not in the model.

Files are parsed with the csv module and written back with the same delimiter,
line terminator, BOM and trailing-newline convention as the original. Only the
targeted cells/rows change; the header is always kept.
"""

import ast
import csv
import io
import math
import operator
import re

from tools import ToolError

PREVIEW_ROWS = 5


# ---------------------------------------------------------------------------
# Parsing and writing
# ---------------------------------------------------------------------------

class Row(list):
    """Parsed cell values plus the original text of each cell, so rows (and cells)
    that are not edited are written back byte-for-byte."""

    def __init__(self, values, raw_cells):
        super().__init__(values)
        self.raw_cells = raw_cells

    def set(self, idx, value, delimiter):
        while len(self) <= idx:
            self.append("")
            self.raw_cells.append("")
        was_quoted = self.raw_cells[idx].startswith('"')
        self[idx] = value
        self.raw_cells[idx] = quote_cell(value, delimiter, was_quoted)

    def raw(self, delimiter):
        return delimiter.join(self.raw_cells)


def quote_cell(value, delimiter, force=False):
    if force or any(ch in value for ch in (delimiter, '"', "\n", "\r")) or value != value.strip():
        return '"' + value.replace('"', '""') + '"'
    return value


def split_raw_cells(record, delimiter):
    cells, current, in_quotes = [], [], False
    for ch in record:
        if ch == '"':
            in_quotes = not in_quotes
        if ch == delimiter and not in_quotes:
            cells.append("".join(current))
            current = []
        else:
            current.append(ch)
    cells.append("".join(current))
    return cells


def split_records(text, newline):
    """Physical lines -> CSV records (a quoted field may span lines)."""
    lines = text.split(newline)
    if lines and lines[-1] == "":
        lines.pop()
    records, buf = [], []
    for line in lines:
        buf.append(line)
        joined = newline.join(buf)
        if joined.count('"') % 2 == 0:
            records.append(joined)
            buf = []
    if buf:
        records.append(newline.join(buf))
    return records


class Table:
    def __init__(self, header, rows, delimiter, newline, trailing_newline, bom):
        self.header = header          # Row
        self.rows = rows              # list of Row
        self.delimiter = delimiter
        self.newline = newline
        self.trailing_newline = trailing_newline
        self.bom = bom

    def render(self):
        text = self.newline.join(r.raw(self.delimiter) for r in [self.header] + self.rows)
        if self.trailing_newline:
            text += self.newline
        return ("\ufeff" if self.bom else "") + text


def load_table(ws, path):
    target = ws.resolve(path)
    if not target.exists():
        raise ToolError(f"file not found: {path}")
    if target.is_dir():
        raise ToolError(f"{path} is a directory")
    raw = target.read_bytes().decode("utf-8", errors="replace")
    bom = raw.startswith("\ufeff")
    text = raw[1:] if bom else raw
    if not text.strip():
        raise ToolError(f"{path} is empty")
    newline = "\r\n" if "\r\n" in text else "\n"
    trailing_newline = text.endswith(newline)
    try:
        delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    rows = []
    for record in split_records(text, newline):
        if not record.strip():
            continue
        values = next(csv.reader(io.StringIO(record), delimiter=delimiter), [])
        rows.append(Row(values, split_raw_cells(record, delimiter)))
    ws.read_paths.add(ws.rel(target))
    return Table(rows[0], rows[1:], delimiter, newline, trailing_newline, bom)


def save_table(ws, table, path):
    target = ws.resolve(path)
    if target.is_dir():
        raise ToolError(f"{path} is a directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.write(table.render())
    ws.changed_paths.add(ws.rel(target))
    return ws.rel(target)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm(s):
    return re.sub(r"[\s_\-]+", " ", str(s)).strip().lower()


def find_column(table, name):
    if name is None or str(name).strip() == "":
        raise ToolError(f"a column name is required. Columns: {table.header}")
    for i, col in enumerate(table.header):
        if _norm(col) == _norm(name):
            return i
    raise ToolError(f"column {name!r} not found. Columns: {table.header}")


def id_column_index(table, id_column):
    if id_column:
        return find_column(table, id_column)
    names = [_norm(c) for c in table.header]
    for i, n in enumerate(names):
        if n == "id":
            return i
    for i, n in enumerate(names):
        if n.endswith(" id"):
            return i
    return 0


def parse_number(value):
    """'$1,200.50' -> 1200.5, '45%' -> 45.0, '(30)' -> -30.0, '' / 'n/a' -> None."""
    s = str(value).strip()
    if not s:
        return None
    negative = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[\s$€£¥,%()]", "", s)
    try:
        x = float(s)
    except ValueError:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return -x if negative else x


def fmt(x):
    """Integers without '.0'; otherwise rounded to 2 decimals (trailing zeros dropped)."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def fmt_exact(x):
    return fmt(x) if abs(x - round(x)) < 1e-9 else repr(round(x, 10))


def values_equal(a, b):
    na, nb = parse_number(a), parse_number(b)
    if na is not None and nb is not None and str(a).strip() and str(b).strip():
        return abs(na - nb) < 1e-9
    return _norm(a) == _norm(b)


def matching_rows(table, id_idx, id_value):
    return [r for r in table.rows if id_idx < len(r) and values_equal(r[id_idx], id_value)]


def _ids_hint(table, id_idx):
    ids = [r[id_idx] for r in table.rows if id_idx < len(r)]
    return ", ".join(ids[:15]) + (" ..." if len(ids) > 15 else "")


def _cell(row, idx):
    return row[idx] if idx < len(row) else ""


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def csv_info(ws, path):
    t = load_table(ws, path)
    numeric = [col for i, col in enumerate(t.header)
               if t.rows and all(parse_number(_cell(r, i)) is not None
                                 for r in t.rows if _cell(r, i).strip())
               and any(_cell(r, i).strip() for r in t.rows)]
    preview = "\n".join(r.raw(t.delimiter) for r in [t.header] + t.rows[:PREVIEW_ROWS])
    more = f"\n... ({len(t.rows) - PREVIEW_ROWS} more rows)" if len(t.rows) > PREVIEW_ROWS else ""
    return (f"{ws.rel(ws.resolve(path))}: {len(t.rows)} data rows, columns {t.header}, "
            f"numeric columns {numeric}\n{preview}{more}")


AGGREGATES = {"sum", "total", "average", "mean", "avg", "min", "max", "count"}


def csv_aggregate(ws, path, column, operation, where_column=None, where_value=None):
    op = _norm(operation or "")
    if op not in AGGREGATES:
        raise ToolError(f"operation must be one of: sum, average, min, max, count")
    t = load_table(ws, path)
    idx = find_column(t, column)
    rows = t.rows
    if where_column:
        w = find_column(t, where_column)
        rows = [r for r in rows if values_equal(_cell(r, w), where_value)]
    numbers, skipped = [], []
    for r in rows:
        cell = _cell(r, idx)
        x = parse_number(cell)
        if x is None:
            if cell.strip():
                skipped.append(cell)
        else:
            numbers.append(x)
    if op == "count":
        return f"count of non-empty numeric values in {t.header[idx]!r}: {len(numbers)} (data rows: {len(rows)})"
    if not numbers:
        raise ToolError(f"column {t.header[idx]!r} has no numeric values")
    if op in ("sum", "total"):
        result, label = sum(numbers), "total (sum)"
    elif op in ("average", "mean", "avg"):
        result, label = sum(numbers) / len(numbers), "average"
    elif op == "min":
        result, label = min(numbers), "minimum"
    else:
        result, label = max(numbers), "maximum"
    note = f"; skipped non-numeric values: {skipped}" if skipped else ""
    scope = f" where {where_column} = {where_value!r}" if where_column else ""
    return (f"{label} of column {t.header[idx]!r}{scope} = {fmt(result)} "
            f"(exact: {fmt_exact(result)}; computed over {len(numbers)} values: "
            f"sum {fmt(sum(numbers))}, count {len(numbers)}{note})")


def csv_row_sum(ws, path, id_value, columns, id_column=None):
    if isinstance(columns, str):
        columns = [c for c in re.split(r"\s*,\s*", columns) if c]
    if not columns:
        raise ToolError("columns must be a non-empty list of column names")
    t = load_table(ws, path)
    id_idx = id_column_index(t, id_column)
    rows = matching_rows(t, id_idx, id_value)
    if not rows:
        raise ToolError(f"no row with {t.header[id_idx]} = {id_value!r}. Existing values: {_ids_hint(t, id_idx)}")
    if len(rows) > 1:
        raise ToolError(f"{len(rows)} rows have {t.header[id_idx]} = {id_value!r}; specify id_column")
    row = rows[0]
    parts = []
    total = 0.0
    for col in columns:
        idx = find_column(t, col)
        x = parse_number(_cell(row, idx))
        if x is None:
            raise ToolError(f"value {_cell(row, idx)!r} in column {t.header[idx]!r} is not numeric")
        parts.append(f"{t.header[idx]}={_cell(row, idx)}")
        total += x
    return f"row {t.header[id_idx]} = {_cell(row, id_idx)}: {' + '.join(parts)} = {fmt(total)}"


def csv_update(ws, path, id_value, column, value, id_column=None, output_path=None):
    t = load_table(ws, path)
    id_idx = id_column_index(t, id_column)
    col_idx = find_column(t, column)
    rows = matching_rows(t, id_idx, id_value)
    if not rows:
        raise ToolError(f"no row with {t.header[id_idx]} = {id_value!r}. Existing values: {_ids_hint(t, id_idx)}")
    old = [_cell(r, col_idx) for r in rows]
    for r in rows:
        r.set(col_idx, "" if value is None else str(value), t.delimiter)
    saved = save_table(ws, t, output_path or path)
    return (f"Updated {len(rows)} row(s) where {t.header[id_idx]} = {id_value!r}: "
            f"{t.header[col_idx]} {old} -> {value!r}. Saved {saved} ({len(t.rows)} data rows).")


OPERATORS = {
    "equals": "eq", "eq": "eq", "==": "eq", "=": "eq", "is": "eq",
    "not equals": "ne", "not_equals": "ne", "ne": "ne", "!=": "ne", "is not": "ne",
    "contains": "contains",
    "less than": "lt", "less_than": "lt", "lt": "lt", "<": "lt",
    "greater than": "gt", "greater_than": "gt", "gt": "gt", ">": "gt",
    "less equal": "le", "less_equal": "le", "le": "le", "<=": "le",
    "greater equal": "ge", "greater_equal": "ge", "ge": "ge", ">=": "ge",
}
NUMERIC_OPS = {"lt": operator.lt, "gt": operator.gt, "le": operator.le, "ge": operator.ge}


def _matches(cell, op, value):
    if op == "eq":
        return values_equal(cell, value)
    if op == "ne":
        return not values_equal(cell, value)
    if op == "contains":
        return _norm(value) in _norm(cell)
    a, b = parse_number(cell), parse_number(value)
    if a is None or b is None:
        return False
    return NUMERIC_OPS[op](a, b)


def csv_remove_rows(ws, path, column, operator_name, value, output_path=None):
    op = OPERATORS.get(str(operator_name or "equals").strip().lower().replace("_", " "),
                       OPERATORS.get(str(operator_name or "").strip().lower()))
    if op is None:
        raise ToolError("operator must be one of: equals, not_equals, contains, "
                        "less_than, greater_than, less_equal, greater_equal")
    t = load_table(ws, path)
    idx = find_column(t, column)
    kept = [r for r in t.rows if not _matches(_cell(r, idx), op, value)]
    removed = len(t.rows) - len(kept)
    t.rows = kept
    saved = save_table(ws, t, output_path or path)
    return (f"Removed {removed} row(s) where {t.header[idx]} {op} {value!r}; "
            f"{len(kept)} data rows remain. Saved {saved}.")


# ---------------------------------------------------------------------------
# calculate: safe arithmetic on numbers from earlier results
# ---------------------------------------------------------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sum": lambda *a: sum(a)}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("exponent too large")
        return _BINOPS[type(node.op)](_eval(node.left), right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ToolError("only numbers, + - * / // % **, parentheses and round/abs/min/max/sum are allowed")


def calculate(expression):
    expr = str(expression or "").replace(",", "").replace("$", "")
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval(tree)
    except ZeroDivisionError:
        raise ToolError("division by zero")
    except SyntaxError:
        raise ToolError(f"invalid expression: {expression!r}")
    return f"{expression} = {fmt(float(result))} (exact: {fmt_exact(float(result))})"


# ---------------------------------------------------------------------------
# csv_profile: data overview for programming tasks (what irregularities exist)
# ---------------------------------------------------------------------------

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INT = re.compile(r"^[+-]?\d+$")
_DEC = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)$")


def _kind(value):
    v = value.strip()
    if not v:
        return "empty"
    if _DATE.match(v):
        try:
            import datetime as _dt
            _dt.date.fromisoformat(v)
            return "date"
        except ValueError:
            return "invalid-date"
    if _INT.match(v):
        return "integer"
    if _DEC.match(v):
        return "decimal"
    return "text"


def csv_profile(ws, path, max_examples=4):
    target = ws.resolve(path)
    if not target.is_file():
        raise ToolError(f"file not found: {path}")
    with open(target, encoding="utf-8", errors="replace", newline="") as f:
        text = f.read()
    lines = text.splitlines()
    blank = sum(1 for l in lines if not l.strip())
    records = list(csv.reader(io.StringIO(text)))
    header = records[0] if records else []
    data = [r for r in records[1:] if any(c.strip() for c in r)]
    widths = {}
    for r in data:
        widths[len(r)] = widths.get(len(r), 0) + 1
    out = [f"{ws.rel(target)}: {len(lines)} lines, {len(data)} non-blank data records, {blank} blank lines",
           f"header: {header}",
           "fields per record: " + ", ".join(f"{k} fields: {v}" for k, v in sorted(widths.items()))]
    odd = [r for r in data if len(r) != len(header)][:max_examples]
    if odd:
        out.append(f"examples of records without {len(header)} fields: {odd}")
    for i, col in enumerate(header):
        kinds, examples, spaced = {}, {}, 0
        values = {}
        for r in data:
            if len(r) != len(header):
                continue
            v = r[i]
            if v != v.strip():
                spaced += 1
            k = _kind(v)
            kinds[k] = kinds.get(k, 0) + 1
            examples.setdefault(k, [])
            if len(examples[k]) < max_examples and v not in examples[k]:
                examples[k].append(v)
            if len(values) <= 60:
                values.setdefault(v.strip().lower(), set()).add(v)
        main_kind = max(kinds, key=kinds.get) if kinds else "empty"
        line = f"column {col!r}: " + ", ".join(f"{k}={n}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
        unusual = {k: ex for k, ex in examples.items() if k != main_kind}
        if unusual:
            line += f"; unusual values: {unusual}"
        if spaced:
            line += f"; {spaced} values have leading/trailing spaces"
        if main_kind in ("decimal", "integer"):
            decimals = sorted({len(v.strip().split(".")[1]) if "." in v else 0
                               for r in data if len(r) == len(header) and _kind(r[i]) in ("decimal", "integer")
                               for v in [r[i]]})
            negatives = sum(1 for r in data if len(r) == len(header) and r[i].strip().startswith("-"))
            line += f"; digits after the point: {decimals}; negative values: {negatives}"
        if main_kind == "text" and len(values) <= 60:
            variants = {k: v for k, v in values.items() if len(v) > 1}
            line += f"; {len(values)} distinct values (case-insensitive)"
            if variants:
                shown = {k: sorted(v)[:4] + ([f"... {len(v)} spellings"] if len(v) > 4 else [])
                         for k, v in list(variants.items())[:3]}
                line += (f"; {len(variants)} values appear with different case/spacing, e.g. {shown}")
        out.append(line)
    return "\n".join(out)
