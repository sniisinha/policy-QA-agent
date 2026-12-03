"""File agent: natural-language request -> tool calls on the workspace -> JSON result.

Usage: python3 agent.py "<prompt>" [session_id]   (the current directory is the workspace)
Prints exactly one JSON object {"status": ..., "message": ...} to stdout.
Calls with the same session_id continue the same conversation (see sessions.py).
"""

import json
import os
import re
import sys
import time

import csv_tools
import exec_tools
import sessions
from llm_client import CallLimitError, ContextLengthError, chat
from prompts import LONG_TASK_PROMPT, LONG_TOOLS, SYSTEM_PROMPT, TOOLS
from tools import SCRATCH_DIR as SCRATCH, ToolError, Workspace, remove_scratch, snapshot

TIME_BUDGET = 160    # seconds; Checkpoint 1/2 tasks are killed at 180
MAX_STEPS = 15
# Checkpoint 3 long tasks (programming/debugging) have 300 s and up to 120 model calls.
LONG_TIME_BUDGET = int(os.environ.get("AGENT_LONG_BUDGET", "270"))
LONG_MAX_STEPS = 100
LONG_READ_CAP = 20_000      # characters per read_file call in long tasks
DEADLINE_WARNING = 50       # seconds left when a missing deliverable triggers a warning
CONTEXT_TOKENS = 40_960     # model context window (prompt + output)
PROMPT_TOKEN_TARGET = 26_000
KEEP_RECENT_RESULTS = 6
LONG_MAX_OUTPUT = 4096      # tokens per reply in long tasks (a whole program fits)
# Qwen3's recommended non-thinking sampling; greedy decoding can loop endlessly on
# long generations. Checkpoint 1/2 tasks keep temperature 0 (deterministic).
LONG_SAMPLING = {"top_p": 0.8, "top_k": 20, "min_p": 0}
LONG_TEMPERATURE = 0.7
DEBUG = os.environ.get("AGENT_DEBUG") == "1"
TRACE = os.environ.get("AGENT_TRACE")  # optional path: append every raw model reply (debugging)

# Tools whose results the model must see before acting on them.
OBSERVE_TOOLS = {"read_file", "list_files", "csv_info", "csv_aggregate", "csv_row_sum", "calculate",
                 "search_files", "run_python"}
# Tools that change the workspace (or end the turn).
ACTION_TOOLS = {"write_file", "delete_file", "copy_file", "csv_update", "csv_remove_rows", "finish",
                "edit_file"}
MAX_REVIEWS = 1
REVIEW_NOTE = """

Before finishing, check the file you just wrote against the request:
\"\"\"{prompt}\"\"\"
1. Every item the request asks you to mention or cover is stated explicitly, with the specific figures from the sources.
2. Every length and format limit in the request is met (see the word/line count above).
3. Every statement is directly supported by the sources: no derived numbers, interpretations or filler, and planned or future items are not reported as done.
If anything is missing or wrong, call write_file again with a corrected version; otherwise call finish."""

PATH_TOKEN = re.compile(r"[\w][\w./-]*\.[A-Za-z0-9]+")
KNOWN_TOOLS = {t["function"]["name"] for t in TOOLS}
TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.DOTALL)
_DECODER = json.JSONDecoder(strict=False)   # tolerates raw newlines inside strings


def loads_lenient(text):
    """Parse the first JSON object in text, ignoring anything after it (the model
    sometimes adds an extra closing brace)."""
    text = text.strip()
    try:
        return json.loads(text, strict=False)
    except ValueError:
        obj, _ = _DECODER.raw_decode(text)
        return obj
THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL)


def log(*args):
    print("[agent]", *args, file=sys.stderr)


def debug(*args):
    if DEBUG:
        log(*args)


def mentioned_files(prompt, ws):
    """Existing workspace files whose paths appear literally in the prompt."""
    found = set()
    for token in PATH_TOKEN.findall(prompt):
        token = token.rstrip(".")
        try:
            target = ws.resolve(token)
        except ToolError:
            continue
        if target.is_file():
            found.add(ws.rel(target))
    return found


def parse_tool_calls(reply):
    """Return [(id, name, raw_arguments)] from structured tool_calls, or
    from <tool_call> tags in the text when the server's parser missed them."""
    calls = []
    for i, tc in enumerate(reply.get("tool_calls") or []):
        fn = tc.get("function") or {}
        calls.append((tc.get("id") or f"call_{i}", fn.get("name"), fn.get("arguments") or "{}"))
    if calls:
        return calls
    content = reply.get("content") or ""
    blobs = [part.split("</tool_call>")[0] for part in content.split("<tool_call>")[1:]]
    if not blobs:
        # A bare JSON tool call as the whole reply, possibly inside ``` fences.
        bare = re.sub(r"^```(?:json)?\s*|\s*```$", "", THINK_TAG.sub("", content).strip())
        if bare.startswith("{") and bare.endswith("}"):
            blobs = [bare]
    for i, blob in enumerate(blobs):
        try:
            obj = loads_lenient(blob)
        except ValueError:
            continue
        if not isinstance(obj, dict) or obj.get("name") not in KNOWN_TOOLS:
            continue
        args = obj.get("arguments", obj.get("parameters", {}))
        calls.append((f"call_text_{i}", obj.get("name"),
                      args if isinstance(args, str) else json.dumps(args)))
    return calls


TOOL_HANDLERS = {
    "list_files": lambda ws, a: ws.list_files(a.get("path", ".")),
    "read_file": lambda ws, a: ws.read_file(a.get("path"), a.get("offset"), a.get("limit")),
    "search_files": lambda ws, a: ws.search_files(
        a.get("pattern"), a.get("path", "."), bool(a.get("regex")), bool(a.get("ignore_case")),
        a.get("context", 0)),
    "edit_file": lambda ws, a: ws.edit_file(a.get("path"), a.get("old"), a.get("new", ""),
                                            bool(a.get("replace_all"))),
    "run_python": lambda ws, a: exec_tools.run_python(ws, a.get("args"), a.get("stdin")),
    "write_file": lambda ws, a: ws.write_file(a.get("path"), a.get("content", "")),
    "delete_file": lambda ws, a: ws.delete_file(a.get("path")),
    "copy_file": lambda ws, a: ws.copy_file(a.get("source"), a.get("destination")),
    "csv_info": lambda ws, a: csv_tools.csv_info(ws, a.get("path")),
    "csv_aggregate": lambda ws, a: csv_tools.csv_aggregate(
        ws, a.get("path"), a.get("column"), a.get("operation"),
        a.get("where_column"), a.get("where_value")),
    "csv_row_sum": lambda ws, a: csv_tools.csv_row_sum(
        ws, a.get("path"), a.get("id_value"), a.get("columns"), a.get("id_column")),
    "csv_update": lambda ws, a: csv_tools.csv_update(
        ws, a.get("path"), a.get("id_value"), a.get("column"), a.get("value"),
        a.get("id_column"), a.get("output_path")),
    "csv_remove_rows": lambda ws, a: csv_tools.csv_remove_rows(
        ws, a.get("path"), a.get("column"), a.get("operator"), a.get("value"),
        a.get("output_path")),
    "calculate": lambda ws, a: csv_tools.calculate(a.get("expression")),
}


def run_tool(ws, name, args):
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise ToolError(f"unknown tool: {name}")
    return handler(ws, args)


def check_finish(ws, mentioned, actions, nudged):
    """Return a rejection message if a 'success' finish looks premature, else None.
    Each kind of nudge is used at most once so the agent can never loop forever."""
    if actions == 0 and "no_action" not in nudged:
        nudged.add("no_action")
        return ("Not finished: you have not used any tool in this turn. If the request needs "
                "file data, use the tools now (files may have changed since earlier turns). "
                "If the answer is already established earlier in this conversation, or the "
                "request refers to something not established in this conversation, call "
                "finish again.")
    untouched = sorted(mentioned - ws.read_paths - ws.changed_paths)
    if untouched and "unread" not in nudged:
        nudged.add("unread")
        return ("Not finished: the request mentions " + ", ".join(untouched) +
                " but you have not read it. If it is a source you need, read it now "
                "(and if you are writing a summary, rewrite it using ALL sources). "
                "Then call finish again.")
    return None


# ---------------------------------------------------------------------------
# Checkpoint 3: long tasks
# ---------------------------------------------------------------------------

REPORT_KEY = re.compile(r"^\s*\d+\.\s+`([A-Za-z_]\w*)`\s*[-\u2013\u2014:]+\s*(.*)$", re.MULTILINE)
INT_HINT = re.compile(r"\b(count|counts|number of|how many|integer|ms|milliseconds?|seconds?|"
                      r"duration|attempts?|retries|retry count|port|status code|size|depth|length|"
                      r"amount|cents|bytes|latency|quantity|qty|total)\b", re.I)


def detect_long_task(prompt, root):
    """Programming/debugging tasks (Checkpoint 3): a long prompt that asks for a program
    or a JSON report, or works on logs. Decided from the prompt alone, so a TASK.md in a
    Checkpoint 1/2 workspace cannot switch on the longer 270 s budget (their limit is 180 s)."""
    return len(prompt) > 1000 and bool(re.search(r"`[\w./-]+\.(py|json)`|\blogs/", prompt))


def deliverables(prompt):
    """(report_path, required_keys, key_descriptions, placeholders, program_paths)."""
    report = None
    m = re.search(r"`([\w./-]+\.json)`", prompt)
    keys, descriptions = [], {}
    for key, desc in REPORT_KEY.findall(prompt):
        if key not in descriptions:
            keys.append(key)
            descriptions[key] = desc
    if m and keys:
        report = m.group(1)
    placeholders = set()
    for block in re.findall(r"```json(.*?)```", prompt, re.S):
        placeholders.update(re.findall(r'"\w+":\s*"([^"]+)"', block))
    programs = []
    for name in re.findall(r"`([\w./-]+\.py)`", prompt):
        if name not in programs and re.search(r"(implement|write)[^\n]*`" + re.escape(name) + "`", prompt, re.I):
            programs.append(name)
    return report, keys, descriptions, placeholders, programs


def check_report(ws, path, keys, descriptions, placeholders):
    try:
        target = ws.resolve(path)
    except ToolError as e:
        return [str(e)]
    if not target.is_file():
        return [f"{path} does not exist yet. Write it with write_file."]
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as e:
        return [f"{path} is not valid JSON ({e})."]
    if not isinstance(data, dict):
        return [f"{path} must contain one JSON object."]
    problems = []
    missing = [k for k in keys if k not in data]
    extra = [k for k in data if k not in keys]
    if missing:
        problems.append("missing keys: " + ", ".join(missing))
    if extra:
        problems.append("keys that are not in the required list (remove them): " + ", ".join(extra))
    for k in keys:
        if k not in data:
            continue
        v = data[k]
        if v is None or (isinstance(v, str) and (not v.strip() or v.strip().lower() in
                                                 ("unknown", "n/a", "null", "none", "todo", "tbd"))):
            problems.append(f"{k} has no real value yet ({v!r}); find it in the logs")
        elif isinstance(v, str) and v in placeholders and re.search(r"0{3,}|^Name$|^placeholder", v, re.I):
            problems.append(f"{k} still has the example placeholder value {v!r}")
        elif isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()) and INT_HINT.search(descriptions.get(k, "")):
            problems.append(f"{k} looks like a count/number: use a JSON integer ({v.strip()}), not a string")
        elif isinstance(v, (dict, list)):
            problems.append(f"{k} must be a single string or integer, not {type(v).__name__}")
        elif (isinstance(v, str) and re.search(r"\s", v.strip())
              and re.search(r"(resource|lock|sku|_ip$|span|_id$|worker|hold)", k, re.I)
              and len(re.findall(r"[A-Za-z]+[-_.][\w.-]*\d[\w.-]*", v)) == 1):
            token = re.findall(r"[A-Za-z]+[-_.][\w.-]*\d[\w.-]*", v)[0]
            problems.append(f"{k} should be just the identifier as it appears in the logs ({token!r}), "
                            f"without extra words: {v!r}")
        elif (isinstance(v, str) and re.search(r":\d+\)?$", v.strip())
              and re.search(r"without (the )?line number", descriptions.get(k, ""), re.I)):
            problems.append(f"{k} must not include the line number: use {re.sub(r':[0-9]+[)]?$', '', v.strip())!r}")
    return problems


ID_LIKE = re.compile(r"^[A-Za-z]+[-_][\w-]*\d[\w-]*$")
VICTIM = re.compile(r"expired|timed out|timeout|waiting|wait_ms|no progress|gave up|giving up", re.I)


def _corpus(ws, exclude):
    """(relative path, line number, text) for every text line in the workspace inputs."""
    lines = []
    for d, _, names in os.walk(ws.root):
        if SCRATCH in d:
            continue
        for n in names:
            p = os.path.join(d, n)
            rel = ws.rel(p)
            if rel in exclude or os.path.getsize(p) > 5_000_000:
                continue
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    for i, line in enumerate(f, 1):
                        lines.append((rel, i, line.rstrip("\n")))
            except OSError:
                continue
    return lines


TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?")
LEVEL = re.compile(r"\b(WARN|WARNING|ERROR|FATAL|CRITICAL|SEVERE)\b")


def _fmt(lines, n=6):
    return "\n".join(f"  {c[0]}:{c[1]}: {c[2][:220]}" for c in lines[:n])


def _incident_window(with_ids, ids):
    """WARN/ERROR lines mentioning the request's identifiers, from 5 minutes before the
    request's own lines up to its last line, sorted by time."""
    from datetime import datetime, timedelta

    def _t(x):
        return datetime.fromisoformat(x.replace(" ", "T")[:19])
    stamped = [(c, TIMESTAMP.search(c[2])) for c in with_ids]
    stamped = [(c, _t(m.group(0)), m.group(0)) for c, m in stamped if m]
    if not stamped:
        return []
    anchor = [t for c, t, _ in stamped if any(i in c[2] for i in ids[:3])] or [t for _, t, _ in stamped]
    lo, hi = min(anchor) - timedelta(minutes=5), max(anchor)
    return [c for c, t, raw in sorted(stamped, key=lambda x: x[2])
            if lo <= t <= hi and LEVEL.search(c[2])]


def _field_problem(key, value, with_ids, ids):
    """A numeric key named like a log field (gateway_latency_ms ~ latency_ms=, queue_depth ~
    queue_depth=) must equal that field's value on one of the request's own lines."""
    parts = key.lower().split("_")
    for n in range(len(parts), 0, -1):
        name = "_".join(parts[-n:])
        if len(name) < 4:
            continue
        rx = re.compile(r"(?<![\w-])" + re.escape(name) + r"\s*[=:]\s*\"?(-?\d+)\b", re.I)
        found = [(c, m.group(1)) for c in with_ids for m in rx.finditer(c[2])]
        if not found:
            continue
        if any(int(x) == value for _, x in found):
            return None
        return (f"{key} = {value} does not match the `{name}=` field on this request's lines "
                f"({', '.join(ids)}):\n" + _fmt([c for c, _ in found])
                + "\nCopy the number from the line that belongs to this request.")
    return None


def verify_report(ws, path, keys, show_window=False, descriptions=None):
    """Evidence checks of a report's values against the workspace's log/input files:
    every value must appear verbatim; numbers and timestamps must come from a line that
    carries one of the report's own identifiers; a root cause must not be a mere victim.
    With show_window, also list the warnings/errors around the request (for the root cause)."""
    try:
        data = json.loads(ws.resolve(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, ToolError):
        return []
    corpus = _corpus(ws, {path, "TASK.md"})
    ids = [v for v in data.values() if isinstance(v, str) and ID_LIKE.match(v)]
    with_ids = [c for c in corpus if any(i in c[2] for i in ids)]
    window = _incident_window(with_ids, ids) if ids else []
    problems = []
    for k in keys:
        v = data.get(k)
        if v is None or isinstance(v, (dict, list, bool)):
            continue
        text = str(v)
        if isinstance(v, int):
            rx = re.compile(r"(?:(?<=[=:])|(?<=: )|(?<=\s)|^)" + re.escape(text) + r"(?![\w.:-])")
            hits = [c for c in corpus if rx.search(c[2])]
        else:
            hits = [c for c in corpus if text in c[2]]
        about = k + " " + (descriptions or {}).get(k, "")
        if isinstance(v, str) and (ws.root / text).is_file() and not text.endswith(".py"):
            if re.search(r"source|stack|code|module", about, re.I) and not re.search(r"\blog\b", k, re.I):
                problems.append(f"{k} = {v!r} is the name of a log file, but {k} asks for the source code path "
                                "printed inside a log line (in the stack trace, e.g. `at Class.method "
                                "(dir/file.py:123)` gives `dir/file.py`). Search the logs for it.")
                continue
            if not hits:
                continue
        if not hits:
            hint = ""
            if re.search(r"path|file|source", k, re.I):
                hint = " A source path usually appears in a stack-trace line such as `at Class.method (dir/file.py:123)`."
            problems.append(f"{k} = {v!r} does not appear anywhere in the input files. Copy the value exactly "
                            f"from a log line (never reconstruct or shorten it).{hint}")
            continue
        if ids and (isinstance(v, int) or TIMESTAMP.match(text)):
            own = [c for c in hits if any(i in c[2] for i in ids if i != text)]
            if not own:
                files = {c[0] for c in hits}
                candidates = [c for c in with_ids if c[0] in files]
                problems.append(f"{k} = {v!r} only appears on lines that do not mention any identifier of this "
                                f"request ({', '.join(ids)}), e.g. {hits[0][0]}:{hits[0][1]}. It belongs to a "
                                "different request. Lines in the same log that DO mention this request:\n"
                                + _fmt(candidates))
        if isinstance(v, int) and ids:
            field = _field_problem(k, v, with_ids, ids)
            if field:
                problems.append(field)
        if (isinstance(v, str) and re.search(r"root|cause", k, re.I)
                and re.fullmatch(r"[A-Za-z_][\w.$]*", v) and not ID_LIKE.match(v)):
            mentions = [c for c in window if text in c[2]]
            if mentions and all(VICTIM.search(c[2]) for c in mentions):
                problems.append(f"{k} = {v!r} only reports symptoms (expired / timed out / waiting):\n"
                                + _fmt(mentions, 3) + "\nIt is a victim, not the cause. Find the component whose "
                                "errors started EARLIER on the same worker or resource.")
    if show_window and window and any(re.search(r"root|cause", k, re.I) for k in keys):
        problems.append("CONFIRM THE ROOT CAUSE. These are the warnings/errors mentioning this request's "
                        "identifiers in the 5 minutes before it failed, earliest first:\n" + _fmt(window, 14)
                        + "\nThe root cause is the component whose problem began FIRST and led to the later "
                        "timeouts/expiries. If REPORT.json names a different component (or the related "
                        "first-error time / source / resource), correct it; then call finish.")
    return problems


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10}
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")


def _num(x):
    return int(x) if x.isdigit() else _NUM_WORDS.get(x.lower())


def limit_problems(prompt, content):
    """Explicit length/format limits in a summary request, checked by counting."""
    problems = []
    words = len(content.split())
    for m in re.finditer(r"\b(no more than|at most|up to|maximum of|max(?:imum)?|within|under|fewer than|"
                         r"less than|below)\s+(\d+)\s+words", prompt, re.I):
        limit = int(m.group(2)) - (1 if m.group(1).lower() in ("under", "fewer than", "less than", "below") else 0)
        if words > limit:
            target = max(10, int(limit * 0.8))
            problems.append(f"the file has {words} words but the request says {m.group(0)!r}: remove at least "
                            f"{words - target} words (aim for about {target} words; drop minor details, keep "
                            "the facts the request asks for)")
    for m in re.finditer(r"\b(\d+)\s+words\s+or\s+(fewer|less)\b", prompt, re.I):
        if words > int(m.group(1)):
            problems.append(f"the file has {words} words but the request says {m.group(0)!r}")
    m = re.search(r"\b(?:exactly\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+bullet", prompt, re.I)
    if m and _num(m.group(1)):
        n = sum(1 for line in content.splitlines() if _BULLET.match(line))
        if n != _num(m.group(1)):
            problems.append(f"the file has {n} bullet points but the request asks for {m.group(0)!r}")
    m = re.search(r"\b(\d+|one|two|three|four|five|six)[- ]sentences?\b", prompt, re.I)
    if m and _num(m.group(1)) and not _BULLET.search(content):
        text = re.sub(r"\b(Dr|Mr|Mrs|Ms|St|Inc|Ltd|Co|vs|etc|e\.g|i\.e|approx|No)\.", r"\1", content.strip())
        n = len([x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()])
        if n != _num(m.group(1)):
            problems.append(f"the file has about {n} sentences but the request asks for {m.group(0)!r}")
    return problems


REVIEWER_PROMPT = """You check a summary written for a request. Be strict and specific.

REQUEST:
{prompt}

SOURCE FILES:
{sources}

SUMMARY TO CHECK:
{draft}

List the problems, one per line, starting each line with "- ":
1. For EACH item the request says to mention, include or cover: does the summary state it explicitly, with the specific figures from the sources? For a comparison such as "X versus Y", both values must be given. Name the missing figure.
2. Any statement that is not supported by the sources, or that reports a planned / future / follow-up item as already done.
Do not complain about style or length. If there are no problems, reply with exactly: OK"""


def review_summary(prompt, ws, draft, remaining):
    """One independent model call that checks a summary against the request and the
    sources it was written from. Returns a bullet list of problems, or "" if none."""
    if remaining < 40:
        return ""
    sources = []
    for rel in sorted(ws.read_paths):
        try:
            text = ws.resolve(rel).read_text(encoding="utf-8", errors="replace")
        except (OSError, ToolError):
            continue
        sources.append(f"--- {rel} ---\n{text[:20000]}")
    body = REVIEWER_PROMPT.format(prompt=prompt, sources="\n".join(sources)[:60000], draft=draft)
    try:
        reply = chat([{"role": "user", "content": body}], max_tokens=600, timeout=min(45, remaining - 20))
    except (RuntimeError, CallLimitError) as e:
        log("reviewer call failed:", e)
        return ""
    text = THINK_TAG.sub("", reply.get("content") or "").strip()
    debug("  reviewer:", text[:400])
    if not text or text.upper().startswith("OK") or not re.search(r"^\s*-\s+\S", text, re.M):
        return ""
    return "\n".join(line for line in text.splitlines() if line.strip().startswith("-"))[:1500]


def check_program(ws, path, dirty):
    try:
        target = ws.resolve(path)
    except ToolError as e:
        return [str(e)]
    if not target.is_file():
        return [f"{path} does not exist yet. Write it with write_file."]
    problems = []
    try:
        compile(target.read_text(encoding="utf-8"), path, "exec")
    except SyntaxError as e:
        problems.append(f"{path} has a syntax error: line {e.lineno}: {e.msg}")
    if dirty:
        problems.append(f"{path} changed since you last ran it. Run the example command of every "
                        "requirement with run_python and check the outputs.")
    return problems


CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
REQUIREMENT = re.compile(r"^\s*(\d+)\.\s+\*\*(.+?)\*\*", re.MULTILINE)


def requirement_list(prompt):
    return [f"{n}. {title.replace('`', '')}" for n, title in REQUIREMENT.findall(prompt)]


def syntax_feedback(ws, path):
    try:
        target = ws.resolve(path)
        source = target.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        return " Syntax check: OK."
    except SyntaxError as e:
        lines = source.splitlines()
        lo, hi = max(1, (e.lineno or 1) - 3), min(len(lines), (e.lineno or 1) + 3)
        snippet = "\n".join(f"{n:4d}| {lines[n - 1]}" for n in range(lo, hi + 1))
        return (f"\nSYNTAX ERROR in {path} line {e.lineno}: {e.msg}. The file cannot run until this is "
                f"fixed. Lines {lo}-{hi}:\n{snippet}")
    except (OSError, ToolError, UnicodeDecodeError):
        return ""


def initial_observations(ws, prompt):
    """Programming tasks: profile the data files named in the prompt before the first
    model step, so the model sees their irregularities without having to look."""
    msgs = []
    names = []
    for name in re.findall(r"`([\w./-]+\.csv)`", prompt):
        if name not in names:
            names.append(name)
    for i, name in enumerate(names[:3]):
        try:
            if not ws.resolve(name).is_file():
                continue
            preview = ws.read_file(name, 1, 8)
            profile = csv_tools.csv_profile(ws, name)
        except (ToolError, OSError):
            continue
        cid = f"auto_profile_{i}"
        msgs.append({"role": "assistant", "content": "First I will look at the data file.",
                     "tool_calls": [{"id": cid, "type": "function",
                                     "function": {"name": "read_file",
                                                  "arguments": json.dumps({"path": name, "offset": 1, "limit": 8})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid,
                     "content": preview + "\n\nPROFILE OF THE WHOLE FILE (irregularities to handle):\n" + profile})
    return msgs


def estimate_tokens(messages):
    # Roughly 3 characters per token for logs/code/JSON (conservative).
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 3


def compact(messages, meta, target, keep_recent):
    """Replace old, large tool results (and long arguments of old write calls)
    with short stubs, oldest first, until the conversation fits `target` tokens."""
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    cutoff = tool_idx[-keep_recent] if keep_recent and len(tool_idx) > keep_recent else (
        0 if keep_recent else len(messages))
    for i, m in enumerate(messages[:cutoff]):
        if estimate_tokens(messages) <= target:
            break
        if m.get("role") == "tool" and len(m.get("content") or "") > 300:
            name, brief = meta.get(m.get("tool_call_id"), ("tool", ""))
            m["content"] = (f"[Old result of {name}({brief}) removed to save context. "
                            "Re-run the tool if you need it again.]")
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc["function"]
                if len(fn.get("arguments") or "") > 600:
                    try:
                        args = json.loads(fn["arguments"])
                    except ValueError:
                        args = {}
                    for k, v in list(args.items()):
                        if isinstance(v, str) and len(v) > 200:
                            args[k] = f"[{len(v)} characters omitted]"
                    fn["arguments"] = json.dumps(args)
    return messages


def brief_args(args):
    parts = []
    for k, v in args.items():
        v = v if isinstance(v, str) else json.dumps(v)
        parts.append(f"{k}={v[:60]}")
    return ", ".join(parts)[:160]


def run(prompt, history, steps):
    """Run one turn. `history` is the replayed session; executed tool calls are
    appended to `steps` (so they are saved even if the turn fails)."""
    start = time.monotonic()
    long_task = detect_long_task(prompt, os.getcwd())
    ws = Workspace(os.getcwd(), read_cap=LONG_READ_CAP) if long_task else Workspace(os.getcwd())
    mentioned = mentioned_files(prompt, ws)
    debug("mentioned files:", sorted(mentioned), "long task:", long_task)

    budget, max_steps = (LONG_TIME_BUDGET, LONG_MAX_STEPS) if long_task else (TIME_BUDGET, MAX_STEPS)
    tools = LONG_TOOLS if long_task else TOOLS
    system = SYSTEM_PROMPT + (LONG_TASK_PROMPT if long_task else "")
    report, report_keys, key_desc, placeholders, programs = deliverables(prompt) if long_task else (None, [], {}, set(), [])
    debug("deliverables:", report, report_keys, programs)

    messages = ([{"role": "system", "content": system}] + history +
                [{"role": "user", "content": prompt}])
    if long_task and programs:
        messages += initial_observations(ws, prompt)
    meta = {}            # tool_call_id -> (tool name, short args), for compaction stubs
    actions = 0
    reviews = 0
    nudged = set()
    deliverable_nudges = 0
    limit_notes = 0
    giveups = 0
    verifications = 0
    text_nudges = 0
    repeats = {}         # signature of write/edit calls -> times made
    runs_seen = set()    # (run_python call, program versions) already executed
    searches_seen = set()
    changes_seen = {}    # path -> number of writes/edits (program version)
    test_runs = set()    # distinct run_python argument lists that ran a program
    checklist_sent = False
    requirements = requirement_list(prompt) if programs else []

    def after_save_note(result):
        """First clean save: ask for a requirement-by-requirement review. Second: ask for tests."""
        nonlocal checklist_sent
        if "SYNTAX ERROR" in result or checklist_sent == "tests":
            return ""
        if not checklist_sent:
            checklist_sent = "review"
            return ("\nBefore testing, REVIEW the code against the specification. In your reply, go through "
                    "the requirements one by one: name the function that implements it, and say exactly "
                    "where each option it uses (e.g. --file, --json, --category, --from, --to) is read from "
                    "(they are in the options dict returned by parse_args, not in the positional list). "
                    "List every mismatch you find. Then send the corrected COMPLETE file in a ```python "
                    "block, or reply 'no changes needed' and start testing. Requirements:\n"
                    + "\n".join(requirements))
        checklist_sent = "tests"
        return ("\nNow test it. Run at least one command for EVERY requirement with run_python, "
                "including options placed in different positions and --file on a small CSV you create "
                "in .agent_scratch/ whose correct answers you work out by hand. Compare every output "
                "with what the specification says it must be. Requirements:\n" + "\n".join(requirements))

    def save_code_block(code):
        """Programming tasks: a ```python block in a plain reply is the program file."""
        nonlocal actions
        target = programs[0]
        result = ws.write_file(target, code) + syntax_feedback(ws, target)
        actions += 1
        changes_seen[target] = changes_seen.get(target, 0) + 1
        dirty[target] = True
        result += after_save_note(result)
        steps.append(sessions.make_step("write_file", {"path": target, "content": code}, result))
        return result
    dirty = {p: False for p in programs}   # program changed since it was last run?

    def deliverable_problems():
        problems = []
        if report:
            problems += check_report(ws, report, report_keys, key_desc, placeholders)
        for p in programs:
            problems += check_program(ws, p, dirty.get(p))
        return problems

    def adopt_report(text):
        """The model sometimes answers with the corrected report as text instead of writing
        it. If the text holds a JSON object with exactly the required keys that differs from
        the file, save it to the report. Returns True when the file was updated."""
        if not (report and text and "{" in text):
            return False
        i = text.find("{")
        try:
            obj, _ = json.JSONDecoder(strict=False).raw_decode(text[i:])
        except ValueError:
            return False
        if not isinstance(obj, dict) or set(obj) != set(report_keys):
            return False
        try:
            target = ws.resolve(report)
        except ToolError:
            return False
        try:
            if target.is_file() and json.loads(target.read_text(encoding="utf-8")) == obj:
                return False
        except (ValueError, OSError):
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({k: obj[k] for k in report_keys}, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        ws.changed_paths.add(report)
        log(f"saved the report JSON from the model's reply to {report}")
        return True

    def wrap_up(reason):
        """Out of time/steps/calls: success only if the deliverable is complete."""
        if long_task and (report or programs):
            problems = deliverable_problems()
            done = [p for p in ([report] if report else []) + programs if os.path.isfile(p)]
            if done and not [q for q in problems if "does not exist" in q or "not valid JSON" in q
                             or "syntax error" in q]:
                return "success", f"Wrote {', '.join(done)} ({reason})."
        return "error", reason

    for step in range(max_steps):
        remaining = budget - (time.monotonic() - start)
        if remaining < 5:
            return wrap_up("Ran out of time before finishing the task.")
        if (long_task and remaining < DEADLINE_WARNING and "deadline" not in nudged
                and (report or programs)):
            missing = deliverable_problems()
            if missing:
                nudged.add("deadline")
                messages.append({"role": "user", "content":
                                 "TIME IS ALMOST UP. Immediately write the deliverable with your best "
                                 "current values (write_file), then call finish. Open problems: "
                                 + "; ".join(missing[:6])})

        if estimate_tokens(messages) > PROMPT_TOKEN_TARGET:
            compact(messages, meta, PROMPT_TOKEN_TARGET, KEEP_RECENT_RESULTS)
        cap = LONG_MAX_OUTPUT if long_task else 8192
        max_tokens = max(1024, min(cap, CONTEXT_TOKENS - estimate_tokens(messages) - 2000))
        sample = dict(temperature=LONG_TEMPERATURE, sampling=LONG_SAMPLING) if long_task else {}
        try:
            reply = chat(messages, tools=tools, max_tokens=max_tokens, timeout=min(120, remaining), **sample)
        except ContextLengthError:
            log("context overflow; compacting harder")
            compact(messages, meta, PROMPT_TOKEN_TARGET // 2, 2)
            reply = chat(messages, tools=tools, max_tokens=min(4096, max_tokens),
                         timeout=min(120, remaining), **sample)
        except CallLimitError as e:
            return wrap_up(f"Stopped: {e}.")
        except RuntimeError as e:
            if not long_task:
                raise
            # A busy shared server (429/5xx/connection errors) usually recovers within a
            # minute or two: keep retrying while time remains, then keep whatever exists.
            log("model call failed:", e)
            left = budget - (time.monotonic() - start)
            if left > 40 and re.search(r"HTTP (429|5\d\d)|connection error|timed out|busy|Bad request",
                                       str(e), re.I):
                time.sleep(min(10, left - 35))
                continue
            return wrap_up(f"Stopped: model endpoint error ({e}).")
        content = THINK_TAG.sub("", reply.get("content") or "").strip()
        calls = parse_tool_calls(reply)
        if TRACE:
            with open(TRACE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "reply": reply}, ensure_ascii=False) + "\n")
        debug(f"step {step} ({time.monotonic() - start:.0f}s, ~{estimate_tokens(messages)} tok): "
              f"content={content[:200]!r} calls={[(c[1], c[2][:200]) for c in calls]}")

        blocks = [b for b in CODE_BLOCK.findall(content) if len(b) > 200] if (long_task and programs) else []
        pending_note = None
        if blocks and not any(c[1] in ("write_file", "edit_file") for c in calls):
            result = save_code_block(blocks[-1])
            debug("  code block saved ->", result[:200])
            if not calls:
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": f"[harness] {result}"})
                continue
            pending_note = f"[harness] {result}"

        if not calls and "<tool_call>" in content and "bad_call" not in nudged:
            nudged.add("bad_call")
            messages.append({"role": "assistant", "content": content[:2000]})
            messages.append({"role": "user", "content":
                             "Your tool call could not be parsed (invalid JSON). Call the tool again "
                             "using the normal tool-call format with valid JSON arguments."})
            continue

        if not calls and long_task and programs and checklist_sent == "review" and not blocks:
            checklist_sent = "tests"
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": after_save_note("") or
                             "Now run a test command for every requirement with run_python."})
            continue

        if not calls:
            if long_task:
                # Long tasks: plain text is usually the model thinking aloud. Keep it
                # working until the deliverable passes its checks.
                if adopt_report(content) and text_nudges < 4:
                    text_nudges += 1
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content":
                                     f"[harness] Saved the JSON from your reply to {report}. Call finish "
                                     "(tools only) to complete the task."})
                    continue
                problems = deliverable_problems()
                if (problems or actions == 0) and text_nudges < 4:
                    text_nudges += 1
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content":
                                     "Continue the task by calling tools. "
                                     + ("Still open: " + "; ".join(problems[:6]) + ". " if problems else "")
                                     + "Call finish when the deliverable is complete."})
                    continue
                return ("success", content.replace("**", "")[:2000] or "Done.") if not problems else wrap_up(
                    "Stopped without completing the deliverable.")
            # Plain-text reply. After real work it is the final answer; before any work,
            # remind the model once. The reminder repeats the request verbatim so it can
            # never be mistaken for a new (vague) request.
            if actions > 0 and content:
                return "success", content.replace("**", "")
            if "plain_text" not in nudged:
                nudged.add("plain_text")
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content":
                                 "Reminder: you must complete this request with the tools, then "
                                 f"call the finish tool:\n{prompt}"})
                continue
            return ("success", content.replace("**", "")) if content else ("error", "The model gave no answer.")

        # Echo the calls back as valid JSON: the server re-parses the arguments of
        # assistant messages, and the model's raw text may contain stray braces.
        def _normalized(raw):
            try:
                obj = loads_lenient(raw) if raw and raw.strip() else {}
                return json.dumps(obj if isinstance(obj, dict) else {}, ensure_ascii=False)
            except ValueError:
                return "{}"
        calls = [(cid, name, raw if _normalized(raw) == "{}" and raw.strip() not in ("", "{}") else _normalized(raw))
                 for cid, name, raw in calls]
        messages.append({
            "role": "assistant",
            "content": TOOL_CALL_TAG.sub("", content).strip(),
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": name, "arguments": _normalized(raw)}}
                           for cid, name, raw in calls],
        })

        finish = None
        # Once a call in this batch produces information the model has not seen yet
        # (file contents, or a summary that needs review), later actions in the same
        # batch were decided blindly; skip them so the model must decide again.
        blind = False
        for cid, name, raw in calls:
            try:
                args = loads_lenient(raw) if raw.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except ValueError as e:
                result = f"ERROR: invalid JSON arguments ({e}). Call the tool again with valid JSON."
                messages.append({"role": "tool", "tool_call_id": cid, "content": result})
                continue
            meta[cid] = (name, brief_args(args))
            if blind and name in ACTION_TOOLS:
                result = ("NOT EXECUTED: this call was made before you saw the results above. "
                          "Review those results, then call it again if it is still correct.")
                messages.append({"role": "tool", "tool_call_id": cid, "content": result})
                debug(f"  {name} skipped (blind)")
                continue
            if name == "finish":
                finish = (cid, args)
                continue
            signature = name + json.dumps(args, sort_keys=True)
            if long_task and name == "search_files":
                if signature in searches_seen:
                    result = ("You already ran this exact search; its result is above (or was summarised to "
                              "save space) and the files have not changed. Do not repeat it: use a different "
                              "pattern or `context`, or read specific lines with read_file offset/limit.")
                    messages.append({"role": "tool", "tool_call_id": cid, "content": result})
                    debug("  search_files blocked (repeat)")
                    continue
                searches_seen.add(signature)
            if long_task and name == "run_python":
                state = (signature, tuple(sorted(changes_seen.items())))
                if state in runs_seen:
                    result = ("NOT EXECUTED: you already ran this exact command and the program has not "
                              "changed since, so the output would be identical. If that output was wrong, "
                              "first explain in your reply which line of code causes it, then fix the code.")
                    messages.append({"role": "tool", "tool_call_id": cid, "content": result})
                    debug("  run_python blocked (unchanged)")
                    continue
                runs_seen.add(state)
            if long_task and name in ACTION_TOOLS:
                repeats[signature] = repeats.get(signature, 0) + 1
                if repeats[signature] > 2:
                    result = ("NOT EXECUTED: you already made this exact call twice and it did not solve "
                              "the problem. Stop repeating it. Read the latest error carefully, look at the "
                              "relevant lines with read_file, and take a different approach (for example "
                              "rewrite the whole function or the whole file with write_file).")
                    messages.append({"role": "tool", "tool_call_id": cid, "content": result})
                    debug(f"  {name} blocked (repeat)")
                    continue
            try:
                result = run_tool(ws, name, args)
                if long_task and name in ("write_file", "edit_file") and str(args.get("path", "")).endswith(".py"):
                    result += syntax_feedback(ws, args.get("path"))
                    if programs:
                        result += after_save_note(result)
                actions += 1
                target = str(args.get("path") or "").strip().lstrip("./") if name in ("write_file", "edit_file") else ""
                if target:
                    changes_seen[target] = changes_seen.get(target, 0) + 1
                if target in dirty:
                    dirty[target] = True
                if name == "run_python":
                    first = [str(x) for x in (args.get("args") or [])] if isinstance(args.get("args"), list) else str(args.get("args") or "").split()
                    first = [x for x in first if x not in ("python", "python3")][:1]
                    if first and first[0].lstrip("./") in dirty:
                        dirty[first[0].lstrip("./")] = False
                        test_runs.add(json.dumps(args.get("args")))
                if name in OBSERVE_TOOLS:
                    blind = True
                elif (name == "write_file" and ws.read_paths and not long_task
                      and not str(args.get("path", "")).lower().endswith((".py", ".json"))):
                    # Summary written from sources: deterministic limit checks every time
                    # (at most 3), plus one independent reviewer pass (replaces thinking mode).
                    limits = limit_problems(prompt, args.get("content") or "")
                    if limits and limit_notes < 3:
                        limit_notes += 1
                        blind = True
                        result += ("\nLIMIT CHECK FAILED: " + "; ".join(limits) +
                                   ". Rewrite the file with write_file so it meets the request exactly, "
                                   "keeping the key facts.")
                    elif reviews < MAX_REVIEWS:
                        reviews += 1
                        blind = True
                        critique = review_summary(prompt, ws, args.get("content") or "",
                                                  budget - (time.monotonic() - start))
                        if critique:
                            result += ("\nAn independent reviewer compared your file with the request and the "
                                       "sources and found these problems:\n" + critique +
                                       "\nRewrite the file with write_file fixing every problem (stay within the "
                                       "requested length and format), then call finish.")
                        else:
                            result += REVIEW_NOTE.format(prompt=prompt)
            except ToolError as e:
                result = f"ERROR: {e}"
            except OSError as e:
                result = f"ERROR: {e.strerror or e}"
            debug(f"  {name} -> {result[:200]!r}")
            steps.append(sessions.make_step(name, args, result.split(REVIEW_NOTE[:20])[0]))
            messages.append({"role": "tool", "tool_call_id": cid, "content": result})

        if pending_note:
            messages.append({"role": "user", "content": pending_note})

        if finish:
            cid, args = finish
            status = str(args.get("status", "success")).strip().lower()
            status = "error" if status == "error" else "success"
            message = str(args.get("message") or "").strip()
            if long_task and status == "success":
                adopt_report(message)
            rejection = check_finish(ws, mentioned, actions, nudged) if status == "success" else None
            if status == "error" and history and actions == 0 and "history_check" not in nudged:
                # A session with earlier turns: make sure the model actually looked at them
                # before saying the request is unclear (isolation errors are for NEW sessions).
                nudged.add("history_check")
                rejection = ("Check again: this conversation HAS earlier turns (shown above, before the latest "
                             "request), including the files, columns and results used there. If they establish "
                             "what the latest request refers to, use them and complete the request with the "
                             "tools. Only if they truly do not, call finish with status error again.")
            if (status == "error" and long_task and programs and giveups < 2
                    and budget - (time.monotonic() - start) > 60):
                giveups += 1
                rejection = ("Do not give up yet: there is still time. Read the function that handles the "
                             "failing command with read_file, explain in your reply which line is wrong, and "
                             "send the corrected COMPLETE file in a ```python block. Then test again.")
            if (not rejection and long_task and programs and requirements and "few_tests" not in nudged
                    and len(test_runs) < len(requirements)):
                nudged.add("few_tests")
                rejection = (f"Not finished: you ran only {len(test_runs)} different test commands, but there "
                             f"are {len(requirements)} requirements. Run a command for every requirement "
                             "(and fix what fails) before finishing:\n" + "\n".join(requirements))
            time_left = budget - (time.monotonic() - start)
            if not rejection and long_task and (deliverable_nudges < 3 or
                                                (deliverable_nudges < 6 and time_left > 45)):
                problems = deliverable_problems()
                if not problems and report and (verifications < 3 or (verifications < 5 and time_left > 45)):
                    evidence = verify_report(ws, report, report_keys, show_window=(verifications == 0),
                                             descriptions=key_desc)
                    if evidence:
                        verifications += 1
                        problems = evidence
                if problems:
                    deliverable_nudges += 1
                    rejection = ("Not finished. Fix these problems with the deliverable, then call "
                                 "finish again:\n- " + "\n- ".join(problems))
            if rejection:
                debug("  finish rejected:", rejection)
                messages.append({"role": "tool", "tool_call_id": cid, "content": rejection})
                continue
            if not message:
                message = "Done." if status == "success" else "The task could not be completed."
            return status, message

    return wrap_up("Stopped after too many steps without finishing.")


def main():
    real_stdout = sys.stdout
    sys.stdout = sys.stderr  # nothing but the final JSON may reach stdout

    if len(sys.argv) < 2 or not sys.argv[1].strip():
        status, message = "error", "No prompt was given."
    else:
        prompt = sys.argv[1]
        session = None
        history = []
        steps = []
        try:
            session = sessions.Session(sys.argv[2] if len(sys.argv) > 2 else None)
            history = sessions.render(session.load())
            log(f"session {session.id}: {len(history)} history messages")
        except Exception as e:  # history problems must not break the turn
            log("session unavailable:", e)
        before = snapshot(os.getcwd())
        try:
            status, message = run(prompt, history, steps)
        except Exception as e:  # always emit valid JSON
            status, message = "error", f"Agent failure: {e}"
        finally:
            remove_scratch(os.getcwd())
        import llm_client
        log(f"model calls: {llm_client.calls_made}")
        after = snapshot(os.getcwd())
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
        log("files changed:", changed or "none")
        try:
            if session:
                session.append({"prompt": prompt, "steps": steps,
                                "status": status, "message": message})
        except Exception as e:
            log("could not save session:", e)

    real_stdout.write(json.dumps({"status": status, "message": message}) + "\n")
    real_stdout.flush()
    return 0 if status == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
