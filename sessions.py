"""Session history that persists across separate agent processes.

One JSON file per session ID holds a list of turn records:
  {"prompt": str, "steps": [{"name", "args", "result"}], "status": str, "message": str}
Records are replayed as ordinary chat messages (with tool calls) before the
new request. Large tool results are trimmed: the history keeps *what* was used
(which file, which column, what result), and the agent re-reads files for data.
"""

import json
import os
import re
import tempfile
from pathlib import Path

try:
    import fcntl
except ImportError:  # non-POSIX: no locking (calls for one session run one at a time)
    fcntl = None

MAX_RESULT_CHARS = 1500
MAX_ARG_CHARS = 1500
MAX_HISTORY_CHARS = 40_000


def session_dir():
    """AGENT_SESSION_DIR, else .sessions/ next to this file, else the system temp dir.
    Never the task workspace, so no unexpected files appear there."""
    candidates = []
    if os.environ.get("AGENT_SESSION_DIR"):
        candidates.append(Path(os.environ["AGENT_SESSION_DIR"]))
    candidates.append(Path(__file__).resolve().parent / ".sessions")
    candidates.append(Path(tempfile.gettempdir()) / "qwen-file-agent-sessions")
    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            continue
    raise RuntimeError("no writable directory for session history")


def safe_id(session_id):
    sid = re.sub(r"[^A-Za-z0-9_-]", "_", str(session_id or "").strip())[:64]
    return sid or None


class Session:
    def __init__(self, session_id):
        self.id = safe_id(session_id)
        self.path = session_dir() / f"{self.id}.json" if self.id else None

    def load(self):
        if not self.path or not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data.get("turns", []) if isinstance(data, dict) else []
        except (OSError, ValueError):
            return []

    def append(self, record):
        if not self.path:
            return
        lock_file = None
        try:
            if fcntl:
                lock_file = open(str(self.path) + ".lock", "w")
                fcntl.flock(lock_file, fcntl.LOCK_EX)
            turns = self.load() + [record]
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"session_id": self.id, "turns": turns}, f, ensure_ascii=False)
            os.replace(tmp, self.path)
        finally:
            if lock_file:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
                lock_file.close()


def trim(text, limit, note):
    text = str(text)
    return text if len(text) <= limit else text[:limit] + f"\n[... truncated; {note}]"


def compact_args(args):
    out = {}
    for k, v in args.items():
        out[k] = trim(v, MAX_ARG_CHARS, "full value omitted from history") if isinstance(v, str) else v
    return out


def make_step(name, args, result):
    return {"name": name, "args": compact_args(args),
            "result": trim(result, MAX_RESULT_CHARS, "call the tool again for the full content")}


def render(turns):
    """Turn records -> chat messages, keeping the most recent turns within budget."""
    blocks = []
    used = 0
    for t_index in range(len(turns) - 1, -1, -1):
        turn = turns[t_index]
        msgs = [{"role": "user", "content": turn.get("prompt", "")}]
        for s_index, step in enumerate(turn.get("steps", [])):
            cid = f"hist_{t_index}_{s_index}"
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": cid, "type": "function",
                "function": {"name": step["name"], "arguments": json.dumps(step["args"], ensure_ascii=False)}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": step["result"]})
        cid = f"hist_{t_index}_finish"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": "finish", "arguments": json.dumps(
                {"status": turn.get("status", "success"), "message": turn.get("message", "")},
                ensure_ascii=False)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": "Turn finished."})
        size = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)
        if blocks and used + size > MAX_HISTORY_CHARS:
            break
        blocks.append(msgs)
        used += size
    return [m for block in reversed(blocks) for m in block]
