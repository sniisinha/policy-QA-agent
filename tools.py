"""File tools the agent can call. Every path is confined to the workspace."""

import json
import os
import re
import shutil
from pathlib import Path

MAX_READ_BYTES = 100_000
MAX_LIST_ENTRIES = 300
# Scratch area for the agent's own test files (programming tasks). Inside the
# workspace so the generated program can read it; deleted before the agent exits.
SCRATCH_DIR = ".agent_scratch"
MAX_SEARCH_MATCHES = 60
MAX_LINE_CHARS = 400


class ToolError(Exception):
    pass


class Workspace:
    def __init__(self, root, read_cap=MAX_READ_BYTES):
        self.root = Path(root).resolve()
        self.read_cap = read_cap    # max characters returned by one read_file call
        self.read_paths = set()     # workspace-relative paths read so far
        self.changed_paths = set()  # paths written or deleted so far

    # -- path handling -----------------------------------------------------

    def resolve(self, path):
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path must be a non-empty string")
        path = path.strip()
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = Path(os.path.realpath(candidate))
        if os.path.commonpath([str(resolved), str(self.root)]) != str(self.root):
            raise ToolError(f"path is outside the workspace: {path}")
        return resolved

    def rel(self, resolved):
        rel = os.path.relpath(resolved, self.root)
        return "." if rel == "." else rel.replace(os.sep, "/")

    # -- tools -------------------------------------------------------------

    def list_files(self, path="."):
        base = self.resolve(path or ".")
        if not base.exists():
            raise ToolError(f"directory not found: {path}")
        if not base.is_dir():
            raise ToolError(f"not a directory: {path}")
        entries = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames.sort()
            for name in sorted(dirnames):
                entries.append(self.rel(Path(dirpath) / name) + "/")
            for name in sorted(filenames):
                entries.append(self.rel(Path(dirpath) / name))
            if len(entries) > MAX_LIST_ENTRIES:
                break
        if not entries:
            return "(empty)"
        shown = sorted(entries)[:MAX_LIST_ENTRIES]
        more = len(entries) - len(shown)
        return "\n".join(shown) + (f"\n... ({more} more)" if more > 0 else "")

    def read_file(self, path, offset=None, limit=None):
        """Whole file (up to read_cap characters), or lines offset..offset+limit-1
        (1-based) when offset/limit are given."""
        target = self.resolve(path)
        if not target.exists():
            raise ToolError(f"file not found: {path}")
        if target.is_dir():
            raise ToolError(f"{path} is a directory; use list_files")
        self.read_paths.add(self.rel(target))
        if offset is None and limit is None:
            raw = target.read_bytes()
            text = raw[:self.read_cap].decode("utf-8", errors="replace")
            note = ""
            if len(raw) > self.read_cap:
                total = raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1)
                shown = text.count("\n")
                note = (f"\n[truncated: showing about the first {shown} of {total} lines "
                        f"({self.read_cap} of {len(raw)} bytes). Use offset/limit to read "
                        f"other lines, or search_files to find specific text.]")
            return text + note
        try:
            start = max(1, int(offset or 1))
            count = max(1, int(limit or 200))
        except (TypeError, ValueError):
            raise ToolError("offset and limit must be integers")
        with open(target, encoding="utf-8", errors="replace", newline="") as f:
            lines = f.read().splitlines(keepends=True)
        chunk = "".join(lines[start - 1:start - 1 + count])
        cut = ""
        if len(chunk) > self.read_cap:
            chunk = chunk[:self.read_cap]
            cut = " (cut at the size limit; use a smaller limit)"
        end = min(len(lines), start - 1 + count)
        return f"[{self.rel(target)}: lines {start}-{end} of {len(lines)}{cut}]\n{chunk}"

    def search_files(self, pattern, path=".", regex=False, ignore_case=False, context=0):
        """grep: matching lines as path:line: text, with optional context lines."""
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern must be a non-empty string")
        base = self.resolve(path or ".")
        if not base.exists():
            raise ToolError(f"path not found: {path}")
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(pattern if regex else re.escape(pattern), flags)
        except re.error as e:
            raise ToolError(f"invalid regex: {e}")
        try:
            context = max(0, min(int(context or 0), 10))
        except (TypeError, ValueError):
            context = 0
        files = [base] if base.is_file() else sorted(
            Path(d) / n for d, _, ns in os.walk(base) for n in ns)
        out, total, shown_files = [], 0, set()
        for f in files:
            try:
                with open(f, encoding="utf-8", errors="replace", newline="") as fh:
                    lines = fh.read().splitlines()
            except OSError:
                continue
            rel = self.rel(f)
            hits = [i for i, line in enumerate(lines) if rx.search(line)]
            if hits:
                self.read_paths.add(rel)
            total += len(hits)
            for i in hits:
                if len(out) >= MAX_SEARCH_MATCHES:
                    break
                shown_files.add(rel)
                lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                for j in range(lo, hi):
                    mark = ":" if j == i else "-"
                    text = lines[j]
                    if len(text) > MAX_LINE_CHARS:
                        text = text[:MAX_LINE_CHARS] + " [...]"
                    out.append(f"{rel}:{j + 1}{mark} {text}")
                if context:
                    out.append("--")
        if total == 0:
            return f"No matches for {pattern!r} in {self.rel(base)}."
        head = f"{total} matching line(s) for {pattern!r}"
        if total > MAX_SEARCH_MATCHES:
            head += f"; showing the first {MAX_SEARCH_MATCHES}. Use a more specific pattern to see the rest"
        return head + ":\n" + "\n".join(out)

    def edit_file(self, path, old, new, replace_all=False):
        """Replace an exact snippet of a file."""
        target = self.resolve(path)
        if not target.is_file():
            raise ToolError(f"file not found: {path}")
        if not isinstance(old, str) or old == "":
            raise ToolError("old must be the exact non-empty text to replace")
        with open(target, encoding="utf-8", newline="") as f:
            text = f.read()
        n = text.count(old)
        if n == 0:
            raise ToolError("old text not found in the file (it must match exactly, including "
                            "indentation). Read the file again to copy the exact text.")
        if n > 1 and not replace_all:
            raise ToolError(f"old text occurs {n} times; include more surrounding lines to make "
                            "it unique, or set replace_all")
        text = text.replace(old, new if isinstance(new, str) else "", -1 if replace_all else 1)
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        self.changed_paths.add(self.rel(target))
        return f"Edited {self.rel(target)}: replaced {n if replace_all else 1} occurrence(s)."

    def write_file(self, path, content):
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        target = self.resolve(path)
        if target.is_dir():
            raise ToolError(f"{path} is a directory")
        content = normalize_content(content)
        if target.suffix.lower() == ".json" and content.strip():
            try:
                json.loads(content)
            except ValueError as e:
                raise ToolError(f"content is not valid JSON ({e}); nothing was written. "
                                "Fix the JSON and call write_file again.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        self.changed_paths.add(self.rel(target))
        words = len(content.split())
        lines = len(content.splitlines())
        return (f"Wrote {self.rel(target)} ({len(content.encode('utf-8'))} bytes, "
                f"{lines} lines, {words} words).")

    def copy_file(self, source, destination):
        src = self.resolve(source)
        dst = self.resolve(destination)
        if not src.is_file():
            raise ToolError(f"file not found: {source}")
        if dst.is_dir():
            raise ToolError(f"{destination} is a directory; give a full file path")
        if src == dst:
            raise ToolError("source and destination are the same file")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        self.read_paths.add(self.rel(src))
        self.changed_paths.add(self.rel(dst))
        return f"Copied {self.rel(src)} to {self.rel(dst)} ({dst.stat().st_size} bytes, identical content)."

    def delete_file(self, path):
        target = self.resolve(path)
        if not os.path.lexists(target):
            raise ToolError(f"file not found: {path}")
        if target.is_dir():
            raise ToolError(f"{path} is a directory; only single files can be deleted")
        target.unlink()
        self.changed_paths.add(self.rel(target))
        return f"Deleted {self.rel(target)}."


def normalize_content(content):
    """Single-line content gets no trailing newline; multi-line content ends with one."""
    content = content.replace("\r\n", "\n")
    body = content.rstrip("\n")
    if "\n" in body:
        return body + "\n"
    return body


def remove_scratch(root):
    shutil.rmtree(Path(root) / SCRATCH_DIR, ignore_errors=True)


def snapshot(root):
    """Map of relative path -> (size, mtime_ns) for every file under root."""
    root = Path(root)
    state = {}
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            state[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return state
