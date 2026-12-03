"""run_python: lets the agent test the programs it writes.

Only Python can be run (no general shell). The process runs in the workspace,
with a timeout, capped output, and without the API key in its environment.
"""

import os
import shlex
import subprocess
import sys

from tools import ToolError

RUN_TIMEOUT = 30
MAX_STDOUT_CHARS = 3000
MAX_STDERR_CHARS = 2000
SECRET_VARS = {"QWEN_API_KEY", "OPENAI_API_KEY", "GRADING_API_KEY"}


def _clip(text, limit, keep="head"):
    if len(text) <= limit:
        return text
    lines = text.count("\n")
    if keep == "tail":
        return f"[... {len(text) - limit} chars cut ...]\n" + text[-limit:]
    return text[:limit] + f"\n[... output cut: {len(text)} chars, {lines} lines in total ...]"


def run_python(ws, args, stdin=None, timeout=RUN_TIMEOUT):
    """Run `python3 <args>` in the workspace and report exit code, stdout, stderr."""
    if isinstance(args, str):
        try:
            args = shlex.split(args)
        except ValueError as e:
            raise ToolError(f"could not parse args: {e}")
    if not isinstance(args, list) or not args or not all(isinstance(a, (str, int, float)) for a in args):
        raise ToolError('args must be a non-empty list of strings, e.g. ["tally.py", "count"]')
    args = [str(a) for a in args]
    if args[0] in ("python", "python3", sys.executable):
        args = args[1:]  # the model sometimes repeats the interpreter name
    if not args:
        raise ToolError("args must name a script (or -c / -m)")
    if not args[0].startswith("-"):
        script = ws.resolve(args[0])  # scripts must live inside the workspace
        if not script.is_file():
            raise ToolError(f"script not found: {args[0]}")
    env = {k: v for k, v in os.environ.items() if k not in SECRET_VARS}
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run([sys.executable] + args, cwd=str(ws.root), env=env,
                              input=stdin if isinstance(stdin, str) else None,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"$ python3 {shlex.join(args)}\nTIMEOUT: the process ran longer than {timeout}s and was killed."
    stdout = proc.stdout
    out = [f"$ python3 {shlex.join(args)}", f"exit code: {proc.returncode}"]
    out.append("--- stdout ---\n" + (_clip(stdout, MAX_STDOUT_CHARS) if stdout else "(empty)"))
    if stdout and not stdout.endswith("\n"):
        out.append("(stdout does not end with a newline)")
    if proc.stderr:
        out.append("--- stderr ---\n" + _clip(proc.stderr, MAX_STDERR_CHARS, keep="tail"))
    return "\n".join(out)
