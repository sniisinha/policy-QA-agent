"""Run the agent on every test case end to end, one process per turn.

  python3 tests/run_tests.py                 # all cases, 1 run each
  python3 tests/run_tests.py -n 3            # 3 runs per case
  python3 tests/run_tests.py -k csv          # only a task type, or cases whose name contains "csv"
  python3 tests/run_tests.py --session       # also pass a session ID to single-turn cases

Each run: fresh temp workspace and session store, `cd` into the workspace,
`bash run_agent.sh "<prompt>" "<session_id>"` once per turn. Logical session
names in a case ("A", "B") map to fresh random numeric IDs on every run.
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import ALL  # noqa: E402

BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
TURN_KEYS = ("prompt", "status", "expect", "absent", "facts", "not_facts", "summary")


def has_fact(text, fact):
    options = fact if isinstance(fact, tuple) else (fact,)
    return any(o.lower() in text.lower() for o in options)


def turns_of(case, with_session):
    if "turns" in case:
        return case["turns"]
    turn = {k: case[k] for k in TURN_KEYS if k in case}
    turn["session"] = "S" if with_session else None
    return [turn]


def check_turn(turn, ws, proc, elapsed, time_limit=180):
    problems = []
    lines = proc.stdout.strip().splitlines()
    try:
        if len(lines) != 1:
            raise ValueError(f"{len(lines)} stdout lines")
        out = json.loads(lines[0])
        if set(out) != {"status", "message"} or not all(isinstance(v, str) for v in out.values()):
            raise ValueError(f"bad keys/types: {out}")
    except ValueError as e:
        return [f"invalid stdout JSON ({e}): {proc.stdout[:300]!r}"], None

    want_status = turn.get("status", "success")
    if out["status"] != want_status:
        problems.append(f"status {out['status']!r} != {want_status!r}")
    if (proc.returncode == 0) != (want_status == "success"):
        problems.append(f"exit code {proc.returncode}")
    if elapsed > time_limit:
        problems.append(f"took {elapsed:.0f}s (limit {time_limit}s)")

    for path, content in turn.get("expect", {}).items():
        p = ws / path
        if not p.is_file():
            problems.append(f"missing {path}")
        else:
            actual = p.read_bytes().decode("utf-8")
            if actual != content:
                problems.append(f"{path} content {actual!r} != {content!r}")
    for path in turn.get("absent", []):
        if os.path.lexists(ws / path):
            problems.append(f"{path} still exists")
    for fact in turn.get("facts", []):
        if not has_fact(out["message"], fact):
            problems.append(f"message lacks {fact!r}")
    for fact in turn.get("not_facts", []):
        if has_fact(out["message"], fact):
            problems.append(f"message wrongly contains {fact!r}")

    summary = turn.get("summary")
    if summary:
        p = ws / summary["path"]
        if not p.is_file():
            problems.append(f"summary {summary['path']} missing")
        else:
            text = p.read_text(encoding="utf-8")
            words = len(text.split())
            if summary.get("max_words") and words > summary["max_words"]:
                problems.append(f"summary has {words} words > {summary['max_words']}")
            if summary.get("bullets"):
                n = sum(1 for l in text.splitlines() if BULLET.match(l))
                if n != summary["bullets"]:
                    problems.append(f"summary has {n} bullets != {summary['bullets']}")
            for fact in summary["facts"]:
                if not has_fact(text, fact):
                    problems.append(f"summary lacks {fact!r}")
    return problems, out


def run_case(case, with_session):
    turns = turns_of(case, with_session)
    session_ids = {}
    results = []
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as store:
        ws = Path(tmp)
        for path, content in case.get("files", {}).items():
            (ws / path).parent.mkdir(parents=True, exist_ok=True)
            with open(ws / path, "w", encoding="utf-8", newline="") as f:
                f.write(content)
        expected = case["setup"](ws) if case.get("setup") else None
        baseline = {str(p.relative_to(ws)): p.read_bytes() for p in ws.rglob("*") if p.is_file()}
        time_limit = case.get("time_limit", 180)
        env = {k: v for k, v in os.environ.items() if k != "AGENT_DEBUG"}
        env["AGENT_SESSION_DIR"] = store
        touched = set()
        problems = []
        for i, turn in enumerate(turns):
            args = ["bash", str(ROOT / "run_agent.sh"), turn["prompt"]]
            if turn.get("session"):
                sid = session_ids.setdefault(turn["session"], str(random.randint(10**6, 10**9)))
                args.append(sid)
            start = time.monotonic()
            try:
                proc = subprocess.run(args, cwd=ws, env=env, capture_output=True, text=True,
                                      timeout=time_limit + 30)
            except subprocess.TimeoutExpired as e:
                proc = subprocess.CompletedProcess(args, -9, e.stdout or "", e.stderr or "")
                if isinstance(proc.stdout, bytes):
                    proc = subprocess.CompletedProcess(args, -9, proc.stdout.decode(), (proc.stderr or b"").decode())
            elapsed = time.monotonic() - start
            turn_problems, out = check_turn(turn, ws, proc, elapsed, time_limit)
            problems += [f"turn {i + 1}: {p}" for p in turn_problems]
            results.append(dict(prompt=turn["prompt"], session=turn.get("session"), elapsed=elapsed,
                                output=out, stderr=proc.stderr[-1500:]))
            touched |= set(turn.get("expect", {})) | set(turn.get("absent", []))
            if turn.get("summary"):
                touched.add(turn["summary"]["path"])

        touched |= set(case.get("outputs", []))
        for path, content in baseline.items():
            if path in touched:
                continue
            p = ws / path
            if not p.is_file() or p.read_bytes() != content:
                problems.append(f"unrelated file {path} changed/removed")
        extra = {str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file()} - set(baseline) - touched
        if extra:
            problems.append(f"unexpected new files: {sorted(extra)}")
        points = None
        if case.get("score"):
            got, total, score_problems = case["score"](ws, expected)
            points = (got, total)
            problems += score_problems
        summary_text = None
        for turn in turns:
            if turn.get("summary") and (ws / turn["summary"]["path"]).is_file():
                summary_text = (ws / turn["summary"]["path"]).read_text(encoding="utf-8")
    calls = [int(m) for r in results for m in re.findall(r"model calls: (\d+)", r["stderr"])]
    return dict(name=case["name"], ok=not problems, problems=problems, turns=results,
                elapsed=max(r["elapsed"] for r in results), summary_text=summary_text,
                points=points, calls=max(calls) if calls else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=1, help="runs per case")
    ap.add_argument("-k", default="", help="task type, or substring of case names")
    ap.add_argument("-j", type=int, default=2, help="parallel runs (keep low: shared GPU)")
    ap.add_argument("--session", action="store_true", help="pass a session ID to single-turn cases too")
    ap.add_argument("--save", help="write full results JSON to this path")
    args = ap.parse_args()

    jobs = [(task, case) for task, cases in ALL.items() for case in cases
            if args.k == task or (args.k not in ALL and args.k in case["name"])] * args.n
    with ThreadPoolExecutor(args.j) as pool:
        results = list(pool.map(lambda tc: (tc[0], run_case(tc[1], args.session)), jobs))

    by_task = {}
    for task, r in results:
        by_task.setdefault(task, []).append(r)
        mark = "PASS" if r["ok"] else "FAIL"
        extra = ""
        if r.get("points"):
            extra = f" [{r['points'][0]}/{r['points'][1]} pts, {r['calls']} calls]"
        print(f"{mark} {task:9s} {r['name']:32s} {r['elapsed']:5.1f}s{extra}  "
              + ("" if r["ok"] else "; ".join(r["problems"])))
        if not r["ok"]:
            for t in r["turns"]:
                if t["output"]:
                    print(f"      [{t['session']}] {t['prompt'][:60]!r} -> {t['output']['message'][:160]!r}")
    print()
    for task, rs in by_task.items():
        passed = sum(r["ok"] for r in rs)
        pts = [r["points"] for r in rs if r.get("points")]
        score = f"  ({sum(p[0] for p in pts)}/{sum(p[1] for p in pts)} points)" if pts else ""
        print(f"{task:9s} {passed}/{len(rs)} runs passed -> {'PASS' if passed == len(rs) else 'FAIL'}{score}")
    print(f"slowest call: {max(r['elapsed'] for _, r in results):.1f}s")
    if args.save:
        Path(args.save).write_text(json.dumps([r for _, r in results], indent=2, ensure_ascii=False))
    return 0 if all(r["ok"] for _, r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
