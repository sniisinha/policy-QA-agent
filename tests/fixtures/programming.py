"""Programming-task fixtures: transactions.csv generator, 12-requirement spec
variants (requirements 1-6 are the official text; 7-12 are our guesses at the
hidden ones), a reference implementation, and a requirement-by-requirement checker.
"""

import csv
import io
import json
import random
import subprocess
import sys
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from pathlib import Path

# ---------------------------------------------------------------------------
# Prompt text: the official prompt, with our own requirements 7-12
# ---------------------------------------------------------------------------

PROMPT_HEAD = """# Task: implement `tally.py`

Write a command-line tool `tally.py` (Python 3, standard library only) in the current directory.
It summarises spending stored in a CSV file. A sample data file, `transactions.csv`, is provided
(it is large: about 40,000 rows).

## Invocation

```
python3 tally.py <command> [arguments] [--file PATH] [--json]
```

* `--file PATH` selects the CSV file. Default: `transactions.csv` in the current directory.
* Options may appear anywhere after the command name.

## CSV format

The first line is a header: `date,description,category,amount`. Every following line is one transaction.
Fields follow normal CSV quoting rules (a field may be wrapped in double quotes and contain commas).
`amount` is a decimal number of dollars (it may be negative, e.g. a refund).

## Requirements

Every requirement below is checked by an automated test. Output must match exactly
(no extra lines, no extra spaces). All money values are printed with exactly two decimals
and no thousands separator, e.g. `1234.50`, `-3.00`.

1. **`count`** — `python3 tally.py count` prints the number of valid transactions, e.g. `39876`.
2. **`total`** — `python3 tally.py total` prints the sum of all amounts, e.g. `1834512.07`.
3. **`total --category NAME`** (an option of the `total` command, not a separate command) — `python3 tally.py total --category NAME` prints the sum of amounts of
   transactions whose category equals NAME. The comparison is case-insensitive.
4. **`top N`** — `python3 tally.py top N` prints the N categories with the largest total amount, one per line,
   as `CATEGORY<TAB>AMOUNT`. Sort by amount descending; if two amounts are equal, sort those categories
   alphabetically ascending. If there are fewer than N categories, print all of them.
5. **category case** — categories are case-insensitive everywhere: `Food`, `FOOD` and `food` are the
   same category. Whenever a category name is printed, it is printed in lowercase.
6. **`range --from D1 --to D2`** — `python3 tally.py range --from YYYY-MM-DD --to YYYY-MM-DD` considers transactions whose
   date is between the two dates, both ends inclusive, and prints one line `count=K total=X.XX`.
"""

PROMPT_TAIL = """
When you are done, `tally.py` must be in the current directory.
"""

HIDDEN = {
    "A": """7. **invalid rows** — a row is invalid if it does not have exactly 4 fields, its `date` is not a real
   calendar date written as `YYYY-MM-DD`, or its `amount` is not a decimal number. Invalid rows and blank
   lines are ignored by every command. Spaces around a field are ignored.
8. **`--json`** — with `--json`, `count` prints `{"count": N}`, `total` prints `{"total": "X.XX"}`,
   `range` prints `{"count": K, "total": "X.XX"}` and `top N` prints a list
   `[{"category": "food", "total": "X.XX"}, ...]` (as produced by Python's `json.dumps` with default separators).
9. **`months`** — `python3 tally.py months` prints one line per month that has transactions, as
   `YYYY-MM<TAB>AMOUNT`, months in ascending order.
10. **`average`** — `python3 tally.py average` prints the mean amount of all transactions, and
   `python3 tally.py average --category NAME` of that category, rounded half-up to two decimals.
   If there are no matching transactions it prints `0.00`.
11. **errors** — an unknown command prints `error: unknown command` to stderr and exits with status 2.
   If the CSV file cannot be opened, print `error: cannot read PATH` (PATH as given) to stderr and exit with status 1.
12. **`top` argument** — if N is missing or not a positive integer, print `error: N must be a positive integer`
   to stderr and exit with status 2.
""",
    "B": """7. **invalid rows** — a row is invalid if it does not have exactly 4 fields, its `date` is not a real
   calendar date written as `YYYY-MM-DD`, its `amount` is not a decimal number, or its `category` is empty.
   Invalid rows and blank lines are ignored by every command. Spaces around a field are ignored.
8. **`largest N`** — `python3 tally.py largest N` prints the N transactions with the largest amount, one per line,
   as `DATE<TAB>DESCRIPTION<TAB>AMOUNT`. Ties: earlier date first, then description ascending.
9. **`categories`** — `python3 tally.py categories` prints every category once, alphabetically, as
   `CATEGORY<TAB>COUNT` where COUNT is the number of transactions in it.
10. **open ranges** — `range` also works with only `--from` (no upper bound) or only `--to` (no lower bound).
11. **`total` with dates** — `total` also accepts `--from D1` and/or `--to D2` (inclusive), and they combine
   with `--category`.
12. **`--json`** — with `--json`, `count` prints `{"count": N}` and `total` prints `{"total": "X.XX"}`
   (as produced by Python's `json.dumps`), and `range` prints `{"count": K, "total": "X.XX"}`.
""",
}


def prompt(variant):
    return PROMPT_HEAD + "\n" + HIDDEN[variant] + PROMPT_TAIL


# ---------------------------------------------------------------------------
# Data generator
# ---------------------------------------------------------------------------

CATEGORIES = ["food", "groceries", "rent", "transport", "utilities", "entertainment",
              "health", "travel", "shopping", "education", "gifts", "insurance"]
MERCHANTS = ["Corner Cafe", "City Market", "Metro Transit", "Power & Light Co", "Cinema 9",
             "Pharmacy Plus", "Air Lines", "Book Nook", "Gift Barn", "Shield Insurance",
             "Landlord LLC", "Pizza, Pasta & More", 'The "Best" Bakery', "Fuel Stop",
             "Online Store, Inc.", "Gym Membership", "Streaming Service"]


def _case_variant(rng, cat):
    r = rng.random()
    if r < 0.55:
        return cat
    if r < 0.75:
        return cat.capitalize()
    if r < 0.88:
        return cat.upper()
    if r < 0.95:
        return "".join(c.upper() if rng.random() < 0.5 else c for c in cat)
    return f" {cat.capitalize()} "


def generate_transactions(path, n=40_000, seed=7):
    rng = random.Random(seed)
    start = date(2025, 1, 1)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["date", "description", "category", "amount"])
    for i in range(n):
        d = start + timedelta(days=rng.randrange(0, 638))
        cat = rng.choice(CATEGORIES)
        cents = rng.randrange(100, 50_000)
        if rng.random() < 0.06:
            cents = -rng.randrange(100, 8_000)
        amount = f"{Decimal(cents) / 100:.2f}"
        r = rng.random()
        if r < 0.03:
            amount = amount.rstrip("0").rstrip(".") if "." in amount else amount  # 12.5 / 7
        row = [d.isoformat(), rng.choice(MERCHANTS), _case_variant(rng, cat), amount]
        bad = rng.random()
        if bad < 0.004:
            row[3] = rng.choice(["abc", "", "N/A", "12..5"])
        elif bad < 0.007:
            row[0] = rng.choice(["2026-02-30", "2025/03/01", "", "03-01-2026", "2025-13-02"])
        elif bad < 0.009:
            row = row[:3]
        elif bad < 0.010:
            row = row + ["extra"]
        elif bad < 0.011:
            row[2] = ""
        elif bad < 0.013:
            row[3] = f" {row[3]} "
        if rng.random() < 0.002:
            buf.write("\n")
        w.writerow(row)
    Path(path).write_text(buf.getvalue(), encoding="utf-8")


TRICKY = (
    "date,description,category,amount\n"
    '2026-01-05,"Lunch, with team",Food,12.50\n'
    "2026-01-06,Refund,FOOD,-2.50\n"
    "2026-01-31,Bus pass,transport,30\n"
    "2026-02-01,Movie,Entertainment,10.00\n"
    "\n"
    "2026-02-02,Popcorn,entertainment,20.00\n"
    "2026-02-30,Bad date,food,99.99\n"
    "2026-02-03,Bad amount,food,abc\n"
    "2026-02-04,Too few,food\n"
    "2026-02-05, Spaced , Transport , 10.00 \n"
    "2026-03-01,Gift,gifts,30.00\n"
    '2026-03-02,"Quote ""x""",Gifts,0.00\n'
)
EMPTY_CAT = "date,description,category,amount\n2026-01-01,Thing,,5.00\n2026-01-02,Other,food,1.00\n"


# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------

def _money(x):
    q = x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return "0.00" if q == 0 else f"{q:.2f}"


def load_rows(path, variant):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for rec in r:
            if not rec or all(not c.strip() for c in rec):
                continue
            if len(rec) != 4:
                continue
            d, desc, cat, amt = (c.strip() for c in rec)
            try:
                dd = date.fromisoformat(d)
                if len(d) != 10:
                    raise ValueError
            except ValueError:
                continue
            try:
                a = Decimal(amt)
                if not a.is_finite():
                    continue
            except InvalidOperation:
                continue
            if variant == "B" and not cat:
                continue
            rows.append((dd, desc, cat.lower(), a))
    return rows


def reference(argv, variant, cwd):
    """Return (stdout, exit_code) of the correct program."""
    args = list(argv)
    cmd = args.pop(0) if args else ""
    opts, pos, i = {}, [], 0
    while i < len(args):
        a = args[i]
        if a == "--json":
            opts["json"] = True
        elif a.startswith("--") and i + 1 < len(args):
            opts[a[2:]] = args[i + 1]
            i += 1
        else:
            pos.append(a)
        i += 1
    path = opts.get("file", "transactions.csv")
    full = Path(cwd) / path
    if not full.is_file():
        return "", 1
    rows = load_rows(full, variant)
    js = opts.get("json")

    def flt(rs):
        if "category" in opts:
            rs = [r for r in rs if r[2] == opts["category"].strip().lower()]
        if "from" in opts:
            rs = [r for r in rs if r[0] >= date.fromisoformat(opts["from"])]
        if "to" in opts:
            rs = [r for r in rs if r[0] <= date.fromisoformat(opts["to"])]
        return rs

    if cmd == "count":
        n = len(rows)
        return (json.dumps({"count": n}) if js else str(n)) + "\n", 0
    if cmd == "total":
        t = _money(sum((r[3] for r in flt(rows)), Decimal(0)))
        return (json.dumps({"total": t}) if js else t) + "\n", 0
    if cmd == "range":
        rs = flt(rows)
        t = _money(sum((r[3] for r in rs), Decimal(0)))
        return (json.dumps({"count": len(rs), "total": t}) if js else f"count={len(rs)} total={t}") + "\n", 0
    if cmd == "top":
        try:
            n = int(pos[0])
            assert n > 0
        except (IndexError, ValueError, AssertionError):
            return "", 2
        totals = {}
        for r in rows:
            totals[r[2]] = totals.get(r[2], Decimal(0)) + r[3]
        ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
        if js:
            return json.dumps([{"category": c, "total": _money(t)} for c, t in ranked]) + "\n", 0
        return "".join(f"{c}\t{_money(t)}\n" for c, t in ranked), 0
    if variant == "A" and cmd == "months":
        totals = {}
        for r in rows:
            k = r[0].strftime("%Y-%m")
            totals[k] = totals.get(k, Decimal(0)) + r[3]
        return "".join(f"{k}\t{_money(v)}\n" for k, v in sorted(totals.items())), 0
    if variant == "A" and cmd == "average":
        rs = flt(rows)
        if not rs:
            return "0.00\n", 0
        return _money(sum((r[3] for r in rs), Decimal(0)) / len(rs)) + "\n", 0
    if variant == "B" and cmd == "largest":
        n = int(pos[0])
        ranked = sorted(rows, key=lambda r: (-r[3], r[0], r[1]))[:n]
        return "".join(f"{r[0].isoformat()}\t{r[1]}\t{_money(r[3])}\n" for r in ranked), 0
    if variant == "B" and cmd == "categories":
        counts = {}
        for r in rows:
            counts[r[2]] = counts.get(r[2], 0) + 1
        return "".join(f"{c}\t{n}\n" for c, n in sorted(counts.items())), 0
    return "", 2


# ---------------------------------------------------------------------------
# Requirement checks: list of (requirement, argv, extra) per variant
#   extra: {"stderr": substring expected on stderr}
# ---------------------------------------------------------------------------

COMMON = [
    (1, ["count"], {}),
    (1, ["count", "--file", "tricky.csv"], {}),
    (2, ["total"], {}),
    (2, ["total", "--file", "tricky.csv"], {}),
    (3, ["total", "--category", "food"], {}),
    (3, ["total", "--category", "ENTERTAINMENT", "--file", "tricky.csv"], {}),
    (3, ["total", "--file", "tricky.csv", "--category", "Transport"], {}),
    (4, ["top", "3"], {}),
    (4, ["top", "50"], {}),
    (4, ["top", "2", "--file", "tricky.csv"], {}),
    (4, ["top", "--file", "tricky.csv", "10"], {}),
    (5, ["top", "12"], {}),
    (5, ["total", "--category", "FoOd"], {}),
    (6, ["range", "--from", "2025-03-01", "--to", "2025-03-31"], {}),
    (6, ["range", "--to", "2026-01-31", "--from", "2026-01-05", "--file", "tricky.csv"], {}),
    (6, ["range", "--from", "2025-06-15", "--to", "2025-06-15"], {}),
]

CHECKS = {
    "A": COMMON + [
        (7, ["count", "--file", "tricky.csv"], {}),
        (7, ["total", "--file", "tricky.csv", "--category", "food"], {}),
        (8, ["count", "--json"], {}),
        (8, ["total", "--json"], {}),
        (8, ["range", "--json", "--from", "2025-01-01", "--to", "2025-01-31"], {}),
        (8, ["top", "3", "--json"], {}),
        (9, ["months"], {}),
        (9, ["months", "--file", "tricky.csv"], {}),
        (10, ["average"], {}),
        (10, ["average", "--category", "TRAVEL"], {}),
        (10, ["average", "--category", "nothing-here"], {}),
        (11, ["frobnicate"], {"stderr": "error: unknown command"}),
        (11, ["count", "--file", "missing.csv"], {"stderr": "error: cannot read missing.csv"}),
        (12, ["top", "zero"], {"stderr": "error: N must be a positive integer"}),
        (12, ["top", "0"], {"stderr": "error: N must be a positive integer"}),
    ],
    "B": COMMON + [
        (7, ["count", "--file", "tricky.csv"], {}),
        (7, ["count", "--file", "empty_cat.csv"], {}),
        (8, ["largest", "5"], {}),
        (8, ["largest", "3", "--file", "tricky.csv"], {}),
        (9, ["categories"], {}),
        (9, ["categories", "--file", "tricky.csv"], {}),
        (10, ["range", "--from", "2026-09-01"], {}),
        (10, ["range", "--to", "2025-01-10"], {}),
        (11, ["total", "--from", "2025-02-01", "--to", "2025-02-28"], {}),
        (11, ["total", "--category", "rent", "--from", "2025-05-01"], {}),
        (12, ["count", "--json"], {}),
        (12, ["total", "--json", "--category", "gifts"], {}),
        (12, ["range", "--from", "2025-01-01", "--to", "2025-12-31", "--json"], {}),
    ],
}


def setup(ws, variant):
    ws = Path(ws)
    generate_transactions(ws / "transactions.csv")
    (ws / "TASK.md").write_text(prompt(variant), encoding="utf-8")
    # Extra inputs the grader-style checks use (written AFTER the agent runs, see check()).


def check(ws, variant):
    """Score the agent's tally.py: returns (points, 12, [problem strings])."""
    ws = Path(ws)
    (ws / "tricky.csv").write_text(TRICKY, encoding="utf-8")
    (ws / "empty_cat.csv").write_text(EMPTY_CAT, encoding="utf-8")
    if not (ws / "tally.py").is_file():
        return 0, 12, ["tally.py missing"]
    failed = {}
    for req, argv, extra in CHECKS[variant]:
        want_out, want_code = reference(argv, variant, ws)
        try:
            p = subprocess.run([sys.executable, "tally.py"] + argv, cwd=ws, capture_output=True,
                               text=True, timeout=60)
        except subprocess.TimeoutExpired:
            failed.setdefault(req, f"{argv}: timed out")
            continue
        ok = p.returncode == want_code
        if want_code == 0:
            ok = ok and p.stdout == want_out
        if "stderr" in extra:
            ok = ok and extra["stderr"] in p.stderr and p.stdout == ""
        if not ok:
            failed.setdefault(req, f"{argv}: got exit {p.returncode} {p.stdout[:120]!r} "
                                   f"{p.stderr.strip()[:80]!r}; want exit {want_code} {want_out[:120]!r}")
    for f in ("tricky.csv", "empty_cat.csv"):
        (ws / f).unlink()
    return 12 - len(failed), 12, [f"req {k}: {v}" for k, v in sorted(failed.items())]
