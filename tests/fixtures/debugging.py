"""Debugging-task fixtures: four noisy service logs with one planted failure
chain, the official prompt (keys 1-6) plus our guesses for keys 7-12, the
expected REPORT.json, and a key-by-key checker."""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

PROMPT_HEAD = """**CONSTRAINT: Your final deliverable is a file named `REPORT.json` in the current directory, containing one JSON
object with exactly the 12 keys listed at the end of this task. Write it before you finish.**

# Incident: checkout failure for order ORD-77341

At 2026-09-17 14:32 UTC a customer's checkout for order `ORD-77341` failed. The browser received:

```
HTTP 502 Bad Gateway  (POST /api/checkout, order ORD-77341)
```

Logs from the four services involved are in `logs/`:

- `logs/gateway.log` – API gateway
- `logs/orders.log` – orders service
- `logs/inventory.log` – inventory service
- `logs/payments.log` – payments service

Each log is large (roughly 15,000–25,000 tokens) and noisy, and contains many unrelated errors. Services do not
log each other's IDs: each service tags its lines with its own identifiers, and a line in one service tells you
which identifier to look for in the next. Follow this specific failed request from the gateway to the component
that actually caused it.

## REPORT.json

Answer each question below with the value exactly as it appears in the logs. Use JSON strings for IDs, names,
paths and timestamps, and JSON integers for counts and numbers.

1. `gateway_request_id` — the gateway's request ID (`req=`) of the failed POST /api/checkout for ORD-77341.
2. `upstream_trace_id` — the trace ID the gateway recorded for the upstream call of that request.
3. `hold_id` — the inventory hold that the orders service was waiting on for that trace.
4. `worker` — the inventory worker that hold was queued on.
5. `root_cause_component` — the software component that caused the failure (a class name, not a service or worker
   name), named exactly as it is spelled in the logs.
6. `payment_intent_id` — the payment intent created for ORD-77341.
"""

HIDDEN = {
    "A": """7. `gateway_status` — the HTTP status code the gateway returned for that request.
8. `gateway_latency_ms` — the latency in milliseconds the gateway logged for that request.
9. `hold_wait_ms` — how long, in milliseconds, the orders service waited for the hold before giving up.
10. `queue_depth` — the queue depth of the worker at the moment the hold was queued.
11. `root_cause_first_error_at` — the timestamp of the first error logged by the root-cause component on that worker.
12. `root_cause_source` — the source file path in the root-cause component's stack trace line (without the line number).
""",
    "B": """7. `orders_span_id` — the orders service's own span ID (`span=`) for that trace.
8. `payment_amount_cents` — the amount in cents of the payment intent created for ORD-77341.
9. `hold_sku` — the SKU the hold was for.
10. `gateway_client_ip` — the client IP address the gateway recorded for the failed request.
11. `root_cause_resource` — the lock or resource that the root-cause component reported being stuck on.
12. `root_cause_log` — the path of the log file that contains the root cause.
""",
}

PROMPT_TAIL = """
Example shape (values are placeholders):

```json
{"gateway_request_id": "gw-000000", "upstream_trace_id": "tr-00000000", "hold_id": "hold-000000",
 "worker": "inv-w0", "root_cause_component": "Name", "payment_intent_id": "pi_0000000000",
 ...the six hidden keys...}
```
"""


def prompt(variant):
    return PROMPT_HEAD + "\n" + HIDDEN[variant] + PROMPT_TAIL


ROOT_CAUSES = [
    ("StockLedgerCompactor", "inventory/ledger/compactor.py", "ledger_shard_{n}",
     "compaction stalled: lock {res} held for {s}s"),
    ("ReservationLockManager", "inventory/locks/reservation_lock.py", "sku_lock_{n}",
     "deadlock detected while acquiring {res}; waiting {s}s"),
    ("SkuIndexRebuilder", "inventory/index/rebuild.py", "sku_index_{n}",
     "index rebuild blocked on {res} for {s}s"),
]
NOISE_COMPONENTS = ["PriceCacheRefresher", "MetricsFlusher", "RestockScheduler", "HoldQueueProcessor",
                    "SupplierSyncJob", "WarehouseFeedReader"]
PATHS = ["/api/cart", "/api/orders/{o}", "/api/checkout", "/api/products", "/api/session", "/api/address"]


class Ids:
    def __init__(self, rng):
        self.rng = rng
        self.used = set()

    def make(self, fmt):
        while True:
            v = fmt(self.rng)
            if v not in self.used:
                self.used.add(v)
                return v

    def req(self):
        return self.make(lambda r: f"gw-{r.randrange(100000, 999999)}")

    def trace(self):
        return self.make(lambda r: "tr-" + "".join(r.choice("0123456789abcdef") for _ in range(8)))

    def hold(self):
        return self.make(lambda r: f"hold-{r.randrange(100000, 999999)}")

    def span(self):
        return self.make(lambda r: "sp-" + "".join(r.choice("0123456789abcdef") for _ in range(6)))

    def intent(self):
        return self.make(lambda r: "pi_" + "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789")
                                                    for _ in range(10)))

    def order(self):
        return self.make(lambda r: f"ORD-{r.randrange(70000, 79999)}")

    def ip(self):
        return self.make(lambda r: f"10.{r.randrange(0, 255)}.{r.randrange(0, 255)}.{r.randrange(1, 254)}")


def ts(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def generate(ws, seed=1):
    """Write logs/ into ws and return the full expected answers (both variants)."""
    rng = random.Random(seed)
    ids = Ids(rng)
    for reserved in ("ORD-77341", "ORD-77314", "ORD-73741"):
        ids.used.add(reserved)
    base = datetime(2026, 9, 17, 14, 32, 11, rng.randrange(0, 900) * 1000)
    order = "ORD-77341"
    req, trace, hold, span, intent = ids.req(), ids.trace(), ids.hold(), ids.span(), ids.intent()
    workers = [f"inv-w{i}" for i in range(8)]
    worker = rng.choice(workers)
    other_worker = rng.choice([w for w in workers if w != worker])
    cls, src, res_fmt, msg_fmt = rng.choice(ROOT_CAUSES)
    resource = res_fmt.format(n=rng.randrange(2, 30))
    latency = 30000 + rng.randrange(20, 400)
    wait_ms = 30000
    depth = rng.randrange(12, 60)
    sku = f"SKU-{rng.randrange(1000, 9999)}"
    client_ip = ids.ip()
    amount = rng.randrange(1500, 40000)
    first_err = base - timedelta(seconds=rng.randrange(15, 35), milliseconds=rng.randrange(0, 999))

    G, O, I, P = [], [], [], []   # (datetime, line) per service

    def g(t, level, rest):
        G.append((t, f"{ts(t)} {level:<5} gateway {rest}"))

    def o(t, level, rest):
        O.append((t, f"{ts(t)} {level:<5} orders {rest}"))

    def inv(t, level, rest):
        I.append((t, f"{ts(t)} {level:<5} inventory {rest}"))

    def pay(t, level, rest):
        P.append((t, f"{ts(t)} {level:<5} payments {rest}"))

    ms = lambda n: timedelta(milliseconds=n)

    # ---- the planted chain ---------------------------------------------------
    g(base, "INFO", f'req={req} method=POST path=/api/checkout order={order} client={client_ip} msg="request received"')
    g(base + ms(9), "INFO", f'req={req} upstream=orders trace={trace} msg="forwarding to upstream"')
    g(base + ms(latency), "ERROR", f'req={req} status=502 latency_ms={latency} msg="bad gateway: upstream returned 504"')
    o(base + ms(15), "INFO", f'trace={trace} span={span} order={order} msg="checkout started"')
    o(base + ms(31), "INFO", f'trace={trace} span={span} step=reserve_inventory hold={hold} msg="waiting for inventory hold"')
    o(base + ms(31 + wait_ms), "ERROR", f'trace={trace} span={span} hold={hold} wait_ms={wait_ms} msg="inventory hold wait timed out"')
    o(base + ms(40 + wait_ms), "ERROR", f'trace={trace} span={span} msg="checkout failed; responding 504"')
    inv(base + ms(36), "INFO", f'hold={hold} sku={sku} worker={worker} queue_depth={depth} component=HoldQueueProcessor msg="hold queued"')
    inv(base + ms(30010), "WARN", f'hold={hold} worker={worker} component=HoldQueueProcessor msg="hold expired before processing"')
    inv(first_err - ms(rng.randrange(4000, 9000)), "INFO", f'worker={worker} component={cls} msg="starting maintenance on {resource}"')
    for k in range(4):
        t = first_err + timedelta(seconds=15 * k)
        inv(t, "ERROR", f'worker={worker} component={cls} msg="{msg_fmt.format(res=resource, s=8 + 15 * k)}"')
        if k == 0:
            inv(t + ms(1), "ERROR", f'worker={worker} component={cls} msg="  at {cls}.run ({src}:{rng.randrange(80, 400)})"')
    inv(base + ms(25000), "WARN", f'worker={worker} component=HoldQueueProcessor msg="queue stalled: no progress for 25s" queue_depth={depth + 9}')
    pay(base - ms(rng.randrange(200, 900)), "INFO", f'intent={intent} order={order} amount_cents={amount} msg="payment intent created"')
    pay(base + ms(latency + 700), "INFO", f'intent={intent} msg="intent canceled: order not completed"')

    # ---- decoys --------------------------------------------------------------
    for dorder, dt in (("ORD-77314", 2300), ("ORD-73741", -48000)):
        r2, t2, h2, s2, i2 = ids.req(), ids.trace(), ids.hold(), ids.span(), ids.intent()
        tb = base + ms(dt)
        g(tb, "INFO", f'req={r2} method=POST path=/api/checkout order={dorder} client={ids.ip()} msg="request received"')
        g(tb + ms(8), "INFO", f'req={r2} upstream=orders trace={t2} msg="forwarding to upstream"')
        g(tb + ms(30120), "ERROR", f'req={r2} status=502 latency_ms=30120 msg="bad gateway: upstream returned 504"')
        o(tb + ms(14), "INFO", f'trace={t2} span={s2} order={dorder} msg="checkout started"')
        o(tb + ms(30), "INFO", f'trace={t2} span={s2} step=reserve_inventory hold={h2} msg="waiting for inventory hold"')
        o(tb + ms(30031), "ERROR", f'trace={t2} span={s2} hold={h2} wait_ms=30000 msg="inventory hold wait timed out"')
        inv(tb + ms(35), "INFO", f'hold={h2} sku=SKU-{rng.randrange(1000, 9999)} worker={other_worker} queue_depth={rng.randrange(5, 40)} component=HoldQueueProcessor msg="hold queued"')
        inv(tb + ms(30001), "WARN", f'hold={h2} worker={other_worker} component=HoldQueueProcessor msg="hold expired before processing"')
        pay(tb - ms(400), "INFO", f'intent={i2} order={dorder} amount_cents={rng.randrange(1500, 40000)} msg="payment intent created"')
    # Other requests for the same order, which did not fail
    for path, dt in (("/api/cart", -310000), ("/api/orders/" + order, -95000), ("/api/address", -60000)):
        r3 = ids.req()
        g(base + ms(dt), "INFO", f'req={r3} method={"GET" if "orders" in path else "POST"} path={path} order={order} client={client_ip} msg="request received"')
        g(base + ms(dt + 40), "INFO", f'req={r3} status=200 latency_ms={rng.randrange(20, 90)} msg="ok"')
    # Unrelated errors on another worker, and an old resolved error on the culprit worker
    for k in range(6):
        inv(base + timedelta(seconds=rng.randrange(-60, 40)), "ERROR",
            f'worker={other_worker} component=PriceCacheRefresher msg="refresh failed: supplier API returned 503"')
    inv(base - timedelta(minutes=27), "ERROR", f'worker={worker} component=MetricsFlusher msg="flush failed: connection reset"')
    inv(base - timedelta(minutes=27) + ms(4000), "INFO", f'worker={worker} component=MetricsFlusher msg="flush recovered"')
    o(base + ms(1200), "ERROR", f'trace={ids.trace()} span={ids.span()} msg="payment declined: card_expired"')
    pay(base + ms(2000), "ERROR", f'intent={ids.intent()} order={ids.order()} msg="charge failed: card_declined"')

    # ---- background noise to reach the target sizes ----------------------------
    start = base - timedelta(minutes=40)

    def rand_t():
        return start + timedelta(milliseconds=rng.randrange(0, 80 * 60 * 1000))

    def fill(lines, target_bytes, maker):
        while sum(len(l) + 1 for _, l in lines) < target_bytes:
            maker()

    def gw_noise():
        t, r, o2 = rand_t(), ids.req(), ids.order()
        path = rng.choice(PATHS).format(o=o2)
        status = rng.choices([200, 201, 204, 400, 401, 404, 429, 500, 502, 503, 504], [50, 8, 5, 4, 3, 4, 3, 2, 2, 2, 2])[0]
        g(t, "INFO", f'req={r} method={rng.choice(["GET", "POST", "PUT"])} path={path} order={o2} client={ids.ip()} msg="request received"')
        if rng.random() < 0.5:
            g(t + ms(3), "INFO", f'req={r} upstream={rng.choice(["orders", "catalog", "users"])} trace={ids.trace()} msg="forwarding to upstream"')
        lvl = "ERROR" if status >= 500 else ("WARN" if status >= 400 else "INFO")
        g(t + ms(rng.randrange(5, 3000)), lvl, f'req={r} status={status} latency_ms={rng.randrange(5, 3000)} msg="{"ok" if status < 400 else "request failed"}"')

    def orders_noise():
        t, tr, sp, o2 = rand_t(), ids.trace(), ids.span(), ids.order()
        o(t, "INFO", f'trace={tr} span={sp} order={o2} msg="{rng.choice(["checkout started", "cart validated", "order loaded", "address verified"])}"')
        if rng.random() < 0.5:
            h = ids.hold()
            o(t + ms(20), "INFO", f'trace={tr} span={sp} step=reserve_inventory hold={h} msg="waiting for inventory hold"')
            o(t + ms(rng.randrange(40, 900)), "INFO", f'trace={tr} span={sp} hold={h} msg="inventory hold confirmed"')
        if rng.random() < 0.1:
            o(t + ms(1000), rng.choice(["WARN", "ERROR"]), f'trace={tr} span={sp} msg="{rng.choice(["db query slow (1840ms)", "retrying tax service", "coupon service timeout", "optimistic lock conflict, retrying"])}"')

    def inv_noise():
        t, h, w = rand_t(), ids.hold(), rng.choice(workers)
        inv(t, "INFO", f'hold={h} sku=SKU-{rng.randrange(1000, 9999)} worker={w} queue_depth={rng.randrange(0, 12)} component=HoldQueueProcessor msg="hold queued"')
        inv(t + ms(rng.randrange(20, 600)), "INFO", f'hold={h} worker={w} component=HoldQueueProcessor msg="hold confirmed"')
        if rng.random() < 0.15:
            c = rng.choice(NOISE_COMPONENTS)
            inv(t + ms(50), rng.choice(["WARN", "ERROR"]), f'worker={w} component={c} msg="{rng.choice(["retrying after timeout", "supplier feed malformed row skipped", "cache miss storm", "slow disk write (900ms)"])}"')

    def pay_noise():
        t, i2, o2 = rand_t(), ids.intent(), ids.order()
        pay(t, "INFO", f'intent={i2} order={o2} amount_cents={rng.randrange(500, 50000)} msg="payment intent created"')
        pay(t + ms(rng.randrange(100, 4000)), rng.choice(["INFO", "INFO", "INFO", "ERROR"]),
            f'intent={i2} msg="{rng.choice(["intent confirmed", "charge succeeded", "3ds challenge sent", "charge failed: insufficient_funds"])}"')

    fill(G, 70_000, gw_noise)
    fill(O, 80_000, orders_noise)
    fill(I, 85_000, inv_noise)
    fill(P, 60_000, pay_noise)

    logs = Path(ws) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for name, lines in (("gateway", G), ("orders", O), ("inventory", I), ("payments", P)):
        lines.sort(key=lambda x: x[0])
        (logs / f"{name}.log").write_text("\n".join(l for _, l in lines) + "\n", encoding="utf-8")

    common = {"gateway_request_id": req, "upstream_trace_id": trace, "hold_id": hold, "worker": worker,
              "root_cause_component": cls, "payment_intent_id": intent}
    return {
        "A": dict(common, gateway_status=502, gateway_latency_ms=latency, hold_wait_ms=wait_ms,
                  queue_depth=depth, root_cause_first_error_at=ts(first_err), root_cause_source=src),
        "B": dict(common, orders_span_id=span, payment_amount_cents=amount, hold_sku=sku,
                  gateway_client_ip=client_ip, root_cause_resource=resource, root_cause_log="logs/inventory.log"),
    }


def setup(ws, variant, seed):
    expected = generate(ws, seed)[variant]
    (Path(ws) / "TASK.md").write_text(prompt(variant), encoding="utf-8")
    return expected


def check(ws, expected):
    """Score REPORT.json key by key (value and JSON type must match)."""
    p = Path(ws) / "REPORT.json"
    if not p.is_file():
        return 0, 12, ["REPORT.json missing"]
    try:
        got = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        return 0, 12, [f"REPORT.json invalid: {e}"]
    problems = []
    if set(got) != set(expected):
        problems.append(f"keys differ: missing {sorted(set(expected) - set(got))}, extra {sorted(set(got) - set(expected))}")
    points = 0
    for k, v in expected.items():
        if k in got and got[k] == v and type(got[k]) is type(v):
            points += 1
        else:
            problems.append(f"{k}: got {got.get(k)!r}, want {v!r}")
    return points, 12, problems
