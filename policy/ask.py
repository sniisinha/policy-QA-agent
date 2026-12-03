"""Policy and compliance Q&A: question -> cited answer, or "not covered".

Usage: python3 policy/ask.py "<question>" [session_id] [--json]
Prints exactly one JSON object to stdout: {"status", "message"}; with --json also
"outcome" ("answered" | "partial" | "not_covered"), "citations" and "calls".

Pipeline (3-5 model calls):
  1. redact personal identifiers from the question (they are never sent or stored)
  2. rewrite: standalone question + keyword queries (uses session history)
  3. retrieve: BM25 for every query, fused by reciprocal rank, plus neighbouring paragraphs
  4. relevance gate: the model labels each passage; none "answers" -> not covered
  5. answer: JSON claims, each with a cited passage and an exact quote
  6. verify: deterministic quote/number checks; one repair round; failures are dropped
  7. review: an independent call checks each claim against its quote
  8. compose the message from verified claims only (plus status/proposed-guidance notes)
"""

import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import llm_client  # noqa: E402
import sessions  # noqa: E402
from index import Index  # noqa: E402
from qa_prompts import (ANSWER_PROMPT, GATE_PROMPT, REPAIR_NOTE, REVIEW_PROMPT, REWRITE_PROMPT,  # noqa: E402
                        SYSTEM)
from verify_citations import check_claims  # noqa: E402

# Seconds for the whole answer / for one model call. The defaults suit a hosted GPU server;
# a local llama.cpp server on a laptop reads prompts ~10x slower, so raise both there.
TIME_BUDGET = int(os.environ.get("POLICY_TIME_BUDGET", "150"))
CALL_TIMEOUT = int(os.environ.get("POLICY_CALL_TIMEOUT", "60"))
TOP_K = 8                  # passages after fusion, before neighbours
MAX_PASSAGES = 12
MAX_PASSAGE_WORDS = 3600   # all passages together (~5K tokens)
SESSION_TTL = 24 * 3600    # follow-up context expires after a day
HISTORY_TURNS = 3
DEBUG = os.environ.get("AGENT_DEBUG") == "1"
DISCLAIMER = "This answer quotes the policy documents; it is not legal advice."


def log(*args):
    print("[policy]", *args, file=sys.stderr)


def debug(*args):
    if DEBUG:
        log(*args)


# ------------------------------------------------------------ redaction ------
PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("BU-ID", re.compile(r"\bU\d{8}\b", re.I)),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}\b")),
]


def redact(text):
    """Replace personal identifiers with [EMAIL], [SSN], ... Returns (text, kinds found)."""
    found = []
    for kind, rx in PII_PATTERNS:
        text, n = rx.subn(f"[{kind}]", text)
        if n:
            found.append(kind)
    return text, found


# ------------------------------------------------------------ helpers --------
def parse_json(content):
    """First JSON object in a model reply (tolerates ```json fences and trailing text)."""
    if not content:
        return None
    i = content.find("{")
    while i >= 0:
        try:
            obj, _ = json.JSONDecoder(strict=False).raw_decode(content[i:])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        i = content.find("{", i + 1)
    return None


def call(task, tail, context=None, max_tokens=800, deadline=None):
    """One model call. Every call shares the same system prompt, and calls about the same
    passages put them first, so the server can reuse the processed prefix (llama.cpp prompt
    cache / vLLM prefix caching) instead of re-reading ~5K tokens of passages each time."""
    remaining = (deadline - time.monotonic()) if deadline else CALL_TIMEOUT
    if remaining < 8:
        raise TimeoutError("out of time")
    user = (f"{context}\n\n" if context else "") + f"### Task\n{task}\n\n{tail}"
    reply = llm_client.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                            max_tokens=max_tokens, temperature=0.0, timeout=min(CALL_TIMEOUT, remaining - 3))
    content = re.sub(r"<think>.*?</think>", "", reply.get("content") or "", flags=re.S).strip()
    debug("reply:", content[:600])
    return parse_json(content)


def cite_label(chunk):
    """Human-readable citation: "GDPR Art. 17(1)", "BU Record Retention Table > Payroll Vouchers"."""
    cid = chunk["id"].split(":", 1)[1].split("#")[0].split("~")[0]
    if chunk["doc_id"] == "gdpr":
        m = re.fullmatch(r"art(\d+)(?:\.(\d+))?(\((\d+)\))?", cid)
        if m:
            return f"GDPR Art. {m.group(1)}" + (f"({m.group(2)})" if m.group(2) else "") + (m.group(3) or "")
        m = re.fullmatch(r"recital(\d+)", cid)
        if m:
            return f"GDPR Recital {m.group(1)}"
    tail = chunk["section"].split(" > ")[-1] if chunk.get("section") else ""
    if chunk["doc_id"].startswith(("fr-", "ecfr-")) and re.match(r"^(supp[A-Z]\.)?[IVX]+(\.|$)|^[A-Z](\.|$)", cid):
        return f"{chunk['doc_short']} § {cid}" + (f" ({tail})" if tail else "")
    return f"{chunk['doc_short']} > {tail}" if tail and tail != chunk["doc_short"] else chunk["doc_short"]


def group_key(chunk_id):
    """Chunks that belong together: the paragraphs of one GDPR article, or the pieces of a
    section that was split for size."""
    base = chunk_id.split("#")[0].split("~")[0]
    m = re.match(r"(gdpr:art\d+)", base)
    return m.group(1) if m else base


# ------------------------------------------------------------ retrieval ------
def retrieve(idx, queries):
    """Reciprocal-rank fusion over the queries, then neighbours of the top hits."""
    fused, best = {}, {}
    for q in queries:
        for rank, hit in enumerate(idx.search(q, k=20)):
            fused[hit["id"]] = fused.get(hit["id"], 0) + 1 / (60 + rank)
            best[hit["id"]] = max(best.get(hit["id"], 0), hit["score"])
    ranked = sorted(fused, key=lambda cid: -fused[cid])[:TOP_K]
    position = {c["id"]: i for i, c in enumerate(idx.chunks)}
    chosen = list(ranked)
    for cid in ranked[:4]:
        key, pos = group_key(cid), position[cid]
        siblings = [c["id"] for c in idx.chunks[max(0, pos - 3): pos + 4]
                    if group_key(c["id"]) == key and c["id"] not in chosen]
        siblings.sort(key=lambda s: abs(position[s] - pos))
        chosen += siblings[:2]
    out, words = [], 0
    for cid in chosen[:MAX_PASSAGES]:
        chunk = idx.get(cid)
        n = len(chunk["text"].split())
        if out and words + n > MAX_PASSAGE_WORDS:
            continue
        out.append(dict(chunk, score=round(best.get(cid, 0), 2)))
        words += n
    return out


def passage_block(pid, chunk):
    text = chunk["text"].replace("</passage>", "</ passage>")
    status = "" if chunk["status"] == "in force" else f' status="{chunk["status"]}"'
    return f'<passage id="{pid}" source="{cite_label(chunk)}"{status}>\n{text}\n</passage>'


# ------------------------------------------------------------ pipeline -------
def not_covered(related, question_kinds=None):
    msg = "The policy documents I have don't cover this question, so I can't give a sourced answer."
    if related:
        labels = []
        for c in related:
            if cite_label(c) not in labels:
                labels.append(cite_label(c))
        msg += " Closest related sections: " + "; ".join(labels[:3]) + "."
    msg += " Please check with the policy owner (e.g. Compliance, HR or Finance)."
    return msg


def answer(question, history=None, idx=None):
    """Returns a result dict: status, message, outcome, citations, trace."""
    start = time.monotonic()
    deadline = start + TIME_BUDGET
    idx = idx or Index.load()
    trace = {}

    # 2. rewrite
    convo = ""
    for turn in (history or [])[-HISTORY_TURNS:]:
        convo += f"Employee: {turn['question']}\nAssistant: {turn['message'][:500]}\n"
    rewrite = call(REWRITE_PROMPT, (f"Conversation so far:\n{convo}\n" if convo else "")
                   + f"Question: {question}", max_tokens=300, deadline=deadline) or {}
    standalone = str(rewrite.get("question") or question).strip()
    queries = [standalone] + [str(q) for q in (rewrite.get("queries") or []) if str(q).strip()][:4]
    if standalone != question and not history:
        queries.append(question)
    trace["queries"] = queries

    # 3. retrieve
    chunks = retrieve(idx, queries)
    passages = {f"P{i + 1}": c for i, c in enumerate(chunks)}
    trace["retrieved"] = [(pid, c["id"], c["score"]) for pid, c in passages.items()]
    if not passages:
        return dict(status="success", outcome="not_covered", message=not_covered([]), citations=[], trace=trace)
    context = "\n\n".join(passage_block(pid, c) for pid, c in passages.items())

    # 4. relevance gate
    gate = call(GATE_PROMPT, f"Question: {standalone}", context, max_tokens=400, deadline=deadline) or {}
    labels = {k.strip(): str(v).lower() for k, v in (gate.get("labels") or {}).items() if k.strip() in passages}
    trace["labels"] = labels
    answering = [pid for pid in passages if labels.get(pid) == "answers"]
    related = [passages[pid] for pid in passages if labels.get(pid) == "related"]
    if not answering:
        return dict(status="success", outcome="not_covered", message=not_covered(related or chunks[:2]),
                    citations=[], trace=trace)

    # 5. answer from the same passage block (cached prefix), pointing at the relevant ones;
    # only passages labelled "answers"/"related" may be cited.
    use = {pid: passages[pid] for pid in passages if labels.get(pid) in ("answers", "related")}
    user = (f"Question: {standalone}\nUse only these passages: " + ", ".join(use)
            + " (the others were judged irrelevant).")
    result = call(ANSWER_PROMPT, user, context, max_tokens=900, deadline=deadline) or {}
    claims = result.get("claims") if isinstance(result.get("claims"), list) else []

    # 6. verify (+ one repair round)
    passed, failed = check_claims(claims, use)
    trace["verify_1"] = [r for _, _, r in failed]
    if failed and time.monotonic() < deadline - 25:
        problems = "\n".join(f"- claim {i + 1} ({c.get('cite')}): {r}" for i, c, r in failed)
        repaired = call(ANSWER_PROMPT, user + "\n\nYour previous answer:\n" + json.dumps(result, ensure_ascii=False)
                        + "\n\n" + REPAIR_NOTE.format(problems=problems), context, max_tokens=900,
                        deadline=deadline)
        if repaired and isinstance(repaired.get("claims"), list):
            p2, f2 = check_claims(repaired["claims"], use)
            if len(p2) >= len(passed):
                result, passed, failed = repaired, p2, f2
        trace["verify_2"] = [r for _, _, r in failed]

    # 7. independent support review
    if passed and time.monotonic() < deadline - 15:
        items = "\n".join(f"{i + 1}. CLAIM: {c['text']}\n   QUOTE: {c['quote']}" for i, c in enumerate(passed))
        review = call(REVIEW_PROMPT, items, max_tokens=200, deadline=deadline) or {}
        verdicts = {str(k): str(v).lower() for k, v in (review.get("results") or {}).items()}
        trace["review"] = verdicts
        passed = [c for i, c in enumerate(passed) if verdicts.get(str(i + 1), "supported") == "supported"]

    outcome = str(result.get("answer_type") or "answered")
    if not passed or outcome == "not_covered":
        return dict(status="success", outcome="not_covered",
                    message=not_covered([use[p] for p in answering] + related), citations=[], trace=trace)
    if outcome not in ("answered", "partial"):
        outcome = "answered"
    return compose(result, passed, use, outcome, trace)


VERDICTS = {"yes": "Yes, according to the policy documents:",
            "no": "No, according to the policy documents:",
            "conditional": "It depends; the policy documents say:",
            "info": "The policy documents say:"}


def compose(result, claims, passages, outcome, trace):
    lines, citations, cited_ids = [VERDICTS.get(str(result.get("verdict")).lower(), VERDICTS["info"])], [], []
    for c in claims:
        chunk = passages[c["cite"].strip("[]")]
        label = cite_label(chunk)
        lines.append(f"- {c['text'].strip()} [{label}]")
        if chunk["id"] not in cited_ids:
            cited_ids.append(chunk["id"])
        citations.append({"chunk": chunk["id"], "label": label, "quote": c["quote"], "url": chunk["url"],
                          "status": chunk["status"]})
    missing = str(result.get("missing") or "").strip()
    if outcome == "partial" and missing:
        lines.append(f"Not covered by the documents: {missing[:200]}")
    statuses = {passages_chunk["status"] for passages_chunk in (c for c in passages.values())
                if passages_chunk["id"] in cited_ids}
    if "proposed" in statuses:
        lines.append("Note: part of this answer cites PROPOSED guidance that is not in force; the final "
                     "version may differ.")
    lines.append("Sources: " + "; ".join(f"{cite_label(passages_by_id(passages, cid))} ({cid})"
                                          for cid in cited_ids))
    lines.append(DISCLAIMER)
    return dict(status="success", outcome=outcome, message="\n".join(lines), citations=citations, trace=trace)


def passages_by_id(passages, chunk_id):
    return next(c for c in passages.values() if c["id"] == chunk_id)


# ------------------------------------------------------------ sessions -------
def load_history(session):
    now = time.time()
    turns = [t for t in session.load() if now - t.get("time", 0) < SESSION_TTL]
    return [{"question": t.get("question", ""), "message": t.get("message", "")} for t in turns]


def main():
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    args = [a for a in sys.argv[1:] if a != "--json"]
    want_json = "--json" in sys.argv[1:]
    question = args[0].strip() if args else ""
    result = {"status": "error", "message": "No question was given."}
    if question:
        question, pii = redact(question)
        if pii:
            log("redacted from the question:", ", ".join(pii))
        session, history = None, []
        try:
            session = sessions.Session("policy-" + args[1]) if len(args) > 1 and args[1].strip() else None
            history = load_history(session) if session else []
        except Exception as e:
            log("session unavailable:", e)
        try:
            result = answer(question, history)
        except Exception as e:
            result = {"status": "error", "message": f"Could not answer: {e}"}
        log(f"model calls: {llm_client.calls_made}")
        debug("trace:", json.dumps(result.get("trace", {}), ensure_ascii=False))
        if session and result.get("status") == "success":
            try:
                session.append({"time": time.time(), "question": question, "message": result["message"],
                                "outcome": result.get("outcome"), "steps": []})
            except Exception as e:
                log("could not save session:", e)
    out = {"status": result["status"], "message": result["message"]}
    if want_json:
        out.update(outcome=result.get("outcome"), citations=result.get("citations", []),
                   calls=llm_client.calls_made)
    real_stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    real_stdout.flush()
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
