"""BM25 retrieval over policy/corpus/chunks.json (stdlib only).

  from index import Index
  idx = Index.load()
  for hit in idx.search("how long do we keep payroll records", k=5):
      print(hit["score"], hit["id"])

  python3 policy/index.py "can I expense alcohol?"     # quick manual search

Scoring is BM25 (k1=1.2, b=0.75) over the chunk text plus its section path and document
title (counted twice: headings are short and very informative). Query words are stemmed
and expanded with a small synonym map; expansions count at half weight so the user's own
words dominate. Explicit references ("Article 17", "Art. 5(1)", "Recital 39") are matched
exactly and boost those chunks.
"""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNKS = HERE / "corpus" / "chunks.json"

K1, B = 1.2, 0.75
SYNONYM_WEIGHT = 0.5
REFERENCE_BOOST = 8.0
# GDPR recitals explain the articles but are not binding: rank them slightly below.
SECTION_PRIOR = [(re.compile(r"^gdpr:recital"), 0.85)]

STOPWORDS = set("""
a an and are as at be been being but by can could did do does doing for from had has have
having how i if in into is it its may me might must my no not of on or our shall should so
than that the their them then there these they this those to too under up us was we were what
when where which while who whom why will with would you your yours about any all also am
policy policies standard standards guidance guideline guidelines rule rules regulation say says
""".split())

# Groups of interchangeable terms (written unstemmed; stemmed on load).
SYNONYMS = [
    ["expense", "expenses", "reimburse", "reimbursement", "reimbursable", "claim"],
    ["keep", "retain", "retention", "store", "storage", "preserve", "hold"],
    ["delete", "deletion", "erase", "erasure", "destroy", "destruction", "dispose", "disposal", "purge"],
    ["personal data", "personal information", "pii", "personally identifiable"],
    ["vendor", "supplier", "third party", "third-party", "service provider", "contractor", "outsourcing"],
    ["breach", "incident", "unauthorized access", "compromise"],
    ["alcohol", "alcoholic", "liquor", "wine", "beer"],
    ["flight", "airfare", "air travel", "airline"],
    ["hotel", "lodging", "accommodation"],
    ["meal", "meals", "food", "dining", "dinner", "lunch", "breakfast", "per diem"],
    ["car", "vehicle", "rental", "mileage"],
    ["laptop", "computer", "device", "equipment"],
    ["password", "credential", "authentication", "login"],
    ["email", "e-mail", "mail"],
    ["consent", "permission", "agree"],
    ["fine", "penalty", "penalties", "sanction"],
    ["notify", "notification", "notice", "inform", "report"],
    ["receipt", "receipts", "documentation"],
    ["gift", "gifts", "award", "awards"],
    ["spouse", "spousal", "partner", "family"],
    ["appoint", "designate", "assign", "name"],
    ["portability", "port", "move", "transmit"],
    ["definition", "definitions", "define", "meaning", "means", "counts"],
    ["regulator", "supervisory authority", "authority", "agency"],
    ["employee", "employees", "staff", "faculty", "worker"],
    ["fly", "flight", "airfare", "air travel"],
]

REFERENCES = [
    (re.compile(r"\bart(?:icle)?\.?\s*(\d{1,2})(?:\s*\((\d+)\))?", re.I),
     lambda m: f"gdpr:art{m.group(1)}" + (f".{m.group(2)}" if m.group(2) else "")),
    (re.compile(r"\brecital\s*(\d{1,3})", re.I), lambda m: f"gdpr:recital{m.group(1)}"),
]

TOKEN = re.compile(r"[a-z0-9]+")


IRREGULAR = {"kept": "keep", "held": "hold", "paid": "pay", "spent": "spend", "bought": "buy",
             "sent": "send", "made": "make", "gave": "give", "given": "give", "taken": "take",
             "data": "data", "media": "media", "criteria": "criteria", "alcoholic": "alcohol"}
SUFFIXES = (  # (suffix, replacement, minimum word length), first match wins
    ("ational", "ate", 8), ("ization", "ize", 8), ("ations", "ate", 7), ("ation", "ate", 6),
    ("itions", "ite", 7), ("ition", "ite", 6), ("ions", "", 6), ("ion", "", 5),
    ("ments", "", 7), ("ment", "", 6), ("ies", "y", 5), ("sses", "ss", 5),
    ("ings", "", 7), ("ing", "", 6), ("edly", "", 7), ("ied", "y", 5), ("ed", "", 5),
    ("ables", "", 7), ("able", "", 6), ("ibles", "", 7), ("ible", "", 6),
    ("ers", "", 6), ("er", "", 5), ("es", "", 5), ("s", "", 4),
)


def stem(w):
    """A small suffix stripper (a few Porter-style rules): enough to match plurals, verb
    forms and -ion/-ment/-able nouns ("terminated" ~ "termination", "deletion" ~ "delete")."""
    if w in IRREGULAR:
        return IRREGULAR[w]
    if len(w) <= 3 or w.isdigit():
        return w
    for suf, rep, min_len in SUFFIXES:
        if w.endswith(suf) and len(w) >= min_len:
            if suf == "s" and w.endswith(("ss", "us", "is")):
                return w
            if suf == "es" and not w.endswith(("ses", "xes", "zes", "ches", "shes")):
                w = w[:-1]
                break
            w = w[: len(w) - len(suf)] + rep
            break
    # Final silent e and doubled consonants: "delete"/"delet", "planned"/"plan".
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 4 and w[-1] == w[-2] and w[-1] not in "lsz":
        w = w[:-1]
    return w


def tokens(text):
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _synonym_map():
    groups = defaultdict(set)
    for group in SYNONYMS:
        stems = {" ".join(tokens(term)) for term in group}
        stems.discard("")
        for s in stems:
            groups[s] |= stems - {s}
    return groups


class Index:
    def __init__(self, chunks, documents=None):
        self.chunks = chunks
        self.documents = {d["id"]: d for d in (documents or [])}
        self.by_id = {c["id"]: c for c in chunks}
        self.tf, self.lengths = [], []
        df = Counter()
        for c in chunks:
            head = f"{c['section']} {c['doc_title']}"
            toks = tokens(c["text"]) + tokens(head) * 2
            counts = Counter(toks)
            # Bigrams of the body let multi-word synonyms ("third party") match as a unit.
            body = tokens(c["text"])
            counts.update(f"{a} {b}" for a, b in zip(body, body[1:]))
            self.tf.append(counts)
            self.lengths.append(len(toks))
            df.update(counts.keys())
        n = len(chunks)
        self.avg_len = sum(self.lengths) / max(1, n)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.synonyms = _synonym_map()

    @classmethod
    def load(cls, path=CHUNKS):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["chunks"], data.get("documents"))

    def query_terms(self, query):
        """{term: weight}: the query's own stems (and bigrams) at 1.0, synonyms at 0.5."""
        toks = tokens(query)
        terms = Counter({t: 1.0 for t in toks})
        terms.update({f"{a} {b}": 1.0 for a, b in zip(toks, toks[1:])})
        grams = set(toks) | {f"{a} {b}" for a, b in zip(toks, toks[1:])}
        for g in grams:
            for syn in self.synonyms.get(g, ()):
                if syn not in terms:
                    terms[syn] = SYNONYM_WEIGHT
        return {t: w for t, w in terms.items() if t in self.idf}

    def references(self, query):
        refs = set()
        for rx, make in REFERENCES:
            for m in rx.finditer(query):
                refs.add(make(m))
        return refs

    def search(self, query, k=10, docs=None):
        """Top-k chunks as dicts (chunk fields + "score" + "matched" terms)."""
        terms = self.query_terms(query)
        refs = self.references(query)
        scores = []
        for i, c in enumerate(self.chunks):
            if docs and c["doc_id"] not in docs:
                continue
            tf = self.tf[i]
            norm = K1 * (1 - B + B * self.lengths[i] / self.avg_len)
            score, matched = 0.0, []
            for t, w in terms.items():
                f = tf.get(t)
                if f:
                    score += w * self.idf[t] * f * (K1 + 1) / (f + norm)
                    matched.append(t)
            if refs and any(c["id"] == r or c["id"].startswith(r + ".") or c["id"].startswith(r + "(")
                            or c["id"].startswith(r + "#") for r in refs):
                score += REFERENCE_BOOST
            for rx, factor in SECTION_PRIOR:
                if rx.match(c["id"]):
                    score *= factor
            if score > 0:
                scores.append((score, i, matched))
        scores.sort(key=lambda x: -x[0])
        return [dict(self.chunks[i], score=round(s, 3), matched=m) for s, i, m in scores[:k]]

    def get(self, chunk_id):
        return self.by_id.get(chunk_id)


if __name__ == "__main__":
    idx = Index.load()
    q = " ".join(sys.argv[1:]) or "how long can personal data be kept"
    print("terms:", idx.query_terms(q))
    for h in idx.search(q, k=8):
        print(f"{h['score']:6.2f}  {h['id']:55s} {h['text'][:90]!r}")
