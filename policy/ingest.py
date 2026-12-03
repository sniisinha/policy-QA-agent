"""Offline ingest: policy/corpus/raw/* -> policy/corpus/chunks.json.

  python3 policy/ingest.py            # parse every source in policy/corpus/manifest.json

Each source is split along its own structure (GDPR articles/paragraphs, Federal Register
and eCFR numbered headings, BU page headings and table rows), then packed into chunks of
at most MAX_WORDS. Every chunk carries a stable, human-readable id that is also its
citation, e.g. "gdpr:art17.1", "fr-2023-12340:IV.C.2", "bu-expense:lodging".
This is the only step that reads raw HTML; it makes no network calls (downloads are
done separately and recorded in the manifest).
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from html_blocks import blocks  # noqa: E402

CORPUS = HERE / "corpus"
MAX_WORDS = 320
MIN_WORDS = 25


def words(text):
    return len(text.split())


def slug(text, limit=48):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:limit].rstrip("-") or "section"


class Section:
    def __init__(self, label, path, kind="text"):
        self.label = label          # citation suffix, e.g. "art17.1"
        self.path = path            # heading path, e.g. ["Chapter III", "Article 17 Right to erasure"]
        self.kind = kind            # "text" or "table"
        self.lines = []             # block texts
        self.header = None          # table header cells (for "Column: value" rows)


def pack(doc, sections):
    """Sections -> chunks of at most MAX_WORDS, never splitting a block; tiny tail pieces
    are merged into the previous piece of the same section."""
    chunks = []
    for sec in sections:
        lines = [l for l in sec.lines if l.strip()]
        if not lines:
            continue
        if sec.kind == "row":
            pieces = [lines]
        else:
            pieces, cur = [], []
            for line in lines:
                if cur and words(" ".join(cur + [line])) > MAX_WORDS:
                    pieces.append(cur)
                    cur = []
                cur.append(line)
            if cur:
                if pieces and words(" ".join(cur)) < MIN_WORDS and \
                        words(" ".join(pieces[-1] + cur)) <= MAX_WORDS * 1.3:
                    pieces[-1] += cur
                else:
                    pieces.append(cur)
        for k, piece in enumerate(pieces):
            cid = f"{doc['id']}:{sec.label}" + (f"#{k + 1}" if len(pieces) > 1 else "")
            chunks.append({
                "id": cid,
                "doc_id": doc["id"],
                "doc_title": doc["title"],
                "doc_short": doc.get("short", doc["title"]),
                "status": doc.get("status", "in force"),
                "effective": doc.get("effective"),
                "url": doc["url"],
                "section": " > ".join(sec.path),
                "text": "\n".join(piece),
            })
    # Ids must be unique: suffix any repeats.
    seen = {}
    for c in chunks:
        n = seen.get(c["id"], 0)
        seen[c["id"]] = n + 1
        if n:
            c["id"] += f"~{n + 1}"
    return chunks


# ---------------------------------------------------------------- GDPR ------
def parse_gdpr(doc, markup):
    """Recitals (one section each) and articles split by numbered paragraph. Article 4
    (definitions) is split per defined term."""
    bl = blocks(markup, row_sep=" ")
    sections, by_key, titles, chapter = [], {}, {}, ""
    for b in bl:
        ids = b["ids"]
        art = next((i for i in ids if re.fullmatch(r"art_\d+", i)), None)
        rct = next((i for i in ids if re.fullmatch(r"rct_\d+", i)), None)
        cpt = next((i for i in ids if re.fullmatch(r"cpt_[IVXL]+", i)), None)
        if cpt and not art and b["text"].startswith("CHAPTER"):
            chapter = re.sub(r"^CHAPTER", "Chapter", b["text"])
            continue
        if rct:
            n = rct.split("_")[1]
            key = ("rct", n)
            if key not in by_key:
                by_key[key] = Section(f"recital{n}", [f"Recital {n}"])
                sections.append(by_key[key])
            by_key[key].lines.append(b["text"])
            continue
        if not art:
            continue
        n = art.split("_")[1]
        if b["text"] == f"Article {n}":
            continue
        if any(i == f"{art}.tit_1" for i in ids):
            titles[n] = b["text"]
            continue
        para = next((i for i in ids if re.fullmatch(r"\d{3}\.\d{3}", i)), None)
        label = f"art{n}"
        if para:
            label += f".{int(para.split('.')[1])}"
        elif n == "4":
            m = re.match(r"\((\d+)\)", b["text"])
            if m:
                label += f"({m.group(1)})"
            elif ("art", label) in by_key or not b["text"].startswith("For the purposes"):
                label = next(reversed([k[1] for k in by_key if k[0] == "art" and k[1].startswith("art4")]),
                             label)
        key = ("art", label)
        if key not in by_key:
            head = f"Article {n}" + (f" {titles[n]}" if n in titles else "")
            by_key[key] = Section(label, [p for p in (chapter, head) if p])
            sections.append(by_key[key])
        by_key[key].lines.append(b["text"])
    # GDPR Article 4 intro line ("For the purposes of this Regulation:") alone is useless.
    return [s for s in sections if not (s.label == "art4" and words(" ".join(s.lines)) < 10)]


# ----------------------------------------------------- Federal Register -----
LOWER_ROMAN = r"(?:i{1,3}|iv|v|vi{1,3}|ix|x)"
NUMBERING = re.compile(r"^(?:([IVX]+)|([A-Z])|(\d+)|(" + LOWER_ROMAN + r")|([a-z]))[.)]\s")


def numbering(heading, prev_upper=None, prev_lower=None):
    """(rank, token) of a numbered heading, or None. Ranks nest: I. > A. > 1. > a. > i.
    A lone "i"/"v"/"x" right after "h"/"u"/"w" is a letter, not a roman numeral."""
    m = NUMBERING.match(heading)
    if not m:
        return None
    upper_roman, upper, digit, lower_roman, lower = m.groups()
    if upper_roman and upper_roman in ("I", "V", "X") and prev_upper in ("H", "U", "W"):
        upper, upper_roman = upper_roman, None
    if lower_roman and len(lower_roman) == 1 and prev_lower and prev_lower == chr(ord(lower_roman.upper()) - 1):
        lower, lower_roman = lower_roman, None
    for rank, token in enumerate((upper_roman, upper, digit, lower, lower_roman), 1):
        if token:
            return rank, token
    return None


def parse_federal_register(doc, markup):
    """Sections follow the heading tree. Numbered headings nest by numbering type (so an
    "a." heading sits under the preceding "2." even when both are <h4>); unnumbered ones
    by tag level. Citation labels use the numbering tokens only ("IV.C.2.a"), plus a slug
    when the deepest heading is unnumbered."""
    bl = blocks(markup)
    sections, stack, sec = [], [], None     # stack: dicts {heading, level, rank, token}
    skip_heads = {"AGENCY:", "ACTION:", "FOR FURTHER INFORMATION CONTACT:", "ADDRESSES:", "Table of Contents"}
    skipping = True
    last_letter = {}                          # rank -> last letter token seen at that rank
    for b in bl:
        text = b["text"].replace("Back to Citation", "").strip()
        if not text or text.startswith(("[FR Doc.", "BILLING CODE")):
            continue
        tag = b["tag"]
        if tag in ("h1", "h2", "h3", "h4", "h5"):
            level = int(tag[1])
            if text in skip_heads:
                skipping = True
                continue
            skipping = False
            heading = text.rstrip(":")
            if level == 1:
                stack = []
                heading = heading.title()
            num = numbering(heading, last_letter.get(2), last_letter.get(4))
            if num:
                rank, token = num
                while stack and ((stack[-1]["rank"] and stack[-1]["rank"] >= rank)
                                 or (not stack[-1]["rank"] and stack[-1]["level"] >= level)):
                    stack.pop()
                if rank in (2, 4):
                    last_letter[rank] = token.upper()
                for r in [r for r in last_letter if r > rank]:
                    del last_letter[r]
            else:
                rank, token = None, None
                while stack and stack[-1]["level"] >= level and stack[-1]["level"] > 1 or \
                        (stack and level == 1):
                    stack.pop()
            stack.append({"heading": heading, "level": level, "rank": rank, "token": token})
            tokens = [e["token"] for e in stack if e["token"]]
            if not stack[-1]["token"]:
                tokens.append(slug(heading, 32))
            sec = Section(".".join(tokens), [e["heading"] for e in stack])
            sections.append(sec)
            continue
        if skipping or sec is None:
            continue
        if any(i.startswith("footnote-") for i in b["ids"]):
            text = "Footnote: " + text
        sec.lines.append(text)
    return sections


# ---------------------------------------------------------------- eCFR ------
def parse_ecfr(doc, markup):
    """Headings are written inline ("I. Introduction", "A. Scope. The Guidelines ...");
    the body starts at the second "I. Introduction" (the first is the table of contents)."""
    bl = [b for b in blocks(markup) if b["tag"] in ("p", "li", "tr")]
    starts = [k for k, b in enumerate(bl) if b["text"] == "I. Introduction"]
    bl = bl[starts[1]:] if len(starts) > 1 else bl
    sections, roman, letter, sec = [], None, None, None
    prefix, top = "", []
    for b in bl:
        text = b["text"]
        if text.startswith("Supplement A to Appendix B"):
            prefix, top, roman = "suppA.", ["Supplement A: " + text.split("\u2014", 1)[-1]], None
            continue
        m1 = re.fullmatch(r"([IVX]+)\.\s+(.+)", text)
        m2 = (re.match(r"([A-H])\.\s+([A-Z][^.]{2,80})\.\s*(.*)", text)
              or re.fullmatch(r"([A-H])\.\s+([A-Z][^.]{2,80})()", text) if words(text) <= 10 else
              re.match(r"([A-H])\.\s+([A-Z][^.]{2,80})\.\s*(.*)", text))
        if m1 and words(text) <= 12:
            roman, letter = f"{m1.group(1)}. {m1.group(2)}", None
            sec = Section(prefix + m1.group(1), top + [roman])
            sections.append(sec)
            continue
        if m2 and roman:
            letter = f"{m2.group(1)}. {m2.group(2)}"
            sec = Section(f"{prefix}{roman.split('.')[0]}.{m2.group(1)}", top + [roman, letter])
            sections.append(sec)
            if m2.group(3):
                sec.lines.append(m2.group(3))
            continue
        if sec is None:
            continue
        if text.startswith(("Editorial Note", "[")) and "FR" in text:
            continue
        sec.lines.append(text)
    return sections


# ---------------------------------------------------------------- BU --------
NAV_HEADS = re.compile(r"^(table of contents|additional resources regarding this policy)$", re.I)


def parse_bu(doc, markup):
    i, j = markup.find("<main"), markup.find("</main>")
    bl = blocks(markup[i:j + 7] if i >= 0 and j > i else markup)
    sections, path, levels, sec, skipping = [], [], [], None, False
    header = None
    intro = Section("intro", [doc["title"]])
    sections.append(intro)
    for b in bl:
        text, tag = b["text"], b["tag"]
        if tag in ("h1", "h2", "h3", "h4"):
            level = int(tag[1])
            if NAV_HEADS.match(text):
                skipping = True
                continue
            if skipping and level > 2:
                continue
            skipping = False
            while levels and levels[-1] >= level:
                levels.pop()
                path.pop()
            path.append(text)
            levels.append(level)
            sec = Section(".".join(slug(p, 32) for p in path), [doc["title"]] + list(path))
            sections.append(sec)
            header = None
            continue
        if skipping or tag in ("h5", "h6"):
            continue
        target = sec or intro
        if tag == "tr":
            cells = text.split(" | ")
            if header is None and doc.get("table_rows") and len(cells) >= 3:
                header = cells
                continue
            if header and doc.get("table_rows"):
                # One chunk per record row, written as "Column: value" lines.
                base = "" if target is intro else target.label + "."
                row = Section(f"{base}{slug(cells[1] if len(cells) > 1 else cells[0], 40)}",
                              target.path + [cells[1] if len(cells) > 1 else cells[0]], kind="row")
                row.lines = [f"{h}: {c}" for h, c in zip(header, cells) if c]
                sections.append(row)
                continue
        target.lines.append(text)
    return sections


PARSERS = {"gdpr": parse_gdpr, "federal_register": parse_federal_register, "ecfr": parse_ecfr,
           "bu": parse_bu}


def build(manifest_path=CORPUS / "manifest.json", out_path=CORPUS / "chunks.json"):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    chunks = []
    for doc in manifest["documents"]:
        markup = (CORPUS / "raw" / doc["file"]).read_text(encoding="utf-8")
        sections = PARSERS[doc["format"]](doc, markup)
        doc_chunks = pack(doc, sections)
        print(f"{doc['id']:22s} {len(sections):4d} sections -> {len(doc_chunks):4d} chunks", file=sys.stderr)
        chunks += doc_chunks
    Path(out_path).write_text(json.dumps({"documents": manifest["documents"], "chunks": chunks},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(chunks)} chunks to {out_path}", file=sys.stderr)
    return chunks


if __name__ == "__main__":
    build()
