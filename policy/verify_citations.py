"""Deterministic citation checks for policy answers.

A claim survives only if:
  - it cites a passage that was actually given to the model;
  - its quote (5+ words) appears verbatim in that passage, after normalizing whitespace,
    quote marks, dashes and case; an ellipsis may join pieces that appear in order;
  - every number in the claim text appears in the quote.
"""

import re
import unicodedata

TRANSLATE = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                           "“": '"', "”": '"', "„": '"', "″": '"',
                           "–": "-", "—": "-", "‒": "-", "−": "-", " ": " "})
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
MIN_QUOTE_WORDS = 5


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").translate(TRANSLATE).lower()
    text = re.sub(r"\s+([%.,;:)])", r"\1", text)      # "4 %" -> "4%", "word ," -> "word,"
    text = re.sub(r"([(])\s+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in(quote, passage):
    """True if the quote occurs in the passage (pieces split by an ellipsis must occur in order)."""
    q = normalize(quote).strip(" \"'")
    pieces = [p.strip(" \"'.,;:") for p in re.split(r"\.\.\.|…|\[\.\.\.\]", q)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    text, pos = normalize(passage), 0
    for p in pieces:
        found = text.find(p, pos)
        if found < 0:
            return False
        pos = found + len(p)
    return True


def numbers(text):
    return {n.replace(",", "") for n in NUMBER.findall(text or "")}


def check_claim(claim, passages):
    """None if the claim passes, else a short reason. `passages` maps P-id -> chunk dict."""
    cite = str(claim.get("cite", "")).strip().strip("[]")
    quote = str(claim.get("quote", "")).strip()
    text = str(claim.get("text", "")).strip()
    if not text:
        return "the claim has no text"
    if cite not in passages:
        return f"cites {cite or 'nothing'}, which is not one of the provided passages"
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return f"the quote must be at least {MIN_QUOTE_WORDS} words copied from {cite}"
    if not quote_in(quote, passages[cite]["text"]):
        return f"the quote does not appear word-for-word in {cite}"
    missing = numbers(text) - numbers(quote)
    if missing:
        return f"the claim states {', '.join(sorted(missing))}, which is not in its quote"
    return None


def check_claims(claims, passages):
    """(passed, failed) where failed is a list of (index, claim, reason)."""
    passed, failed = [], []
    for i, claim in enumerate(claims or []):
        if not isinstance(claim, dict):
            continue
        reason = check_claim(claim, passages)
        if reason:
            failed.append((i, claim, reason))
        else:
            passed.append(claim)
    return passed, failed
