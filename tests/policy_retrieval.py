"""Retrieval-only evaluation for the policy Q&A index (no model calls).

  python3 tests/policy_retrieval.py          # recall@1/3/5/10, MRR, misses, score gaps
  python3 tests/policy_retrieval.py -v       # also print the top hits of every miss

Each answerable question lists gold chunk ids; a hit counts if a retrieved chunk id equals
a gold id or starts with it followed by "#" / "~" (one section split into several chunks).
Not-covered questions have no answer in the corpus: their top score is compared with
the answerable questions' top scores to see whether a score threshold separates them.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "policy"))
from index import Index  # noqa: E402

ANSWERABLE = [
    # GDPR
    ("How long are we allowed to hold on to customers' personal data?", ["gdpr:art5.1"]),
    ("A customer asked us to delete everything we have on them. Do we have to?", ["gdpr:art17.1"]),
    ("How quickly do we need to tell the regulator about a personal data breach?", ["gdpr:art33.1"]),
    ("What's the maximum fine for violating GDPR?", ["gdpr:art83.5", "gdpr:art83.6"]),
    ("When is a company required to appoint a data protection officer?", ["gdpr:art37.1"]),
    ("Do we need proof that a user consented to processing?", ["gdpr:art7.1"]),
    ("Can a 14-year-old consent to our app processing their data?", ["gdpr:art8.1"]),
    ("When must affected individuals be told about a breach of their data?", ["gdpr:art34.1"]),
    ("Can users ask for a copy of their data to move it to another service?", ["gdpr:art20.1"]),
    ("What counts as personal data?", ["gdpr:art4(1)"]),
    ("What does Article 17 say?", ["gdpr:art17"]),
    # BU travel and business expenses
    ("Can I expense alcohol at a business dinner?", ["bu-expense:travel-expense-policies.meals",
                                                     "bu-expense:appendix-b", "bu-expense:appendix-a"]),
    ("Can I fly business class on a university trip?", ["bu-expense:travel-expense-policies.transportation"]),
    ("How soon after a trip do I have to submit my expense report?",
     ["bu-expense:business-expense-policies.expense-reporting-process"]),
    ("Will the university pay for dry cleaning during a long trip?", ["bu-expense:travel-expense-policies.lodging"]),
    ("Can I stay with a friend instead of a hotel and get reimbursed?", ["bu-expense:travel-expense-policies.lodging"]),
    ("Can my spouse's travel costs be reimbursed?", ["bu-expense:travel-expense-policies.spousal-travel"]),
    ("How does the per diem allowance work?", ["bu-expense:travel-expense-policies.per-diem-allowance"]),
    # BU records, data and IT
    ("How long do we keep payroll records?", ["bu-retention:record-of-payments-and-deductions",
                                               "bu-retention:annual-payment-records", "bu-retention:payroll-vouchers",
                                               "bu-retention:time-cards"]),
    ("How long are student disciplinary records retained?", ["bu-retention:disciplinary-records-students"]),
    ("How long are security logs retained?", ["bu-log-retention:standards"]),
    ("Can I share my BU password with a coworker?", ["bu-acceptable-use:university-policy"]),
    ("What is Restricted Use data?", ["bu-data-classification:standard.classification-levels.restricted-use"]),
    # Banking guidance
    ("What should a bank consider when ending a relationship with a vendor?", ["fr-2023-12340:IV.C.5"]),
    ("What due diligence should a bank do before signing with a third-party provider?", ["fr-2023-12340:IV.C.2"]),
    ("How should banks oversee subcontractors used by their vendors?", ["fr-2023-12340:IV.C.2.l", "fr-2023-12340:IV.C.3",
                                                                       "fr-2023-12340:II.F"]),
    ("What is the board's role in the bank's information security program?", ["ecfr-12cfr30b:III.A"]),
    ("When must a bank notify customers about unauthorized access to their information?",
     ["ecfr-12cfr30b:suppA.III.A"]),
    ("How should banks dispose of customer information?", ["ecfr-12cfr30b:III.C", "ecfr-12cfr30b:I.C"]),
    ("Is the 2026 third-party risk management guidance final yet?", ["fr-2026-18859:dates", "fr-2026-18859:summary"]),
]

NOT_COVERED = [
    "What is our parental leave policy?",
    "How many vacation days do new employees get?",
    "Can I work remotely from another country for a month?",
    "What is the dress code for client meetings?",
    "Are employees allowed to trade crypto on work computers?",
    "What is the 401k matching percentage?",
    "How do I request a standing desk?",
    "What are the rules for bringing a dog to the office?",
    "Can I expense a gym membership?",
    "What is the company's policy on dating coworkers?",
]


def hit(chunk_id, gold):
    return any(chunk_id == g or chunk_id.startswith(g + "#") or chunk_id.startswith(g + "~")
               or chunk_id.startswith(g + ".") or chunk_id.startswith(g + "(") or chunk_id.startswith(g + "-")
               for g in gold)


def main():
    verbose = "-v" in sys.argv
    idx = Index.load()
    ranks, top_scores, misses = [], [], []
    for q, gold in ANSWERABLE:
        hits = idx.search(q, k=10)
        rank = next((i + 1 for i, h in enumerate(hits) if hit(h["id"], gold)), None)
        ranks.append(rank)
        top_scores.append(hits[0]["score"] if hits else 0)
        if rank is None or rank > 3:
            misses.append((q, gold, rank, hits))
    n = len(ranks)
    for k in (1, 3, 5, 10):
        print(f"recall@{k:<2d} {sum(1 for r in ranks if r and r <= k) / n:.2f}")
    print(f"MRR       {sum(1 / r for r in ranks if r) / n:.2f}")
    print(f"\nrank > 3 or missing ({len(misses)}):")
    for q, gold, rank, hits in misses:
        print(f"  [{rank or '-'}] {q}  (gold {gold[0]})")
        if verbose:
            for h in hits[:5]:
                print(f"        {h['score']:6.2f} {h['id']}")
    nc = [(idx.search(q, k=1) or [{"score": 0}])[0]["score"] for q in NOT_COVERED]
    print("\ntop score  answerable: min %.1f  median %.1f" % (min(top_scores), sorted(top_scores)[n // 2]))
    print("top score  not covered: max %.1f  median %.1f" % (max(nc), sorted(nc)[len(nc) // 2]))
    for q, s in sorted(zip(NOT_COVERED, nc), key=lambda x: -x[1])[:4]:
        print(f"  {s:5.1f}  {q}")


if __name__ == "__main__":
    main()
