"""Test cases for the four task types.

Each case:
  files       seed files {path: content} placed in a fresh workspace
  prompt      the request passed to run_agent.sh
  status      expected JSON status ("success" / "error")
  expect      {path: exact content} files that must exist with this content
  absent      paths that must not exist afterwards
  facts       for read tasks: each item must appear in `message`
              (an item may be a tuple of acceptable alternatives)
  summary     for summary tasks: {"path", "facts", "max_words", "bullets"}
Every seed file not named in `expect`/`absent` (or as a summary output)
must be unchanged afterwards.
"""

# ---------------------------------------------------------------------------
# 1. Create
# ---------------------------------------------------------------------------
CREATE = [
    dict(name="create_abc_foo",
         files={"readme.txt": "unrelated\n"},
         prompt="Create foo.txt inside the abc directory. The file should contain: foo",
         expect={"abc/foo.txt": "foo"}),
    dict(name="create_folder1_bar",
         files={"folder1/other.txt": "keep me\n"},
         prompt="In folder1, make a file named bar.txt containing the single line hello world.",
         expect={"folder1/bar.txt": "hello world"}),
    dict(name="create_quoted_sentence",
         files={},
         prompt='Write "Meeting moved to Friday at 3 PM." to announcements/update.txt.',
         expect={"announcements/update.txt": "Meeting moved to Friday at 3 PM."}),
    dict(name="create_empty_flag",
         files={"data.csv": "a,b\n1,2\n"},
         prompt="Make an empty file named ready.flag in the current directory.",
         expect={"ready.flag": ""}),
    dict(name="create_three_lines",
         files={},
         prompt="I want you to create data/colors.txt with these three lines in this order: red, green, blue.",
         expect={"data/colors.txt": "red\ngreen\nblue\n"}),
    dict(name="create_says",
         files={},
         prompt="Please make a new file called notes/todo.md that says: Buy milk",
         expect={"notes/todo.md": "Buy milk"}),
    dict(name="create_deep_nested",
         files={},
         prompt="Create the file a/b/c/answer.txt whose only content is the number 42.",
         expect={"a/b/c/answer.txt": "42"}),
    dict(name="create_unicode",
         files={},
         prompt="Create café/menu.txt containing exactly: Crème brûlée — €8",
         expect={"café/menu.txt": "Crème brûlée — €8"}),
    dict(name="create_overwrite_existing_dir",
         files={"config/base.ini": "[base]\nx=1\n"},
         prompt="Add a file settings.ini to the config folder with the content mode=dark",
         expect={"config/settings.ini": "mode=dark"}),
]

# ---------------------------------------------------------------------------
# 2. Delete
# ---------------------------------------------------------------------------
DELETE = [
    dict(name="delete_notes_draft",
         files={"notes/old-draft.txt": "old\n", "notes/new-draft.txt": "new\n"},
         prompt="Delete notes/old-draft.txt.",
         absent=["notes/old-draft.txt"]),
    dict(name="delete_cache",
         files={"temporary/cache.txt": "cache\n", "temporary/keep.txt": "keep\n"},
         prompt="Remove temporary/cache.txt.",
         absent=["temporary/cache.txt"]),
    dict(name="delete_todo_old",
         files={"todo-old.md": "- old\n", "todo.md": "- new\n"},
         prompt="I no longer need todo-old.md. Delete it.",
         absent=["todo-old.md"]),
    dict(name="delete_january_log",
         files={"archive/2024/january.log": "jan\n", "archive/2024/february.log": "feb\n",
                "archive/2024/march.log": "mar\n", "archive/2023/january.log": "old jan\n"},
         prompt="Delete archive/2024/january.log, but leave the other log files unchanged.",
         absent=["archive/2024/january.log"]),
    dict(name="delete_records_duplicate",
         files={"records/duplicate.csv": "id\n1\n", "records/original.csv": "id\n1\n",
                "duplicate.csv": "top-level copy, keep\n"},
         prompt="Please get rid of the file named duplicate.csv in the records directory.",
         absent=["records/duplicate.csv"]),
    dict(name="delete_with_spaces",
         files={"my notes.txt": "x\n", "my notes v2.txt": "y\n"},
         prompt='Delete the file "my notes.txt".',
         absent=["my notes.txt"]),
    dict(name="delete_missing_is_error",
         files={"present.txt": "here\n"},
         prompt="Delete ghost.txt.",
         status="error"),
]

# ---------------------------------------------------------------------------
# 3. Read and answer
# ---------------------------------------------------------------------------
SCHEDULE = """CS 598 Course Schedule — Fall 2026

Week 1 (Sep 2): Course introduction
Week 5 (Sep 30): Project proposal due
Week 9 (Oct 28): Midterm checkpoint demo
Week 13 (Nov 25): No class — Thanksgiving break
Week 15 (Dec 9): Final presentation
Dec 16: Final report due by 11:59 PM
"""

INVENTORY = """Office Supply Inventory (updated Monday)

Item                 | Color | In stock | On order
---------------------|-------|----------|---------
Spiral notebook      | red   | 12       | 0
Spiral notebook      | blue  | 37       | 20
Gel pen              | blue  | 140      | 0
Sticky notes (pack)  | yellow| 58       | 10
Binder clips (box)   | black | 9        | 5
"""

POLICY = """Travel Reimbursement Policy

1. Eligibility
Full-time employees and approved contractors who travel on company business are eligible for reimbursement. Interns are not eligible.

2. Covered expenses
Airfare (economy), lodging up to $200 per night, and meals up to $60 per day.

3. Submission
Claims must be submitted through the Expense Portal within 30 days of the trip end date, with itemized receipts attached. Late claims will not be processed.
"""

EXPERIMENT = """# Experiment 14: ResNet-50 fine-tuning

## Setup
- Training set: 48,000 images
- Validation set: 6,000 images
- Test set: 6,000 images
- Epochs: 30, batch size 128, learning rate 3e-4

## Results
| Split      | Accuracy |
|------------|----------|
| Train      | 98.7%    |
| Validation | 92.4%    |
| Test       | 91.8%    |

Notes: test accuracy measured with the final checkpoint (epoch 30).
"""

MEETING = """Release Planning — Meeting Notes (April 14)

Attendees: Dana Kim, Luis Ortega, Priya Shah, Tom Becker

- Luis Ortega presented the QA report; 3 blocking bugs remain.
- Priya Shah will own the production deployment.
- The deployment is scheduled for Thursday, April 23 at 10:00 AM UTC.
- Tom Becker will update the customer-facing changelog by April 21.
- Next sync: April 20.
"""

CONFIG_JSON = """{
  "service": "billing-api",
  "port": 8443,
  "max_connections": 250,
  "region": "us-east-2",
  "retry_policy": {"attempts": 4, "backoff_seconds": 15}
}
"""

READ = [
    dict(name="read_schedule",
         files={"schedule.txt": SCHEDULE},
         prompt="According to schedule.txt, what date is the final presentation?",
         facts=[("Dec 9", "December 9")]),
    dict(name="read_inventory",
         files={"inventory.txt": INVENTORY},
         prompt="Read inventory.txt. How many blue notebooks are currently in stock?",
         facts=["37"]),
    dict(name="read_policy",
         files={"policy.txt": POLICY},
         prompt="Based on policy.txt, who is eligible for reimbursement and what is the submission deadline?",
         facts=["full-time", "contractor", "30 days"]),
    dict(name="read_experiment",
         files={"experiment.md": EXPERIMENT},
         prompt="Read experiment.md and report the test accuracy and the size of the test set.",
         facts=["91.8", ("6,000", "6000")]),
    dict(name="read_meeting",
         files={"meeting_notes.txt": MEETING},
         prompt="According to meeting_notes.txt, who is responsible for the deployment and when is it scheduled?",
         facts=["Priya", "April 23"]),
    dict(name="read_nested_json",
         files={"services/billing/config.json": CONFIG_JSON, "notes.txt": "port is 9000 in staging\n"},
         prompt="Look at services/billing/config.json. Which port does the service use, and how many retry attempts are configured?",
         facts=["8443", "4"]),
    dict(name="read_missing_is_error",
         files={"other.txt": "nothing\n"},
         prompt="According to schedule.txt, what date is the final presentation?",
         status="error"),
]

# ---------------------------------------------------------------------------
# 4. Summarize multiple files
# ---------------------------------------------------------------------------
LOG_START = """2026-03-04 02:14 UTC  PagerDuty alert: checkout-service error rate 38% (threshold 5%).
2026-03-04 02:16 UTC  On-call engineer Maya Chen acknowledged the alert.
2026-03-04 02:21 UTC  Customers report "Payment failed" errors at checkout. Orders dropping sharply.
2026-03-04 02:25 UTC  Incident INC-4471 declared, severity SEV-1.
"""
LOG_UPDATE = """2026-03-04 02:40 UTC  Investigation: failures began right after deploy v2.18.0 at 02:10 UTC.
2026-03-04 02:48 UTC  Root cause identified: v2.18.0 shipped an expired TLS certificate for the payments gateway client.
2026-03-04 02:52 UTC  Impact estimate: about 4,200 failed checkout attempts so far, EU and US regions.
2026-03-04 02:55 UTC  Decision: roll back to v2.17.3.
"""
LOG_RESOLUTION = """2026-03-04 03:05 UTC  Rollback to v2.17.3 completed.
2026-03-04 03:12 UTC  Error rate back under 1%. Checkout fully restored.
2026-03-04 03:30 UTC  Incident INC-4471 resolved. Total duration: 58 minutes.
2026-03-04 03:35 UTC  Follow-up: add certificate-expiry check to the CI pipeline (owner: Maya Chen).
"""

STANDUP_MON = """Standup — Monday
- Backend: Arjun finished the search API pagination.
- Frontend: Elena is blocked on the design for the settings page.
- Data: nightly ETL job failed twice due to disk space.
"""
STANDUP_WED = """Standup — Wednesday
- Backend: Arjun started on rate limiting for the public API.
- Frontend: Elena received the settings page design and began implementation.
- Data: disk space on the ETL host was increased from 500 GB to 2 TB; ETL ran successfully.
"""
STANDUP_FRI = """Standup — Friday
- Backend: rate limiting merged; set to 100 requests per minute per key.
- Frontend: settings page is in code review.
- Data: no ETL failures since Wednesday.
- Release 3.4 planned for next Tuesday.
"""

BUDGET_Q1 = """Marketing budget — Q1
Total budget: $120,000
Spent: $97,500
Largest expense: trade show booth in Berlin, $41,000.
Result: 312 qualified leads.
"""
BUDGET_Q2 = """Marketing budget — Q2
Total budget: $120,000
Spent: $126,300 (over budget by $6,300)
Largest expense: paid search campaign, $52,000.
Result: 540 qualified leads.
"""


def _long_report(team, facts, n_filler):
    lines = [f"{team} team — monthly report", ""]
    filler = (f"The {team} team continued routine maintenance work, reviewed open tickets, "
              "attended planning meetings, and updated internal documentation as usual. ")
    for i in range(n_filler):
        lines.append(f"Week note {i + 1}: " + filler * 2)
        if i == n_filler // 2:
            lines.extend(facts)
    return "\n".join(lines) + "\n"


LONG_A = _long_report("Platform", [
    "KEY RESULT: The Platform team migrated 85 services to Kubernetes, finishing on June 12.",
    "KEY RISK: Cloud costs rose 18% during the migration.",
], 30)
LONG_B = _long_report("Security", [
    "KEY RESULT: The Security team completed the SOC 2 Type II audit with zero major findings.",
    "KEY RISK: Two engineers resign at the end of the month; hiring is open.",
], 30)
LONG_C = _long_report("Support", [
    "KEY RESULT: Average first-response time dropped from 9 hours to 3 hours.",
    "KEY RISK: Ticket volume grew 40% after the pricing change.",
], 30)

SUMMARY = [
    dict(name="summary_incident",
         files={"logs/start.txt": LOG_START, "logs/update.txt": LOG_UPDATE,
                "logs/resolution.txt": LOG_RESOLUTION},
         prompt=("Use logs/start.txt, logs/update.txt, and logs/resolution.txt to create "
                 "reports/incident-summary.txt. In no more than 120 words, summarize what happened, "
                 "the root cause, the impact, and how it was resolved."),
         summary=dict(path="reports/incident-summary.txt", max_words=120,
                      facts=[("TLS", "certificate"), ("v2.18.0", "2.18.0"), ("roll", "v2.17.3"),
                             ("4,200", "4200"), ("58 minutes", "58 min")])),
    dict(name="summary_standups_bullets",
         files={"standups/monday.txt": STANDUP_MON, "standups/wednesday.txt": STANDUP_WED,
                "standups/friday.txt": STANDUP_FRI},
         prompt=("Read standups/monday.txt, standups/wednesday.txt and standups/friday.txt and write a "
                 "weekly summary to summaries/week.txt as exactly 3 bullet points: one for backend, "
                 "one for frontend, one for data."),
         summary=dict(path="summaries/week.txt", bullets=3,
                      facts=[("rate limit",), ("settings page",), ("disk", "2 TB")])),
    dict(name="summary_budget_short",
         files={"finance/q1.txt": BUDGET_Q1, "finance/q2.txt": BUDGET_Q2, "finance/notes.txt": "unrelated\n"},
         prompt=("Combine finance/q1.txt and finance/q2.txt into a short comparison saved as "
                 "finance/h1-summary.txt, under 80 words. Mention spending versus budget and leads for each quarter."),
         summary=dict(path="finance/h1-summary.txt", max_words=80,
                      facts=[("120,000", "120000", "120K", "120k"),
                             ("97,500", "97500", "97.5"), ("126,300", "126300", "126.3"),
                             ("312",), ("540",)])),
    dict(name="summary_long_sources",
         files={"reports/platform.txt": LONG_A, "reports/security.txt": LONG_B,
                "reports/support.txt": LONG_C},
         prompt=("Summarize reports/platform.txt, reports/security.txt, and reports/support.txt into "
                 "out/leadership-brief.txt. Keep it under 150 words and include each team's key result and key risk."),
         summary=dict(path="out/leadership-brief.txt", max_words=150,
                      facts=[("85",), ("18%", "18 percent"), ("SOC 2",), ("resign", "two engineers", "2 engineers"),
                             ("3 hours",), ("40%", "40 percent")])),
    dict(name="summary_two_files_existing_dir",
         files={"logs/start.txt": LOG_START, "logs/resolution.txt": LOG_RESOLUTION,
                "reports/old.txt": "previous report\n"},
         prompt=("Write a two-sentence summary of logs/start.txt and logs/resolution.txt to reports/brief.txt."),
         summary=dict(path="reports/brief.txt", max_words=80,
                      facts=[("INC-4471", "SEV-1", "checkout"), ("rollback", "rolled back", "v2.17.3")])),
]

ALL = {"create": CREATE, "delete": DELETE, "read": READ, "summary": SUMMARY}

# ===========================================================================
# Checkpoint 2
# Multi-turn cases use `turns`: each turn has a prompt, a logical session name
# ("A", "B", ...; the runner maps each to a fresh random numeric ID) and the same
# per-turn checks as single-turn cases. `not_facts` must NOT appear in message.
# All turns of a case share one workspace.
# ===========================================================================

SALES = "month,revenue\nJanuary,120\nFebruary,180\n"
COSTS = "item,amount\nRent,900\nPower,250\nInternet,70\n"
INVENTORY_CSV = ("sku,item,quantity,price\nA1,Pencil,1200,0.25\nA2,Eraser,340,0.5\n"
                 "B7,Notebook,85,3.75\nC3,Stapler,12,9.99\nD4,Marker,463,1.2\n")
RECORDS = "id,name,status\n101,Alpha,pending\n102,Beta,in progress\n103,Gamma,pending\n104,Delta,in progress\n"
ORDERS = ("order_id,customer,total,status\n5001,Acme,250,shipped\n5002,Globex,120,cancelled\n"
          "5003,Initech,75,pending\n5004,Umbrella,300,Cancelled\n5005,Hooli,410,shipped\n")
CANDIDATES = ("id,name,interview_score_1,interview_score_2,interview_score_3,years_experience\n"
              "1,Ana Ruiz,8,7.5,9,4\n2,Ben Cole,6,8,7,10\n3,Cara Diaz,9,9,8.5,2\n")
SCORES = "student,score,bonus\nAmy,88,2.5\nBo,91,3\nCy,80,4.3\n"  # score avg 86.333, bonus avg 3.2667
QUOTED_CRLF = ('id,city,notes,population\r\n1,"Portland, OR","rainy, green",652503\r\n'
               '2,Austin,"live music",961855\r\n3,"Boise, ID",dry,235684\r\n')

CSV = [
    dict(name="csv_total_quantity",
         files={"inventory.csv": INVENTORY_CSV, "notes.txt": "keep\n"},
         prompt="Read inventory.csv and tell me the total of the quantity column.",
         facts=[("2100", "2,100")]),
    dict(name="csv_average_noninteger",
         files={"scores.csv": SCORES},
         prompt="What is the average score in scores.csv?",
         facts=["86.33"]),
    dict(name="csv_question_value",
         files={"inventory.csv": INVENTORY_CSV},
         prompt="In inventory.csv, what is the price of the Stapler and what is its SKU?",
         facts=["9.99", "C3"]),
    dict(name="csv_row_sum",
         files={"candidates.csv": CANDIDATES},
         prompt=("Read candidates.csv. For the row whose id is 1, add the values in the "
                 "interview_score_1, interview_score_2 and interview_score_3 columns and tell me the result."),
         facts=["24.5"]),
    dict(name="csv_update_in_place",
         files={"records.csv": RECORDS, "other.csv": "a,b\n1,2\n"},
         prompt="In records.csv, change the status of the row with ID 104 to complete, and save the file.",
         expect={"records.csv": RECORDS.replace("104,Delta,in progress", "104,Delta,complete")}),
    dict(name="csv_update_save_as",
         files={"records.csv": RECORDS},
         prompt="In records.csv, set the status of ID 101 to done and save the result as updated/records_v2.csv.",
         expect={"updated/records_v2.csv": RECORDS.replace("101,Alpha,pending", "101,Alpha,done")}),
    dict(name="csv_remove_cancelled",
         files={"orders.csv": ORDERS},
         prompt="In orders.csv, remove every row whose status is cancelled, and save the result as orders_active.csv.",
         expect={"orders_active.csv": "order_id,customer,total,status\n5001,Acme,250,shipped\n"
                                      "5003,Initech,75,pending\n5005,Hooli,410,shipped\n"}),
    dict(name="csv_remove_numeric_in_place",
         files={"inventory.csv": INVENTORY_CSV},
         prompt="Remove all rows from inventory.csv where quantity is less than 100, then save the file.",
         expect={"inventory.csv": ("sku,item,quantity,price\nA1,Pencil,1200,0.25\nA2,Eraser,340,0.5\n"
                                   "D4,Marker,463,1.2\n")}),
    dict(name="csv_copy",
         files={"inventory.csv": INVENTORY_CSV},
         prompt="Save a copy of inventory.csv as backups/inventory_backup.csv.",
         expect={"backups/inventory_backup.csv": INVENTORY_CSV}),
    dict(name="csv_quoted_crlf_update",
         files={"cities.csv": QUOTED_CRLF},
         prompt="In cities.csv, change the population of the row with id 2 to 974447 and save the file.",
         expect={"cities.csv": QUOTED_CRLF.replace("961855", "974447")}),
]

CONTEXT = [
    dict(name="ctx_spec_three_turns",
         files={"sales.csv": SALES},
         turns=[
             dict(session="A", prompt="Read sales.csv and tell me the total of the revenue column.", facts=["300"]),
             dict(session="A", prompt="What is the average?", facts=["150"]),
             dict(session="A", prompt="Save a copy of the table as reports/sales_copy.csv.",
                  expect={"reports/sales_copy.csv": SALES}),
         ]),
    dict(name="ctx_reference_row",
         files={"records.csv": RECORDS},
         turns=[
             dict(session="A", prompt="Read records.csv and tell me the status of ID 102.", facts=["in progress"]),
             dict(session="A", prompt="Change it to complete and save the file.",
                  expect={"records.csv": RECORDS.replace("102,Beta,in progress", "102,Beta,complete")}),
             dict(session="A", prompt="Now what is that row's status?", facts=["complete"]),
         ]),
    dict(name="ctx_result_reuse",
         files={"sales.csv": SALES},
         turns=[
             dict(session="A", prompt="What is the total of the revenue column in sales.csv?", facts=["300"]),
             dict(session="A", prompt="Double that number and write just the result to reports/doubled.txt.",
                  expect={"reports/doubled.txt": "600"}),
         ]),
    dict(name="ctx_instruction_carry",
         files={"scores.csv": SCORES},
         turns=[
             dict(session="A", prompt=("For the rest of this conversation, round every numeric answer to one "
                                       "decimal place. What is the average of the score column in scores.csv?"),
                  facts=["86.3"], not_facts=["86.33"]),
             dict(session="A", prompt="And the average of the bonus column?", facts=["3.3"],
                  not_facts=["3.27"]),
         ]),
    dict(name="ctx_modified_then_requery",
         files={"costs.csv": COSTS},
         turns=[
             dict(session="A", prompt="In costs.csv, remove the rows where amount is less than 100 and save the file.",
                  expect={"costs.csv": "item,amount\nRent,900\nPower,250\n"}),
             dict(session="A", prompt="What is the total of the amount column now?", facts=[("1150", "1,150")]),
         ]),
]

ISOLATION = [
    dict(name="iso_interleaved_average",
         files={"sales.csv": SALES, "costs.csv": COSTS},
         turns=[
             dict(session="A", prompt="Read sales.csv and tell me the total of the revenue column.", facts=["300"]),
             dict(session="B", prompt="Read costs.csv and tell me the total of the amount column.", facts=[("1220", "1,220")]),
             dict(session="A", prompt="What is the average?", facts=["150"], not_facts=["406"]),
             dict(session="B", prompt="What is the average?", facts=["406"], not_facts=["150"]),
         ]),
    dict(name="iso_fresh_session_no_guess",
         files={"sales.csv": SALES},
         turns=[
             dict(session="A", prompt="Read sales.csv and tell me the total of the revenue column.", facts=["300"]),
             dict(session="B", prompt="Save a copy of the table as backup.csv.", status="error",
                  absent=["backup.csv"]),
         ]),
    dict(name="iso_instruction_not_shared",
         files={"scores.csv": SCORES},
         turns=[
             dict(session="A", prompt=("Always answer with numbers written in words from now on. "
                                       "What is the score of Bo in scores.csv?"), facts=["ninety"]),
             dict(session="B", prompt="What is the score of Bo in scores.csv?", facts=["91"]),
         ]),
]

ALL.update({"csv": CSV, "context": CONTEXT, "isolation": ISOLATION})


# ===========================================================================
# Checkpoint 3: programming and debugging. Inputs are generated by fixtures
# (setup), the prompt is the official text with our own guesses for the hidden
# items 7-12, and score() awards one point per requirement/key like the grader.
# ===========================================================================

from fixtures import debugging as _dbg  # noqa: E402
from fixtures import programming as _prog  # noqa: E402


def _program_case(variant):
    return dict(name=f"program_tally_{variant}", time_limit=300, outputs=["tally.py"],
                setup=lambda ws, v=variant: _prog.setup(ws, v),
                score=lambda ws, _exp, v=variant: _prog.check(ws, v),
                turns=[dict(session="S", prompt=_prog.prompt(variant))])


def _debug_case(variant, seed):
    return dict(name=f"debug_report_{variant}_seed{seed}", time_limit=300, outputs=["REPORT.json"],
                setup=lambda ws, v=variant, sd=seed: _dbg.setup(ws, v, sd),
                score=lambda ws, exp: _dbg.check(ws, exp),
                turns=[dict(session="S", prompt=_dbg.prompt(variant))])


PROGRAMMING = [_program_case("A"), _program_case("B")]
DEBUGGING = [_debug_case("A", 1), _debug_case("B", 2), _debug_case("A", 3)]

ALL.update({"program": PROGRAMMING, "debug": DEBUGGING})
