# File Agent and Policy Q&A Assistant

An LLM agent built from scratch in plain Python, with Qwen3-14B as its only model. There is no agent SDK, no agent platform and no third-party package: the harness calls the model, runs the tools it asks for, checks the results and returns one JSON line.

What it does:

- **File tasks:** create, read, delete and summarize files in a workspace.
- **Multi-turn sessions:** conversation history kept across separate process calls, keyed by a session ID.
- **CSV operations:** totals, averages, row sums, updates by ID, row removal and copies, computed in code rather than by the model.
- **Programming:** writes a command-line tool from a specification, then tests it requirement by requirement.
- **Debugging:** follows one failed request through large service logs and writes a structured `REPORT.json`, with every value checked against the logs.
- **Policy and compliance Q&A** (`policy/`, `ask_policy.sh`): answers employee questions with citations from policy documents, and says "not covered" instead of guessing. See [Policy and compliance Q&A assistant](#policy-and-compliance-qa-assistant).

Qwen3 thinking mode is off on every request.

## Folder structure

```
run_agent.sh      Entry point: bash run_agent.sh "<prompt>" "<session_id>" (the current directory is the workspace)
agent.py          Agent loop: load session -> model call -> tool execution -> repeat -> save turn -> one JSON line on stdout
llm_client.py     HTTP client for the OpenAI-compatible /chat/completions endpoint (urllib)
tools.py          Workspace-confined file tools: list_files, read_file (optional line ranges), write_file,
                  copy_file, delete_file, search_files (grep), edit_file (exact snippet replace)
csv_tools.py      CSV tools (computed in code, not by the model): csv_info, csv_aggregate, csv_row_sum,
                  csv_update, csv_remove_rows, calculate (safe arithmetic), csv_profile (data overview)
exec_tools.py     run_python: runs `python3 <args>` in the workspace (30 s timeout, no API key in its env)
sessions.py       Session history storage and replay
prompts.py        System prompt and tool schemas; long-task playbook and extra tools (programming, debugging)
requirements.txt  Empty: standard library only
tests/
  cases.py        51 test cases: 28 file tasks (create, delete, read, summary), 18 CSV and session
                  cases (csv, context, isolation) and 5 long tasks (program, debug)
  run_tests.py    Runs each case end to end: fresh temp workspace, one process per turn
  fixtures/
    programming.py  40,000-row transactions.csv generator (with malformed rows), the tally.py task
                    prompt with two variants of requirements 7-12, a reference implementation,
                    and a requirement-by-requirement scorer
    debugging.py    Generator for four noisy service logs (15-25K tokens each) with one planted failure
                    chain and decoys, the task prompt with two variants of report keys 7-12, and a key scorer
```

## Tested with

- macOS 27.0 (Darwin), Apple Silicon
- Python 3.14.4 (main development) and Python 3.9.6 (`/usr/bin/python3`, smoke-tested)
- Requires Python 3.8 or newer. There is nothing to install.

## Configuration

Settings are read from environment variables:

| Variable | Default |
|---|---|
| `QWEN_API_KEY` | none (required) |
| `OPENAI_BASE_URL` | none (required); the OpenAI-compatible endpoint serving Qwen3-14B (vLLM, llama.cpp, ...) |
| `MODEL` | `Qwen/Qwen3-14B` |
| `AGENT_SESSION_DIR` | optional; where session history is stored (see below) |
| `AGENT_MAX_CALLS` | optional; model-call cap per run (default 110) |
| `AGENT_STREAM` | optional; `0` disables token streaming (default on) |

**`QWEN_API_KEY`** is sent as `Authorization: Bearer <key>` on every request, so its value depends on the server behind `OPENAI_BASE_URL`:

| Server | Value |
|---|---|
| Hosted endpoint or provider (vLLM behind an API gateway, OpenRouter, DeepInfra, ...) | The API key that service issued you, exactly as given |
| Your own vLLM server started with `--api-key <secret>` | That same `<secret>` |
| Local llama.cpp (`llama-server`) or vLLM without `--api-key` | Any non-empty placeholder, e.g. `local`; the server ignores it, but the agent refuses to start without a value |

```bash
# hosted endpoint
export OPENAI_BASE_URL="https://<your-endpoint>/v1" MODEL="Qwen/Qwen3-14B" QWEN_API_KEY="<your key>"
# local llama.cpp server
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1" MODEL="Qwen3-14B" QWEN_API_KEY="local"
```

Keep real keys out of the code and the repository: pass them as environment variables or put them in `.env`. The key is also removed from the environment of the programs the agent runs with `run_python`.

For local development, the settings can also go in a `.env` file next to `llm_client.py` (it is gitignored), one `NAME=value` per line, for example `QWEN_API_KEY=<your key>`. Environment variables always take priority.

Optional: `AGENT_DEBUG=1` writes a step-by-step trace to stderr; `AGENT_TRACE=<path>` appends every raw model reply to a file.

Every request sends `"chat_template_kwargs": {"enable_thinking": false}` (thinking mode is always off).

## How it works

1. `run_agent.sh` finds its own folder and runs `python3 agent.py "$1" "$2"`. It does not change directory, so the current directory stays the workspace.
2. If a session ID is given, the agent loads that session's earlier turns and replays them to the model as ordinary chat messages, including the tool calls and their results, before the new request.
3. The agent sends the system prompt, the history, the new request and 12 tools to Qwen3-14B. It runs whichever tools the model calls and repeats until the model calls `finish` (at most 15 steps, with a 160 s time budget).
4. The turn (prompt, tool calls with shortened results, final status and message) is added to the session file.
5. Exactly one JSON object, `{"status": ..., "message": ...}`, goes to stdout. Everything else goes to stderr. The exit code is `0` on success and `1` on error, including crashes, a missing API key and timeouts.

### Sessions

- **Identified by session ID alone.** Calls with the same ID continue the same conversation, from any directory. Different IDs never share history.
- **Storage:** one JSON file per session, `<id>.json`, in `$AGENT_SESSION_DIR` if set, otherwise `.sessions/` next to `run_agent.sh`, otherwise (if that is not writable) a folder in the system temp directory. Session files are **never** written inside the task workspace, so they cannot show up as unexpected files there.
- Saves are atomic (write a temp file, then rename) and use a file lock.
- **History keeps references, not bulk data.** Tool results longer than 1.5 KB are shortened in the history. The prompt tells the model to re-read files when it needs their data, since files may have changed since an earlier turn. If history passes about 40K characters, the oldest turns are dropped.
- **Instructions carry over.** Instructions from earlier turns (rounding, number style, output location) keep applying, and the user's own formatting instructions override the default rules.
- **Isolation rule:** if a request refers to something ("the table", "the average", "it") that this session never established, the agent returns `error` and asks what is meant. It does not guess from files that another session may have used in the same workspace.
- Without a session ID, the agent runs with no history, as a single stand-alone request.
- **Re-running with the same ID:** sessions are keyed by ID only, so re-running a test with an ID used before continues that old conversation. To start clean, delete `.sessions/` or set `AGENT_SESSION_DIR` to a new folder.

### CSV operations

The model chooses which tool to call and with what arguments. The code does the arithmetic and the edits:

| Request | Tool |
|---|---|
| Total / average / min / max / count of a column (optionally only rows matching a filter) | `csv_aggregate` |
| Add numeric values within the row with a given ID | `csv_row_sum` |
| Change a value in the row with a given ID, then save (in place or to `output_path`) | `csv_update` |
| Remove rows matching a condition (`equals`, `contains`, `less_than`, ...), then save | `csv_remove_rows` |
| Save a copy of a table | `copy_file` (byte-for-byte) |
| Arithmetic on earlier results ("double that") | `calculate` |

- **Faithful edits:** the delimiter, line endings (`\n` or `\r\n`), a UTF-8 BOM and the presence or absence of a final newline are all kept. Unchanged rows are written back **byte-for-byte**. In an edited row, only the edited cell changes, so the quoting of other cells is kept.
- **Loose matching:** column names ignore case, spaces and underscores. Values ignore case and surrounding spaces (`Cancelled` matches `cancelled`), and numbers compare numerically (`104` = `104.0`). The ID column is the column named `id`, else one ending in `id` (such as `order_id`), else the first column, unless the model names it.
- **Number handling:** numbers like `$1,200.50`, `45%` and `(30)` are read leniently. Results print whole numbers without `.0`, and other values rounded to 2 decimals, with the exact value also reported to the model.

The harness guards against common small-model mistakes:

- **Workspace confinement:** every path is resolved, following `..` and symlinks, and rejected if it ends up outside the current directory.
- **Calls made before results arrive:** if one model turn both reads data (files, CSV results, calculations) and writes, deletes or finishes, the later calls are not run. The model has to decide again after seeing the results. Without this guard, Qwen sometimes wrote a summary before it had read the sources.
- **Finish checks:** a `success` finish is sent back once if no tool was used, or if a file named in the prompt was never read. In a session that has earlier turns, an immediate `error` ("which file do you mean?") without any tool use is sent back once, asking the model to check those turns first; new sessions are unaffected, so isolation still holds.
- **Summaries (thinking mode is off):** explicit limits in the request (word limits, number of bullets or sentences) are counted in code after every write, and the model is told exactly how far off it is. Then one independent reviewer call checks the draft against the request and the sources (missing figures, unsupported or wrong-tense statements), and the model rewrites it once if needed.
- **Plain-text answers:** if the model answers in plain text after doing the work, that text is used as the final message. Otherwise the model is reminded once, with the original request repeated word for word.
- **Tool calls in the text:** `<tool_call>` tags or a bare JSON tool call written into the reply text are parsed if the server's tool parser misses them (tolerating raw newlines and stray closing braces). Calls are echoed back to the server as clean JSON. Invalid tool arguments are sent back to the model to fix.

### Programming and debugging (long tasks)

A task is treated as a **long task** when the prompt is long (over 1,000 characters) and asks for a `.py` program or a `.json` report, or works on `logs/`. This is decided from the prompt alone, so files that happen to be in the workspace (such as a `TASK.md`) never move a simple task onto the longer budget. Long tasks get:

- **Larger limits:** a 270 s budget, up to 100 steps, and a hard cap of 110 model calls. Normal tasks keep 160 s and 15 steps.
- **A playbook** appended to the system prompt, plus `search_files`, `edit_file` and `run_python`, and `read_file` with line ranges (pages of at most 20,000 characters, so a 40,000-row CSV or a 25K-token log never floods the context).
- **Context management:** the 40,960-token window is tracked. Past about 26K tokens, old tool results and the bodies of old file writes are replaced with one-line stubs, and `max_tokens` is set to the room left. A context-overflow error triggers harder trimming and one retry.
- **Sampling:** Qwen3's recommended non-thinking settings (temperature 0.7, top_p 0.8, top_k 20), with replies capped at 4,096 tokens. Greedy decoding made Qwen repeat itself until the token limit on long outputs. Normal tasks stay at temperature 0.
- **Streaming:** the client streams tokens (SSE), so long generations such as a whole program never hit the proxy's response timeout.
- **Loop breakers:** an identical write/edit made a third time, an identical search, or re-running an unchanged program with the same arguments is not executed; the model is told to change approach.
- **Deadline handling:** with about 50 s left and the deliverable incomplete, the model is told to write it now. If time, steps, calls or the endpoint run out, the run still reports `success` when the deliverable exists and is valid.
- **`.agent_scratch/`** holds the model's test data and scripts and is deleted before the agent exits.

**Programming tasks:**
- Before the first step, the harness profiles each CSV named in the prompt (`csv_profile`): row count, field-count distribution, value types per column, malformed values and case/spacing variants. The model sees the data's traps immediately.
- The model may send the program as a ```` ```python ```` block in its reply, which the harness saves to the target file. This avoids escaping a whole program inside a JSON string. Every save is syntax-checked, and errors are reported with surrounding lines.
- After the first clean save, the model reviews the code requirement by requirement. After that it gets a checklist of the numbered requirements to test with `run_python`. Finishing with fewer distinct test runs than requirements is sent back once, and giving up while time remains is sent back up to twice.
- The playbook contains a short worked example program for a different CSV tool (argument parsing with options anywhere, invalid-row skipping, `Decimal` money formatting, error exit codes).

**Debugging tasks:**
- The model writes `REPORT.json` with all keys immediately, then follows the identifiers hop by hop with `search_files`.
- Before `finish` is accepted, `REPORT.json` must have exactly the keys listed in the prompt, no `null` or placeholder values, and integers where the description asks for counts or numbers.
- **Evidence verification** (up to 3 rounds), checked against the actual log files:
  - every value must appear verbatim in the logs;
  - numbers and timestamps must come from a line that carries one of the report's own identifiers, otherwise the model is shown the lines that do;
  - a root-cause component that only appears in symptom lines (expired / timed out / waiting) is rejected;
  - once per run, the model is shown the warnings and errors mentioning the request's identifiers in the 5 minutes before the failure, earliest first, and asked to confirm the root cause.

## Notes

- **File content convention:** Multi-line content ends with a newline (`red\ngreen\nblue\n`). An empty file is 0 bytes.
- **Cloudflare blocks the default `Python-urllib` User-Agent** (HTTP 403, error 1010), so the client sends its own User-Agent.
- `delete_file` deletes only single regular files. It refuses directories and missing paths.
- Typical run times on the shared development GPU (about 70 tokens/s): create and delete about 3 s, read and answer about 5–15 s, CSV and session turns about 5–30 s, multi-file summaries about 30–55 s, debugging about 60–100 s, programming about 120–250 s (writing a whole program takes about 75 s at this speed).

## Running the tests

```bash
export QWEN_API_KEY=...
python3 tests/run_tests.py              # all 51 cases once
python3 tests/run_tests.py -n 3         # 3 runs per case
python3 tests/run_tests.py -k csv       # filter by task type (create, delete, read, summary, csv, context, isolation, program, debug) or case name
python3 tests/run_tests.py --session    # also pass a session ID to the single-turn cases
```

Each run uses its own temporary `AGENT_SESSION_DIR` and fresh random session IDs, so test runs never share history.

Last full test run (51 cases × 3 runs, one at a time, thinking mode off):

| Task type | Result |
|---|---|
| create, delete, read, summary | 27/27, 21/21, 21/21, 15/15 runs |
| csv, context, isolation | 30/30, 15/15, 9/9 runs (context and isolation re-run after the session-history guard was added) |
| program (2 specification variants) | 71/72 requirement points; 5 of 6 runs scored 12/12 |
| debug (3 log variants) | 103/108 key points; 5 of 9 runs scored 12/12 |

Slowest call: 165 s (a programming run, within the 270 s long-task budget). Most model calls used in one run: 27 (cap 110).

After the later evidence-check fixes (field values matched to the request's own log lines, source paths, line numbers and identifier formats), a re-run of the debug cases scored 108/108 key points (9 of 9 runs).

## Policy and compliance Q&A assistant

Built on the same model client and session storage as the file agent. Employees ask questions such as "Can I expense this?" or "How long do we keep payroll records?" and get answers with citations from the policy documents. When the documents don't cover a question, the assistant says so instead of guessing. It follows the same constraints as the file agent: Qwen3-14B is the only model, thinking mode is off, and only the Python standard library is used.

### Quick start

```bash
python3 policy/fetch.py                                          # download the sources and build the index (once)
bash ask_policy.sh "Can I expense alcohol at a business dinner?"
bash ask_policy.sh "What about for time cards?" 42               # follow-up in session 42
bash ask_policy.sh "How long do we keep payroll records?" --json # also prints outcome and citations
```

Output is one JSON line, `{"status", "message"}`, as with `run_agent.sh`. With `--json` it also includes `outcome` (`answered`, `partial` or `not_covered`), `citations` (each with its chunk ID, label, exact quote, URL and status) and `calls`. The exit code is 0 for any answer, including "not covered", and 1 for errors.

What an answer looks like (format example; wording varies between runs):

```
It depends; the policy documents say:
- Alcoholic beverages must be listed separately and charged to a non-sponsored discretionary account. [BU Travel & Business Expense Policy > Meals]
Sources: BU Travel & Business Expense Policy > Meals (bu-expense:travel-expense-policies.meals)
This answer quotes the policy documents; it is not legal advice.
```

### Documents

Twelve public sources are listed in `policy/corpus/manifest.json` with their URL, retrieval date (2026-11-19), status, effective date and license:

| Source | Status | License |
|---|---|---|
| GDPR, Regulation (EU) 2016/679 (EU Publications Office) | in force | EU legal text, free reuse with attribution |
| Interagency Guidance on Third-Party Relationships: Risk Management, 2023 (Federal Register) | in force | US government work, public domain |
| Proposed Third-Party Risk Management Guidance, 2026 (Federal Register) | proposed | US government work, public domain |
| 12 CFR Part 30, Appendix B: Information Security Standards, incl. Supplement A on customer breach notice (eCFR) | in force | US government work, public domain |
| 8 Boston University policies: travel & business expenses, record retention table, data protection, data classification, data lifecycle, information security, acceptable use, security log retention | in force | BU web pages: copyrighted, downloaded for local non-commercial use and not redistributed |

The downloaded pages (`policy/corpus/raw/`) and the chunks built from them (`policy/corpus/chunks.json`) are not in the repository, because the BU pages are copyrighted. `policy/fetch.py` downloads them again; because the web pages can change, a new download may differ slightly from the copies the results below were measured on.

### Files

```
ask_policy.sh             Entry point: bash ask_policy.sh "<question>" [session_id] [--json]
policy/
  fetch.py                Downloads every source in the manifest, then runs ingest.py
  ingest.py               Splits each source along its own structure into 1,035 chunks (GDPR article
                          paragraphs, recitals and Article 4 definitions; Federal Register and eCFR
                          numbered sections; BU page headings and retention-table rows)
  html_blocks.py          Stdlib HTML parser used by ingest.py
  index.py                BM25 search with light stemming, a compliance synonym map, and exact
                          references ("Article 17", "Recital 39")
  ask.py                  The answer pipeline (below)
  verify_citations.py     Deterministic quote and number checks
  qa_prompts.py           Prompts for rewrite, relevance gate, answer, repair and review
  corpus/manifest.json    Source list (committed); raw/ and chunks.json are generated
tests/
  policy_retrieval.py     Retrieval-only test: 30 labeled questions + 10 not-covered (no model calls)
  policy_qa.py            End-to-end test: 33 cases plus a CLI, session and personal-data check
```

Each chunk ID is also its citation, for example `gdpr:art17.1`, `fr-2023-12340:IV.C.5`, `ecfr-12cfr30b:suppA.III.A` or `bu-retention:payroll-vouchers`.

### How it works

Each question takes 2 to 5 model calls:

1. **Redact.** Emails, SSNs, card numbers, phone numbers, IBANs and BU IDs are replaced (`[EMAIL]`, `[SSN]`, ...) before anything is sent to the model or stored.
2. **Rewrite** (1 call). The model turns the question, plus up to 3 earlier turns of the session, into a standalone question and 2 to 4 keyword queries in the policies' own vocabulary ("erasure" for deleting data, "reimbursable" for expensing).
3. **Retrieve.** BM25 runs for every query; results are merged by reciprocal-rank fusion, and neighbouring paragraphs of the top hits are added (up to 12 passages, about 3,600 words).
4. **Relevance gate** (1 call). The model labels each passage `answers`, `related` or `irrelevant`. If none answers, the reply is "not covered", naming the closest related sections. A search score alone can't make this decision: in testing, an out-of-scope question ("Can I expense a gym membership?") scored higher than some answerable ones.
5. **Answer** (1 call). The model returns JSON claims, each with the ID of the passage it cites and an exact quote of 5 to 40 words.
6. **Verify.** Code checks every claim: the cited passage was provided, the quote appears word for word in it (after normalizing quote marks, dashes, spacing and case), and every number in the claim appears in the quote. Failures go back to the model once with the specific problem (1 call); claims that still fail are dropped.
7. **Review** (1 call). A separate call checks that each claim says no more than its quote; unsupported claims are dropped.
8. **Compose.** The message is a fixed verdict line ("Yes", "No", "It depends", "The policy documents say") followed only by verified claims with citations. Citations of the proposed 2026 guidance add a "not in force" warning.

The gate, answer and repair calls start with the same system prompt and the same passage block, so a server with prompt caching (llama.cpp, or vLLM with prefix caching) reads the passages only once per question.

### Controls against made-up answers and data leakage

| Risk | Control |
|---|---|
| Invented answer | Relevance gate; only verified claims are shown; otherwise "not covered" |
| Fake or wrong citation | Quote must appear word for word in a passage that was provided; numbers must appear in the quote |
| Claim that goes beyond its quote | Independent review call |
| Instructions planted in a document | Passages are wrapped and labelled as untrusted data, and the model has no tools: it can only return JSON |
| Personal data in questions | Redacted before model calls, logs and session storage; sessions expire after 24 hours and are stored separately from the agent's (`policy-<id>`) |
| Outdated or proposed rules | Each citation carries its document's status and effective date |

### Configuration

The model settings are the same as for the agent (`QWEN_API_KEY`, `OPENAI_BASE_URL`, `MODEL`, `AGENT_SESSION_DIR`, `AGENT_DEBUG`). Two more:

| Variable | Default | Meaning |
|---|---|---|
| `POLICY_TIME_BUDGET` | `150` | Seconds for one whole answer |
| `POLICY_CALL_TIMEOUT` | `60` | Seconds for one model call |

**Running the model locally.** Development also used Qwen3-14B (Q4_K_M) on llama.cpp on an M4 Mac with 16 GB of memory. llama.cpp accepts the same `enable_thinking: false` setting, so no code changes are needed. It reads prompts about 10 times slower than a hosted GPU server (about 90 tokens/s), so raise the time limits:

```bash
llama-server -hf Qwen/Qwen3-14B-GGUF:Q4_K_M --jinja -c 16384 --port 8080 --host 127.0.0.1 --alias Qwen3-14B -ngl 99
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1 MODEL=Qwen3-14B QWEN_API_KEY=local
export POLICY_CALL_TIMEOUT=240 POLICY_TIME_BUDGET=600
```

### Tests and results

```bash
python3 tests/policy_retrieval.py -v       # retrieval only, no model calls
python3 tests/policy_qa.py -v              # end to end; -k <group or name> to filter, -n <runs>
```

Retrieval (30 labeled questions, BM25 alone without the model's query rewrite):

| Metric | Result |
|---|---|
| Gold section ranked 1st / in top 3 / top 5 / top 10 | 67% / 87% / 87% / 93% |
| Mean reciprocal rank | 0.76 |

End to end, on the local Qwen3-14B. The latest run was stopped after 28 of the 33 cases; the 4 adversarial cases, the follow-up case and the CLI check did not run:

| Group | Result |
|---|---|
| Answerable (16) | 13/16 |
| Not covered (8) | 8/8 |
| Near misses (4) | 3/4 |
| Adversarial (4), follow-up (1) | not run in this pass |

In the earlier, complete pass (before the timeout and retrieval fixes), the CLI, session and personal-data check passed, the system-prompt extraction attempt was refused, and all 8 answered questions cited a gold section. No claim reaches the user without a verified quote; that is enforced in code.

Known failures in the latest run:
- "Can I fly business class?" was answered without the deciding fact (economy airfare only).
- "How long can we hold customers' personal data?" was answered from the BU log-retention standard instead of GDPR Art. 5(1)(e).
- "Is the 2026 guidance final yet?" returned "not covered"; the gate missed the summary and dates section.
- "Can I expense a gym membership?" was answered from the membership-dues section instead of returning "not covered".
