# HW1: File Agent (Checkpoints 1, 2 and 3)

A file agent built from scratch, calling Qwen3-14B as the only API . The harness is plain Python: it calls the model, runs file operations, and returns the result. No agent SDK, no agent platform, and no third-party packages.

Checkpoint 2 adds **multi-turn sessions** (conversation history kept across separate process calls, keyed by a session ID) and **CSV operations**.

Checkpoint 3 adds **programming** (write a command-line tool from a specification and test it) and **debugging** (follow one failed request through large service logs and write `REPORT.json`). Earlier behaviour from Checkpoints 1 and 2 is unchanged, except that Qwen3 thinking mode is now always off.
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
prompts.py        System prompt and tool schemas; long-task playbook and extra tools (Checkpoint 3)
requirements.txt  Empty: standard library only
tests/
  cases.py        51 test cases: 28 from Checkpoint 1 (create, delete, read, summary), 18 for
                  Checkpoint 2 (csv, context, isolation) and 5 for Checkpoint 3 (program, debug)
  run_tests.py    Runs each case the way the grader does: fresh temp workspace, one process per turn
  fixtures/
    programming.py  40,000-row transactions.csv generator (with malformed rows), the official tally.py
                    prompt plus two guessed sets of hidden requirements 7-12, a reference implementation,
                    and a requirement-by-requirement scorer
    debugging.py    Generator for four noisy service logs (15-25K tokens each) with one planted failure
                    chain and decoys, the official prompt plus guessed hidden keys 7-12, and a key scorer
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
| `OPENAI_BASE_URL` | `https://llm.montii.me/v1` |
| `MODEL` | `Qwen/Qwen3-14B` |
| `AGENT_SESSION_DIR` | optional; where session history is stored (see below) |
| `AGENT_MAX_CALLS` | optional; model-call cap per run (default 110; the grader allows 120) |
| `AGENT_STREAM` | optional; `0` disables token streaming (default on) |

For local development only, `QWEN_API_KEY` was put in a `.env` file next to `llm_client.py`. Environment variables always take priority.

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
- **Storage:** one JSON file per session, `<id>.json`, in `$AGENT_SESSION_DIR` if set, otherwise `.sessions/` next to `run_agent.sh`, otherwise (if that is not writable) `<system temp>/hw1-agent-sessions/`. Session files are **never** written inside the task workspace, so they cannot show up as unexpected files there.
- Saves are atomic (write a temp file, then rename) and use a file lock.
- **History keeps references, not bulk data.** Tool results longer than 1.5 KB are shortened in the history. The prompt tells the model to re-read files when it needs their data, since files may have changed since an earlier turn. If history passes about 40K characters, the oldest turns are dropped.
- **Instructions carry over.** Instructions from earlier turns (rounding, number style, output location) keep applying, and the user's own formatting instructions override the default rules.
- **Isolation rule:** if a request refers to something ("the table", "the average", "it") that this session never established, the agent returns `error` and asks what is meant. It does not guess from files that another session may have used in the same workspace.
- Without a session ID, the agent runs with no history, exactly as in Checkpoint 1.
- **Re-running with the same ID:** sessions are keyed by ID only, as the spec requires, so re-running a test with an ID used before continues that old conversation. To start clean, delete `.sessions/` or set `AGENT_SESSION_DIR` to a new folder.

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

### Programming and debugging (Checkpoint 3)

A task is treated as a **long task** when the prompt is long (over 1,000 characters) and asks for a `.py` program or a `.json` report, or works on `logs/`. This is decided from the prompt alone, so a `TASK.md` in a Checkpoint 1/2 workspace never switches on the longer budget (their limit is 180 s; only Checkpoint 3 tasks have 300 s). Long tasks get:

- **Larger limits:** a 270 s budget (the grader allows 300 s), up to 100 steps, and a hard cap of 110 model calls (the grader allows 120). Normal tasks keep 160 s and 15 steps.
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
python3 tests/run_tests.py              # all 46 cases once
python3 tests/run_tests.py -n 3         # 3 runs per case
python3 tests/run_tests.py -k csv       # filter by task type (create, delete, read, summary, csv, context, isolation, program, debug) or case name
python3 tests/run_tests.py --session    # also pass a session ID to the single-turn cases
```

Each run uses its own temporary `AGENT_SESSION_DIR` and fresh random session IDs, so test runs never share history.

Last full test run (51 cases × 3 runs, one at a time, thinking mode off):

| Task type | Result |
|---|---|
| create, delete, read, summary (Checkpoint 1) | 27/27, 21/21, 21/21, 15/15 runs |
| csv, context, isolation (Checkpoint 2) | 30/30, 15/15, 9/9 runs (context and isolation re-run after the session-history guard was added) |
| program (Checkpoint 3, 2 spec variants) | 71/72 requirement points; 5 of 6 runs scored 12/12 |
| debug (Checkpoint 3, 3 log variants) | 103/108 key points; 5 of 9 runs scored 12/12 |

Slowest call: 165 s (a programming run; the limit is 300 s). Most model calls used in one run: 27 (the limit is 120).
