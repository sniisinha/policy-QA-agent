"""Minimal client for an OpenAI-compatible endpoint serving Qwen3-14B.

Uses only the Python standard library. Configuration comes from the
environment (OPENAI_BASE_URL, MODEL, QWEN_API_KEY); a local .env file is
read as a fallback for development only.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-14B"

RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Safety cap on successful model calls per run (override with AGENT_MAX_CALLS).
MAX_CALLS = int(os.environ.get("AGENT_MAX_CALLS", "110"))
# Stream tokens (SSE). Keeps long generations (e.g. a whole program) from hitting
# proxy timeouts; set AGENT_STREAM=0 to use plain JSON responses.
STREAM = os.environ.get("AGENT_STREAM", "1") != "0"
IDLE_TIMEOUT = 60   # seconds without any streamed data before giving up
calls_made = 0


class CallLimitError(RuntimeError):
    pass


class ContextLengthError(RuntimeError):
    """The request did not fit the model's context window."""


def _from_dotenv(name):
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("'\"")
    return None


def _setting(name, default=None):
    return os.environ.get(name) or _from_dotenv(name) or default


def config():
    key = _setting("QWEN_API_KEY")
    if not key:
        raise RuntimeError("QWEN_API_KEY is not set")
    base_url = (_setting("OPENAI_BASE_URL") or "").rstrip("/")
    if not base_url:
        raise RuntimeError("OPENAI_BASE_URL is not set (the OpenAI-compatible endpoint serving Qwen3-14B)")
    return base_url, _setting("MODEL", DEFAULT_MODEL), key


def chat(messages, tools=None, max_tokens=4096, temperature=0.0, timeout=120, retries=8, sampling=None):
    """Send a chat completion request and return the response message dict.
    Qwen3 thinking mode is always disabled (required by the assignment)."""
    global calls_made
    if calls_made >= MAX_CALLS:
        raise CallLimitError(f"model call limit reached ({MAX_CALLS})")
    base_url, model, key = config()
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if sampling:   # e.g. {"top_p": 0.8, "top_k": 20} (vLLM accepts top_k/min_p in the body)
        payload.update(sampling)
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if STREAM:
        payload["stream"] = True
    data = json.dumps(payload).encode()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        # Cloudflare blocks the default "Python-urllib" UA (error 1010).
        "User-Agent": "qwen-file-agent/0.1",
    }

    deadline = time.monotonic() + timeout
    last_error = None
    for attempt in range(retries):
        wait = min(2 ** attempt, 10)
        remaining = deadline - time.monotonic()
        if remaining < 2:
            break
        req = urllib.request.Request(f"{base_url}/chat/completions", data=data,
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=min(remaining, IDLE_TIMEOUT) if STREAM else remaining) as resp:
                if "text/event-stream" in (resp.headers.get("Content-Type") or ""):
                    message = read_stream(resp, deadline)
                else:
                    message = json.load(resp)["choices"][0]["message"]
            calls_made += 1
            return message
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            last_error = RuntimeError(f"HTTP {e.code}: {detail}")
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.strip().isdigit():
                wait = int(retry_after.strip())
            # A 400 with an HTML page (not vLLM's JSON error) comes from the server's
            # front end during outages/restarts ("Bad request syntax"); retry it.
            transient_400 = e.code == 400 and not detail.lstrip().startswith("{")
            if e.code == 400 and re.search(r"context length|maximum context|too many tokens|max_tokens", detail, re.I):
                raise ContextLengthError(last_error) from e
            if e.code not in RETRYABLE_STATUS and not transient_400:
                raise last_error from e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last_error = RuntimeError(f"connection error: {e}")
        print(f"[llm] attempt {attempt + 1} failed: {last_error}", file=sys.stderr)
        if attempt + 1 < retries:
            time.sleep(min(wait, max(0, deadline - time.monotonic() - 2)))
    raise last_error or RuntimeError("LLM request timed out")


def read_stream(resp, deadline):
    """Assemble a chat message from an OpenAI-style SSE stream (content and tool-call deltas)."""
    content, tool_calls = [], {}
    for raw in resp:
        if time.monotonic() > deadline:
            raise TimeoutError("streamed response exceeded the time budget")
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        try:
            event = json.loads(chunk)
        except ValueError:
            continue
        if event.get("error"):
            raise RuntimeError(f"stream error: {event['error']}")
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                  "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    message = {"role": "assistant", "content": "".join(content) or None}
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    return message


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "What is 2+2? Reply briefly."
    reply = chat([{"role": "user", "content": prompt}])
    print(reply.get("content"))
