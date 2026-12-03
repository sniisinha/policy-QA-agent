"""Download the policy sources listed in policy/corpus/manifest.json (stdlib only).

  python3 policy/fetch.py                 # download missing sources, then build chunks.json
  python3 policy/fetch.py --force         # re-download everything
  python3 policy/fetch.py --only gdpr     # one source (repeatable)
  python3 policy/fetch.py --list          # show what would be downloaded
  python3 policy/fetch.py --no-ingest     # download only

Each document is saved to policy/corpus/raw/<file>. A document's "fetch" entry gives the
download address and headers when they differ from its citation "url" (the EU Cellar API,
the Federal Register's full-text HTML, the eCFR rendering API). This is an offline setup
step: the Q&A pipeline itself never touches the network except for the model endpoint.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
RAW = CORPUS / "raw"
# Some of the sites reject the default "Python-urllib" user agent.
USER_AGENT = "Mozilla/5.0 (policy-corpus-fetch; coursework)"
TIMEOUT = 90
RETRIES = 3
MIN_BYTES = 10_000   # anything smaller is an error page or bot challenge, not the document


def download(url, headers):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    last = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
                data = resp.read()
                kind = resp.headers.get("Content-Type", "")
            if "html" not in kind.lower():
                raise ValueError(f"unexpected content type {kind!r}")
            if len(data) < MIN_BYTES:
                raise ValueError(f"only {len(data)} bytes (blocked or empty page?)")
            return data
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            last = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                break
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(str(last))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--only", action="append", default=[], help="document id to fetch (repeatable)")
    ap.add_argument("--list", action="store_true", help="list sources and exit")
    ap.add_argument("--no-ingest", action="store_true", help="do not rebuild chunks.json afterwards")
    ap.add_argument("--out", type=Path, default=RAW, help="directory to save into (default: corpus/raw)")
    args = ap.parse_args()

    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    docs = [d for d in manifest["documents"] if not args.only or d["id"] in args.only]
    unknown = set(args.only) - {d["id"] for d in docs}
    if unknown:
        sys.exit(f"unknown document id(s): {', '.join(sorted(unknown))}")

    if args.list:
        for d in docs:
            src = d.get("fetch", {}).get("url", d["url"])
            state = "present" if (args.out / d["file"]).exists() else "missing"
            print(f"{d['id']:24s} {state:8s} {d['file']:46s} {src}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for d in docs:
        target = args.out / d["file"]
        if target.exists() and not args.force:
            print(f"skip  {d['id']:24s} (already downloaded)")
            continue
        fetch = d.get("fetch", {})
        url = fetch.get("url", d["url"])
        try:
            data = download(url, fetch.get("headers", {}))
        except RuntimeError as e:
            print(f"FAIL  {d['id']:24s} {url}\n      {e}", file=sys.stderr)
            failed.append(d["id"])
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        print(f"ok    {d['id']:24s} {len(data):>9,d} bytes -> {target}")

    if failed:
        print(f"\n{len(failed)} source(s) failed: {', '.join(failed)}. Re-run to retry; "
              "chunks.json was not rebuilt.", file=sys.stderr)
        return 1
    if not args.no_ingest and args.out == RAW:
        sys.path.insert(0, str(HERE))
        import ingest
        ingest.build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
