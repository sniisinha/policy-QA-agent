#!/usr/bin/env bash
# Policy and compliance Q&A: bash ask_policy.sh "<question>" [session_id] [--json]
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
  echo '{"status": "error", "message": "Python 3.8 or newer is required (python3 not found or too old)."}'
  exit 1
fi
exec "$PY" "$DIR/policy/ask.py" "$@"
