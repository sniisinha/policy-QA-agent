#!/usr/bin/env bash
# Entry point: bash run_agent.sh "<prompt>" ["<session_id>"]
# The current working directory is the task workspace; source files are
# resolved relative to this script, so do not cd anywhere.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
  echo '{"status": "error", "message": "Python 3.8 or newer is required (python3 not found or too old)."}'
  exit 1
fi
exec "$PY" "$DIR/agent.py" "$1" "$2"
