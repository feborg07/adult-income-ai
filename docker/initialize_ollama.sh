#!/bin/sh
# Start the server, provision the explicitly selected model, and gate readiness.
set -eu
model=${ADULT_INCOME_LLM_MODEL:?Model tag required}
case "$model" in
  -*|*[Cc][Ll][Oo][Uu][Dd]*|*[!a-zA-Z0-9._:/-]*|:*|*:) echo 'Invalid local model tag' >&2; exit 1 ;;
  *:*) ;;
  *) echo 'An explicit local model tag is required' >&2; exit 1 ;;
esac
rm -f /tmp/adult-income-ready
ollama serve &
# All subsequent CLI commands talk to the local server, not the bind address.
export OLLAMA_HOST=127.0.0.1:11434
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
attempt=0
until ollama list >/dev/null 2>&1; do
  kill -0 "$server"
  attempt=$((attempt + 1))
  if [ "$attempt" -ge 120 ]; then echo 'Ollama startup timed out' >&2; exit 1; fi
  sleep 1
done
if ! ollama show "$model" >/dev/null 2>&1; then
  ollama pull "$model"
fi
ollama show "$model" >/dev/null
touch /tmp/adult-income-ready
wait "$server"
