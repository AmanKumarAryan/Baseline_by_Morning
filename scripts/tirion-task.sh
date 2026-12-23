#!/usr/bin/env bash
# Run one Tirion task headless from a brief, trying cheap Gemini models in order until one has quota.
# Usage: scripts/tirion-task.sh <brief.md> <out-prefix>
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
BRIEF="$1"; OUT="$2"
mkdir -p "$(dirname "$OUT")"
for model in gemini-3.6-flash gemini-3.5-flash-lite gemini-3.1-flash-lite gemini-3.7-flash gemini-3.8-flash; do
  echo "$(date -u +%FT%TZ) model $model" >> "$OUT.status"
  tirion --prompt "@$BRIEF" --format jsonl --access workspace --no-subagents \
    --prompt-permission-mode allow-and-record --timeout 900 \
    --build-provider-profile google --build-base-model "$model" -C "$PWD" > "$OUT.jsonl" 2> "$OUT.err"
  outcome=$(grep -o '"outcome":{"status":"[a-z]*"' "$OUT.jsonl" | tail -1)
  echo "$(date -u +%FT%TZ) $model -> $outcome" >> "$OUT.status"
  if grep -q RESOURCE_EXHAUSTED "$OUT.err"; then continue; fi
  break
done
echo "$(date -u +%FT%TZ) done" >> "$OUT.status"
