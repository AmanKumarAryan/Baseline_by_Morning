#!/usr/bin/env bash
# Start a night run in the running Omega Studio. Usage: scripts/start-night.sh <runId> [thread title] [port]
# Omega stops a workflow after 64 supersteps by default. One watch → decide → act pass is 3 supersteps, so an
# 8-hour night needs far more: the run asks Studio for a 3000-step limit (Studio allows up to 10000).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ID="${1:?usage: start-night.sh <runId> [title] [port]}"
TITLE="${2:-$RUN_ID}"
BASE="http://127.0.0.1:${3:-4191}/studio/v1"
KEY="$(cat .omega/studio.key)"
auth=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json")

thread="$(curl -sf "${auth[@]}" -X POST "$BASE/threads" \
  -d "$(node -e 'console.log(JSON.stringify({metadata:{title:process.argv[1]}}))' "$TITLE")" \
  | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>console.log(JSON.parse(s).id))')"
echo "$thread" > ".cache/$RUN_ID.thread"

# The run request stays open while the run streams; send it and let it go.
curl -s "${auth[@]}" -X POST "$BASE/threads/$thread/runs" --max-time 15 \
  -d "$(node -e 'console.log(JSON.stringify({entry:"nightwatch",input:{runId:process.argv[1]},metadata:{studioStepLimit:3000},onDisconnect:"continue",durability:"sync"}))' "$RUN_ID")" \
  > /dev/null || true

curl -sf "${auth[@]}" "$BASE/threads/$thread/runs" \
  | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{const r=JSON.parse(s).runs[0];console.log(`thread ${process.argv[1]}\nrun ${r.id} ${r.status}`)})' "$thread"
