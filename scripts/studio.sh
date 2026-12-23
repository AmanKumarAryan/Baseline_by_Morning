#!/usr/bin/env bash
# Open Omega Studio for this project (http://localhost:4191 or the next free port).
# While it runs, the laptop does not sleep, even with the lid closed: a suspended laptop stops the night crew.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
if command -v systemd-inhibit >/dev/null 2>&1; then
  exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who="FineTune NightWatch" \
    --why="Overnight agent run in progress" --mode=block omega dev --project . "$@"
fi
exec omega dev --project . "$@"
