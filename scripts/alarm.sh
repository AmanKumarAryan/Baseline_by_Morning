#!/usr/bin/env bash
# Loud wake-up alarm for a broken night run. Rings until stopped with:  bash scripts/alarm.sh stop
# Started by the supervisor as a systemd user unit, so it keeps ringing after the supervisor's session ends.
set -u
UNIT=nightwatch-alarm
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "stop" ]]; then
  systemctl --user stop "$UNIT" 2>/dev/null
  echo "alarm stopped"
  exit 0
fi

if [[ "${1:-}" == "start" ]]; then
  REASON="${2:-NightWatch run needs you}"
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$REASON" >> .cache/alarm.log
  systemctl --user is-active --quiet "$UNIT" && { echo "alarm already ringing"; exit 0; }
  systemd-run --user --unit="$UNIT" --collect bash "$PWD/scripts/alarm.sh" ring "$REASON" >/dev/null
  echo "alarm started: $REASON"
  exit 0
fi

# ring: loop until the unit is stopped
REASON="${2:-NightWatch run needs you}"
SOUND=/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga
while true; do
  wpctl set-mute @DEFAULT_AUDIO_SINK@ 0 2>/dev/null
  wpctl set-volume @DEFAULT_AUDIO_SINK@ 1.0 2>/dev/null
  notify-send -u critical "NightWatch ALARM" "$REASON — stop with: bash scripts/alarm.sh stop" 2>/dev/null
  for _ in 1 2 3; do pw-play "$SOUND" 2>/dev/null || paplay "$SOUND" 2>/dev/null || speaker-test -t sine -f 880 -l 1 >/dev/null 2>&1; done
  sleep 2
done
