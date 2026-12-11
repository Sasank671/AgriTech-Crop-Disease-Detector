#!/usr/bin/env bash
# Hit the app continuously (~5 req/s) while a new build rolls out. Prints a line
# whenever the set of builds answering changes (old → old+new → new) and every
# failed request. Ends with a summary (also on Ctrl-C).
# Usage: scripts/zero_downtime_check.sh [base_url] [seconds]
URL=${1:-http://localhost:30080}
DURATION=${2:-180}
ok=0; fail=0; prev=""

summary() {
  echo "requests ok=$ok failed=$fail"
  if [ "$fail" -eq 0 ]; then echo "ZERO DOWNTIME: every request succeeded"; fi
}
trap 'summary; exit' INT TERM

echo "Polling $URL/version for ${DURATION}s — push a commit now..."
end=$((SECONDS + DURATION))
while [ $SECONDS -lt $end ]; do
  window_end=$((SECONDS + 1)); seen=""
  while [ $SECONDS -lt $window_end ]; do
    out=$(curl -s -m 2 -w ' HTTP%{http_code}' "$URL/version")
    code=${out##*HTTP}
    if [ "$code" = "200" ]; then
      ok=$((ok + 1))
      seen="$seen build-$(printf '%s' "$out" | sed -E 's/.*"app_version":"([^"]*)".*/\1/')"
    else
      fail=$((fail + 1))
      seen="$seen FAILED(HTTP-$code)"
    fi
    sleep 0.2
  done
  state=$(printf '%s\n' $seen | sort -u | tr '\n' ' ')
  if [ "$state" != "$prev" ]; then
    echo "$(date +%T)  answering: $state"
    prev=$state
  fi
done
summary
[ "$fail" -eq 0 ]
