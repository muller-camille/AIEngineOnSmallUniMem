#!/bin/bash
# Run a server and start it again when it fails: a server exits with 1 when its engine died. The policy is the one of
# ps5lm-server.service: 30 s between tries, at most 3 starts in 15 minutes (an engine that died holding a pinned slab
# must release it before the next one sizes its pool; pinning past the edge hung the console).
#   setsid -f bash keep_serving.sh python3 .../qwen4_server.py ARGS...  >> server.log 2>&1 < /dev/null
# Not started again: a clean stop (exit 0), a usage error (2), a stop signal (HUP, INT, PIPE, TERM).
# To stop for good, kill this script first and then the server (model_switch.sh stop and glm_restart.sh do): it does not
# pass signals on, so the server never gets them twice.
DELAY=${KEEP_SERVING_DELAY:-30} WINDOW=900 BURST=3
SRV='^(/usr/bin/)?python3 [^ ]*tools/(glm|qwen4|ps5lm)_server\.py'
ENG='^(sudo )?/[^ ]*/((glm|qwen4)_)?(flash_)?decode( |$)'
say() { echo "[keep_serving] $(date '+%F %T') $*"; }
[ $# -gt 0 ] || { echo "usage: $0 COMMAND [ARGS...]" >&2; exit 2; }
starts=()
while :; do
  now=$(date +%s)
  recent=()
  for t in "${starts[@]}"; do [ $((now - t)) -lt $WINDOW ] && recent+=("$t"); done
  if [ ${#recent[@]} -ge $BURST ]; then say "$BURST starts within $WINDOW s: giving up"; exit 1; fi
  starts=("${recent[@]}" "$now")
  "$@"
  rc=$?
  case $rc in 0|2|129|130|141|143) say "server ended ($rc): not started again"; exit $rc;; esac
  say "server failed ($rc): next start in $DELAY s"
  sleep "$DELAY"
  if pgrep -f "$SRV" > /dev/null; then say "another server is running: left alone"; exit 1; fi
  for _ in $(seq 60); do pgrep -f "$ENG" > /dev/null || break; sleep 1; done
  if pgrep -f "$ENG" > /dev/null; then say "an engine is still running: not starting a second one"; exit 1; fi
  # what the dead engine left behind: reserved hugepages, freed pages in amdgpu's TTM pool (both invisible to MemAvailable)
  sudo -n sysctl -w vm.nr_hugepages=0 > /dev/null 2>&1
  for _ in $(seq 512); do
    v=$(sudo -n cat /sys/kernel/debug/ttm/page_pool_shrink 2> /dev/null | head -1)
    case "$v" in ""|*": 0/"*|*"-2/"*) break;; esac
  done
done
