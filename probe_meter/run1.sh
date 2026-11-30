#!/bin/bash
# usage: run1.sh '<json spec with "out">'  -- one capped, killable probe run
W=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-a99de361fe90a540d
out=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["out"])' "$1")
[ -f "$out" ] && exit 0
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 12 ]; do sleep 30; done
# Shared budget (coordinator, until ~23:00): at most 4 metering sims at once.
# flock serialises the check-then-launch so two waiters cannot both pass at 3.
exec 9>/tmp/claude-1000/meter-launch.lock
flock 9
while [ "$(pgrep -f 'python .*probe_meter/probe.py' | wc -l)" -ge 4 ]; do sleep 30; done
(sleep 20; flock -u 9) &
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 -p OOMPolicy=continue choom -n 200 -- \
  "$W/scripts/with_env.sh" python "$W/probe_meter/probe.py" "$1" > "${out%.json}.log" 2>&1
echo "done rc=$? $out"
