#!/bin/bash
# Emit a line every 12 completed runs, on any nonzero rc, and at the end.
L=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-a99de361fe90a540d/probe_meter/sweep.log
last=$(grep -c "^done" "$L")
while true; do
  n=$(grep -c "^done" "$L")
  if [ $((n / 12)) -gt $((last / 12)) ]; then echo "progress $n/101"; fi
  last=$n
  if grep -q "rc=[1-9]" "$L"; then grep "rc=[1-9]" "$L"; exit 0; fi
  if [ "$n" -ge 101 ]; then echo "all 101 done"; exit 0; fi
  sleep 60
done
