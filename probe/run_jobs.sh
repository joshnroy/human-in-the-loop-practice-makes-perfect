#!/usr/bin/env bash
# Run replan jobs (one line of args each), N in parallel, each in its own capped killable scope.
set -u
JOBS=$1
N=$2
WT=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-a58b93710df9a0d48
one() {
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 12 ]; do sleep 10; done
  out=$(echo "$@" | awk '{print $4}')
  [ -s "$out" ] && return 0
  timeout 400 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 -p OOMPolicy=continue \
    choom -n 200 -- "$WT/scripts/with_env.sh" python "$WT/probe/replan.py" "$@" 2>&1 | grep -v -e Warning -e "build time"
}
export -f one
export WT
xargs -P "$N" -L 1 bash -c 'one "$@"' _ < "$JOBS"
