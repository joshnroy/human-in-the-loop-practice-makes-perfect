#!/usr/bin/env bash
# Launch the 2026-09-23 short-range coverage probe: 9 cells in parallel scopes.
set -uo pipefail
WT=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-aab3163a6199ba690
INH=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-a07835c4bdb697ad1
OUT=$INH/results/short-range-probe-20260923
export PYTHONPATH=$INH/reference/kindergarden/src:$INH/reference/kinder-baselines/kinder-models/src
SPEEDS=120,140,160,180,200,220,240,260,280,300,320,340,360,380,400,420
RELEASES=400,460,520,580,640,700,760,820
mkdir -p "$OUT"
pids=()
for bin in "-0.35 0.95" "0.2 -0.75" "-0.75 -0.5"; do
  read -r bx by <<<"$bin"
  for d in 1.25 1.5 1.75; do
    name="cell_x${bx}_y${by}_d${d}"
    systemd-run --user --scope -p MemoryMax=6G -p OOMPolicy=continue \
      "$WT/scripts/with_env.sh" python "$WT/scratch_probe/probe_short_range.py" \
      --bin-x "$bx" --bin-y "$by" --standoff "$d" \
      --speeds "$SPEEDS" --releases "$RELEASES" \
      --out "$OUT/$name.jsonl" > "$OUT/$name.log" 2>&1 &
    pids+=($!)
  done
done
wait "${pids[@]}"
echo "ALL_CELLS_DONE $(date)" >> "$OUT/launcher.log"
