#!/usr/bin/env bash
W=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-a81ee28302055ea02
cd "$W" || exit 1
export PYTHONPATH="$W/reference/kindergarden/src:$W/reference/kinder-baselines/kinder-models/src"
exec "$W/scripts/with_env.sh" "$@"
