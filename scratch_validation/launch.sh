#!/usr/bin/env bash
# launch.sh <tag> <seeds> "<skill> <arm>" ...   -- each job in its own capped scope
cd "$(dirname "$0")"
mkdir -p logs
tag=$1; seeds=$2; shift 2
for job in "$@"; do
    read -r skill arm only <<<"$job"
    systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue \
        ../scripts/with_env.sh python run_validation.py "$skill" "$arm" "$seeds" "${only:-}" "${only:+_$only}" \
        > "logs/${tag}_${skill}_${arm}${only:+_$only}.log" 2>&1 &
done
wait
