#!/usr/bin/env bash
# clip.sh <skill> <arm> <seed> <cond-prefix> <name>
cd "$(dirname "$0")"
export CLIP=/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/artifacts/fragile-mat-comparison-notion-20261009/public/sweepoffshelf_validation/$5
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue \
  ../scripts/with_env.sh python run_validation.py "$1" "$2" "$3" "$4" "_clip"
