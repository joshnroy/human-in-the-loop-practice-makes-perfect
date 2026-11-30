#!/usr/bin/env bash
# Attribute every chosen run. Read-only on the results tree; writes attribution.json here.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/home/josh/Documents/repos/research/hitl-pmp-results
C=$R/exp22c-della
K=$R/coded-sampler-20261014/full/results
specs=()
for s in 0 1 2; do
  specs+=("pomdp:exp22c/ModelB-lam3e-6/$s=$C/gpoff/results/local_trend-lam3e-6/pomdp/$s")
  specs+=("pomdp:exp22c/ModelB-lam3e-4/$s=$C/gpoff/results/local_trend-lam3e-4/pomdp/$s")
  specs+=("pomdp:exp22c/ModelA-lam3e-6/$s=$C/gpoff/results/global_curve-lam3e-6/pomdp/$s")
  specs+=("eessimple:exp22c/EES-gpoff/$s=$C/ees-gpoff/results/ees-lamcost5/ees/$s")
  specs+=("eessimple:exp22c/EES-gpon/$s=$C/ees-gpon/results/ees-lamcost5/ees/$s")
  specs+=("eesev:current/EES-scorer/$s=$K/ees-scorer/$s")
  specs+=("eesev:current/EES-sampler/$s=$K/ees-sampler/$s")
  specs+=("pomdp:current/astar-scorer/$s=$K/astar-scorer/$s")
  specs+=("pomdp:current/astar-sampler/$s=$K/astar-sampler/$s")
done
python3 scripts/attribute.py attribution.json "${specs[@]}"
