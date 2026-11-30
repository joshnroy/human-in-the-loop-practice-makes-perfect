# Tossing v13 manuscript figures (provisional)

These figures re-render the audited simulation cache for the manuscript. They add
no simulation, policy evaluation, hypothesis test, or method change. The generation
script is `analysis/tossing_paper_figures.py`.

![Tossing learning curves](../figures/tossing-v13/tossing-learning.png)

The learning curves show tasks solved out of 50 against counted practice steps,
with one panel per charged human-reset cost. Bold lines are means, shading is one
sample standard error across 10 learning seeds, and faint traces retain each seed.
Curves end at actual measurements. In the cost-10000 panel our methods stop after
one session; they are not extrapolated across the full practice budget.

![Tossing assistance and cost trade-off](../figures/tossing-v13/tossing-tradeoff.png)

The summary shows the existing mean of the last up to three 50-task snapshot
scores per seed, human invocation totals, and logged robot-plus-human costs.
Dots are seeds, connected markers are means, and bars are one standard error.
Our methods and EES have 10/10 seeds at each cost; DP and DP-period have 5/5.
Neither DP variant has 50-task rescoring, so neither is drawn in the solved panel.
DP-period replans each period with a learning-rate floor of 1e-4.

At cost 10000 our methods' saved score aggregate includes both the initial and
post-first-session checkpoints. These cells represent early stopping. This
retains the published aggregation rather than recalculating a new endpoint.

## Reproduce

Run from the repository root:

```bash
scripts/with_env.sh python -m analysis.tossing_paper_figures \
  --input-dir docs/experiment-logs/data/2026-11-10-tossing-paper-figures \
  --output-dir docs/figures/tossing-v13
```

The frozen inputs are byte-for-byte copies of the audited cache packaged in local
experiment-record commit `4c77c9b9d`; their original paths and hashes are recorded in
[provenance.json](data/2026-11-10-tossing-paper-figures/provenance.json).
The reader requires all 240 run summaries and 180 re-scored curves; there are
10,280/10,280 scored snapshots. It raises on missing coverage and never substitutes
DP's 10-task scores for a 50-task score.

Outputs include vector PDFs, PNG previews, the [240-row per-seed table](../figures/tossing-v13/per-seed.csv),
and an [input/aggregation manifest](../figures/tossing-v13/manifest.json). The same
PDF bytes are used in the Overleaf project. This log and its script do not modify
the manuscript's methods or experiments prose.
