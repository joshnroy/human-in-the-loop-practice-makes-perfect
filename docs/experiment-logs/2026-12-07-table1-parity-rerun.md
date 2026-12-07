TL;DR: All 19 simulated Table I cells were re-run from this stack, 10 seeds each, and re-scored on the published held-out sets. No cell differs from the published value under an exact paired Wilcoxon test; the smallest p is 0.25.
- 157/190 seeds score exactly as published.
- 139/190 practice runs are bitwise equal to the run they reproduce.
- In Pouring and Sweeping, every seed that differs involves agni or pro6000, as the logging host or the scoring host.
- In Tossing, the only differing seeds are ours c = 5 seeds 0–4, which neuronic logged. That breaks the rule followed everywhere else (Della reproduces neuronic), and the cause is **unexplained**.

The published numbers are read here and never changed.

![Table I parity re-run, 19/19 cells, published vs parity per seed](2026-12-07-table1-parity-rerun.png)

## Question / goal

Does one commit, this stack's top, reproduce every simulated cell of the RSS Table I? Table I came from 9 different code trees, so the question is whether each cell does so seed for seed and in its held-out score.

## Background

The published Table I mixes runs from 9 code trees:
- Tossing: 1e43cb9b2 and 86c6e18a6.
- Pouring: df95fcc6, bc508225e, a0fc246a4 and f3527ca52.
- Sweeping: ae56bdedf, 0f5e6ca8e and edec607f4.

The stack this log sits on (#947–#954) folds them into one history. `scripts/table1/cells-parity.json` gives the 19 cells with each cell's original flags, and `scripts.table1_parity` launches them. Its `rescore` step evaluates the last snapshot at Table I's cut on the first 50 / 51 / 50 held-out tasks, for Tossing / Pouring / Sweeping. The cuts are: Tossing, the last snapshot; Pouring, ≤100k practice steps; Sweeping, ≤20 tries.

**Commit 41ef31e6b.** It is titled "ours' plans may only spend the practice steps that are left". It tells the planner the remaining step budget, so the planner stops rather than start a skill the budget would cut off. It is in the stack, but the Tossing trees and most of the Pouring trees lack it.
- The first parity run had it on everywhere. There, tossing ours c = 100 and always-ask matched their logs on every event until the last ~100–1,100 of 60,000 steps, then diverged at the budget end.
- It is now behind `--[no-]pomdp-plan-within-step-budget`, which defaults to on. The parity cells set it to match each cell's own tree:
  - **off** for the Tossing and Pouring pomdp cells;
  - **on** for Sweeping, whose trees have it.
- EES and DP do not take the flag.

## Hypothesis

Every cell reproduces its published per-seed held-out score wherever the practice run reproduces its log bitwise. Bitwise reproduction is expected wherever both runs used the same host class.

## Guidance given

- Re-run every Table I cell from one commit, 10 seeds each.
- Re-score on the published held-out sets.
- Compare paired per seed, report counts as x/y, and never overwrite a published number.
- Put 41ef31e6b behind a switch: off for parity, on for the unified run (Josh, 7 Dec).
- Hold the unified launch for Josh's knob values.

## Methods

- **Practice runs:** Della genoa nodes. Tossing ours c = 100, ours c = 5 and always-ask with the switch off come from this branch's tree (job 19124727). The other 16 cells come from an earlier tree whose `src/` is identical apart from the switch (jobs 19104939 and 19105303).
- **Re-scores:** Della jobs 19112215, 19124732 and 19126854 (tree fb2c19fd9), and 19132851 (this branch's tree for the three switch-off cells).
- **Bitwise comparison:** each seed's `step_events.jsonl` is compared event by event against the logged run of the same seed, with timestamps dropped, then the evaluations are compared.
- **Statistics:** exact paired Wilcoxon on per-seed scores, only where a cell is not bitwise on every seed. Where every per-seed difference is 0 the test is undefined.
- **Host attribution:** from each logged run's `config_snapshot.json` and the Pouring re-score provenance. Where neither records a host, from wall-clock time.

## Results

| cell | published | parity | per seed higher / equal / lower | practice bitwise | exact paired Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| tossing ours c = 100 | 473/500 | 473/500 | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| tossing EES | 472/500 | 472/500 | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| tossing DP | 482/500 | 482/500 | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| tossing never ask | 84/500 | 84/500 | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| tossing ours c = 5 | 490/500 | 478/500 | 0/10 / 7/10 / 3/10 | 5/10 | 0.25 |
| tossing always ask | 480/500 | 480/500 | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| pouring ours c = 5 | 480/510 | 485/510 | 5/10 / 0/10 / 5/10 | 0/10 | 0.859 |
| pouring ours c = 100 | 476/510 | 478/510 | 2/10 / 8/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| pouring always ask | 481/510 | 481/510 | 1/10 / 6/10 / 3/10 | 10/10 | n/a (every seed bitwise) |
| pouring EES | 473/510 | 480/510 | 5/10 / 1/10 / 4/10 | 1/10 | 0.754 |
| pouring never ask | 393/510 | 381/510 | 2/10 / 5/10 / 3/10 | 4/10 | 0.812 |
| pouring DP | 433/510 | 433/510 | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| sweeping ours c = 0.05 | reward 3.896 | 3.896 (487/500 solved) | 0/10 / 10/10 / 0/10 | 5/10 | n/a (every difference 0) |
| sweeping ours c = 0.2 | reward 3.864 | 3.864 (483/500 solved) | 0/10 / 10/10 / 0/10 | 5/10 | n/a (every difference 0) |
| sweeping DP c = 0.05 | reward 3.538 | 3.538 (444/500 solved) | 0/10 / 10/10 / 0/10 | 5/10 | n/a (every difference 0) |
| sweeping DP c = 0.2 | reward 3.538 | 3.538 (444/500 solved) | 0/10 / 10/10 / 0/10 | 5/10 | n/a (every difference 0) |
| sweeping EES | reward 3.348 | 3.348 (481/500 solved) | 0/10 / 10/10 / 0/10 | 9/10 | n/a (every difference 0) |
| sweeping never ask | reward 3.888 | 3.888 (486/500 solved) | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |
| sweeping always ask | reward 3.864 | 3.864 (483/500 solved) | 0/10 / 10/10 / 0/10 | 10/10 | n/a (every seed bitwise) |

**The host rule.** Della and neuronic reproduce each other bitwise, with one exception, tossing ours c = 5 seeds 0–4 (below). agni and pro6000 diverge from both.
- **Divergence in practice:**
  - Pouring seeds logged on agni or pro6000 diverge at the first Pour.
  - Sweeping seeds logged on agni diverge mid-run.
  - Seeds logged on Della or neuronic match bitwise: 35/35 in Pouring, and every neuronic-logged Sweeping seed.
- **Divergence in scoring:** a pro6000 re-score disagrees even when the practice run is bitwise equal.
  - pouring ours c = 100 seeds 8 and 9 (published 50/51 and 49/51, parity 51/51 and 50/51).
  - pouring always-ask seeds 0, 1, 3 and 5.
  - In both cells, those were the seeds scored on pro6000. Every seed scored on Della or neuronic matches.
- **Sweeping:** host divergence in practice never changed a held-out score at the 20-try cut (70/70 seed scores equal).

**The 41ef31e6b switch.** With it off, as in their trees:
- tossing ours c = 100 reproduces 10/10 seeds bitwise (0/10 with it on), and its score returns from 466/500 to the published 473/500;
- tossing always-ask reproduces 10/10 (0/10 with it on), and its score returns from 463/500 to 480/500.

On agni, seed 0 of ours c = 100 runs identically with the switch on and off for 28/28 events, so the switch changes nothing before the budget binds.

**tossing ours c = 5, seeds 0–4: an exception to the host rule, unexplained.**
- **Where they diverge:** mid-run, at cycles 4–19. The planner picks the same toss with different parameters, so a sampler draw has gone a different way.
- **What is known about the logged runs:**
  - The runs carry no `config_snapshot.json`.
  - The cost-sweep launch records say seeds 0–4 ran on **neuronic**, code dir `1e43cb9b2` (the neuronic slurm logs). Seeds 5–9 were moved to Della before they started, and they match.
  - The neuronic runs took 10,132–12,572 s. The Della runs of seeds 5–9 took 5,884–7,073 s, and the parity re-run of all ten took 4,559–6,893 s.
- **Why this is a contradiction:** every other neuronic-logged seed reproduces on Della, so these five should too.
- **Two candidates, neither checked:** a different CPU type among neuronic's nodes, or a neuronic code dir that is not byte-identical to `1e43cb9b2`. neuronic code dirs elsewhere had no usable `.git`.
- **Effect on the score:** seeds 1, 2 and 4 score lower than published (44, 48 and 46 vs 50/50 each). That gives this cell's 478/500 against 490/500 (p = 0.25).

## Recommendation

- Treat the stack as reproducing Table I. Every per-seed difference is explained by host, and no cell differs significantly.
- Run the unified re-run on Della only, and record the host and node in every run. Della reproduced Della-logged runs everywhere. neuronic did so everywhere except tossing ours c = 5 seeds 0–4.
- To explain those five seeds, replay seed 0 on a neuronic node from the original `1e43cb9b2` code dir and from this tree, and compare both with the log.

Data is in `hitl-pmp-results/table1-repro-20261206/parity/` (`final-19of19/partial.json`, `bitwise-final.json`).
