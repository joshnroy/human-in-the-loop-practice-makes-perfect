# BlockTower3D: design (Phase 1)

The third RSS 2027 experiment. TidyBot practises stacking a block on top of a tower on a
table. A failed stack can topple the tower and scatter k blocks. The robot can rebuild
them itself, at a cost that grows with k. A human can rebuild them in one request, at a
cost and competence that depend on who the human is and on the height asked for.

Status: design and prototype renders only. Nothing here has been run as an experiment.
Two decisions are Josh's (2026-10-15): one robot skill per height, `StackAt_h`, and one
human skill per height, `human_build_height_n`.

## What this experiment adds over the other two

| | Tossing3D | SweepOffShelf3D | BlockTower3D |
| --- | --- | --- | --- |
| failure strands the robot | yes (cube past barrier) | no | no (optional floor tier) |
| robot can reset itself | no | yes, slowly | yes, cost grows with tower height |
| failure severity depends on what was practised | no | no | **yes**: a failure at height h scatters up to h blocks |
| human competence depends on state | no | no | **yes**: κ_n per requested height n |
| robot reset is itself practice | no | partly | **yes**: a rebuild runs `StackAt_1 … StackAt_{n-1}` |

The risk is that a reviewer reads this as "SweepOffShelf with blocks". The last three rows
are what has to carry the experiment.

## Fit with the belief-space practice framework

It drops into `PracticeDomain` (`methods/belief_space/practice_domain.py`) the same way
`SweepOffShelfPracticeDomain` does.

- **One competence belief per skill name.** Height dependence is therefore one skill per
  height (decided). Each `StackAt_h` has its own (κ, η) belief.
- **Human resets are named human skills with inferred competence and cost.** This is the
  `reset_cubes` pattern, here as `human_build_height_n` (decided).
- **Robot reset cost is not hand-written.** The planner rebuilds with ordinary robot
  skills, each charged `PracticeCosts.robot_step`, so the cost grows with k by
  construction.
- **Collapse outcomes come from `EmpiricalFailureEffects`.** It learns the symbolic
  effects of a failed stack per exact precontext. Interchangeable blocks get the
  existing object-symmetry and count-keyed search reduction.
- **The deployment value J is a small DP over (tower height, hand)**, the same shape as
  `SweepOffShelfDeployment`.
- **The sampler skill is the stack.** See open question 3, since there are H stack skills.

**Search depth.** Every expectimax node is valued by the STOP value G(J(belief),
summed cost). J is the solve probability on a fresh held-out task, so a scattered tower at
a leaf is not penalised for its own sake: a reset is worth only the practice it unlocks
within the horizon. A robot rebuild to height n − 1 is 2(n − 1) skills, so at the default
depth 7 a robot rebuild to height 4 (8 skills) cannot reach its payoff, another
`StackAt_5` attempt, while the one-step human route can. That biases the comparison toward
asking. See open question 2.

## Objects

| type | instances | notes |
| --- | --- | --- |
| `robot` | TidyBot (mobile base, Kinova Gen3, Robotiq 2F-85) | upstream KINDER robot |
| `block` | `block0 … block{N-1}`, 5 cm cubes, 50 g | upstream `Cube` (`size` is a half-extent, 0.025) |
| `table` | `table_1`, 1.2 × 0.6 m, 0.40 m high | upstream `Table` fixture, the SortClutteredBlocks3D table |
| `tower_site` | a fixed region on the table top | new region; the only place a tower is built |

The blocks are interchangeable: the goal is a height, not an order. That is what lets the
count-keyed symmetry reduction apply. Colours are for the viewer only.

## Predicates

| predicate | classifier | source |
| --- | --- | --- |
| `HandEmpty(r)` | gripper command open | upstream `kinder_models` abstractor (Tossing3D, Shelf3D), reused |
| `Holding(r, b)` | contact-based holding evidence | upstream `kinder_models`, reused |
| `OnTable(b)` | resting flat on the table top and *outside* `tower_site` | upstream `OnFixture(b, table)` (Shelf3D) plus a site exclusion. **Deviation**, see below |
| `OnFloor(b)` | resting flat on the floor | upstream `OnGround`, reused |
| `Level_h(b)` | upright; xy within `tol_xy` of the site centre; z within `tol_z` of table + (h − ½)·edge; and, for h > 1, some block satisfies `Level_{h-1}` | **new** |
| `Clear(b)` | `Level_h(b)` and no block satisfies `Level_{h+1}` | **new** |

`Level_h` is a unary per-height predicate rather than a binary `On(b, b')`. A plan never
needs to know *which* block is underneath. Unary levels also keep the abstract state
count-keyed, so symmetry reduction applies and the precontext of a failed `StackAt_h`
names the height directly. Proposed tolerances are `tol_xy` = 1.5 cm and `tol_z` = 1 cm;
calibrate them in Phase 2 against the settled poses.

## Skills and operators

### Robot

| skill | parameters | pre | add | del | learned |
| --- | --- | --- | --- | --- | --- |
| `PickFromTable(r, b)` | none | `HandEmpty(r)`, `OnTable(b)` | `Holding(r, b)` | `HandEmpty(r)`, `OnTable(b)` | no |
| `PlaceBase(r, b)` | none | `Holding(r, b)`, no `Level_1` atom | `Level_1(b)`, `Clear(b)`, `HandEmpty(r)` | `Holding(r, b)` | no |
| `StackAt_h(r, b, t)`, h = 1 … H−1 | (dx, dy, release_dz, descent_speed) | `Holding(r, b)`, `Level_h(t)`, `Clear(t)` | `Level_{h+1}(b)`, `Clear(b)`, `HandEmpty(r)` | `Holding(r, b)`, `Clear(t)` | **yes** |
| `PickFromFloor(r, b)` | none | `HandEmpty(r)`, `OnFloor(b)` | `Holding(r, b)` | `HandEmpty(r)`, `OnFloor(b)` | no (only if the floor tier is in, Q4) |

`StackAt_h` puts a block on a tower of height h, making it h + 1. `PlaceBase` is the
h = 0 case, kept separate because it has no tower to hit. If it should also be practised,
it becomes `StackAt_0` (Q5).

Learned parameters of `StackAt_h` are the place offset (dx, dy) relative to the top block,
in [−2, 2] cm each; the release height above contact, `release_dz`, in [0, 3] cm; and the
final descent speed, in [0.02, 0.2] m/s. The approach clearance over the tower is fixed,
not learned, so that the bad transport behind collapse case (b) below is a sampler
failure, not a free parameter.

Non-parametric skills are held to the project's skill-gate rule: 100% success on their
benchmark states. They carry no learned competence that the planner can blame.

### Human

| skill | pre | effect on success | effect on failure | θ |
| --- | --- | --- | --- | --- |
| `human_build_height_n`, n = 1 … H | none | exactly n blocks at `Level_1 … Level_n`, the rest `OnTable`, robot `HandEmpty` | blocks left `OnTable` (none in the tower) | κ_n, η_n, c_n |

The human builds from any state, including blocks on the floor. A failure leaves nothing
stacked, which is the conservative reading (Q6).

### Upstream reuse versus new

| piece | status |
| --- | --- |
| TidyBot, Cube, Table, lab2 scene, task-JSON loader | **reused** upstream KINDER (`kinder.envs.dynamic3d`), unchanged |
| task layout (table, cubes, TidyBot facing the table) | **new JSON**, closest upstream is `SortClutteredBlocks3D-o4` |
| `HandEmpty`, `Holding`, `OnGround` classifiers | **reused** from `kinder_models` |
| `OnFixture` | **reused**, with a tower-site exclusion: listed deviation |
| `Level_h`, `Clear` | **new** |
| pick-from-table controller | **new or adapted**. Upstream has no TidyBot table-top pick; Shelf3D's `pick_shelf` and SweepOffShelf3D's own pick controllers are the candidates |
| stack controller | **new**. No upstream equivalent |
| floor pick | candidate reuse of Tossing3D's ground `pick_cube` or SweepOffShelf3D's `PickCubeFromFloor` |
| `PracticeDomain`, expectimax, beliefs, failure effects | **reused** hitl-pmp machinery |
| deployment DP, `BlockTowerPracticeDomain` | **new**, modelled on `SweepOffShelfDeployment` |

**Listed deviation:** `OnTable` is upstream `OnFixture(b, table)` restricted to outside
the tower site. Without the restriction a `Level_1` block would also be `OnTable`, and
`PickFromTable` could pull the base out from under the tower.

## Failure modes as a function of height

Two mechanisms, both physical rather than scripted.

**(a) Placement error accumulates with height.** A misplaced block's offset adds to the
offsets below it; past the support edge the upper part topples. This came from a probe
with perfect towers plus Gaussian placement jitter σ per block, settled for 3 s, counting
a tower as stable when every block moved under 1 cm (`scripts/blocktower3d/probe.py`,
KINDER `64ce45c`, MuJoCo default friction 1.0):

| height | σ = 0 | σ = 3 mm | σ = 6 mm |
| --- | --- | --- | --- |
| 3 | 5/5 | 5/5 | 5/5 |
| 5 | 5/5 | 5/5 | 4/5 |
| 7 | 5/5 | 4/5 | 0/5 |

That is 5 trials per cell, so it is a premise check, not an estimate. It establishes the
two things the design needs: MuJoCo holds a 7-block tower, and the same placement noise
does more damage at height 7 than at height 3. Competence-by-height therefore emerges from
the learned placement precision. No hand-set p(h) is needed.

**(b) Contact with the tower in transport or descent.** The held block or the fingers
strike the tower on the way in. The higher the tower, the more blocks sit above the
contact point and fall.

**Failure outcome distribution.** For a failed `StackAt_h`, the outcomes are:

| outcome | symbolic effect | expected trend |
| --- | --- | --- |
| miss: block dropped beside the tower | held block → `OnTable` | roughly constant in h |
| partial collapse: top j blocks fall | `Level_{h-j+1 … h}` lost; those blocks → `OnTable` / `OnFloor` | j and its spread grow with h |
| full collapse | every `Level_*` lost | grows with h |
| block off the table | some blocks → `OnFloor` | grows with h (taller towers fall farther) |

These probabilities are what `EmpiricalFailureEffects` learns online. Phase 2 measures
them by rollouts of the real stack controller at each h, with a perturbed sampler. They
are not assumed here.

## Reset options and costs

| option | cost | θ |
| --- | --- | --- |
| robot rebuild to height n | Σ robot skill steps. Expected ≈ Σ_{h<n} (t_pick + t_stack) / p_h, plus re-scatter when a rebuild stack fails | robot κ_h (the `StackAt_h` beliefs) |
| `human_build_height_n` | c_n per request (`PracticeCosts.human_skills`), repeated on failure, so expected ≈ c_n / κ_n | human κ_n, η_n, c_n |

Two illustrative human profiles for the schematic and the arms:

- **"Child":** cheap, c_n = c_low for every n; κ_n high for n ≤ 3, falling steeply after.
- **"Engineer":** expensive, c_n = c_high; κ_n ≈ 1 at every n.

The crossover to show: the robot rebuilds short towers itself, which is also cheap
practice of low `StackAt_h`. For tall towers it asks, but only a human whose κ_n is high
at that n. With the child it keeps rebuilding tall towers itself, or stops practising the
tallest heights.

## Evaluation tasks and metrics

- **Practice start state:** all N blocks `OnTable` in the supply area, robot `HandEmpty`.
- **Eval task:** build a tower of height H_eval from that start state with no human,
  within a fixed skill budget. Supply positions are drawn per task from a fixed seed list.
- **Metrics, at each checkpoint:**
  - eval solved, as x/y over the held-out tasks;
  - cumulative human cost, with requests counted by n;
  - cumulative robot steps;
  - the height at which each collapse happened, and how many blocks scattered.
- **Arms:** human profile (child / engineer) × method (ours / EES), with a no-human arm as
  the floor.
- **Generalisation add-on:** practise only towers of at most 3, evaluate on 5. With one
  skill per height this is not a competence question (Q3).

## Open questions, each with a recommendation

1. **Block count N and eval height H_eval.** Recommend N = 5, H_eval = 5. A tower of 7
   already fell 0/5 at σ = 6 mm, and the search depth (Q2) gets worse with H.
2. **Search depth versus rebuild length.** A robot rebuild to height 4 is 8 skills,
   past the default depth 7. Recommend raising the depth for this domain to 2(H − 1) + 1 = 9,
   paid for by the count-keyed symmetry reduction. Measure the time per decision before
   committing, rather than adding a macro "robot rebuild" action, which would hide the
   per-stack practice that makes the coupling interesting (and the planner must choose,
   not be given the shortcut).
3. **One sampler or H.** `PracticeDomain` has a single `sampler_skill`, and there are now H
   stack skills. Recommend one shared sampler, conditioned on h, trained on every
   `StackAt_h` outcome, with competence beliefs kept per height. That is also the only
   way the "practise ≤ 3, evaluate on 5" add-on means anything.
4. **Off-table tier.** Collapses will put blocks on the floor whether we want them there
   or not. Recommend the robot recovers them with `PickFromFloor`, slow but possible.
   That keeps this experiment "costly, not irreversible": Tossing3D already covers
   irreversible.
5. **Is the base placement practised?** Recommend no: `PlaceBase` is non-parametric and
   gated at 100%, so the only practised skills are `StackAt_1 … StackAt_{H-1}`.
6. **What a failed `human_build_height_n` leaves.** Recommend blocks `OnTable` and nothing
   stacked, rather than a partial tower. A partial tower would give the human a
   per-height outcome distribution of its own.
7. **Does the human learn (η) within a run?** The belief carries η for every skill.
   Recommend fixing η_n = 0 for the first version, so θ = {κ_n, c_n}, and adding it back
   only if a "human gets better at towers" arm is wanted.
8. **Table edge distance.** This sets how often collapses reach the floor. Recommend
   leaving the tower site where it is (0.28 m from the far edge) and measuring the
   floor rate in Phase 2 before tuning it.

## Prototype artefacts

- `docs/experiments/blocktower3d/BlockTower3D-o7.json`: the task layout (lab2, table, 7
  cubes, TidyBot). It is not registered in KINDER; it is loaded by absolute
  `task_config_path`.
- `scripts/blocktower3d/probe.py`: the stability probe.
- `scripts/blocktower3d/render_prototype.py`: the stills and stack/collapse video.
