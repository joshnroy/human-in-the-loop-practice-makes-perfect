"""Post-run analysis: `--practice-reset-policy scheduled` vs `never` on Tossing3D's
two-skill domain (`ees`, 3 seeds each), following the paper's own protocol shape but at
reduced seed count (Josh's explicit scope for this run).

**Why this is a new module and not a repointing of `tossing3d_ees_arms.py` /
`tossing3d_reset_free_arms.py`.** Both of those carry an explicit header warning that they
were written for the retired three-skill domain (`Pick`, `MoveToThrowPose`, `Toss`) and
fail *quietly* on the current two-skill domain (`PickCube`,
`MoveToTossLocationAndToss`): their skill-keyed tallies read `.get(skill_name)` against
names that no longer exist and report a false "never practiced" `0/0` rather than raising.
This module reads only `evaluations` (task-success checkpoints), which is domain-agnostic,
and never touches `practice_outcomes_per_cycle`'s skill-name keys.

Post-run analysis only: reads `--results-root` output back in, never drives a `Method`
(CLAUDE.md's `analysis/` convention).

## Reading the two arms on this domain

`Tossing3DTasks.sample_train_task_in_place` (see its own docstring) means a `never` run
practices in exactly ONE scene for its whole length -- the canonical seed's scene -- since
the only way to get a new scene on this domain is a reset. Combined with `Toss` deleting
`Reachable` (no skill applicable after a throw, so a practice period is effectively one
throw), the two arms diverge sharply in `num_online_transitions`: `scheduled` keeps
gaining transitions cycle over cycle (a fresh scene each reset), while `never` collects
its transitions once at cycle 1 and then plateaus, receiving zero-length practice periods
every cycle after -- confirmed directly from these runs' own `evaluations`: `never`'s
`num_online_transitions` reads 2 at every checkpoint from cycle 1 onward, in all 3 seeds.
That is *this domain's* mechanism, not an instrumentation defect, and it is why the x-axis
here is checkpoint (cycle) index, the controlled variable both arms share, rather than
transitions -- exactly the choice `tossing3d_ees_arms.py`'s own docstring argues for.

## The test-set partition question

Tossing3D has no TRASH/RECYCLING/EMPTY-style fixed partition (that convention is Tossing
Room-specific -- see `tasks.py`'s module docstring: one goal family, a task is a scene
seed, not a category). The only denominator here is `--num-test-tasks` (10, the CLI
default / the paper's own value, unchanged from the original 10-seed design -- only
`--num-seeds` was reduced to 3). So every per-checkpoint count below is genuinely `x/10`;
every per-arm seed-level count is `x/3`.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from analysis.practice_makes_perfect.paired_tests import PairedTests  # noqa: E402

_SCHEDULED_COLOUR = "#0072B2"  # has a reset mechanism available
_NEVER_COLOUR = "#D55E00"  # nothing helps
_SEED_ALPHA = 0.16
_SEED_WIDTH = 0.8
_MEAN_WIDTH = 2.3
_CANVAS = "white"
_NUM_TEST_TASKS = 10  # --num-test-tasks default; unchanged by the seed-count reduction


def load_evaluations(
    *, results_root: Path, seeds: tuple[int, ...]
) -> dict[int, list[tuple[int, int, int]]]:
    """seed -> list of (num_online_transitions, num_solved, num_total) checkpoints."""
    out = {}
    for seed in seeds:
        stats_path = results_root / "ees" / str(seed) / "stats.json"
        with stats_path.open() as f:
            stats = json.load(f)
        evaluations = [tuple(e) for e in stats["evaluations"]]
        for _, _, num_total in evaluations:
            if num_total != _NUM_TEST_TASKS:
                raise ValueError(
                    f"{stats_path}: expected num_total={_NUM_TEST_TASKS} (the CLI default), "
                    f"got {num_total} -- denominator assumption below is wrong for this run"
                )
        out[seed] = evaluations
    return out


def final_checkpoint_solved(
    *, evaluations_by_seed: dict[int, list[tuple[int, int, int]]]
) -> dict[int, int]:
    """seed -> num_solved at the LAST evaluation checkpoint (the trained policy)."""
    return {seed: evals[-1][1] for seed, evals in evaluations_by_seed.items()}


def load_num_practice_resets(*, results_root: Path, seeds: tuple[int, ...]) -> dict[int, int]:
    """seed -> num_practice_resets, read straight off stats.json (a scalar, unlike
    evaluations -- kept as a separate loader rather than folded into load_evaluations,
    since it answers a different question: did the reset policy actually fire at the
    rate the flag claims, not what task success it bought."""
    out = {}
    for seed in seeds:
        with (results_root / "ees" / str(seed) / "stats.json").open() as f:
            out[seed] = json.load(f)["num_practice_resets"]
    return out


def print_report(
    *,
    scheduled: dict[int, list[tuple[int, int, int]]],
    never: dict[int, list[tuple[int, int, int]]],
    scheduled_resets: dict[int, int],
    never_resets: dict[int, int],
) -> None:
    seeds = sorted(scheduled)
    assert seeds == sorted(never), "the two arms must share the same seed set (paired design)"

    print(f"Tossing3D EES: --practice-reset-policy scheduled vs never, {len(seeds)} seeds each\n")

    scheduled_final = final_checkpoint_solved(evaluations_by_seed=scheduled)
    never_final = final_checkpoint_solved(evaluations_by_seed=never)

    print("Final-checkpoint task success (x/10 test tasks):")
    for seed in seeds:
        print(
            f"  seed={seed}  scheduled={scheduled_final[seed]}/{_NUM_TEST_TASKS}"
            f"  never={never_final[seed]}/{_NUM_TEST_TASKS}"
            f"  diff(scheduled-never)={scheduled_final[seed] - never_final[seed]:+d}"
        )

    differences = [float(scheduled_final[seed] - never_final[seed]) for seed in seeds]
    total_scheduled = sum(scheduled_final.values())
    total_never = sum(never_final.values())
    print(
        f"\nPooled across seeds: scheduled {total_scheduled}/{len(seeds) * _NUM_TEST_TASKS}, "
        f"never {total_never}/{len(seeds) * _NUM_TEST_TASKS}"
    )
    print(
        f"Seeds where scheduled beat never: "
        f"{sum(1 for d in differences if d > 0)}/{len(seeds)}; "
        f"tied: {sum(1 for d in differences if d == 0)}/{len(seeds)}; "
        f"never beat scheduled: {sum(1 for d in differences if d < 0)}/{len(seeds)}"
    )

    print("\nnum_practice_resets, confirming the flag actually fired at the claimed rate:")
    for seed in seeds:
        print(f"  seed={seed}  scheduled={scheduled_resets[seed]}  never={never_resets[seed]}")

    print(f"\nPaired test over final-checkpoint differences (scheduled - never), n={len(seeds)}:")
    wilcoxon = PairedTests.wilcoxon_signed_rank(differences=differences)
    sign_flip = PairedTests.sign_flip(differences=differences)
    print(
        f"  Wilcoxon signed-rank: statistic={wilcoxon.statistic}, p={wilcoxon.p_value:.4f}, "
        f"zero differences={wilcoxon.num_zero_differences}"
    )
    print(
        f"  Sign-flip permutation: statistic(mean diff)={sign_flip.statistic:.3f}, "
        f"p={sign_flip.p_value:.4f}, zero differences={sign_flip.num_zero_differences}"
    )
    smallest_possible_p = 2 / 2 ** len(seeds)
    print(
        f"\n  At n={len(seeds)} seeds, the smallest attainable two-sided exact p-value is "
        f"{smallest_possible_p:.3f} (2 / 2^n) -- ABOVE the conventional 0.05 threshold no "
        f"matter what the data show. So NO significance claim is supported at this n, by "
        f"construction, independent of the effect observed. This is a power statement, not "
        f"a null result: report the raw numbers above and do not assert an effect either way."
    )
    if len(seeds) >= 2:
        mde = PairedTests.minimum_detectable_effect(differences=differences)
        power_n = PairedTests.seeds_for_80_percent_power(differences=differences)
        print(
            f"  Minimum detectable effect at this observed spread (80% power, alpha=0.05): "
            f"{mde:.2f} test tasks (of {_NUM_TEST_TASKS}). "
            f"Seeds needed for 80% power at the observed effect size: "
            f"{power_n:.1f}"
            if power_n != float("inf")
            else "  (observed mean difference is 0: no n detects it)"
        )


def build_figure(
    *,
    scheduled: dict[int, list[tuple[int, int, int]]],
    never: dict[int, list[tuple[int, int, int]]],
) -> Figure:
    seeds = sorted(scheduled)
    num_seeds = len(seeds)

    fig, ax = plt.subplots(figsize=(9.0, 5.2), facecolor=_CANVAS)
    ax.set_facecolor(_CANVAS)

    def plot_arm(*, data: dict[int, list[tuple[int, int, int]]], colour: str, label: str) -> None:
        # Faint per-seed traces first, underneath the bold mean -- house style.
        max_len = max(len(evals) for evals in data.values())
        for seed in seeds:
            evals = data[seed]
            xs = list(range(len(evals)))
            ys = [e[1] for e in evals]
            ax.plot(xs, ys, color=colour, alpha=_SEED_ALPHA, linewidth=_SEED_WIDTH)
        # Bold mean across seeds, checkpoint by checkpoint (all seeds share the same
        # checkpoint COUNT here -- 11 -- so no ragged-grid averaging is needed).
        assert all(len(evals) == max_len for evals in data.values()), (
            "seeds have differing checkpoint counts -- mean-per-checkpoint would silently "
            "average over a shrinking seed set; this run's seeds are aligned so this should "
            "never fire"
        )
        xs = list(range(max_len))
        means = [sum(data[seed][i][1] for seed in seeds) / num_seeds for i in range(max_len)]
        ax.plot(
            xs,
            means,
            color=colour,
            linewidth=_MEAN_WIDTH,
            label=f"{label} — mean, n={num_seeds}",
        )

    plot_arm(data=scheduled, colour=_SCHEDULED_COLOUR, label="scheduled")
    plot_arm(data=never, colour=_NEVER_COLOUR, label="never")

    ax.set_xlabel("practice cycle (evaluation checkpoint)")
    ax.set_ylabel("test tasks solved")
    ax.set_title(
        f"Tossing3D, EES — practice-reset-policy scheduled vs never "
        f"(of {_NUM_TEST_TASKS} test tasks)"
    )
    ax.set_ylim(-0.3, _NUM_TEST_TASKS + 0.3)
    ax.legend(loc="upper left", frameon=False)

    caption = (
        "Reset-free (`never`) practices in one scene for its whole length -- the only way to "
        "get a new scene on this domain is a reset -- and Toss deletes Reachable, so after "
        "cycle 1 every further cycle is a zero-transition no-op (num_online_transitions "
        "plateaus at 2 in all 3 seeds). `scheduled` gets a fresh scene every cycle via its "
        "reset. n=3 seeds (Josh's explicit scope for this run, reduced from the original "
        "10-seed protocol) -- at this n no two-sided exact paired test can reach p<0.05 "
        "regardless of effect size (smallest attainable p = 2/2^3 = 0.25); see printed report."
    )
    fig.text(
        0.5,
        0.01,
        "\n".join(textwrap.wrap(caption, width=132)),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    fig.subplots_adjust(bottom=0.22)
    return fig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduled-root", type=Path, required=True)
    parser.add_argument("--never-root", type=Path, required=True)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--output-png", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    seeds = tuple(range(args.num_seeds))
    scheduled = load_evaluations(results_root=args.scheduled_root, seeds=seeds)
    never = load_evaluations(results_root=args.never_root, seeds=seeds)
    scheduled_resets = load_num_practice_resets(results_root=args.scheduled_root, seeds=seeds)
    never_resets = load_num_practice_resets(results_root=args.never_root, seeds=seeds)
    print_report(
        scheduled=scheduled,
        never=never,
        scheduled_resets=scheduled_resets,
        never_resets=never_resets,
    )
    fig = build_figure(scheduled=scheduled, never=never)
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_png, dpi=150, bbox_inches="tight")
    print(f"\nFigure written to {args.output_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
