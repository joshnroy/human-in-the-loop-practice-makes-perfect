"""The committed Table I cells: 19 per file (6 Tossing, 6 Pouring, 7 Sweeping), each
one a command line this commit's CLI accepts, with its cost file in the repo. The
parity cells write every consolidation switch at its Table I value; the unified cells
differ from them only in the settings decided so far."""

import json
from pathlib import Path

import pytest

from hitl_pmp.cli import Cli
from scripts.table1_parity import REPO, ParityCells

CELLS = {name: REPO / "scripts/table1" / f"cells-{name}.json" for name in ("parity", "unified")}
PARITY = ParityCells.load(path=CELLS["parity"]).cells
UNIFIED = ParityCells.load(path=CELLS["unified"]).cells


def test_there_are_nineteen_cells_in_each_file() -> None:
    for cells in (PARITY, UNIFIED):
        envs = [cell.env for cell in cells]
        assert (envs.count("kitchen_recycling3d"), envs.count("pouring3d_kitchen")) == (6, 6)
        assert envs.count("racktoserving3d") == 7
    assert [cell.name for cell in PARITY] == [cell.name for cell in UNIFIED]


@pytest.mark.parametrize("cell", PARITY + UNIFIED, ids=lambda cell: cell.name)
def test_every_cell_is_a_command_line_this_cli_accepts(*, cell, tmp_path: Path) -> None:
    cost = REPO / cell.cost
    assert json.loads(cost.read_text())["robot_step"]
    args = Cli.parse_args(
        argv=[
            "--env",
            cell.env,
            "--method",
            cell.method,
            "--seed",
            "0",
            "--output-dir",
            str(tmp_path),
            *cell.args,
            "--practice-cost-config",
            str(cost),
        ]
    )
    assert args.evaluation_task_rng == "per-task"


@pytest.mark.parametrize("cell", PARITY, ids=lambda cell: cell.name)
def test_every_parity_cell_states_its_switches(*, cell) -> None:
    flags = set(cell.args)
    assert flags & {"--observe-session-end", "--no-observe-session-end"}
    if cell.method == "pomdp":
        assert flags & {
            "--pomdp-merge-interchangeable-outcomes",
            "--no-pomdp-merge-interchangeable-outcomes",
        }
        assert cell.args[cell.args.index("--pomdp-cost-estimator") + 1] == "running_mean"
    if cell.name.endswith("-always"):
        assert "--no-always-ask-stop-only-reset" in flags


# Whether each cell's original Table I tree contains 41ef31e6b, the planner's practice
# step budget (checked by ancestry, 2026-12-07). Tossing 1e43cb9b2 / 86c6e18a6 and
# Pouring df95fcc6 / bc508225e / a0fc246a4 lack it; Pouring DP's f3527ca52 and every
# Sweeping tree (ae56bdedf, 0f5e6ca8e, edec607f4) have it. Josh, 2026-12-07: parity
# matches the tree, unified turns it on.
TREE_HAS_STEP_BUDGET = {
    **dict.fromkeys(
        ("tossing-ours-c100", "tossing-ees", "tossing-dp", "tossing-never", "tossing-ours-c5",
         "tossing-always", "pouring-ours-c5", "pouring-ours-c100", "pouring-always",
         "pouring-ees", "pouring-never"),
        False,
    ),
    **dict.fromkeys(
        ("pouring-dp", "sweeping-ours-c0.05", "sweeping-ours-c0.2", "sweeping-dp-c0.05",
         "sweeping-dp-c0.2", "sweeping-ees", "sweeping-never", "sweeping-always"),
        True,
    ),
}  # fmt: skip
STEP_BUDGET = {True: "--pomdp-plan-within-step-budget", False: "--no-pomdp-plan-within-step-budget"}


@pytest.mark.parametrize("cell", PARITY, ids=lambda cell: cell.name)
def test_a_parity_cell_plans_within_the_step_budget_as_its_own_tree_did(*, cell) -> None:
    """A pomdp flag: EES and DP plan without the determinized search, and their CLI
    does not take it."""
    if cell.method != "pomdp":
        assert not set(STEP_BUDGET.values()) & set(cell.args)
        return
    expected = TREE_HAS_STEP_BUDGET[cell.name]
    assert STEP_BUDGET[expected] in cell.args
    assert STEP_BUDGET[not expected] not in cell.args


@pytest.mark.parametrize("cell", UNIFIED, ids=lambda cell: cell.name)
def test_every_unified_cell_plans_within_the_step_budget(*, cell) -> None:
    if cell.method != "pomdp":
        assert not set(STEP_BUDGET.values()) & set(cell.args)
        return
    assert STEP_BUDGET[True] in cell.args
    assert STEP_BUDGET[False] not in cell.args


def _without(*, args: list[str], flags: set[str]) -> list[str]:
    kept, skip = [], False
    for token in args:
        if skip:
            skip = False
        elif token in flags:
            skip = True
        else:
            kept.append(token)
    return kept


def test_unified_cells_change_only_the_decided_settings() -> None:
    decided = {"--pomdp-cost-estimator", "--skill-cost-prior-steps"}
    switch = set(STEP_BUDGET.values())
    for parity, unified in zip(PARITY, UNIFIED, strict=True):
        parity_args = [a for a in parity.args if a not in switch]
        unified_args = [a for a in unified.args if a not in switch]
        assert _without(args=parity_args, flags=decided) == _without(
            args=unified_args, flags=decided
        ), parity.name
        assert parity.cost == unified.cost
        if unified.method == "pomdp":
            assert unified.args[unified.args.index("--pomdp-cost-estimator") + 1] == "histogram"
        if unified.method in ("pomdp", "dp"):
            assert unified.args[unified.args.index("--skill-cost-prior-steps") + 1] == "0"
