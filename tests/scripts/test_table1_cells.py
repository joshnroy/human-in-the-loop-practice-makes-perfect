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
    for parity, unified in zip(PARITY, UNIFIED, strict=True):
        assert _without(args=parity.args, flags=decided) == _without(
            args=unified.args, flags=decided
        ), parity.name
        assert parity.cost == unified.cost
        if unified.method == "pomdp":
            assert unified.args[unified.args.index("--pomdp-cost-estimator") + 1] == "histogram"
        if unified.method in ("pomdp", "dp"):
            assert unified.args[unified.args.index("--skill-cost-prior-steps") + 1] == "0"
