"""scripts/table1_parity.py: every Table I cell launched through run_sweep from one
commit, and each run's final snapshot re-scored on the held-out task set."""

import json
import shlex
import sys
from pathlib import Path

import pytest

from scripts.table1_parity import ParityCell, ParityCells, ParityPlan, ParityRescore

CELL = {
    "name": "tossing-ees",
    "env": "kitchen_recycling3d",
    "method": "ees",
    "args": ["--practice-step-budget", "60000", "--human-reset"],
    "cost": "scripts/table1/costs/tossing-ees.json",
    "heldout_tasks": 50,
}


def _write(*, tmp_path: Path, cells: list[dict]) -> Path:
    path = tmp_path / "cells.json"
    path.write_text(json.dumps({"cells": cells}))
    return path


def test_a_cell_runs_through_run_sweep_with_its_own_flags_and_cost_file() -> None:
    cell = ParityCell.model_validate(CELL)
    command = ParityPlan.sweep_command(
        cell=cell, results_root=Path("/r"), num_seeds=10, max_workers=10, repo=Path("/repo")
    )
    assert command[:3] == [sys.executable, "-m", "scripts.run_sweep"]
    flags = dict(zip(command[3::2], command[4::2], strict=False))
    assert flags["--env"] == "kitchen_recycling3d"
    assert flags["--methods"] == "ees"
    assert flags["--num-seeds"] == "10"
    assert flags["--results-root"] == "/r/tossing-ees"
    assert shlex.split(flags["--shared-args"]) == [
        "--practice-step-budget",
        "60000",
        "--human-reset",
        "--practice-cost-config",
        "/repo/scripts/table1/costs/tossing-ees.json",
    ]


@pytest.mark.parametrize("flag", ["--seed", "--output-dir", "--env", "--method"])
def test_a_cell_may_not_set_what_run_sweep_sets(*, flag: str) -> None:
    with pytest.raises(ValueError, match=flag):
        ParityCell.model_validate({**CELL, "args": [*CELL["args"], flag, "x"]})


def test_a_cell_names_its_cost_file_outside_its_flags() -> None:
    with pytest.raises(ValueError, match="practice-cost-config"):
        ParityCell.model_validate({**CELL, "args": ["--practice-cost-config", "c.json"]})


def test_cell_names_are_unique(*, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tossing-ees"):
        ParityCells.load(path=_write(tmp_path=tmp_path, cells=[CELL, CELL]))


def test_a_run_lives_where_run_sweep_puts_it() -> None:
    cell = ParityCell.model_validate(CELL)
    assert ParityPlan.run_dir(cell=cell, results_root=Path("/r"), seed=3) == Path(
        "/r/tossing-ees/ees/3"
    )


def test_the_rescored_snapshot_is_the_last_one_measured(*, tmp_path: Path) -> None:
    (tmp_path / "measurements.json").write_text(
        json.dumps([{"index": i, "practice_steps": 25_000 * i} for i in (0, 1, 7)])
    )
    cell = ParityCell.model_validate(CELL)
    assert ParityRescore.scored_index(cell=cell, run=tmp_path) == 7


def test_the_rescored_snapshot_respects_table_one_s_cut(*, tmp_path: Path) -> None:
    """Table I scored Pouring at <= 100,000 practice steps and Sweeping at <= 20 tries."""
    rows = [
        {"index": i, "practice_steps": 25_000 * i, "practice_episodes": 4 * i} for i in range(9)
    ]
    (tmp_path / "measurements.json").write_text(json.dumps(rows))
    by_steps = ParityCell.model_validate({**CELL, "score_at": 100_000})
    by_tries = ParityCell.model_validate({
        **CELL,
        "score_axis": "practice_episodes",
        "score_at": 21,
    })
    assert ParityRescore.scored_index(cell=by_steps, run=tmp_path) == 4
    assert ParityRescore.scored_index(cell=by_tries, run=tmp_path) == 5


def test_a_route_reward_is_read_from_the_skill_that_finished_each_solved_task(
    *, tmp_path: Path
) -> None:
    """Sweeping scores reward, not success: sweep3 = 3, sweep5 = 4 (Table I's rule)."""
    rows = [
        {"kind": "action", "task_index": 0, "skill": "gather"},
        {"kind": "action", "task_index": 0, "skill": "sweep5"},
        {"kind": "action", "task_index": 1, "skill": "sweep3"},
        {"kind": "action", "task_index": 2, "skill": "sweep5"},
    ]
    recording = tmp_path / "recording.jsonl"
    recording.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tasks = [{"task": 0, "solved": True}, {"task": 1, "solved": True}, {"task": 2, "solved": False}]
    assert ParityRescore.reward(tasks=tasks, recordings=[recording]) == pytest.approx(7.0 / 3)


def test_the_rescore_refuses_a_run_launched_with_other_flags() -> None:
    saved = {"seed": "3", "num_test_tasks": "10", "human_reset": "True"}
    with pytest.raises(ValueError, match="human_reset"):
        ParityRescore.check(
            saved=saved, parsed={"seed": 3, "num_test_tasks": 10, "human_reset": False}
        )
    ParityRescore.check(saved=saved, parsed={"seed": 3, "num_test_tasks": 10, "human_reset": True})


def test_a_value_the_run_derived_at_startup_is_not_a_launch_flag() -> None:
    """The Kitchen CLI writes its resolved config into the run's args as it starts, so the
    saved snapshot has it and a fresh parse does not; that is not a different launch."""
    saved = {"seed": "3", "kitchen_config_resolved": '{"variant": "v1"}'}
    ParityRescore.check(saved=saved, parsed={"seed": 3})


def test_the_rescore_evaluates_with_the_config_the_run_resolved() -> None:
    saved = {"seed": "3", "kitchen_config_resolved": '{"variant": "v1"}'}
    carried = ParityRescore.carry_derived(saved=saved, parsed={"seed": 3})
    assert carried == {"seed": 3, "kitchen_config_resolved": '{"variant": "v1"}'}
    assert ParityRescore.carry_derived(saved={"seed": "3"}, parsed={"seed": 3}) == {"seed": 3}
