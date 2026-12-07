"""analysis/table1_parity.py: each Table I cell's published per-seed end-of-practice
score against its parity re-run, paired by seed."""

import json
from pathlib import Path

import pytest

from analysis.table1_parity import ParityComparison

CELLS = {
    "cells": [
        {
            "name": "tossing-ees",
            "env": "kitchen_recycling3d",
            "method": "ees",
            "args": [],
            "cost": "c.json",
            "heldout_tasks": 4,
        },
        {
            "name": "sweeping-ours",
            "env": "racktoserving3d",
            "method": "pomdp",
            "args": [],
            "cost": "c.json",
            "heldout_tasks": 2,
        },
    ]
}


def _rescore(*, root: Path, cell: str, method: str, seed: int, result: dict) -> None:
    out = root / cell / method / str(seed) / f"rescore-{result['num_total']}" / "0019"
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(result))


@pytest.fixture
def inputs(*, tmp_path: Path) -> tuple[Path, Path, Path]:
    cells = tmp_path / "cells.json"
    cells.write_text(json.dumps(CELLS))
    published = tmp_path / "published.json"
    published.write_text(
        json.dumps({
            "tossing-ees": {"0": 0.5, "1": 0.25, "2": 1.0},
            "sweeping-ours": {"0": 3.0, "1": 2.0},
        })
    )
    root = tmp_path / "runs"
    for seed, solved in ((0, 2), (1, 3)):  # seed 2 has not been re-scored yet
        _rescore(
            root=root,
            cell="tossing-ees",
            method="ees",
            seed=seed,
            result={"num_total": 4, "num_solved": solved},
        )
    for seed, reward in ((0, 3.5), (1, 2.0)):
        _rescore(
            root=root,
            cell="sweeping-ours",
            method="pomdp",
            seed=seed,
            result={"num_total": 2, "num_solved": 1, "reward": reward},
        )
    return cells, published, root


def test_each_cell_pairs_the_seeds_both_sides_have(*, inputs: tuple[Path, Path, Path]) -> None:
    cells, published, root = inputs
    rows = {
        row.cell: row for row in ParityComparison.rows(cells=cells, published=published, root=root)
    }
    ees = rows["tossing-ees"]
    assert ees.seeds == [0, 1]
    assert ees.published == [0.5, 0.25]
    assert ees.parity == [0.5, 0.75]
    assert ees.missing == "1/3 published seeds not re-run yet"
    assert ees.higher == "1/2" and ees.equal == "1/2" and ees.lower == "0/2"


def test_sweeping_is_compared_on_reward_not_success(*, inputs: tuple[Path, Path, Path]) -> None:
    cells, published, root = inputs
    rows = {
        row.cell: row for row in ParityComparison.rows(cells=cells, published=published, root=root)
    }
    assert rows["sweeping-ours"].metric == "reward"
    assert rows["sweeping-ours"].parity == [3.5, 2.0]


def test_the_paired_test_is_an_exact_wilcoxon(*, inputs: tuple[Path, Path, Path]) -> None:
    cells, published, root = inputs
    rows = {
        row.cell: row for row in ParityComparison.rows(cells=cells, published=published, root=root)
    }
    assert rows["tossing-ees"].wilcoxon_p == pytest.approx(1.0)


def test_the_report_writes_a_table_and_a_figure(
    *, inputs: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    cells, published, root = inputs
    out = tmp_path / "report"
    ParityComparison.report(cells=cells, published=published, root=root, out=out)
    table = (out / "table1_parity.md").read_text()
    assert "| tossing-ees | success | 2 |" in table
    assert "%" not in table
    assert (out / "table1_parity.png").stat().st_size > 0
    assert json.loads((out / "table1_parity.json").read_text())["rows"][0]["cell"] == "tossing-ees"
