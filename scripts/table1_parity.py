"""Re-run every Table I cell from one commit, through run_sweep, and re-score each run's
final snapshot on the held-out task set (Tossing 50, Pouring 51, Sweeping 50).

A cell is one (environment, arm, cost) entry of Table I: its flags, without what
run_sweep sets itself (--env, --method, --seed, --output-dir), and its practice-cost file.
The parity cells (scripts/table1/cells-parity.json) carry each cell's Table I flags,
with every switch the consolidation added set to its Table I value explicitly.

    python -m scripts.table1_parity plan    --cells C --results-root R
    python -m scripts.table1_parity sweep   --cells C --results-root R --cell NAME
    python -m scripts.table1_parity rescore --cells C --results-root R --cell NAME --seed S

`plan` prints each cell's run_sweep command and runs nothing. `rescore` evaluates
<run>/snapshots/<last>.pickle on the first `heldout_tasks` test tasks with the step
protocol's own StepEvaluation, split over W processes by task index (per-task RNG, so a
task's result depends only on snapshot and task), and writes
<run>/rescore-<N>/<index>/results.json. Analysis: analysis/table1_parity.py.
"""

import argparse
import json
import multiprocessing as mp
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO = Path(__file__).resolve().parent.parent


class ParityCell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    RESERVED: ClassVar[tuple[str, ...]] = ("--seed", "--output-dir", "--env", "--method")

    name: str
    env: str
    method: str
    args: list[str]
    cost: str
    heldout_tasks: int = Field(gt=0)
    # Table I's cut: the snapshot scored is the last with this axis <= score_at (None:
    # the last snapshot).
    score_axis: Literal["practice_steps", "practice_episodes"] = "practice_steps"
    score_at: int | None = None
    note: str = ""

    @field_validator("args")
    @classmethod
    def _no_reserved_flags(cls, args: list[str]) -> list[str]:  # noqa: PLR0917 -- pydantic
        for flag in (*cls.RESERVED, "--practice-cost-config"):
            if flag in args:
                where = "the cell's cost" if flag == "--practice-cost-config" else "run_sweep"
                raise ValueError(f"{flag} is set by {where}, not by a cell's args")
        return args


class ParityCells(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    cells: list[ParityCell]

    @staticmethod
    def load(*, path: Path) -> "ParityCells":
        loaded = ParityCells.model_validate_json(path.read_text())
        names = [cell.name for cell in loaded.cells]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"cell names repeat: {repeated}")
        return loaded

    def cell(self, *, name: str) -> ParityCell:
        return next(cell for cell in self.cells if cell.name == name)


class ParityPlan:
    @staticmethod
    def sweep_command(
        *, cell: ParityCell, results_root: Path, num_seeds: int, max_workers: int, repo: Path
    ) -> list[str]:
        shared = [*cell.args, "--practice-cost-config", str(repo / cell.cost)]
        return [
            sys.executable,
            "-m",
            "scripts.run_sweep",
            "--env",
            cell.env,
            "--methods",
            cell.method,
            "--num-seeds",
            str(num_seeds),
            "--results-root",
            str(results_root / cell.name),
            "--max-workers",
            str(max_workers),
            "--shared-args",
            shlex.join(shared),
        ]

    @staticmethod
    def run_dir(*, cell: ParityCell, results_root: Path, seed: int) -> Path:
        return results_root / cell.name / cell.method / str(seed)


class ParityRescore:
    # Host paths, and the launch gate's override, which run_sweep may add.
    EXEMPT: ClassVar[tuple[str, ...]] = (
        "output_dir",
        "practice_cost_config",
        "skip_skill_benchmark_gate",
    )
    # Values a run writes into its own args as it starts, not launch flags. The rescore
    # evaluates with the run's saved value, so it scores the scene the run practised in.
    DERIVED: ClassVar[tuple[str, ...]] = ("kitchen_config_resolved",)
    REWARD: ClassVar[dict[str, float]] = {"sweep3": 3.0, "sweep5": 4.0}
    REWARDED_ENVIRONMENTS: ClassVar[tuple[str, ...]] = ("racktoserving3d",)

    @staticmethod
    def scored_index(*, cell: ParityCell, run: Path) -> int:
        rows = json.loads((run / "measurements.json").read_text())
        return max(
            int(m["index"])
            for m in rows
            if cell.score_at is None or m[cell.score_axis] <= cell.score_at
        )

    @staticmethod
    def check(*, saved: dict[str, str], parsed: dict[str, Any]) -> None:
        differing = sorted(
            key
            for key in saved.keys() | parsed.keys()
            if key not in ParityRescore.EXEMPT + ParityRescore.DERIVED
            and str(parsed.get(key)) != str(saved.get(key))
        )
        if differing:
            raise ValueError(f"the run was launched with other flags: {differing}")

    @staticmethod
    def carry_derived(*, saved: dict[str, str], parsed: dict[str, Any]) -> dict[str, Any]:
        return {
            **parsed,
            **{key: saved[key] for key in ParityRescore.DERIVED if key in saved},
        }

    @staticmethod
    def reward(*, tasks: list[dict[str, Any]], recordings: list[Path]) -> float:
        last: dict[int, str] = {}
        for recording in recordings:
            for line in recording.read_text().splitlines():
                row = json.loads(line)
                if row.get("kind") == "action" and row.get("skill") in ParityRescore.REWARD:
                    last[row["task_index"]] = row["skill"]
        solved = [task for task in tasks if task["solved"]]
        return sum(ParityRescore.REWARD.get(last.get(t["task"], ""), 0.0) for t in solved) / len(
            tasks
        )

    @staticmethod
    def configuration(*, cell: ParityCell, run: Path, seed: int) -> dict[str, Any]:
        from hitl_pmp.cli import Cli  # noqa: PLC0415 -- `plan` runs without the simulator

        argv = [
            "--env",
            cell.env,
            "--method",
            cell.method,
            "--seed",
            str(seed),
            "--output-dir",
            str(run),
            *cell.args,
            "--practice-cost-config",
            str(REPO / cell.cost),
        ]
        parsed = vars(Cli.parse_args(argv=argv)).copy()
        saved = json.loads((run / "config_snapshot.json").read_text())["args"]
        ParityRescore.check(saved=saved, parsed=parsed)
        if parsed.get("evaluation_task_rng") != "per-task":
            raise ValueError("a held-out re-score needs --evaluation-task-rng per-task")
        return ParityRescore.carry_derived(saved=saved, parsed=parsed)

    @staticmethod
    def part(job: tuple[str, dict[str, Any], str, list[int]]) -> None:  # noqa: PLR0917 -- Pool.map
        from hitl_pmp.cli import STEP_PROTOCOL_ENVIRONMENTS  # noqa: PLC0415
        from hitl_pmp.step_protocol import StepEvaluation  # noqa: PLC0415

        snapshot, configuration, output, indices = job
        StepEvaluation.run(
            snapshot=snapshot,
            configuration=configuration,
            output=output,
            environment=STEP_PROTOCOL_ENVIRONMENTS[configuration["env"]],
            checkpoint=None,
            label="rescore",
            task_indices=indices,
        )

    @staticmethod
    def run(*, cell: ParityCell, run: Path, seed: int, workers: int) -> Path:
        configuration = ParityRescore.configuration(cell=cell, run=run, seed=seed)
        tasks_total = cell.heldout_tasks
        configuration.update(num_test_tasks=tasks_total, evaluation_workers=1)
        index = ParityRescore.scored_index(cell=cell, run=run)
        snapshot = run / "snapshots" / f"{index:04d}.pickle"
        if not snapshot.exists():
            raise FileNotFoundError(snapshot)
        out = run / f"rescore-{tasks_total}" / f"{index:04d}"
        out.mkdir(parents=True, exist_ok=True)
        chunks = [list(range(tasks_total))[w::workers] for w in range(workers)]
        jobs = [
            (str(snapshot), configuration, str(out / f"part{w:02d}"), chunk)
            for w, chunk in enumerate(chunks)
            if chunk
        ]
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            pool.map(ParityRescore.part, jobs, chunksize=1)
        tasks: list[dict[str, Any]] = []
        for _, _, part, _ in jobs:
            tasks += json.loads((Path(part) / "results.json").read_text())["tasks"]
        tasks.sort(key=lambda task: task["task"])
        if [task["task"] for task in tasks] != list(range(tasks_total)):
            raise RuntimeError(f"{out}: the parts did not score every task once")
        result: dict[str, Any] = {
            "cell": cell.name,
            "seed": seed,
            "snapshot": index,
            "num_total": tasks_total,
            "num_solved": sum(bool(task["solved"]) for task in tasks),
            "tasks": tasks,
        }
        if cell.env in ParityRescore.REWARDED_ENVIRONMENTS:
            result["reward"] = ParityRescore.reward(
                tasks=tasks,
                recordings=[Path(part) / "recording.jsonl" for _, _, part, _ in jobs],
            )
        (out / "results.json").write_text(json.dumps(result, indent=1))
        return out / "results.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "sweep", "rescore"])
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--cell", action="append", default=[])
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cells = ParityCells.load(path=args.cells)
    chosen = [cells.cell(name=name) for name in args.cell] or cells.cells
    if args.command == "rescore":
        for cell in chosen:
            run = ParityPlan.run_dir(cell=cell, results_root=args.results_root, seed=args.seed)
            print(ParityRescore.run(cell=cell, run=run, seed=args.seed, workers=args.workers))
        return 0
    status = 0
    for cell in chosen:
        command = ParityPlan.sweep_command(
            cell=cell,
            results_root=args.results_root,
            num_seeds=args.num_seeds,
            max_workers=args.max_workers,
            repo=REPO,
        )
        print(shlex.join(command), flush=True)
        if args.command == "sweep":
            status |= subprocess.run(command, cwd=REPO, check=False).returncode
    return status


if __name__ == "__main__":
    raise SystemExit(main())
