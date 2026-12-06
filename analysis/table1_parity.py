"""Compare each Table I cell's published end-of-practice score with its parity re-run
(scripts/table1_parity.py), paired by seed. Post-run only.

    python -m analysis.table1_parity --cells C --published P --results-root R --out O

P maps cell -> seed -> the published score Table I used for that seed: the held-out
success fraction (Tossing, Pouring) or mean route reward (Sweeping). The parity score is
the run's own held-out re-score of its final snapshot. Writes table1_parity.{md,json,png}
to O; never touches a published number.
"""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from analysis.kitchen_recycling3d_cost_sweep import PairedTests
from scripts.table1_parity import ParityCells, ParityPlan, ParityRescore

# Method colours, fixed project-wide (CLAUDE.md); always and never ask take the next two.
COLOURS = {"pomdp": "#4472C4", "ees": "#70AD47", "dp": "#ED7D31"}
OTHER = ("#5B9BD5", "#A5A5A5")


class ParityRow(BaseModel):
    cell: str
    env: str
    method: str
    metric: str
    seeds: list[int]
    published: list[float]
    parity: list[float]
    missing: str
    higher: str
    equal: str
    lower: str
    wilcoxon_p: float | None

    def mean(self, *, values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None


class ParityComparison:
    @staticmethod
    def parity_score(*, run: Path, rewarded: bool) -> float | None:
        results = sorted(run.glob("rescore-*/[0-9]*/results.json"))
        if not results:
            return None
        result = json.loads(results[-1].read_text())
        if rewarded:
            return float(result["reward"])
        return result["num_solved"] / result["num_total"]

    @staticmethod
    def rows(*, cells: Path, published: Path, root: Path) -> list[ParityRow]:
        scores = json.loads(published.read_text())
        rows = []
        for cell in ParityCells.load(path=cells).cells:
            rewarded = cell.env in ParityRescore.REWARDED_ENVIRONMENTS
            seeds, before, after = [], [], []
            for seed_text, value in sorted(
                scores.get(cell.name, {}).items(), key=lambda kv: int(kv[0])
            ):
                seed = int(seed_text)
                run = ParityPlan.run_dir(cell=cell, results_root=root, seed=seed)
                score = ParityComparison.parity_score(run=run, rewarded=rewarded)
                if score is None:
                    continue
                seeds.append(seed)
                before.append(float(value))
                after.append(score)
            n = len(seeds)
            total = len(scores.get(cell.name, {}))
            rows.append(
                ParityRow(
                    cell=cell.name,
                    env=cell.env,
                    method=cell.method,
                    metric="reward" if rewarded else "success",
                    seeds=seeds,
                    published=before,
                    parity=after,
                    missing=f"{total - n}/{total} published seeds not re-run yet",
                    higher=f"{sum(a > b for a, b in zip(after, before, strict=True))}/{n}",
                    equal=f"{sum(a == b for a, b in zip(after, before, strict=True))}/{n}",
                    lower=f"{sum(a < b for a, b in zip(after, before, strict=True))}/{n}",
                    wilcoxon_p=PairedTests.wilcoxon(first=after, second=before)["p"] if n else None,
                )
            )
        return rows

    @staticmethod
    def report(*, cells: Path, published: Path, root: Path, out: Path) -> None:
        rows = ParityComparison.rows(cells=cells, published=published, root=root)
        out.mkdir(parents=True, exist_ok=True)
        (out / "table1_parity.json").write_text(
            json.dumps({"rows": [row.model_dump() for row in rows]}, indent=1)
        )
        lines = [
            "| cell | metric | seeds paired | published mean | parity mean | parity higher "
            "| equal | lower | exact Wilcoxon p | not re-run |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            before, after = row.mean(values=row.published), row.mean(values=row.parity)
            lines.append(
                f"| {row.cell} | {row.metric} | {len(row.seeds)} | "
                f"{'' if before is None else f'{before:.3f}'} | "
                f"{'' if after is None else f'{after:.3f}'} | {row.higher} | {row.equal} | "
                f"{row.lower} | {'' if row.wilcoxon_p is None else f'{row.wilcoxon_p:.3g}'} | "
                f"{row.missing.split(' ', 1)[0]} |"
            )
        (out / "table1_parity.md").write_text("\n".join(lines) + "\n")
        ParityComparison.figure(rows=rows, path=out / "table1_parity.png")

    @staticmethod
    def figure(*, rows: list[ParityRow], path: Path) -> None:
        import matplotlib as mpl  # noqa: PLC0415 -- `rows` must run without matplotlib

        mpl.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        envs = sorted({row.env for row in rows})
        fig, axes = plt.subplots(1, len(envs), figsize=(5.5 * len(envs), 4.2), squeeze=False)
        others = iter(OTHER * len(rows))
        colour_of: dict[str, str] = {}
        for ax, env in zip(axes[0], envs, strict=True):
            mine = [row for row in rows if row.env == env]
            for x, row in enumerate(mine):
                key = row.cell.split("-")[1]
                colour = colour_of.setdefault(key, COLOURS.get(row.method, next(others)))
                for before, after in zip(row.published, row.parity, strict=True):
                    ax.plot([x - 0.15, x + 0.15], [before, after], color=colour, alpha=0.35, lw=0.8)
                ax.scatter(
                    [x - 0.15] * len(row.published), row.published, color=colour, marker="o", s=14
                )
                ax.scatter([x + 0.15] * len(row.parity), row.parity, color=colour, marker="^", s=14)
            ax.set_xticks(range(len(mine)), [row.cell for row in mine], rotation=30, ha="right")
            ax.set_ylabel(mine[0].metric if mine else "")
            ax.set_title(f"{env}: published (o) vs parity (^), per seed")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ParityComparison.report(
        cells=args.cells, published=args.published, root=args.results_root, out=args.out
    )


if __name__ == "__main__":
    main()
