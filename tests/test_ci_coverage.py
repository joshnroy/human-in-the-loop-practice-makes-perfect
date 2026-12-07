"""Every test file is collected by some CI job.

CI's jobs list their test paths explicitly (`.github/workflows/ci.yml`), so a new test
folder runs nowhere until someone adds it. `tests/environments/sweepoffshelf3d` was
missing from every job, so none of the shelf's simulator tests ran in CI.
"""

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"


class CiPaths:
    @staticmethod
    def collected() -> set[str]:
        """Every path argument of every pytest step, across all jobs."""
        text = CI_WORKFLOW.read_text().replace("\\\n", " ")
        paths: set[str] = set()
        for line in text.splitlines():
            if "pytest" not in line:
                continue
            paths |= set(re.findall(r"(tests/[\w./*-]+)", line))
        return paths

    @staticmethod
    def covers(*, test_file: Path, paths: set[str]) -> bool:
        relative = test_file.relative_to(REPO).as_posix()
        for path in paths:
            if "*" in path and Path(relative).match(path):
                return True
            if relative == path or relative.startswith(path.rstrip("/") + "/"):
                return True
        return False


def test_every_test_file_runs_in_some_ci_job() -> None:
    paths = CiPaths.collected()
    missing = sorted(
        test_file.relative_to(REPO).as_posix()
        for test_file in (REPO / "tests").rglob("test_*.py")
        if not CiPaths.covers(test_file=test_file, paths=paths)
    )
    assert not missing, f"no CI job collects: {missing}"


class CiJobs:
    @staticmethod
    def pytest_command(*, job: str) -> str:
        """The `run:` text of the one pytest step of `job`, continuation lines joined."""
        steps = yaml.safe_load(CI_WORKFLOW.read_text())["jobs"][job]["steps"]
        runs = [step["run"] for step in steps if "pytest" in step.get("run", "")]
        assert len(runs) == 1, f"{job} has {len(runs)} pytest steps"
        return runs[0].replace("\\\n", " ")


def test_the_real_robot_tests_run_outside_the_osmesa_job() -> None:
    """A real-robot run trains torch samplers in-process, and torch's first optimizer
    imports triton, whose bundled LLVM segfaults against the LLVM that MuJoCo's OSMesa
    loaded earlier in the same worker. The real domain never imports MuJoCo, so its tests
    belong in a job that does not load it."""
    tossing3d = CiJobs.pytest_command(job="test-tossing3d")
    unit = CiJobs.pytest_command(job="test-unit")
    assert "--ignore=tests/environments/tossing3d/real" in tossing3d
    assert "tests/environments/tossing3d/real" in unit.split()


def test_the_osmesa_job_removes_triton_before_its_tests() -> None:
    """Simulator tests that also train a torch sampler (a Serving or SweepOffShelf3D reset
    before a practice update) run in the OSMesa job, so triton must be gone there: its
    LLVM and OSMesa's abort a worker that loads both, and the shard then hangs."""
    steps = yaml.safe_load(CI_WORKFLOW.read_text())["jobs"]["test-tossing3d"]["steps"]
    runs = [step.get("run", "") for step in steps]
    removal = next(i for i, run in enumerate(runs) if "pip uninstall -y triton" in run)
    install = next(i for i, run in enumerate(runs) if run.startswith("pip install -e"))
    first_pytest = next(i for i, run in enumerate(runs) if "pytest" in run)
    assert install < removal < first_pytest
