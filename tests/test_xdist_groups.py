"""Every test module that shares an expensive fixture keeps it on one xdist worker.

CI runs `pytest -n auto --dist loadgroup`. Under xdist's default distribution a
module-scoped fixture is not shared: each worker that receives one of the module's tests
builds it again. For `test_sampler_draws.py` that measured as one ~70 s CLI run repeated
on three workers. `--dist loadgroup` sends a module's tests to a single worker only if the
module carries `pytest.mark.xdist_group`, so a module that adds such a fixture without the
mark silently pays the cost again on every worker it lands on.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).parent
SHARED_SCOPE = re.compile(r"""scope=["'](module|class|package)["']""")
CI_WORKFLOW = TESTS.parent / ".github" / "workflows" / "ci.yml"
# Four grouped tests and four ungrouped ones: ungrouped, xdist deals adjacent tests to
# alternate workers, so a group that is honoured in name only lands on both.
GROUPED_MODULE = """
import json, os
from pathlib import Path

import pytest

pytestmark = pytest.mark.xdist_group("one_build")

@pytest.mark.parametrize("case", range(4))
def test_grouped(case):
    worker = os.environ["PYTEST_XDIST_WORKER"]
    Path(f"grouped-{case}.json").write_text(json.dumps(worker))
"""
UNGROUPED_MODULE = """
import pytest

@pytest.mark.parametrize("case", range(4))
def test_ungrouped(case):
    pass
"""


def test_every_ci_pytest_starts_one_worker_per_physical_core() -> None:
    """`-n auto`, not `-n logical`: the two extra hyperthreads measured as no gain at all.

    `-n auto` counts *physical* cores whenever psutil is importable, and it is here, so on
    a 4-vCPU `ubuntu-latest` runner (2 physical cores) it starts 2 workers: `test /
    tossing3d`'s junit times summed to 87.5 min against a 44 min wall clock. `-n logical`
    started 4, and every test ran about twice as slow: 170.6 min of junit time, 46 min of
    wall clock, and one shelf-pick test went from 38 s to 872 s.
    """
    commands = [
        line for line in CI_WORKFLOW.read_text(encoding="utf-8").splitlines() if "pytest -q" in line
    ]
    assert commands, "no pytest steps found"
    assert all(" -n auto " in line for line in commands), commands


def test_every_module_with_a_shared_fixture_is_an_xdist_group() -> None:
    missing = [
        str(path.relative_to(TESTS))
        for path in sorted(TESTS.rglob("test_*.py"))
        if SHARED_SCOPE.search(text := path.read_text(encoding="utf-8"))
        and "pytest.mark.xdist_group(" not in text
    ]
    assert not missing, f"add `pytestmark = pytest.mark.xdist_group(...)` to: {missing}"


def test_an_xdist_group_runs_on_one_worker(*, tmp_path: Path) -> None:
    """`--dist loadgroup` must actually group, under whichever pytest is installed.

    pytest-xdist 3.8.0 groups by rewriting `item._nodeid` to `<nodeid>@<group>`. From
    pytest 9, `Item.nodeid` is derived from `_id` and never reads `_nodeid`, so the
    rewrite is a silent no-op: every test becomes its own scope, a group's tests spread
    over every worker, and each worker builds the group's module-scoped fixture again.
    The mark-presence check above passes either way, so this runs xdist for real.
    """
    (tmp_path / "test_grouped.py").write_text(GROUPED_MODULE, encoding="utf-8")
    (tmp_path / "test_ungrouped.py").write_text(UNGROUPED_MODULE, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2"]
        + ["--dist", "loadgroup", "test_grouped.py", "test_ungrouped.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    workers = {
        json.loads((tmp_path / f"grouped-{case}.json").read_text(encoding="utf-8"))
        for case in range(4)
    }
    assert len(workers) == 1, f"one xdist_group ran on {sorted(workers)}: loadgroup is a no-op"
