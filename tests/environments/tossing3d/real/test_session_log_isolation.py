"""The real domain's session log does not outlive the test that configured it.

`RealSessionLog` is process-wide state. A CLI test that builds the real problem with
`--output-dir unused` attaches a file handler for `unused/robot_session.log` and never
closes it; the handler opens lazily, so the next test in that process to log a line
fails on the missing directory. Which test that is depends on how xdist deals the
suite, so the pair below is run in one process, in that order.
"""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
REAL = "tests/environments/tossing3d/real"
LEAVES_UNUSED = (
    f"{REAL}/test_cli.py::"
    "test_the_real_problems_carry_the_real_toss_set_and_evaluation_skips_hard_reset"
)
LOGS_A_LINE = f"{REAL}/test_pour.py::test_the_real_env_offers_the_pour_where_the_sim_does"


def test_a_test_that_logs_passes_after_one_that_left_the_log_on_a_missing_dir() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist"]
        + [LEAVES_UNUSED, LOGS_A_LINE],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
