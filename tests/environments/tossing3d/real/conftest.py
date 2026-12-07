import pytest

from hitl_pmp.environments.tossing3d.real.session_log import RealSessionLog


@pytest.fixture(autouse=True)
def _session_log_closed_after_each_test():
    """`RealSessionLog` is process-wide: a test that configures it (every real-domain
    CLI run does) would otherwise leave its file handler for the next test on the
    worker, which fails if that directory never existed
    (test_session_log_isolation.py)."""
    yield
    RealSessionLog.close()
