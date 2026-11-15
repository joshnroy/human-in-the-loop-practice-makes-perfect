"""`--pomdp-deep-tie-tolerance`: open-list priorities within the tolerance count as tied,
and the deeper node goes first; at 0 (the default) the order is unchanged."""

import pytest

from hitl_pmp.methods.belief_space.types.determinized import (
    DeterminizedNodeCacheInfo,
    DeterminizedNodeDiagnosticInfo,
    DeterminizedPathRecoveryInfo,
    DeterminizedSearchBelief,
    DeterminizedSearchQueueEntry,
)


def entry(*, priority: float, depth: int, seq: int) -> DeterminizedSearchQueueEntry:
    return DeterminizedSearchQueueEntry(
        belief=DeterminizedSearchBelief.model_construct(
            environment_state=None, belief_state=None, summed_cost=0.0
        ),
        g=priority,
        priority=priority,
        diagnostic_info=DeterminizedNodeDiagnosticInfo(depth=depth),
        cache_info=DeterminizedNodeCacheInfo(key=seq, stop_value=0.0, queue_sequence=seq),
        path_recovery_info=DeterminizedPathRecoveryInfo.model_construct(
            first_action=None, action_path=(), observation_surprise=0.0
        ),
    )


@pytest.fixture
def tolerance():
    yield
    DeterminizedSearchQueueEntry.DEEP_TIE_TOLERANCE = 0.0


def test_default_orders_by_priority_then_insertion(*, tolerance) -> None:
    shallow, deep = entry(priority=1.00, depth=1, seq=1), entry(priority=1.03, depth=9, seq=2)
    assert shallow < deep


def test_within_tolerance_the_deeper_node_goes_first(*, tolerance) -> None:
    DeterminizedSearchQueueEntry.DEEP_TIE_TOLERANCE = 0.1
    shallow, deep = entry(priority=1.00, depth=1, seq=1), entry(priority=1.03, depth=9, seq=2)
    assert deep < shallow
    clearly_better = entry(priority=0.5, depth=1, seq=3)
    assert clearly_better < deep
