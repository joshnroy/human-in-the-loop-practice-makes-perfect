"""Types used by determinized belief-space search."""

import math
from typing import ClassVar, Generic, Literal

from pydantic import BaseModel, ConfigDict

from .protocol import ActionT, BeliefStateT, EnvironmentStateT
from .stop_action import StopAction
from .value_resolution import ValueResolution

# Which search nodes share one sampled outcome for an action: none ("node"), those
# whose atoms and read beliefs agree ("state"), or those whose read beliefs agree
# ("skill"). See DeterminizedAStarPlanner.draw_scope.
DrawScope = Literal["node", "state", "skill"]
# The search itself: ours ("algorithm3") or Curtis et al.'s PO_DAStar ("curtis"). See
# DeterminizedAStarPlanner.variant.
DeterminizedVariant = Literal["algorithm3", "curtis"]


class DeterminizedSearchBelief(
    BaseModel,
    Generic[EnvironmentStateT, BeliefStateT],
):
    """Our factored representation of Algorithm 3's belief ``b``."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    environment_state: EnvironmentStateT
    belief_state: BeliefStateT
    summed_cost: float


class DeterminizedNodeDiagnosticInfo(BaseModel):
    """Per-node information used only for diagnostics."""

    model_config = ConfigDict(frozen=True)

    depth: int


class DeterminizedNodeCacheInfo(BaseModel):
    """Bookkeeping used for Closed/Cost lookup and cached J(C, b)."""

    model_config = ConfigDict(frozen=True)

    key: object
    stop_value: float
    queue_sequence: int


class DeterminizedPathRecoveryInfo(BaseModel, Generic[ActionT]):
    """Minimal path data needed to return Algorithm 3's first action."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    first_action: ActionT | StopAction
    action_path: tuple[ActionT, ...] = ()
    observation_surprise: float = 0.0
    heuristic_cost: float = 0.0
    # Forecast control steps the path spends; only read under a step budget.
    steps: float = 0.0
    # Practice tries the path spends; only read under an episode budget.
    episodes: float = 0.0


class DeterminizedSearchQueueEntry(
    BaseModel,
    Generic[EnvironmentStateT, BeliefStateT, ActionT],
):
    """Recursive representation of Algorithm 3's ``(b, g)`` and bookkeeping."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    belief: DeterminizedSearchBelief[EnvironmentStateT, BeliefStateT]
    g: float
    # The open list's order when set: g plus an optimistic estimate of the gain still
    # reachable (`--pomdp-value-bound-heuristic`). g alone still selects the plan.
    priority: float | None = None
    diagnostic_info: DeterminizedNodeDiagnosticInfo
    cache_info: DeterminizedNodeCacheInfo
    path_recovery_info: DeterminizedPathRecoveryInfo[ActionT]
    # `--pomdp-deep-tie-tolerance`: priorities on a grid this coarse count as tied, and
    # the deeper node goes first among them. 0 keeps the order below. Set once per run.
    DEEP_TIE_TOLERANCE: ClassVar[float] = 0.0

    def __lt__(self, other: object, /) -> bool:  # noqa: PLR0917
        """Path cost on the shared grid, then insertion order: two paths of equal cost
        in exact arithmetic go to the first one found (ValueResolution)."""
        if not isinstance(other, DeterminizedSearchQueueEntry):
            return NotImplemented
        mine = self.g if self.priority is None else self.priority
        theirs = other.g if other.priority is None else other.priority
        tolerance = DeterminizedSearchQueueEntry.DEEP_TIE_TOLERANCE
        if tolerance > 0.0 and math.isfinite(mine) and math.isfinite(theirs):
            return (
                round(mine / tolerance),
                -self.diagnostic_info.depth,
                self.cache_info.queue_sequence,
            ) < (
                round(theirs / tolerance),
                -other.diagnostic_info.depth,
                other.cache_info.queue_sequence,
            )
        return (ValueResolution.rank(value=mine), self.cache_info.queue_sequence) < (
            ValueResolution.rank(value=theirs),
            other.cache_info.queue_sequence,
        )


class DeterminizedSearchNode(BaseModel, Generic[EnvironmentStateT, BeliefStateT]):
    """Generic node information passed to the search heuristic."""

    model_config = ConfigDict(frozen=True)

    environment_state: EnvironmentStateT
    belief_state: BeliefStateT
    summed_cost: float
    depth: int
    stop_value: float
    g: float


class DeterminizedSearchDiagnostics(BaseModel):
    """Record-keeping counters; none affect Algorithm 3's search decisions."""

    expanded_nodes: int = 0
    generated_successors: int = 0
    merged_nodes: int = 0
    action_transitions_evaluated: int = 0
    chance_outcomes_enumerated: int = 0
    max_frontier_size: int = 0
    max_depth_reached: int = 0
    action_horizon_terminal_nodes: int = 0
    step_budget_terminal_nodes: int = 0
    episode_budget_terminal_nodes: int = 0
    reused_outcome_draws: int = 0
    termination_reason: str = "frontier_exhausted"

    def observe_frontier(self, *, size: int) -> None:
        self.max_frontier_size = max(self.max_frontier_size, size)

    def observe_expansion(self, *, depth: int) -> None:
        self.expanded_nodes += 1
        self.max_depth_reached = max(self.max_depth_reached, depth)
