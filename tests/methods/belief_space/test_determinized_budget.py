"""Opt-in ways of spending the determinized planner's pop budget.

Every model here is deterministic (each action has one outcome of probability 1) and the
root's stop value is 0, so a node's g is minus its stop value and best-first pops the
highest-valued node first.
"""

import numpy as np
import pytest
from pydantic import BaseModel, Field

from hitl_pmp.methods.belief_space.determinized import DeterminizedAStarPlanner
from hitl_pmp.methods.belief_space.types.search_trace import SearchTrace


class Place(BaseModel):
    model_config = {"frozen": True}
    name: str


class Worth(BaseModel):
    model_config = {"frozen": True}
    value: float


class Move(BaseModel):
    model_config = {"frozen": True}
    name: str


class TreeModel(BaseModel):
    """`edges[parent][action] = child`; `worth[place]` is the stop value there."""

    edges: dict[str, dict[str, str]] = Field(default_factory=dict)
    worth: dict[str, float] = Field(default_factory=dict)

    def J(self, *, belief_state: Worth, summed_cost: float, num_samples: int) -> float:
        del summed_cost, num_samples
        return belief_state.value

    def sample_policy_values_from_belief(
        self, *, belief_state: Worth, num_samples: int
    ) -> np.ndarray:
        return np.full(num_samples, belief_state.value)

    def get_valid_actions(self, *, environment_state: Place) -> list[Move]:
        return [Move(name=name) for name in self.edges.get(environment_state.name, {})]

    def transition_outcomes(
        self, *, environment_state: Place, practice_action: Move, belief_state: Worth
    ) -> list[tuple[Place, float, float]]:
        del belief_state
        return [(Place(name=self.edges[environment_state.name][practice_action.name]), 0.0, 1.0)]

    def compute_next_belief_state(
        self,
        *,
        belief_state: Worth,
        environment_state: Place,
        potential_next_environment_state: Place,
        practice_action: Move,
    ) -> Worth:
        del belief_state, environment_state, practice_action
        return Worth(value=self.worth[potential_next_environment_state.name])

    def search_cache_key(
        self, *, environment_state: Place, summed_cost: float, belief_state: Worth, horizon: int
    ) -> object:
        del summed_cost, belief_state
        return environment_state, horizon


class Search:
    @staticmethod
    def run(
        *, model: TreeModel, remaining_actions: int | None = None, **planner: object
    ) -> tuple[float, str, dict]:
        trace = SearchTrace()
        value, action = DeterminizedAStarPlanner(seed=0, **planner).solve(
            environment_state=Place(name="root"),
            summed_cost=0.0,
            belief_state=Worth(value=0.0),
            model=model,
            num_samples=1,
            trace=trace,
            remaining_actions=remaining_actions,
        )
        summary = next(event for event in trace.events if event["event"] == "search_summary")
        return value, getattr(action, "name", "STOP"), summary

    @staticmethod
    def greedy_chain_hides_the_better_root_action() -> TreeModel:
        """`a` improves a little at every step, so best-first never leaves it; `b` looks
        bad for one step and is then far better."""
        return TreeModel(
            edges={
                "root": {"a": "a1", "b": "b1"},
                "a1": {"go": "a2"},
                "a2": {"go": "a3"},
                "a3": {"go": "a4"},
                "a4": {"go": "a5"},
                "b1": {"go": "b2"},
            },
            worth={
                "a1": 0.30,
                "a2": 0.31,
                "a3": 0.32,
                "a4": 0.33,
                "a5": 0.34,
                "b1": -0.1,
                "b2": 0.9,
            },
        )

    @staticmethod
    def terminal_leaves_eat_the_budget() -> TreeModel:
        """With two action slots, `a1`'s three children are action-horizon leaves that
        pop before `b1` -- which is the only node whose expansion finds anything."""
        return TreeModel(
            edges={
                "root": {"a": "a1", "b": "b1"},
                "a1": {"x": "t1", "y": "t2", "z": "t3"},
                "b1": {"go": "b2"},
            },
            worth={"a1": 0.30, "t1": 0.31, "t2": 0.32, "t3": 0.33, "b1": -0.1, "b2": 0.9},
        )

    @staticmethod
    def a_share_spent_on_terminal_leaves() -> TreeModel:
        """Three action slots. Inside `b`'s subtree, `b2a`'s three leaves pop before
        `b2b`, whose one child is the best node anywhere; `a` is a dead end worth 0.6."""
        return TreeModel(
            edges={
                "root": {"a": "a1", "b": "b1"},
                "b1": {"p": "b2a", "q": "b2b"},
                "b2a": {"x": "t1", "y": "t2", "z": "t3"},
                "b2b": {"go": "b3"},
            },
            worth={
                "a1": 0.6,
                "b1": 0.4,
                "b2a": 0.5,
                "b2b": 0.05,
                "t1": 0.51,
                "t2": 0.52,
                "t3": 0.53,
                "b3": 0.95,
            },
        )


def test_the_defaults_are_the_shared_budget_that_counts_every_pop() -> None:
    planner = DeterminizedAStarPlanner(max_iterations=4, seed=0)
    assert planner.root_budget == "shared"
    assert planner.count_horizon_terminal_pops is True
    assert planner.log_root_action_pops is False
    value, action, summary = Search.run(
        model=Search.greedy_chain_hides_the_better_root_action(), max_iterations=4
    )
    assert (value, action) == (pytest.approx(0.33), "a")
    assert summary["iterations"] == 4
    assert not {"root_budget", "budgeted_iterations", "root_action_pops"} & set(summary)


@pytest.mark.parametrize(("root_budget", "pops"), [("split", [2, 2]), ("each", [4, 3])])
def test_a_budget_per_root_action_searches_the_one_a_shared_budget_starves(
    *, root_budget: str, pops: list[int]
) -> None:
    value, action, summary = Search.run(
        model=Search.greedy_chain_hides_the_better_root_action(),
        max_iterations=4,
        root_budget=root_budget,
    )
    assert (value, action) == (pytest.approx(0.9), "b")
    assert summary["root_budget"] == root_budget
    # `b`'s subtree is exhausted after root, b1, b2 -- or cut at its share of two.
    assert [entry["iterations"] for entry in summary["per_root_action"]] == pops
    assert summary["iterations"] == sum(pops)


def test_a_split_budget_never_spends_more_than_the_cap_in_total() -> None:
    _, _, summary = Search.run(
        model=Search.greedy_chain_hides_the_better_root_action(),
        max_iterations=5,
        root_budget="split",
    )
    assert [entry["max_iterations"] for entry in summary["per_root_action"]] == [2, 2]
    assert summary["iterations"] <= 5


def test_a_per_root_search_reports_every_root_action_and_lets_stop_win_ties() -> None:
    model = TreeModel(edges={"root": {"a": "a1", "b": "b1"}}, worth={"a1": 0.0, "b1": -0.2})
    trace = SearchTrace()
    value, action = DeterminizedAStarPlanner(max_iterations=10, seed=0, root_budget="each").solve(
        environment_state=Place(name="root"),
        summed_cost=0.0,
        belief_state=Worth(value=0.0),
        model=model,
        num_samples=1,
        trace=trace,
    )
    assert (value, getattr(action, "name", "STOP")) == (0.0, "STOP")
    kinds = [event["event"] for event in trace.events]
    assert kinds == ["stop_value", "action_value", "action_value", "choice", "search_summary"]
    assert [e["action"]["name"] for e in trace.events if e["event"] == "action_value"] == ["a", "b"]


def test_action_horizon_leaves_can_be_left_out_of_the_budget() -> None:
    model = Search.terminal_leaves_eat_the_budget()
    value, action, summary = Search.run(model=model, max_iterations=5, remaining_actions=2)
    assert (value, action) == (pytest.approx(0.33), "a")
    assert summary["termination_reason"] == "iteration_budget"

    value, action, summary = Search.run(
        model=model, max_iterations=5, remaining_actions=2, count_horizon_terminal_pops=False
    )
    assert (value, action) == (pytest.approx(0.9), "b")
    # root, a1, b1 are charged; t1, t2, t3 and b2 are popped free.
    assert summary["budgeted_iterations"] == 3
    assert summary["iterations"] == 7
    assert summary["action_horizon_terminal_nodes"] == 4
    assert summary["termination_reason"] == "action_horizon_exhausted"


def test_uncounted_leaves_do_not_lift_the_cap_on_expansions() -> None:
    _, action, summary = Search.run(
        model=Search.terminal_leaves_eat_the_budget(),
        max_iterations=2,
        remaining_actions=2,
        count_horizon_terminal_pops=False,
    )
    assert action == "a"
    assert summary["budgeted_iterations"] == 2
    assert summary["termination_reason"] == "iteration_budget"


def test_pops_are_attributed_to_the_root_action_whose_subtree_they_fall_in() -> None:
    _, _, summary = Search.run(
        model=Search.terminal_leaves_eat_the_budget(),
        max_iterations=5,
        remaining_actions=2,
        log_root_action_pops=True,
    )
    assert summary["root_action_pops"] == [
        {"action": "ROOT", "pops": 1, "expansions": 1, "horizon_terminal": 0},
        {"action": {"name": "a"}, "pops": 4, "expansions": 1, "horizon_terminal": 3},
        {"action": {"name": "b"}, "pops": 0, "expansions": 0, "horizon_terminal": 0},
    ]


def test_both_options_compose() -> None:
    model = Search.a_share_spent_on_terminal_leaves()
    split = Search.run(model=model, max_iterations=8, remaining_actions=3, root_budget="split")
    assert (split[0], split[1]) == (pytest.approx(0.6), "a")
    both = Search.run(
        model=model,
        max_iterations=8,
        remaining_actions=3,
        root_budget="split",
        count_horizon_terminal_pops=False,
        log_root_action_pops=True,
    )
    assert (both[0], both[1]) == (pytest.approx(0.95), "b")
    assert [entry["budgeted_iterations"] for entry in both[2]["per_root_action"]] == [2, 4]
    assert both[2]["root_action_pops"] == [
        {"action": "ROOT", "pops": 2, "expansions": 2, "horizon_terminal": 0},
        {"action": {"name": "a"}, "pops": 1, "expansions": 1, "horizon_terminal": 0},
        {"action": {"name": "b"}, "pops": 6, "expansions": 3, "horizon_terminal": 3},
    ]


def test_an_unknown_root_budget_is_rejected() -> None:
    with pytest.raises(AssertionError, match="root budget"):
        DeterminizedAStarPlanner(max_iterations=4, seed=0, root_budget="fair")
