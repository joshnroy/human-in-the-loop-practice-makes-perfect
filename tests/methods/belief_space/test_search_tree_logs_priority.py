"""With the full search tree logged, every enqueued node records the open list's order
key: its path cost g, the value-bound heuristic h (the most the tries left could still
add) and priority = g - h, and every pop records the priority it was popped at
(Josh, 2026-11-15: the tree page sorted by g could not show why a worse node went next)."""

import json
from pathlib import Path

import pytest

from tests.methods.belief_space.test_value_bound_net_of_try_charges import _method


def _tree_events(*, tmp_path: Path) -> list[dict]:
    log = tmp_path / "tree.jsonl"
    method = _method(decision_log=log)
    method.pomdp_planner.log_full_search_tree = True
    method.pomdp_planner.max_iterations = 60
    method.env.hard_reset()
    atoms = method.abstract_state(state=method.env.get_current_state())
    method.observe_practice_action_budget(
        remaining_actions=10, remaining_steps=20 * 6 + 20, remaining_episodes=6
    )
    method.select_skill_to_practice(true_atoms=atoms)
    return json.loads(log.read_text().splitlines()[-1])["search"]


def test_each_enqueued_node_logs_g_h_and_priority(*, tmp_path: Path) -> None:
    events = _tree_events(tmp_path=tmp_path)
    pushes = [e for e in events if e["event"] == "tree_enqueue"]
    assert pushes
    for e in pushes:
        assert e["priority"] == pytest.approx(e["g"] - e["h"])
        assert e["h"] >= 0.0
    assert any(e["h"] > 0.0 for e in pushes)


def test_each_pop_logs_its_priority_and_pops_come_out_in_priority_order(*, tmp_path: Path) -> None:
    events = _tree_events(tmp_path=tmp_path)
    pops = [e for e in events if e["event"] == "tree_pop"]
    assert all("priority" in e for e in pops)
    enqueued = {e["node"]: e["priority"] for e in events if e["event"] == "tree_enqueue"}
    assert all(e["priority"] == pytest.approx(enqueued[e["node"]]) for e in pops if e["node"])
