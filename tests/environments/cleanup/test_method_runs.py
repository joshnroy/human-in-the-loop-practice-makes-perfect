"""Each method practises Cleanup end to end and deploys the policy it valued."""

import importlib.util
import json
import pickle
from pathlib import Path

import pytest

from tests.environments.cleanup.run_fixtures import CleanupRun

pytestmark = pytest.mark.xdist_group("cleanup_method_runs")

PRIORS = tuple(
    token
    for name in (
        "Pick", "PlaceTop", "PlaceMiddle", "PlaceBottom",
        "CloseTop", "CloseMiddle", "CloseBottom", "OpenTop", "OpenMiddle", "OpenBottom",
    )
    for token in ("--skill-prior", f"{name}=0.5,2,0.03,0.03")
)  # fmt: skip
DP = (
    "--goal-pursuit-horizon", "0", "--dp-budget", "6", "--dp-solver", "gurobi",
    "--dp-budget-unit", "episodes", "--dp-allocation-schedule", "period",
    "--deploy-current-competence", "--evaluation-policy", "method", *PRIORS,
)  # fmt: skip
OURS = (
    "--pomdp-solver", "determinized_astar", "--pomdp-determinized-variant", "curtis",
    "--pomdp-observation-probability-weight", "0.01", "--pomdp-value-bound-heuristic",
    "--pomdp-plan-beyond-session", "--pomdp-max-search-iterations", "50",
    "--pomdp-learning-rate-process-noise-std", "0", "--stop-on-no-practice-action",
    "--deploy-current-competence", "--evaluation-policy", "method", *PRIORS,
)  # fmt: skip


def policy_kinds(*, output: Path) -> list[str]:
    evaluations = json.loads((output / "step_evaluations.json").read_text())
    assert all(e["complete"] for e in evaluations)
    return [e["deployment_policy"]["kind"] for e in evaluations]


def test_ees_practises_cleanup_to_the_budget(*, tmp_path: Path) -> None:
    output = CleanupRun.run(
        directory=tmp_path, method="ees", budget=20, extra=("--evaluation-policy", "method")
    )
    assert json.loads((output / "status.json").read_text())["practice_steps"] == 20
    assert policy_kinds(output=output) == ["shared_ees", "shared_ees"]


@pytest.mark.skipif(
    importlib.util.find_spec("gurobipy") is None, reason="DP over ten skills needs Gurobi"
)
def test_dp_plans_for_the_drawer_rewards_and_deploys_its_mdp(*, tmp_path: Path) -> None:
    output = CleanupRun.run(directory=tmp_path, method="dp", budget=20, extra=DP)
    assert policy_kinds(output=output) == ["dp_mdp", "dp_mdp"]
    actions = CleanupRun.evaluation_actions(output=output, index=0)
    assert {a["task"] for a in actions} == set(range(8))


def test_ours_practises_cleanup_and_deploys_the_same_mdp_policy(*, tmp_path: Path) -> None:
    output = CleanupRun.run(directory=tmp_path, method="pomdp", budget=12, extra=OURS)
    assert policy_kinds(output=output) == ["dp_mdp", "dp_mdp"]


def test_cmaes_is_the_learner_a_run_snapshots_when_asked_for(*, tmp_path: Path) -> None:
    output = CleanupRun.run(
        directory=tmp_path,
        method="ees",
        budget=20,
        extra=("--evaluation-policy", "method", "--skill-learner", "cmaes"),
    )
    snapshot = max(p for p in (output / "snapshots").rglob("*") if p.is_file())
    payload = pickle.loads(snapshot.read_bytes())
    assert payload["configuration"]["skill_learner"] == "cmaes"
    assert {type(s).__name__ for s in payload["samplers"].values()} == {"CmaesSkillSampler"}
