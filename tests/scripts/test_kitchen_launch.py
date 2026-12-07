import json
from pathlib import Path

import pytest

from hitl_pmp.cli import Cli
from hitl_pmp.core.practice_costs import PracticeAccounting, PracticeCosts
from hitl_pmp.methods.belief_space.skill_plans_domain import POURING_KITCHEN_SKILL_STEPS
from hitl_pmp.methods.belief_space.types.practice_example_source import PracticeExampleSource
from scripts.kitchen_launch import STAGES, KitchenLaunch


@pytest.mark.parametrize("stage,budget", [("pilot", 6400), ("overnight", 25600)])
def test_paired_matrix_and_evaluation_contract(*, stage, budget):
    runs = KitchenLaunch.runs(stage=stage, results_root=Path("/unused"))
    assert len(runs) == 6
    assert len({r.output_dir for r in runs}) == 6
    assert [(r.output_dir.parts[-3], r.seed) for r in runs] == [
        (arm, seed) for arm in ("ees", "curtis", "expectimax") for seed in (0, 2)
    ]
    for run in runs:
        args = Cli.parse_args(argv=run.command[3:])
        assert args.env == "pouring3d_kitchen"
        assert args.practice_step_budget == budget
        assert args.measurement_interval_steps == 6400
        assert args.initial_measurement
        assert args.num_test_tasks == (3 if stage == "pilot" else 9)
        assert args.evaluation_control_steps == 7500
        assert args.requested_counts == [1, 2, 3]
        assert args.payload_count == 3
        assert args.practice_reset_policy == "never"
        assert not args.always_ask_reset
        assert args.stop_after_perfect_evaluations == 0
        assert args.record_motion == "all"
        assert args.scene_bg
        assert args.exploration_epsilon == 0.5
        assert args.sampler_max_train_iters == 10000
        assert args.reproduce_predicators_explore_target_only
        assert not args.reproduce_predicators_double_observe
        assert args.surface_mu == 0.1
        assert args.pour_ramp_rate_bounds == [0.25, 5.0]
        assert args.pour_tilt_bounds is None
        assert args.pour_amplitude_bounds is None
        assert args.pour_duration_bounds is None
        costs = PracticeCosts.load(path=args.practice_cost_config)
        assert costs.robot_step.value == 0.01
        assert costs.objective_lambda == 0.0003
        assert set(costs.human_skills) == {"human_bulk_pour_back"}
        assert costs.human_skills["human_bulk_pour_back"].cost.value == 5
        assert costs.human_skills["human_bulk_pour_back"].duration.value == 1
        if args.method == "ees":
            assert args.ees_score_human_skills
            assert args.practice_groundings == "observed"
            assert args.ees_preview_test_goals
            assert args.record_ees_decisions
            assert not args.reproduce_predicators_skip_perfect
            assert args.reproduce_predicators_random_when_stranded
        else:
            # Curtis is bounded by its iteration budget, never a search depth.
            assert args.pomdp_search_depth == (
                None if args.pomdp_solver == "determinized_astar" else 6
            )
            assert args.pomdp_num_particles == 1024
            assert args.pomdp_competence_model == "local_trend"
            if run.output_dir.parts[-3] == "curtis":
                assert args.pomdp_solver == "determinized_astar"
                assert args.pomdp_determinized_variant == "curtis"
                assert args.pomdp_max_search_iterations == 100
                assert args.pomdp_draw_scope == "node"
                assert args.pomdp_num_rollouts is None
                assert args.pomdp_observation_probability_weight == 0.01
            else:
                assert args.pomdp_solver == "expectimax"
                assert args.pomdp_observation_probability_weight == 0


def test_manifest_is_exclusive_and_contains_resolved_commands(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    path = tmp_path / "manifest.json"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=tmp_path / "results")
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "planned"
    assert len(manifest["runs"]) == 6
    assert all(row["resolved_args"]["initial_measurement"] for row in manifest["runs"])
    assert len(manifest["cost_sha256"]) == 64
    with pytest.raises(FileExistsError):
        KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=tmp_path / "results")


def test_run_refuses_changed_code_before_spawning(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    path = tmp_path / "manifest.json"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=tmp_path / "results")
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "b" * 40})
    with pytest.raises(RuntimeError, match="identity"):
        KitchenLaunch.run(manifest=path, max_workers=1)


def test_run_refuses_modified_manifest_commands(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    path = tmp_path / "manifest.json"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=tmp_path / "results")
    data = json.loads(path.read_text())
    data["runs"][0]["argv"].append("--always-ask-reset")
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="commands"):
        KitchenLaunch.run(manifest=path, max_workers=1)


def test_run_refuses_existing_results(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    path = tmp_path / "manifest.json"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=tmp_path / "results")
    runs = KitchenLaunch.runs(stage="pilot", results_root=tmp_path / "results")
    runs[-1].output_dir.mkdir(parents=True)
    (runs[-1].output_dir / "stats.json").write_text("{}")
    with pytest.raises(FileExistsError):
        KitchenLaunch.run(manifest=path, max_workers=1)


def test_array_worker_only_executes_its_row(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    monkeypatch.setattr(KitchenLaunch, "native_check", lambda: {"ready": True})
    path = tmp_path / "manifest.json"
    root = tmp_path / "results"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=root)
    runs = KitchenLaunch.runs(stage="pilot", results_root=root)
    # A completed sibling task must not block this array worker.
    runs[0].output_dir.mkdir(parents=True)
    observed = []

    def execute(**kwargs):
        observed.extend(kwargs["runs"])
        return []

    monkeypatch.setattr("scripts.kitchen_launch.SweepRunner.execute", execute)
    assert KitchenLaunch.run(manifest=path, max_workers=1, task=3) == 0
    assert observed == [runs[2]]
    receipt = json.loads((runs[2].output_dir / "launch.json").read_text())
    assert receipt["run"]["arm"] == "curtis"
    assert receipt["run"]["seed"] == 0
    assert not runs[3].output_dir.exists()


@pytest.mark.parametrize("task", [0, 7])
def test_array_index_is_checked(*, task, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    path = tmp_path / "manifest.json"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=tmp_path / "results")
    with pytest.raises(ValueError, match="Task index"):
        KitchenLaunch.run(manifest=path, max_workers=1, task=task)


def test_latest_method_factories_accept_every_pouring_arm(*, tmp_path, monkeypatch):
    from hitl_pmp.cli import METHODS
    from hitl_pmp.environments.pouring3d.kitchen.cli import KitchenCli

    built = []

    def capture(*, args, method_factory, **kwargs):
        problem = KitchenCli.build_problem(args=args)
        method = method_factory(KitchenCli.context(args=args, problem=problem))
        built.append(method)
        assert method.goal_pursuit_horizon == 0
        assert method.reproduce_predicators_explore_target_only
        assert method.practice_groundings == "observed"
        assert {skill.name for skill in method.skills() if skill.name.startswith("Pour")} == {
            "Pour1",
            "Pour2",
            "Pour3",
        }
        if args.method == "ees":
            assert (method.prior_alpha, method.prior_beta) == pytest.approx((4.0, 1.0))
            assert method.ees_decision_log == args.output_dir / "ees_decisions.jsonl"
            assert list(method.preview_test_goals) == [
                (("HandEmpty", ("robot",)), ("PitcherHome", ("pitcher",)), (f"Split{n}", ()))
                for n in (1, 2, 3)
            ]
        else:
            assert method.pomdp_solver == args.pomdp_solver
            assert method.pomdp_search_depth == (
                None if args.pomdp_solver == "determinized_astar" else 6
            )
            # Every skill, robot and human, starts at mean 0.8 worth five attempts,
            # and an untried skill is priced at 500 ticks until its first run.
            assert (
                method.pomdp_domain.initial_competence_alpha,
                method.pomdp_domain.initial_competence_beta,
            ) == pytest.approx((4.0, 1.0))
            assert method.skill_cost_prior_steps == 500
            assert method.pomdp_domain.sampler_skills == {"Pour1", "Pour2", "Pour3"}
            assert method.pomdp_domain.human_skill_names == {"human_bulk_pour_back"}
            # The human's attempts condition its competence; they never train it.
            assert (
                dict(method.pomdp_domain.belief_sources)["human_bulk_pour_back"]
                == PracticeExampleSource.NO_TRAINING
            )
            assert "PickShrimpFromSurface" in dict(method.pomdp_domain.belief_sources)
            # Prices evaluation cost once accounting sets lambda and the step price.
            assert method.pomdp_domain.skill_steps == POURING_KITCHEN_SKILL_STEPS
            # Which dumpling a pour releases is not modelled, so such outcomes merge.
            assert method.pomdp_domain.merge_interchangeable_outcomes is True
            assert method._pomdp_model.merge_interchangeable_outcomes is True
            assert method._pomdp_model.valued_domain().deployment_cost_lambda == 0.0
            costs = PracticeCosts.load(path=args.practice_cost_config)
            method.configure_practice_accounting(accounting=PracticeAccounting(costs=costs))
            valued = method._pomdp_model.valued_domain()
            assert (valued.deployment_cost_lambda, valued.robot_step_price) == (3e-4, 0.01)
            assert method.ees_decision_log is None
            assert method.preview_test_goals == ()

    monkeypatch.setattr(KitchenCli, "run_method", staticmethod(capture))
    for run in KitchenLaunch.runs(stage="pilot", results_root=tmp_path):
        args = Cli.parse_args(argv=run.command[3:])
        METHODS[args.method].run(args=args, env_cli=KitchenCli)
    assert len(built) == 6


def test_the_kitchens_outcome_merge_is_switched_off_by_its_flag(*, tmp_path, monkeypatch):
    # Table I's Pouring never-ask and always-ask trees predate the merge (bc508225e).
    from hitl_pmp.cli import METHODS
    from hitl_pmp.environments.pouring3d.kitchen.cli import KitchenCli

    built = []

    def capture(*, args, method_factory, **kwargs):
        problem = KitchenCli.build_problem(args=args)
        built.append(method_factory(KitchenCli.context(args=args, problem=problem)))

    monkeypatch.setattr(KitchenCli, "run_method", staticmethod(capture))
    run = next(
        r
        for r in KitchenLaunch.runs(stage="pilot", results_root=tmp_path)
        if Cli.parse_args(argv=r.command[3:]).method == "pomdp"
    )
    args = Cli.parse_args(argv=[*run.command[3:], "--no-pomdp-merge-interchangeable-outcomes"])
    METHODS[args.method].run(args=args, env_cli=KitchenCli)
    (method,) = built
    assert method.pomdp_domain.merge_interchangeable_outcomes is False
    assert method._pomdp_model.merge_interchangeable_outcomes is False


DELLA_SHA = "a" * 40


def _della(*, tmp_path, monkeypatch, **kwargs):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": DELLA_SHA})
    out = tmp_path / "della"
    KitchenLaunch.della(out=out, tag="kp-test", **kwargs)
    return json.loads((out / "manifest.json").read_text()), (out / "array.sbatch").read_text()


def test_della_manifest_is_frozen_for_the_della_checkout(*, tmp_path, monkeypatch):
    from scripts.kitchen_launch import DELLA

    manifest, _ = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="overnight", seeds=(0, 1, 2)
    )
    code = f"{DELLA}/code/{DELLA_SHA}"
    assert manifest["working_directory"] == code
    assert manifest["results_root"] == f"{DELLA}/results/kp-test"
    assert manifest["seeds"] == [0, 1, 2]
    assert manifest["identity"] == {"commit": DELLA_SHA}
    assert [(row["arm"], row["seed"]) for row in manifest["runs"]] == [
        (arm, seed) for arm in ("ees", "curtis", "expectimax") for seed in (0, 1, 2)
    ]
    for row in manifest["runs"]:
        method = "ees" if row["arm"] == "ees" else "pomdp"
        assert row["output_dir"] == f"{DELLA}/results/kp-test/{row['arm']}/{method}/{row['seed']}"
        cost = row["argv"][row["argv"].index("--practice-cost-config") + 1]
        assert cost == f"{code}/configs/kitchen_pilot_costs.json"
        assert row["resolved_args"]["practice_step_budget"] == 25600


def test_della_rows_carry_no_path_from_the_submitting_checkout(*, tmp_path, monkeypatch):
    """`run` recomputes the rows inside the Della checkout and demands equality."""
    from scripts.kitchen_launch import REPO

    manifest, _ = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="overnight", seeds=(0, 1, 2)
    )
    assert str(REPO) not in json.dumps(manifest["runs"])


def test_della_sbatch_runs_one_manifest_row_per_array_task(*, tmp_path, monkeypatch):
    from scripts.kitchen_launch import DELLA

    _, script = _della(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stage="overnight",
        seeds=(0, 1, 2),
        time="96:00:00",
        mem="12G",
    )
    code = f"{DELLA}/code/{DELLA_SHA}"
    assert "#SBATCH --partition=cpu" in script
    assert "#SBATCH --array=1-9" in script
    assert "#SBATCH --time=96:00:00" in script
    assert "#SBATCH --mem=12G" in script
    assert "#SBATCH --job-name=kp-test" in script
    assert f"cd {code}" in script
    assert f"export HITL_PMP_CONDA_ENV={DELLA}/envs/hitl-pmp" in script
    assert f"export FD_EXEC_PATH={DELLA}/downward" in script
    assert "export DISABLE_AUTO_DYNAMIC3D_SCENES_DOWNLOAD=1" in script
    assert 'export LD_PRELOAD="$HITL_PMP_CONDA_ENV/lib/libstdc++.so.6"' in script
    assert 'export XDG_RUNTIME_DIR="$HITL_PMP_TMPDIR/xdg"' in script
    assert "OPENBLAS_NUM_THREADS=1" in script
    assert (
        script
        .replace(" \\\n  ", " ")
        .rstrip()
        .endswith(
            f"{code}/scripts/with_env.sh python -m scripts.kitchen_launch run "
            '--manifest "$1" --task "$SLURM_ARRAY_TASK_ID" --go'
        )
    )


def test_della_sbatch_pins_the_genoa_nodes_right_after_the_partition(*, tmp_path, monkeypatch):
    _, script = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="overnight", seeds=(0, 1, 2)
    )
    lines = script.splitlines()
    partition = lines.index("#SBATCH --partition=cpu")
    assert lines[partition + 1] == "#SBATCH --constraint=genoa"
    assert script.count("--constraint") == 1


@pytest.mark.parametrize(("constraint", "line"), [("cascade", "#SBATCH --constraint=cascade")])
def test_della_sbatch_takes_another_constraint(*, tmp_path, monkeypatch, constraint, line):
    _, script = _della(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stage="overnight",
        seeds=(0,),
        constraint=constraint,
    )
    assert line in script.splitlines()
    assert script.count("--constraint") == 1


def test_della_sbatch_can_drop_the_constraint(*, tmp_path, monkeypatch):
    _, script = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="overnight", seeds=(0,), constraint=""
    )
    assert "--constraint" not in script


def test_the_della_cli_passes_the_constraint_through(*, tmp_path, monkeypatch):
    import sys

    seen = {}

    def della(**kwargs):
        seen.update(kwargs)
        return tmp_path / "array.sbatch"

    monkeypatch.setattr(KitchenLaunch, "della", della)
    argv = ["kitchen_launch", "della", "--out", str(tmp_path), "--tag", "t"]
    monkeypatch.setattr(sys, "argv", argv)
    assert KitchenLaunch.main() == 0
    assert seen["constraint"] == "genoa"
    monkeypatch.setattr(sys, "argv", [*argv, "--constraint", ""])
    assert KitchenLaunch.main() == 0
    assert seen["constraint"] == ""


def test_della_refuses_a_tag_that_is_not_a_plain_name(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": DELLA_SHA})
    with pytest.raises(ValueError, match="tag"):
        KitchenLaunch.della(out=tmp_path, tag="../x", stage="overnight", seeds=(0,))


def test_dry_stage_keeps_the_protocol_but_shrinks_practice():
    for run in KitchenLaunch.runs(stage="dry", results_root=Path("/unused"), seeds=(0,)):
        args = Cli.parse_args(argv=run.command[3:])
        assert args.practice_step_budget == 1600
        assert args.measurement_interval_steps == 1600
        assert args.num_test_tasks == 3
        assert args.initial_measurement
        assert args.evaluation_control_steps == 7500


def test_a_started_sibling_task_does_not_block_a_later_array_task(*, tmp_path, monkeypatch):
    """Della starts array tasks at different times; a sibling's live run is not ours."""
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    monkeypatch.setattr(KitchenLaunch, "native_check", lambda: {"ready": True})
    path = tmp_path / "manifest.json"
    root = tmp_path / "results"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=root)
    runs = KitchenLaunch.runs(stage="pilot", results_root=root)
    (runs[2].output_dir / "snapshots").mkdir(parents=True)
    observed = []
    monkeypatch.setattr(
        "scripts.kitchen_launch.SweepRunner.execute",
        lambda **kwargs: observed.extend(kwargs["runs"]) or [],
    )
    assert KitchenLaunch.run(manifest=path, max_workers=1, task=1) == 0
    assert observed == [runs[0]]
    with pytest.raises(FileExistsError):
        KitchenLaunch.run(manifest=path, max_workers=1, task=3)


def test_run_honours_the_manifest_seed_list(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    monkeypatch.setattr(KitchenLaunch, "native_check", lambda: {"ready": True})
    path = tmp_path / "manifest.json"
    root = tmp_path / "results"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=root, seeds=(0, 1, 2))
    observed = []
    monkeypatch.setattr(
        "scripts.kitchen_launch.SweepRunner.execute",
        lambda **kwargs: observed.extend(kwargs["runs"]) or [],
    )
    assert KitchenLaunch.run(manifest=path, max_workers=1, task=9) == 0
    assert [(r.output_dir.parts[-3], r.seed) for r in observed] == [("expectimax", 2)]
    with pytest.raises(ValueError, match="between 1 and 9"):
        KitchenLaunch.run(manifest=path, max_workers=1, task=10)


# --- parallel evaluation ----------------------------------------------------------------


def test_local_runs_evaluate_one_task_at_a_time_unless_asked():
    for stage in ("pilot", "overnight", "dry"):
        for run in KitchenLaunch.runs(stage=stage, results_root=Path("/unused")):
            args = Cli.parse_args(argv=run.command[3:])
            assert args.evaluation_workers == 1
            assert args.evaluation_task_rng == "shared"
            assert args.evaluation_task_timeout_seconds is None


def test_parallel_evaluation_flags_take_per_task_rngs_and_a_timeout():
    runs = KitchenLaunch.runs(stage="overnight", results_root=Path("/unused"), evaluation_workers=9)
    for run in runs:
        args = Cli.parse_args(argv=run.command[3:])
        assert args.evaluation_workers == 9
        assert args.evaluation_task_rng == "per-task"
        assert args.evaluation_task_timeout_seconds == 4 * 3600


def test_della_overnight_evaluates_all_nine_tasks_at_once(*, tmp_path, monkeypatch):
    manifest, script = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="overnight", seeds=(0, 1, 2)
    )
    assert manifest["evaluation_workers"] == 9
    for row in manifest["runs"]:
        assert row["resolved_args"]["evaluation_workers"] == 9
        assert row["resolved_args"]["evaluation_task_rng"] == "per-task"
    assert "#SBATCH --cpus-per-task=10" in script
    assert f"#SBATCH --mem={KitchenLaunch.della_memory(evaluation_workers=9)}" in script
    assert "#SBATCH --time=12:00:00" in script


@pytest.mark.parametrize("workers", [1, 3, 9])
def test_della_memory_covers_practice_plus_every_evaluation_process(*, workers):
    from scripts.kitchen_launch import DELLA_EVALUATION_PROCESS_GB, DELLA_PRACTICE_GB

    gigabytes = int(KitchenLaunch.della_memory(evaluation_workers=workers).removesuffix("G"))
    assert gigabytes >= 1.25 * (DELLA_PRACTICE_GB + workers * DELLA_EVALUATION_PROCESS_GB)


def test_della_sizing_follows_an_explicit_worker_count(*, tmp_path, monkeypatch):
    manifest, script = _della(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stage="overnight",
        seeds=(0,),
        evaluation_workers=3,
    )
    assert manifest["evaluation_workers"] == 3
    assert "#SBATCH --cpus-per-task=4" in script
    assert f"#SBATCH --mem={KitchenLaunch.della_memory(evaluation_workers=3)}" in script


def test_run_rebuilds_the_rows_with_the_manifests_worker_count(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    monkeypatch.setattr(KitchenLaunch, "native_check", lambda: {"ready": True})
    path = tmp_path / "manifest.json"
    root = tmp_path / "results"
    KitchenLaunch.write_manifest(path=path, stage="pilot", results_root=root, evaluation_workers=3)
    observed = []
    monkeypatch.setattr(
        "scripts.kitchen_launch.SweepRunner.execute",
        lambda **kwargs: observed.extend(kwargs["runs"]) or [],
    )
    assert KitchenLaunch.run(manifest=path, max_workers=1, task=1) == 0
    assert "--evaluation-workers" in observed[0].command


def test_long_stage_practises_200k_ticks_with_nine_measurements():
    for run in KitchenLaunch.runs(stage="long", results_root=Path("/unused")):
        args = Cli.parse_args(argv=run.command[3:])
        assert args.practice_step_budget == 200_000
        assert args.measurement_interval_steps == 25_000
        assert args.num_test_tasks == 9
        assert args.initial_measurement
        assert args.evaluation_control_steps == 7500
        # The initial measurement, one every 25k ticks short of the budget, the final one.
        interior = len(range(25_000, 200_000, 25_000))
        assert 1 + interior + 1 == 9


def test_della_long_is_sized_for_the_slowest_arm_within_48_hours(*, tmp_path, monkeypatch):
    manifest, script = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="long", seeds=(0, 1, 2)
    )
    assert manifest["evaluation_workers"] == 9
    assert "#SBATCH --constraint=genoa" in script
    assert "#SBATCH --cpus-per-task=10" in script
    assert "#SBATCH --time=48:00:00" in script
    # Practice for 8x the overnight budget gets 12 GB, not 3: tonight's 27G job peaked
    # at 17.9 GB MaxRSS, and evaluations never overlap (one queue, one at a time).
    assert "#SBATCH --mem=38G" in script
    for row in manifest["runs"]:
        assert row["resolved_args"]["practice_step_budget"] == 200_000


def test_della_overnight_memory_is_unchanged_by_the_long_stage():
    assert KitchenLaunch.della_memory(evaluation_workers=9) == "27G"
    assert KitchenLaunch.della_memory(evaluation_workers=9, stage="long") == "38G"


def test_long_learning_early_measures_at_0_after_updates_1_2_4_then_every_25k():
    for stage in ("long", "long_learning_early"):
        for run in KitchenLaunch.runs(stage=stage, results_root=Path("/unused")):
            args = Cli.parse_args(argv=run.command[3:])
            assert args.practice_step_budget == 200_000
            assert args.measurement_interval_steps == 25_000
            assert args.initial_measurement
            assert args.extra_measurement_steps == []
            assert args.measure_after_learning_updates == (
                [1, 2, 4] if stage == "long_learning_early" else []
            )


def test_long_learning_early_differs_from_long_only_by_the_learning_update_measurements():
    long = KitchenLaunch.runs(stage="long", results_root=Path("/unused"))
    early = KitchenLaunch.runs(stage="long_learning_early", results_root=Path("/unused"))
    for a, b in zip(long, early, strict=True):
        assert b.command[: len(a.command)] == a.command
        assert b.command[len(a.command) :] == ["--measure-after-learning-updates", "1", "2", "4"]
    for stage in ("pilot", "overnight", "long", "dry"):
        for run in KitchenLaunch.runs(stage=stage, results_root=Path("/unused")):
            assert "--measure-after-learning-updates" not in run.command
            assert "--extra-measurement-steps" not in run.command
    # Its 5k/10k-tick measurements came before the first learning update, so measured
    # unfitted samplers; the stage is gone rather than kept under a misleading name.
    assert "long_early" not in STAGES


def test_long_learning_early_is_sized_like_long_on_della():
    assert KitchenLaunch.della_memory(evaluation_workers=9, stage="long_learning_early") == "38G"


@pytest.mark.parametrize("arm", ["ees", "curtis", "expectimax"])
def test_long_one_shot_is_long_with_one_pour_per_test_task(*, arm):
    long = KitchenLaunch.flags(arm=arm, stage="long", seed=0, evaluation_workers=9)
    one_shot = KitchenLaunch.flags(arm=arm, stage="long_one_shot", seed=0, evaluation_workers=9)
    assert "--evaluation-max-pour-attempts" not in long
    assert sorted(one_shot) == sorted([*long, "--evaluation-max-pour-attempts", "1"])


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_every_seed_of_every_stage_records_full_motion(*, stage):
    # Every practice run can then be replayed as video, not only seed 0's.
    runs = KitchenLaunch.runs(stage=stage, results_root=Path("/unused"), seeds=(0, 1, 2))
    assert len(runs) == 9
    for run in runs:
        args = Cli.parse_args(argv=run.command[3:])
        assert args.record_motion == "all", (stage, run.output_dir, run.seed)


def test_no_reset_competence_sweep_leaves_every_stage_unchanged():
    for stage in STAGES:
        for run in KitchenLaunch.runs(stage=stage, results_root=Path("/unused")):
            assert "--human-reset-success-probability" not in run.command


def test_a_reset_competence_sweep_crosses_each_p_with_every_arm_and_seed():
    root = Path("/unused")
    runs = KitchenLaunch.runs(
        stage="long", results_root=root, human_reset_success_probabilities=(0.5, 1.0)
    )
    assert len(runs) == 12
    assert len({r.output_dir for r in runs}) == 12
    plain = {
        (r.output_dir.parts[-3], r.seed): r
        for r in KitchenLaunch.runs(stage="long", results_root=root)
    }
    for run in runs:
        p = Cli.parse_args(argv=run.command[3:]).human_reset_success_probability
        assert p in {0.5, 1.0}
        assert run.output_dir.parts[-4] == f"human-reset-p{p}"
        # The stage's own argv plus only the competence: same arm, seed and protocol.
        base = plain[(run.output_dir.parts[-3], run.seed)]
        argv = [a if a != str(run.output_dir) else "OUT" for a in run.command]
        at = argv.index("--human-reset-success-probability")
        assert argv[at + 1] == str(p)
        del argv[at : at + 2]
        assert argv == [a if a != str(base.output_dir) else "OUT" for a in base.command]


def test_a_reset_competence_sweep_survives_the_manifest_round_trip(*, tmp_path, monkeypatch):
    monkeypatch.setattr(KitchenLaunch, "identity", lambda **_: {"commit": "a" * 40})
    monkeypatch.setattr(KitchenLaunch, "native_check", lambda: {"ready": True})
    path = tmp_path / "manifest.json"
    KitchenLaunch.write_manifest(
        path=path,
        stage="pilot",
        results_root=tmp_path / "results",
        human_reset_success_probabilities=(0.25, 0.75),
    )
    manifest = json.loads(path.read_text())
    assert manifest["human_reset_success_probabilities"] == [0.25, 0.75]
    assert len(manifest["runs"]) == 12
    observed = []
    monkeypatch.setattr(
        "scripts.kitchen_launch.SweepRunner.execute",
        lambda **kwargs: observed.extend(kwargs["runs"]) or [],
    )
    assert KitchenLaunch.run(manifest=path, max_workers=1, task=12) == 0
    argv = observed[0].command
    assert argv[argv.index("--human-reset-success-probability") + 1] == "0.75"


def test_a_della_reset_competence_sweep_sizes_its_array_to_every_row(*, tmp_path, monkeypatch):
    manifest, script = _della(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stage="long",
        seeds=(0, 2),
        human_reset_success_probabilities=(0.0, 0.5, 1.0),
    )
    assert len(manifest["runs"]) == 18
    assert "#SBATCH --array=1-18\n" in script


def test_long_one_shot_learning_is_long_one_shot_plus_the_learning_update_measurements():
    one_shot = KitchenLaunch.runs(stage="long_one_shot", results_root=Path("/unused"))
    learning = KitchenLaunch.runs(stage="long_learning_early", results_root=Path("/unused"))
    combined = KitchenLaunch.runs(stage="long_one_shot_learning", results_root=Path("/unused"))
    tail = ["--measure-after-learning-updates", "1", "2", "4"]
    for a, b, c in zip(one_shot, learning, combined, strict=True):
        assert c.command == [*a.command, *tail]
        assert sorted(c.command) == sorted([*b.command, "--evaluation-max-pour-attempts", "1"])
        args = Cli.parse_args(argv=c.command[3:])
        assert args.practice_step_budget == 200_000
        assert args.measurement_interval_steps == 25_000
        assert args.evaluation_max_pour_attempts == 1
        assert args.measure_after_learning_updates == [1, 2, 4]
        assert args.extra_measurement_steps == []
    assert STAGES["long_one_shot_learning"] == STAGES["long"]
    assert KitchenLaunch.della_memory(evaluation_workers=9, stage="long_one_shot_learning") == "38G"


def test_long_one_shot_learning_della_rows_carry_both_flags_on_genoa_for_48h(
    *, tmp_path, monkeypatch
):
    manifest, script = _della(
        tmp_path=tmp_path, monkeypatch=monkeypatch, stage="long_one_shot_learning", seeds=(0, 1, 2)
    )
    assert len(manifest["runs"]) == 9
    for row in manifest["runs"]:
        command = row["argv"]
        i = command.index("--evaluation-max-pour-attempts")
        assert command[i + 1] == "1"
        j = command.index("--measure-after-learning-updates")
        assert command[j + 1 : j + 4] == ["1", "2", "4"]
        assert command[command.index("--practice-step-budget") + 1] == "200000"
        assert command[command.index("--measurement-interval-steps") + 1] == "25000"
        if row["arm"] == "curtis":
            assert command[command.index("--pomdp-max-search-iterations") + 1] == "100"
    assert "#SBATCH --array=1-9" in script
    assert "#SBATCH --time=48:00:00" in script
    assert "#SBATCH --mem=38G" in script
    assert "#SBATCH --constraint=genoa" in script


def test_a_reset_competence_sweep_runs_seed_major_then_p_then_arm():
    # Della starts array rows in order, so every p and arm of seed 0 run before seed 1.
    runs = KitchenLaunch.runs(
        stage="long",
        results_root=Path("/unused"),
        seeds=(0, 1),
        human_reset_success_probabilities=(1.0, 0.1),
    )
    order = [
        (run.seed, Cli.parse_args(argv=run.command[3:]).human_reset_success_probability)
        for run in runs
    ]
    assert order == [(s, p) for s in (0, 1) for p in (1.0, 0.1) for _ in range(3)]


def test_a_della_sweep_over_a_subset_of_arms_plans_and_runs_only_those_arms(
    *, tmp_path, monkeypatch
):
    manifest, script = _della(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stage="long_one_shot_learning",
        seeds=(0, 1),
        human_reset_success_probabilities=(1.0, 0.1),
        arms=("ees", "curtis"),
    )
    assert manifest["arms"] == ["ees", "curtis"]
    assert [(row["seed"], row["arm"]) for row in manifest["runs"]] == [
        (seed, arm) for seed in (0, 1) for _ in (1.0, 0.1) for arm in ("ees", "curtis")
    ]
    assert "#SBATCH --array=1-8\n" in script
    runs = KitchenLaunch.runs(
        stage=manifest["stage"],
        results_root=Path(manifest["results_root"]),
        seeds=(0, 1),
        repo=Path(manifest["working_directory"]),
        evaluation_workers=manifest["evaluation_workers"],
        human_reset_success_probabilities=(1.0, 0.1),
        arms=tuple(manifest["arms"]),
    )
    assert KitchenLaunch.rows(runs=runs, validate=False) == manifest["runs"]
