import argparse
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from hitl_pmp.cli import Cli
from hitl_pmp.environments.lightswitch.cli import LightSwitchCli
from hitl_pmp.environments.lightswitch.environment import LightSwitchEnvironment
from hitl_pmp.methods.practice_makes_perfect.cli import (
    EesCli,
    RandomSkillsCli,
    Tossing3DPomdpCli,
)
from tests.practice_cost_fixtures import CostFixtures


def _weight(*, method: str) -> list[str]:
    # A pomdp launch must name its observation weight; 0.1 keeps these tests' old arm.
    return ["--pomdp-observation-probability-weight", "0.1"] if method == "pomdp" else []


@pytest.fixture(autouse=True)
def _restore_lightswitch_config() -> Iterator[None]:
    """RandomSkillsCli.run() delegates to LightSwitchCli.run_method(), which still
    mutates LightSwitchEnvironment.light_on_tolerance/.same_position_tolerance as a
    ClassVar side effect via apply_config (see that method's own docstring for why
    those two specifically stay ClassVar rather than becoming constructor
    arguments). Everything else run_method touches -- env/tasks/problem/method -- is
    now a freshly constructed instance per call, with nothing left over to restore."""
    original_light_on_tolerance = LightSwitchEnvironment.light_on_tolerance
    original_same_position_tolerance = LightSwitchEnvironment.same_position_tolerance
    try:
        yield
    finally:
        LightSwitchEnvironment.light_on_tolerance = original_light_on_tolerance
        LightSwitchEnvironment.same_position_tolerance = original_same_position_tolerance


def _build_parser() -> argparse.ArgumentParser:
    """Mimics hitl_pmp/cli.py's global flags plus --env lightswitch's own, so
    RandomSkillsCli can be exercised the same way the real global CLI drives it."""
    from hitl_pmp.environments.lightswitch.cli import LightSwitchCli

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-test-tasks", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    LightSwitchCli.add_arguments(parser=parser)
    RandomSkillsCli.add_arguments(parser=parser)
    return parser


def test_add_arguments_registers_only_the_shared_practice_protocol_flags() -> None:
    """RandomSkillsMethod's own RNG reuses the global --seed, so it has no
    hyperparameters of its own -- but it still exposes the two protocol flags
    (shared with --method ees via PracticeCycleCli) so both can be run over the
    same transition budget and charted on one axis."""
    before = argparse.ArgumentParser()
    after = argparse.ArgumentParser()
    RandomSkillsCli.add_arguments(parser=after)
    added = [
        action.dest
        for action in after._actions
        if action.dest not in {a.dest for a in before._actions}
    ]
    assert added == ["num_cycles", "max_steps_per_interaction"]


def test_random_skills_defaults_to_no_practice_cycles() -> None:
    """This baseline never learns, so one evaluation sweep tells you everything --
    the flag exists purely to make an equal-budget comparison possible."""
    args = _build_parser().parse_args([])
    assert args.num_cycles == 0


def test_run_prints_a_parseable_success_rate(*, capsys: pytest.CaptureFixture[str]) -> None:
    """Unlike the oracle, this baseline has no guaranteed 100% solve rate -- just
    confirm run_method wiring actually completes and prints a well-formed
    success-rate line for the requested --num-test-tasks."""
    args = _build_parser().parse_args(["--num-test-tasks", "3", "--grid-size", "5", "--seed", "0"])
    RandomSkillsCli.run(args=args, env_cli=LightSwitchCli)
    out = capsys.readouterr().out
    assert re.search(r"success rate: \d+/3 \(\d+%\)", out)


def test_run_applies_seed_deterministically(*, capsys: pytest.CaptureFixture[str]) -> None:
    args = _build_parser().parse_args(["--num-test-tasks", "3", "--grid-size", "5", "--seed", "42"])
    RandomSkillsCli.run(args=args, env_cli=LightSwitchCli)
    first = capsys.readouterr().out

    args = _build_parser().parse_args(["--num-test-tasks", "3", "--grid-size", "5", "--seed", "42"])
    RandomSkillsCli.run(args=args, env_cli=LightSwitchCli)
    second = capsys.readouterr().out

    assert first == second


def _build_ees_parser() -> argparse.ArgumentParser:
    from hitl_pmp.environments.lightswitch.cli import LightSwitchCli

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-test-tasks", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    LightSwitchCli.add_arguments(parser=parser)
    EesCli.add_arguments(parser=parser)
    return parser


def test_ees_defaults_match_the_papers_light_switch_protocol() -> None:
    """The paper states 150 steps per free period and epsilon-greedy 0.5 for
    Light Switch; 10 cycles is predicators' own num_online_learning_cycles
    default (the paper never states its free-period count)."""
    args = _build_ees_parser().parse_args([])
    assert args.num_cycles == 10
    assert args.max_steps_per_interaction == 150
    assert args.exploration_epsilon == 0.5


def test_ees_run_completes_end_to_end_through_the_cli(
    *, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI *wiring* only: that --method ees parses its flags, builds an EesMethod,
    and drives real practice cycles to completion. The actual learning claim is
    asserted in test_ees_method.py, which can see the returned Metrics; this can
    only see stdout. Small grid/cycle counts to stay fast -- the full protocol
    lives in the experiment log, not the test suite."""
    args = _build_ees_parser().parse_args([
        "--num-test-tasks",
        "5",
        "--grid-size",
        "5",
        "--seed",
        "0",
        "--num-cycles",
        "4",
        "--max-steps-per-interaction",
        "40",
        "--sampler-max-train-iters",
        "300",
    ])
    EesCli.run(args=args, env_cli=LightSwitchCli)
    assert re.search(r"success rate: \d+/5", capsys.readouterr().out)


@pytest.mark.parametrize("flag", ["--ees-reset-gate", "--no-ees-score-human-skills"])
def test_a_removed_ees_mode_is_refused_when_parsed(
    *, flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reset gate and unscored human skills were removed (Josh, 2026-11-08): asking
    for either fails loudly rather than running something else under its name."""
    with pytest.raises(SystemExit):
        _build_ees_parser().parse_args([flag])
    assert "removed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "gate", "score"),
    [([], False, None), (["--no-ees-reset-gate", "--ees-score-human-skills"], False, True)],
)
def test_the_surviving_spellings_still_parse(
    *, argv: list[str], gate: bool, score: bool | None
) -> None:
    """Every launch so far passed --no-ees-reset-gate and --ees-score-human-skills, so
    their argv must keep parsing to the behaviour EES now always has."""
    args = _build_ees_parser().parse_args(argv)
    assert (args.ees_reset_gate, args.ees_score_human_skills) == (gate, score)


def test_ees_has_no_reset_gate_or_unscored_mode() -> None:
    from hitl_pmp.methods.practice_makes_perfect.dp_method import DpMethod
    from hitl_pmp.methods.practice_makes_perfect.ees_method import EesMethod

    for method in (EesMethod, DpMethod):
        assert not {"reset_cost_gate", "score_human_skills"} & set(method.model_fields)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], (10.0, 1.0)), (["--ees-prior-alpha", "1", "--ees-prior-beta", "3"], (1.0, 3.0))],
)
def test_the_ees_competence_prior_flags_reach_ees(
    *, argv: list[str], expected: tuple[float, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beta(10, 1) by default, the paper's prior, so Tossing3D's published EES runs
    reproduce; the shelf rerun gives EES the same Beta(1, 3) as every other method."""
    from types import SimpleNamespace

    from hitl_pmp.environments.lightswitch.skill_provider import LightSwitchSkillProvider
    from hitl_pmp.methods.practice_makes_perfect.ees_method import EesMethod

    args = _build_ees_parser().parse_args(argv)
    captured: dict[str, object] = {}

    def _capture(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(LightSwitchCli, "run_method", staticmethod(_capture))
    EesCli.run(args=args, env_cli=LightSwitchCli)
    env = LightSwitchEnvironment(grid_size=3)
    method = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=LightSwitchSkillProvider(env=env))
    )
    assert isinstance(method, EesMethod)
    assert (method.prior_alpha, method.prior_beta) == expected


def _ees_method_from(*, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> object:
    from types import SimpleNamespace

    from hitl_pmp.environments.lightswitch.skill_provider import LightSwitchSkillProvider

    args = _build_ees_parser().parse_args(argv)
    captured: dict[str, object] = {}

    def _capture(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(LightSwitchCli, "run_method", staticmethod(_capture))
    EesCli.run(args=args, env_cli=LightSwitchCli)
    env = LightSwitchEnvironment(grid_size=3)
    return captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=LightSwitchSkillProvider(env=env))
    )


def test_the_shared_competence_prior_reaches_ees_as_a_beta(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mean 0.8 worth five attempts is Beta(4, 1)."""
    method = _ees_method_from(
        argv=["--competence-prior-mean", "0.8", "--competence-prior-strength", "5"],
        monkeypatch=monkeypatch,
    )
    assert (method.prior_alpha, method.prior_beta) == pytest.approx((4.0, 1.0))  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "argv",
    [
        ["--competence-prior-mean", "0.8"],
        ["--competence-prior-strength", "5"],
        [
            "--competence-prior-mean", "0.8", "--competence-prior-strength", "5",
            "--ees-prior-alpha", "2",
        ],
    ],
)  # fmt: skip
def test_the_shared_competence_prior_is_whole_and_unambiguous(
    *, argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="competence-prior"):
        _ees_method_from(argv=argv, monkeypatch=monkeypatch)


@pytest.mark.parametrize("value", ["0", "1", "1.5", "-0.1"])
def test_the_competence_prior_mean_lies_strictly_inside_the_unit_interval(*, value: str) -> None:
    with pytest.raises(SystemExit):
        _build_ees_parser().parse_args(["--competence-prior-mean", value])


def test_ees_refuses_a_skill_cost_prior_it_would_ignore(*, monkeypatch: pytest.MonkeyPatch) -> None:
    """EES prices a skill by -log(competence) alone; it has no execution-cost estimate."""
    with pytest.raises(ValueError, match="skill-cost-prior-steps"):
        _ees_method_from(argv=["--skill-cost-prior-steps", "500"], monkeypatch=monkeypatch)


def test_pomdp_defaults_leave_the_domain_prior_and_cost_prior_alone() -> None:
    parser = argparse.ArgumentParser()
    Tossing3DPomdpCli.add_arguments(parser=parser)
    args = parser.parse_args([])
    assert args.competence_prior_mean is None
    assert args.competence_prior_strength is None
    assert args.skill_cost_prior_steps is None


@pytest.mark.parametrize("flag", ["--ees-prior-alpha", "--ees-prior-beta"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_the_ees_prior_must_be_positive(*, flag: str, value: str) -> None:
    with pytest.raises(SystemExit):
        _build_ees_parser().parse_args([flag, value])


def test_ees_does_not_register_domain_owned_reset_cost() -> None:
    parser = argparse.ArgumentParser()
    EesCli.add_arguments(parser=parser)
    args = parser.parse_args([])
    assert not hasattr(args, "human_reset_practice_cost")


def test_ees_rejects_the_retired_method_level_reset_cost_flag() -> None:
    parser = argparse.ArgumentParser()
    EesCli.add_arguments(parser=parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--ask-for-reset-cube-bin-cost", "0.134"])


def test_pomdp_does_not_register_domain_owned_reset_cost() -> None:
    parser = argparse.ArgumentParser()
    Tossing3DPomdpCli.add_arguments(parser=parser)
    args = parser.parse_args([])
    assert not hasattr(args, "human_reset_practice_cost")
    assert args.pomdp_linear_cost_lambda is None


def test_pomdp_accepts_linear_cost_coefficient() -> None:
    parser = argparse.ArgumentParser()
    Tossing3DPomdpCli.add_arguments(parser=parser)
    args = parser.parse_args(["--pomdp-linear-cost-lambda", "0.03"])
    assert args.pomdp_linear_cost_lambda == pytest.approx(0.03)


def test_pomdp_rejects_the_ees_score_human_skills_flag() -> None:
    """The belief-space method already scores every non-deterministic human skill;
    the EES flag would otherwise be parsed and silently ignored."""
    parser = argparse.ArgumentParser()
    Tossing3DPomdpCli.add_arguments(parser=parser)
    args = parser.parse_args(["--ees-score-human-skills"])
    with pytest.raises(ValueError, match="ees-score-human-skills"):
        Tossing3DPomdpCli.run(args=args, env_cli=LightSwitchCli)


@pytest.mark.parametrize("flag", ["--ees-prior-alpha", "--ees-prior-beta"])
def test_pomdp_rejects_the_ees_prior_flags(*, flag: str) -> None:
    """The belief-space method's priors come from its practice domain; an EES prior
    would otherwise be parsed and silently ignored."""
    parser = argparse.ArgumentParser()
    Tossing3DPomdpCli.add_arguments(parser=parser)
    args = parser.parse_args([flag, "3"])
    with pytest.raises(ValueError, match="ees-prior"):
        Tossing3DPomdpCli.run(args=args, env_cli=LightSwitchCli)


def test_random_skills_does_not_register_the_reset_skill_cost_flag() -> None:
    """RandomSkillsMethod has no planner to offer the ground skill to -- offering
    the flag would be a lie in --help. Not in the experiment grid."""
    parser = argparse.ArgumentParser()
    RandomSkillsCli.add_arguments(parser=parser)
    args = parser.parse_args([])
    assert not hasattr(args, "ask_for_reset_cube_bin_cost")


def test_non_tossing3d_cli_rejects_the_domain_owned_reset_cost() -> None:
    with pytest.raises(SystemExit):
        Cli.parse_args(
            argv=[
                "--env",
                "lightswitch",
                "--method",
                "ees",
                "--human-reset-practice-cost",
                "0.1",
            ]
        )


@pytest.mark.parametrize(
    ("flag", "field"),
    [
        ("reproduce-predicators-seen-task-order", "reproduce_predicators_seen_task_order"),
        ("reproduce-predicators-skip-perfect", "reproduce_predicators_skip_perfect"),
        (
            "reproduce-predicators-explore-target-only",
            "reproduce_predicators_explore_target_only",
        ),
        (
            "reproduce-predicators-random-when-stranded",
            "reproduce_predicators_random_when_stranded",
        ),
    ],
)
@pytest.mark.parametrize(("prefix", "expected"), [(None, False), ("", True), ("no-", False)])
def test_the_predicators_fidelity_flags_parse_and_reach_ees(
    *, flag: str, field: str, prefix: str | None, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each flag defaults off, so every earlier run keeps its behaviour, and is handed
    to the EesMethod the factory builds rather than dropped between argparse and the
    method."""
    from types import SimpleNamespace

    from hitl_pmp.environments.lightswitch.skill_provider import LightSwitchSkillProvider
    from hitl_pmp.methods.practice_makes_perfect.ees_method import EesMethod

    argv = [] if prefix is None else [f"--{prefix}{flag}"]
    args = _build_ees_parser().parse_args(argv)
    assert getattr(args, field) is expected
    captured: dict[str, object] = {}

    def _capture(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(LightSwitchCli, "run_method", staticmethod(_capture))
    EesCli.run(args=args, env_cli=LightSwitchCli)
    env = LightSwitchEnvironment(grid_size=3)
    method = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=LightSwitchSkillProvider(env=env))
    )
    assert isinstance(method, EesMethod)
    assert getattr(method, field) is expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], False), (["--defer-rendering"], True), (["--no-defer-rendering"], False)],
)
def test_ees_on_tossing3d_honours_the_defer_rendering_flag(
    *, argv: list[str], expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EES renders in-run by default, as it always has; --defer-rendering reaches
    Tossing3DCli.run_method, which then builds no renderer. POMDP forces it on
    regardless, and is not this flag's business."""
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli

    seen: list[bool] = []

    def _run_method(*, args: argparse.Namespace, **_kwargs: object) -> None:
        seen.append(args.defer_rendering)

    monkeypatch.setattr(Tossing3DCli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(argv=["--env", "tossing3d", "--method", "ees", *argv])
    assert seen == [expected]


@pytest.mark.parametrize("method_name", ["ees", "pomdp"])
@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], (1, 1)),
        (["--goal-pursuit-init-cycles", "1", "--goal-pursuit-interval", "5"], (1, 5)),
    ],
)
def test_the_goal_pursuit_schedule_flags_reach_both_methods(
    *,
    method_name: str,
    argv: list[str],
    expected: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hitl_pmp.core.method.skill_provider import DomainContext
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import (
        Tossing3DOracle,
        Tossing3DSkillProvider,
    )

    built: list[object] = []

    def _run_method(*, method_factory: object, **_kwargs: object) -> None:
        env = Tossing3DEnvironment(scene_bg=False)
        built.append(
            method_factory(  # type: ignore[operator]
                DomainContext(
                    env=env,
                    skill_provider=Tossing3DSkillProvider(env=env),
                    oracle=Tossing3DOracle(env=env),
                )
            )
        )

    monkeypatch.setattr(Tossing3DCli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(
        argv=["--env", "tossing3d", "--method", method_name, *_weight(method=method_name), *argv]
    )
    (method,) = built
    assert (method.goal_pursuit_init_cycles, method.goal_pursuit_interval) == expected  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("env_name", "argv", "expected"),
    [
        ("tossing3d", [], 3),
        ("sweepoffshelf3d", [], 7),
        ("sweepoffshelf3d", ["--pomdp-search-depth", "4"], 4),
    ],
)
def test_the_pomdp_search_depth_defaults_to_the_domains(
    *, env_name: str, argv: list[str], expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolved before the run so config_snapshot.json records the depth searched."""
    from hitl_pmp.environments.sweepoffshelf3d.cli import SweepOffShelf3DCli
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli

    seen: list[int] = []

    def _run_method(*, args: argparse.Namespace, **_kwargs: object) -> None:
        seen.append(args.pomdp_search_depth)

    env_cli = {"tossing3d": Tossing3DCli, "sweepoffshelf3d": SweepOffShelf3DCli}[env_name]
    monkeypatch.setattr(env_cli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(
        argv=["--env", env_name, "--method", "pomdp", *_weight(method="pomdp"), *argv]
    )
    assert seen == [expected]


@pytest.mark.parametrize("variant", ["algorithm3", "curtis"])
@pytest.mark.parametrize("env_name", ["tossing3d", "sweepoffshelf3d"])
def test_determinized_astar_resolves_no_search_depth(
    *, env_name: str, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Iteration-bounded search has no depth, so config_snapshot.json records None."""
    from hitl_pmp.environments.sweepoffshelf3d.cli import SweepOffShelf3DCli
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli

    seen: list[int | None] = []

    def _run_method(*, args: argparse.Namespace, **_kwargs: object) -> None:
        seen.append(args.pomdp_search_depth)

    env_cli = {"tossing3d": Tossing3DCli, "sweepoffshelf3d": SweepOffShelf3DCli}[env_name]
    monkeypatch.setattr(env_cli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(
        argv=[
            "--env",
            env_name,
            "--method",
            "pomdp",
            *_weight(method="pomdp"),
            "--pomdp-solver",
            "determinized_astar",
            "--pomdp-determinized-variant",
            variant,
        ]  # fmt: skip
    )
    assert seen == [None]


@pytest.mark.parametrize("variant", ["algorithm3", "curtis"])
def test_determinized_astar_rejects_a_search_depth(*, variant: str) -> None:
    """The flag would otherwise be parsed, recorded and silently ignored."""
    parser = argparse.ArgumentParser()
    Tossing3DPomdpCli.add_arguments(parser=parser)
    args = parser.parse_args([
        "--pomdp-solver", "determinized_astar", "--pomdp-determinized-variant", variant,
        "--pomdp-search-depth", "6",
    ])  # fmt: skip
    with pytest.raises(ValueError, match="pomdp-search-depth"):
        Tossing3DPomdpCli.run(args=args, env_cli=LightSwitchCli)


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("ees", []),
        ("pomdp", ["--pomdp-solver", "expectimax"]),
        ("pomdp", ["--pomdp-solver", "determinized_astar"]),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_the_always_ask_reset_flag_wraps_every_planner(
    *, method: str, extra: list[str], wrapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One flag, the same wrapper, on EES and on both belief-space solvers; off by
    default."""
    from types import SimpleNamespace

    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import Tossing3DSkillProvider
    from hitl_pmp.methods.practice_makes_perfect.always_ask_reset import AlwaysAskReset

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        Tossing3DCli, "run_method", staticmethod(lambda **kwargs: captured.update(kwargs))
    )
    flag = ["--always-ask-reset"] if wrapped else []
    CostFixtures.dispatch(
        argv=["--env", "tossing3d", "--method", method, *_weight(method=method), *extra, *flag]
    )
    env = Tossing3DEnvironment(scene_bg=False)
    built = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=Tossing3DSkillProvider(env=env))
    )
    assert isinstance(built.always_ask_reset, AlwaysAskReset) is wrapped
    if method == "pomdp":
        assert built.pomdp_solver == extra[-1]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "pomdp_decisions.jsonl.zst"),
        (["--no-pomdp-compress-decision-log"], "pomdp_decisions.jsonl"),
    ],
)
def test_the_pomdp_decision_log_is_compressed_by_default(
    *, argv: list[str], expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hitl_pmp.core.method.skill_provider import DomainContext
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import (
        Tossing3DOracle,
        Tossing3DSkillProvider,
    )

    built: list[object] = []

    def _run_method(*, method_factory: object, **_kwargs: object) -> None:
        env = Tossing3DEnvironment(scene_bg=False)
        built.append(
            method_factory(  # type: ignore[operator]
                DomainContext(
                    env=env,
                    skill_provider=Tossing3DSkillProvider(env=env),
                    oracle=Tossing3DOracle(env=env),
                )
            )
        )

    monkeypatch.setattr(Tossing3DCli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(
        argv=[
            *("--env", "tossing3d", "--method", "pomdp", *_weight(method="pomdp")),
            *("--output-dir", str(tmp_path), *argv),
        ]
    )
    (method,) = built
    assert method.decision_log == tmp_path / expected  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "node"),
        (["--pomdp-solver", "determinized_astar", "--pomdp-draw-scope", "skill"], "skill"),
        (["--pomdp-solver", "determinized_astar", "--pomdp-draw-scope", "state"], "state"),
    ],
)
def test_the_draw_scope_flag_reaches_the_determinized_planner(
    *, argv: list[str], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hitl_pmp.core.method.skill_provider import DomainContext
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import (
        Tossing3DOracle,
        Tossing3DSkillProvider,
    )
    from hitl_pmp.methods.belief_space.determinized import DeterminizedAStarPlanner

    built: list[object] = []

    def _run_method(*, method_factory: object, **_kwargs: object) -> None:
        env = Tossing3DEnvironment(scene_bg=False)
        built.append(
            method_factory(  # type: ignore[operator]
                DomainContext(
                    env=env,
                    skill_provider=Tossing3DSkillProvider(env=env),
                    oracle=Tossing3DOracle(env=env),
                )
            )
        )

    monkeypatch.setattr(Tossing3DCli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(
        argv=[
            *("--env", "tossing3d", "--method", "pomdp", *_weight(method="pomdp")),
            *argv,
        ]
    )
    (method,) = built
    assert method.pomdp_draw_scope == expected  # type: ignore[attr-defined]
    planner = method.pomdp_planner  # type: ignore[attr-defined]
    if expected != "node":
        assert isinstance(planner, DeterminizedAStarPlanner)
        assert planner.draw_scope == expected


def test_shared_draws_are_refused_for_expectimax() -> None:
    from hitl_pmp.methods.belief_space.tossing3d_method import make_belief_space_planner

    with pytest.raises(ValueError, match="determinized"):
        make_belief_space_planner(
            planner=None,
            solver="expectimax",
            max_iterations=1,
            seed=0,
            observation_probability_weight=0.0,
            draw_scope="skill",
        )


def _tossing3d_pomdp(*, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> object:
    from hitl_pmp.core.method.skill_provider import DomainContext
    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import (
        Tossing3DOracle,
        Tossing3DSkillProvider,
    )

    built: list[object] = []

    def _run_method(*, method_factory: object, **_kwargs: object) -> None:
        env = Tossing3DEnvironment(scene_bg=False)
        built.append(
            method_factory(  # type: ignore[operator]
                DomainContext(
                    env=env,
                    skill_provider=Tossing3DSkillProvider(env=env),
                    oracle=Tossing3DOracle(env=env),
                )
            )
        )

    monkeypatch.setattr(Tossing3DCli, "run_method", staticmethod(_run_method))
    CostFixtures.dispatch(
        argv=["--env", "tossing3d", "--method", "pomdp", *_weight(method="pomdp"), *argv]
    )
    (method,) = built
    return method


@pytest.mark.parametrize(
    ("argv", "variant", "rollouts"),
    [
        ([], "algorithm3", None),
        (["--pomdp-determinized-variant", "curtis"], "curtis", None),
        (["--pomdp-determinized-variant", "curtis", "--pomdp-num-rollouts", "all"], "curtis", None),
        (["--pomdp-determinized-variant", "curtis", "--pomdp-num-rollouts", "10"], "curtis", 10),
    ],
)
def test_the_curtis_variant_flags_reach_the_determinized_planner(
    *, argv: list[str], variant: str, rollouts: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hitl_pmp.methods.belief_space.determinized import DeterminizedAStarPlanner

    method = _tossing3d_pomdp(
        argv=["--pomdp-solver", "determinized_astar", *argv], monkeypatch=monkeypatch
    )
    assert method.pomdp_determinized_variant == variant  # type: ignore[attr-defined]
    assert method.pomdp_num_rollouts == rollouts  # type: ignore[attr-defined]
    planner = method.pomdp_planner  # type: ignore[attr-defined]
    assert isinstance(planner, DeterminizedAStarPlanner)
    assert (planner.variant, planner.num_rollouts) == (variant, rollouts)


def test_the_curtis_variant_is_refused_for_expectimax() -> None:
    from hitl_pmp.methods.belief_space.tossing3d_method import make_belief_space_planner

    with pytest.raises(ValueError, match="determinized"):
        make_belief_space_planner(
            planner=None,
            solver="expectimax",
            max_iterations=1,
            seed=0,
            observation_probability_weight=0.0,
            variant="curtis",
        )


def test_num_rollouts_must_be_all_or_positive() -> None:
    with pytest.raises(SystemExit):
        Cli.parse_args(
            argv=["--env", "tossing3d", "--method", "pomdp", "--pomdp-num-rollouts", "0"]
        )


def _build_dp_parser() -> argparse.ArgumentParser:
    from hitl_pmp.environments.lightswitch.cli import LightSwitchCli
    from hitl_pmp.methods.practice_makes_perfect.cli import DpCli

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-test-tasks", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    LightSwitchCli.add_arguments(parser=parser)
    DpCli.add_arguments(parser=parser)
    return parser


def test_dp_needs_a_budget() -> None:
    with pytest.raises(SystemExit):
        _build_dp_parser().parse_args([])


def test_dp_flags_parse_with_their_defaults() -> None:
    args = _build_dp_parser().parse_args(["--dp-budget", "50"])
    assert args.dp_budget == pytest.approx(50.0)
    assert args.dp_initial_learning_rate == pytest.approx(0.1)
    assert args.dp_smoothing == pytest.approx(0.5)
    assert args.dp_max_skills == 8
    assert args.dp_max_allocations == 200_000
    assert args.dp_max_states == 4096
    assert args.dp_solver == "gurobi"
    assert args.dp_budget_unit == "cost"
    assert args.dp_allocation_schedule == "period"
    assert args.dp_min_learning_rate is None
    # EES's own flags, inherited.
    assert args.exploration_epsilon == 0.5


def test_dp_cli_builds_a_dp_method_with_its_knobs(*, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from hitl_pmp.environments.lightswitch.skill_provider import LightSwitchSkillProvider
    from hitl_pmp.methods.practice_makes_perfect.cli import DpCli
    from hitl_pmp.methods.practice_makes_perfect.dp_method import DpMethod

    args = _build_dp_parser().parse_args([
        "--dp-budget",
        "12.5",
        "--dp-solver",
        "enumeration",
        "--dp-budget-unit",
        "cost",
        "--dp-allocation-schedule",
        "once",
        "--dp-solver-time-limit",
        "30",
        "--dp-initial-learning-rate",
        "0.2",
        "--dp-smoothing",
        "0.25",
        "--dp-min-learning-rate",
        "0.0001",
        "--dp-max-skills",
        "5",
        "--dp-max-allocations",
        "999",
        "--dp-max-states",
        "123",
        "--ees-prior-alpha",
        "2",
        "--exploration-epsilon",
        "0.3",
    ])
    captured: dict[str, object] = {}

    def _capture(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(LightSwitchCli, "run_method", staticmethod(_capture))
    DpCli.run(args=args, env_cli=LightSwitchCli)
    env = LightSwitchEnvironment(grid_size=3)
    method = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=LightSwitchSkillProvider(env=env))
    )
    assert isinstance(method, DpMethod)
    assert method.dp_budget == pytest.approx(12.5)
    assert method.dp_solver == "enumeration"
    assert method.dp_allocation_schedule == "once"
    assert method.dp_solver_time_limit == 30
    assert method.dp_initial_learning_rate == pytest.approx(0.2)
    assert method.dp_smoothing == pytest.approx(0.25)
    assert method.dp_min_learning_rate == pytest.approx(1e-4)
    assert method.dp_max_skills == 5
    assert method.dp_max_allocations == 999
    assert method.dp_max_states == 123
    assert method.prior_alpha == pytest.approx(2.0)
    assert method.exploration_epsilon == pytest.approx(0.3)


@pytest.mark.parametrize("flag", ["--dp-smoothing", "--dp-budget"])
def test_dp_rejects_out_of_range_knobs(*, flag: str) -> None:
    value = "1.5" if flag == "--dp-smoothing" else "0"
    argv = ["--dp-budget", "1", flag, value]
    with pytest.raises(SystemExit):
        _build_dp_parser().parse_args(argv)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--always-ask-reset-skills", "sweep3", "sweep5"], {"sweep3", "sweep5"})],
)
def test_always_ask_reset_skills_reach_the_wrapper(
    *, flag: list[str], expected: set[str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import Tossing3DSkillProvider

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        Tossing3DCli, "run_method", staticmethod(lambda **kwargs: captured.update(kwargs))
    )
    CostFixtures.dispatch(
        argv=["--env", "tossing3d", "--method", "ees", "--always-ask-reset", *flag]
    )
    env = Tossing3DEnvironment(scene_bg=False)
    built = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=Tossing3DSkillProvider(env=env))
    )
    assert built.always_ask_reset.trigger_skills == (
        None if expected is None else frozenset(expected)
    )


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--always-ask-reset-failure-skills", "gather"], {"gather"})],
)
def test_always_ask_reset_failure_skills_reach_the_wrapper(
    *, flag: list[str], expected: set[str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import Tossing3DSkillProvider

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        Tossing3DCli, "run_method", staticmethod(lambda **kwargs: captured.update(kwargs))
    )
    CostFixtures.dispatch(
        argv=["--env", "tossing3d", "--method", "ees", "--always-ask-reset", *flag]
    )
    env = Tossing3DEnvironment(scene_bg=False)
    built = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=Tossing3DSkillProvider(env=env))
    )
    assert built.always_ask_reset.failure_trigger_skills == (
        None if expected is None else frozenset(expected)
    )


@pytest.mark.parametrize(
    ("argv", "estimator", "prior"),
    [
        ([], "running_mean", 1.0),
        (
            ["--pomdp-cost-estimator", "histogram", "--skill-cost-prior-steps", "0"],
            "histogram",
            0.0,
        ),
    ],
)
def test_the_cost_estimator_and_a_zero_cost_prior_reach_ours(
    *, argv: list[str], estimator: str, prior: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cost prior mean 0 and the histogram-filter cost estimate (Josh, 2 Dec) are flags;
    their defaults keep every Table I run as it was."""
    from types import SimpleNamespace

    from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
    from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
    from hitl_pmp.environments.tossing3d.skill_provider import Tossing3DSkillProvider

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        Tossing3DCli, "run_method", staticmethod(lambda **kwargs: captured.update(kwargs))
    )
    CostFixtures.dispatch(
        argv=["--env", "tossing3d", "--method", "pomdp", *_weight(method="pomdp"), *argv]
    )
    env = Tossing3DEnvironment(scene_bg=False)
    built = captured["method_factory"](  # type: ignore[operator]
        SimpleNamespace(env=env, skill_provider=Tossing3DSkillProvider(env=env))
    )
    assert built.pomdp_cost_estimator == estimator
    assert built.skill_cost_prior_steps == prior


def test_dp_accepts_a_zero_cost_prior() -> None:
    from hitl_pmp.methods.practice_makes_perfect.dp_method import DpMethod

    field = DpMethod.model_fields["skill_cost_prior_steps"]
    assert any(getattr(bound, "ge", None) == 0.0 for bound in field.metadata), field.metadata
