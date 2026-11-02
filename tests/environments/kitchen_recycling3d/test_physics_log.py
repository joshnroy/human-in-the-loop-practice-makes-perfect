"""The per-step physics sidecar: exact replay, exact restore, and no effect on results."""

import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hitl_pmp.environments.kitchen_recycling3d.physics_log import (
    KitchenPhysicsLogReader,
    KitchenPhysicsLogWriter,
)
from hitl_pmp.environments.kitchen_recycling3d.types import (
    PhysicsRowKind,
    PhysicsScene,
    PhysicsSnapshotInfo,
)

pytestmark = pytest.mark.xdist_group("kitchen_recycling3d_test_physics_log")

needs_simulator = pytest.mark.skipif(
    importlib.util.find_spec("kinder") is None or importlib.util.find_spec("kinder_models") is None,
    reason="Optional Tossing3D simulation dependencies are not installed",
)

PICK = np.array([0.0, 0.0, 0.045, 0.0, 0.0, 0.0])
TOSS = np.array([1.0, 0.0, 1.5, 0.0, 150.0, 720.0])


def _scene(*, index: int = 0, nq: int = 3) -> PhysicsScene:
    return PhysicsScene(
        index=index,
        seed=7,
        phase="training",
        scene_bg=False,
        config={"objects": []},
        joint_names=[f"j{i}" for i in range(nq)],
        nq=nq,
    )


def _info(*, scene: int = 0, sim_step: int = 0, boundary: str = "robot") -> PhysicsSnapshotInfo:
    return PhysicsSnapshotInfo(scene=scene, sim_step=sim_step, boundary=boundary, skills_taken=0)


def _events_snapshot(*, events: list[dict]):
    def take(*, events_from: int) -> dict:
        return {"simulator": {"episode": {"events": events[events_from:]}}, "marker": len(events)}

    return take


class TestFormat:
    def test_rows_round_trip_in_order_with_scene_and_kind(self, *, tmp_path: Path) -> None:
        path = tmp_path / "physics.bin"
        writer = KitchenPhysicsLogWriter(path=path, chunk_rows=2)
        writer.begin_scene(scene=_scene())
        for step in range(5):
            writer.record_row(
                sim_step=step,
                kind=PhysicsRowKind.STEP,
                counted=step % 2 == 0,
                qpos=np.array([step, step + 0.5, -step], dtype=float),
            )
        writer.record_row(sim_step=4, kind=PhysicsRowKind.TELEPORT, counted=False, qpos=np.zeros(3))
        writer.close()
        reader = KitchenPhysicsLogReader(path=path)
        assert not reader.truncated
        assert [scene.seed for scene in reader.scenes] == [7]
        assert reader.rows["sim_step"].tolist() == [0, 1, 2, 3, 4, 4]
        assert reader.rows["kind"].tolist() == [0, 0, 0, 0, 0, int(PhysicsRowKind.TELEPORT)]
        assert reader.rows["counted"].tolist() == [True, False, True, False, True, False]
        assert reader.rows["scene"].tolist() == [0] * 6
        np.testing.assert_array_equal(reader.rows["qpos"][3], [3, 3.5, -3])

    def test_everything_before_a_crash_is_readable_without_close(self, *, tmp_path: Path) -> None:
        path = tmp_path / "physics.bin"
        writer = KitchenPhysicsLogWriter(path=path, chunk_rows=1000)
        writer.begin_scene(scene=_scene())
        for step in range(3):
            writer.record_row(
                sim_step=step, kind=PhysicsRowKind.STEP, counted=True, qpos=np.ones(3)
            )
        writer.record_snapshot(info=_info(sim_step=2), take=_events_snapshot(events=[]))
        # Never closed: a boundary snapshot flushes every row before it to disk.
        reader = KitchenPhysicsLogReader(path=path)
        assert len(reader.rows) == 3
        assert len(reader.snapshots) == 1
        assert reader.snapshots[0].row == 3
        writer.close()

    def test_a_record_cut_off_mid_write_is_dropped_not_fatal(self, *, tmp_path: Path) -> None:
        path = tmp_path / "physics.bin"
        writer = KitchenPhysicsLogWriter(path=path, chunk_rows=2)
        writer.begin_scene(scene=_scene())
        for step in range(4):
            writer.record_row(
                sim_step=step, kind=PhysicsRowKind.STEP, counted=True, qpos=np.ones(3)
            )
        writer.close()
        complete = path.read_bytes()
        path.write_bytes(complete[:-5])
        reader = KitchenPhysicsLogReader(path=path)
        assert reader.truncated
        assert reader.rows["sim_step"].tolist() == [0, 1]

    def test_snapshots_store_only_new_events_and_read_back_whole(self, *, tmp_path: Path) -> None:
        path = tmp_path / "physics.bin"
        writer = KitchenPhysicsLogWriter(path=path)
        events: list[dict] = []
        writer.begin_scene(scene=_scene())
        for index in range(4):
            events.append({"kind": "practice", "index": index})
            writer.record_snapshot(info=_info(sim_step=index), take=_events_snapshot(events=events))
        writer.begin_scene(scene=_scene(index=1))
        fresh = [{"kind": "practice", "index": 99}]
        writer.record_snapshot(info=_info(scene=1), take=_events_snapshot(events=fresh))
        writer.close()
        reader = KitchenPhysicsLogReader(path=path)
        assert [info.events_offset for info in reader.snapshots] == [0, 1, 2, 3, 0]
        for index in range(4):
            whole = reader.snapshot(index=index)["simulator"]["episode"]["events"]
            assert [event["index"] for event in whole] == list(range(index + 1))
        assert reader.snapshot(index=4)["simulator"]["episode"]["events"] == fresh


@pytest.fixture(scope="module")
def logged_run(*, tmp_path_factory):
    """A pick, a toss and a human recovery, logged, with every live frame captured."""
    if importlib.util.find_spec("kinder") is None:
        pytest.skip("Optional Tossing3D simulation dependencies are not installed")
    from hitl_pmp.environments.kitchen_recycling3d.domain import KitchenConfig
    from hitl_pmp.environments.kitchen_recycling3d.environment import KitchenRecyclingEnvironment

    config = KitchenConfig()
    cube = config.object(name="cube_control")
    config = KitchenConfig(objects=(cube,), required_objects=("cube_control",))
    path = tmp_path_factory.mktemp("physics") / KitchenPhysicsLogWriter.FILENAME
    env = KitchenRecyclingEnvironment(config=config, seed=3, scene_bg=True)
    env.attach_physics_log(writer=KitchenPhysicsLogWriter(path=path))
    env.set_substep_recording(enabled=True)
    try:
        env.hard_reset()
        frames = []
        for action in (PICK, TOSS):
            env.take_action(action=action)
            frames.extend(env.drain_substep_frames())
        env.reset_movables(destination="recover:cube_control")
        frames.extend(env.drain_substep_frames())
    finally:
        env.close()
    return {"config": config, "path": path, "frames": frames}


@needs_simulator
class TestSimulator:
    def test_replayed_frames_are_pixel_identical_to_live_frames(self, *, logged_run) -> None:
        from hitl_pmp.environments.kitchen_recycling3d.replay import KitchenPhysicsReplay

        reader = KitchenPhysicsLogReader(path=logged_run["path"])
        steps = np.flatnonzero(reader.rows["kind"] == PhysicsRowKind.STEP)
        live = logged_run["frames"]
        assert len(live) == len(steps) > 100
        replayed = dict(KitchenPhysicsReplay.frames(reader=reader))
        mismatched = [
            index
            for index, frame in zip(steps, live, strict=True)
            if not np.array_equal(replayed[index], frame)
        ]
        assert not mismatched, f"{len(mismatched)}/{len(steps)} frames differ"
        # The robot really moved: a replay of a frozen scene would pass trivially.
        assert len({frame.tobytes() for frame in live}) > len(live) // 2

    def test_human_teleport_and_every_boundary_are_logged(self, *, logged_run) -> None:
        reader = KitchenPhysicsLogReader(path=logged_run["path"])
        kinds = reader.rows["kind"].tolist()
        assert kinds[0] == PhysicsRowKind.SCENE_START
        assert kinds.count(PhysicsRowKind.TELEPORT) == 1
        assert [info.boundary for info in reader.snapshots] == [
            "scene_start",
            "robot",
            "robot",
            "human",
        ]
        assert reader.snapshots[1].action == PICK.tolist()
        assert reader.snapshots[3].destination == "recover:cube_control"
        for info in reader.snapshots:
            assert reader.rows["sim_step"][info.row - 1] == info.sim_step
        # Human handling is not counted against the robot's motor-step budget.
        human = slice(reader.snapshots[2].row, reader.snapshots[3].row)
        assert not reader.rows["counted"][human].any()

    def test_restoring_a_boundary_and_re_executing_reproduces_the_next(self, *, logged_run) -> None:
        from hitl_pmp.environments.kitchen_recycling3d.environment import (
            KitchenRecyclingEnvironment,
        )

        reader = KitchenPhysicsLogReader(path=logged_run["path"])
        env = KitchenRecyclingEnvironment(config=logged_run["config"], seed=3, scene_bg=True)
        reproduced = []
        try:
            # scene start -> pick -> toss -> human recovery: each from the one before.
            for index in range(len(reader.snapshots) - 1):
                env.restore(snapshot=reader.snapshot(index=index))
                robot_env = env.simulator().scene._robot_env
                assert np.shares_memory(robot_env.qpos["arm"], env.simulator().data.qpos)
                following = reader.snapshots[index + 1]
                if following.boundary == "robot":
                    env.take_action(action=np.array(following.action))
                else:
                    env.reset_movables(destination=following.destination)
                reproduced.append((env.snapshot(), reader.snapshot(index=index + 1)))
        finally:
            env.close()
        assert len(reproduced) == 3
        for again, logged in reproduced:
            np.testing.assert_array_equal(
                again["simulator"]["physics"], logged["simulator"]["physics"]
            )
            assert again["simulator"]["steps"] == logged["simulator"]["steps"]
            assert again["simulator"]["episode"] == logged["simulator"]["episode"]
            assert again["skills_taken"] == logged["skills_taken"]
            assert again["blocked"] == logged["blocked"]

    def test_a_skill_that_raises_still_leaves_a_snapshot_of_the_failure(
        self, *, tmp_path: Path
    ) -> None:
        from hitl_pmp.environments.kitchen_recycling3d.domain import KitchenConfig
        from hitl_pmp.environments.kitchen_recycling3d.environment import (
            KitchenRecyclingEnvironment,
        )

        class Crash(Exception):
            pass

        counter = {"steps": 0}

        def after() -> None:
            counter["steps"] += 1
            if counter["steps"] == 40:
                raise Crash

        cube = KitchenConfig().object(name="cube_control")
        config = KitchenConfig(objects=(cube,), required_objects=("cube_control",))
        path = tmp_path / KitchenPhysicsLogWriter.FILENAME
        env = KitchenRecyclingEnvironment(config=config, seed=3)
        env.attach_physics_log(writer=KitchenPhysicsLogWriter(path=path))
        try:
            env.hard_reset()
            env.set_control_step_observers(before=None, after=after)
            with pytest.raises(Crash):
                env.take_action(action=PICK)
        finally:
            env.close()
        reader = KitchenPhysicsLogReader(path=path)
        failure = reader.snapshots[-1]
        assert failure.exception == "Crash"
        assert failure.row == len(reader.rows)
        assert reader.rows["counted"].sum() == 40


ARGV = shlex.split(
    "--env kitchen_recycling3d --method ees --seed 0 --practice-step-budget 200 "
    "--measurement-interval-steps 100000 --evaluation-control-steps 60 --num-test-tasks 1 "
    "--no-initial-measurement --max-steps-per-interaction 20 --practice-reset-policy never "
    "--stop-after-perfect-evaluations 0 --no-early-stop --defer-rendering --no-scene-bg "
    "--human-reset --no-ees-reset-gate --exploration-epsilon 0.5 --goal-pursuit-horizon 0 "
    "--sampler-max-train-iters 50 --competence-sharing grounded --practice-groundings all "
    "--ees-score-human-skills"
)
WALL_CLOCK_FIELDS = ("timestamp", "elapsed_seconds")


def _without_wall_clock(*, path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [{k: v for k, v in row.items() if k not in WALL_CLOCK_FIELDS} for row in rows]


@needs_simulator
def test_physics_logging_leaves_stats_and_recording_unchanged(*, tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    config = repo / "scripts" / "kitchen_recycling" / "experiment-config.json"
    costs = repo / "scripts" / "kitchen_recycling" / "costs.json"
    outputs = {}
    for name, flag in (("on", "--kitchen-physics-log"), ("off", "--no-kitchen-physics-log")):
        outputs[name] = tmp_path / name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "hitl_pmp.cli",
                *ARGV,
                "--kitchen-config",
                str(config),
                "--practice-cost-config",
                str(costs),
                flag,
                "--output-dir",
                str(outputs[name]),
            ],
            check=True,
            cwd=repo,
            capture_output=True,
        )
    on, off = outputs["on"], outputs["off"]
    assert (on / "stats.json").read_bytes() == (off / "stats.json").read_bytes()
    for recording in ("recording.jsonl", "evaluations/0000/recording.jsonl"):
        assert _without_wall_clock(path=on / recording) == _without_wall_clock(path=off / recording)
    assert not (off / KitchenPhysicsLogWriter.FILENAME).exists()
    practice = KitchenPhysicsLogReader(path=on / KitchenPhysicsLogWriter.FILENAME)
    assert practice.rows["counted"].sum() >= 200
    evaluation = KitchenPhysicsLogReader(
        path=on / "evaluations" / "0000" / KitchenPhysicsLogWriter.FILENAME
    )
    assert evaluation.rows["counted"].sum() >= 60
