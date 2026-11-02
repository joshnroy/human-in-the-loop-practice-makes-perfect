"""Renders a kitchen physics log exactly: each frame is the logged qpos, never re-simulated.

Not a ``recording.replay.ReplayRenderer``: that interface draws the flat ``PlainState``
of ``recording.jsonl``, which carries no arm joints; this one reads the physics sidecar.
"""

from collections.abc import Iterator

import numpy as np

from .domain import KitchenConfig
from .physics_log import KitchenPhysicsLogReader
from .simulator import RecyclingSimulator
from .types import PhysicsScene


class KitchenPhysicsReplay:
    @staticmethod
    def frames(
        *,
        reader: KitchenPhysicsLogReader,
        start: int | None = None,
        stop: int | None = None,
        pretty: bool | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """``(row, frame)`` for every logged row in ``[start, stop)``; ``pretty`` None
        draws each scene as it was run."""
        import mujoco

        rows = reader.rows
        simulator: RecyclingSimulator | None = None
        built: tuple[int, bool] | None = None
        try:
            for index in range(*slice(start, stop).indices(len(rows))):
                scene = reader.scenes[int(rows["scene"][index])]
                background = scene.scene_bg if pretty is None else pretty
                if built != (scene.index, background):
                    if simulator is not None:
                        simulator.close()
                    simulator = RecyclingSimulator(
                        config=KitchenConfig.model_validate(scene.config),
                        phase=scene.phase,
                        seed=scene.seed,
                        pretty=background,
                    )
                    KitchenPhysicsReplay._check_layout(simulator=simulator, scene=scene)
                    built = (scene.index, background)
                assert simulator is not None
                simulator.data.qpos[:] = rows["qpos"][index]
                mujoco.mj_forward(simulator.model, simulator.data)
                yield index, simulator.backend.render()
        finally:
            if simulator is not None:
                simulator.close()

    @staticmethod
    def _check_layout(*, simulator: RecyclingSimulator, scene: PhysicsScene) -> None:
        model = simulator.model
        names = [model.joint(index).name for index in range(model.njnt)]
        if model.nq != scene.nq or names != scene.joint_names:
            raise ValueError(
                "The rebuilt scene's joints differ from the logged ones; the log was "
                "written by a different scene or KINDER pin"
            )
