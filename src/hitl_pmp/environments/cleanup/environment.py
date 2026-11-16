"""Cleanup (Vats et al., Deliberate Practice, Sec. 5): clear a table into one of three
drawers. No physics: each skill's outcome is whether its noisy executed parameters land
in a hidden success box."""

from collections.abc import Callable
from typing import ClassVar

import numpy as np
from gymnasium.spaces import Box
from pydantic import Field, PrivateAttr

from hitl_pmp.core.problem.environment.environment import Environment
from hitl_pmp.core.problem.environment.types import Action, Object, State, Type

DRAWERS = ("Top", "Middle", "Bottom")
PICK = "Pick"
HUMAN_RESET = "human_reset"
# A robot skill's id is its index here.
ROBOT_SKILL_NAMES = (
    PICK,
    *(f"Place{d}" for d in DRAWERS),
    *(f"Close{d}" for d in DRAWERS),
    *(f"Open{d}" for d in DRAWERS),
)
PARAM_DIM = 2
NOOP_ID = -1.0
# Where each skill's success box sits in its unit parameter square: a property of the
# environment, fixed across run seeds, drawn once from this seed.
SUCCESS_BOX_SEED = 20261115
FEATURES = (
    "top_open",
    "middle_open",
    "bottom_open",
    "hand_empty",
    "holding",
    "on_table",
    "in_top",
    "in_middle",
    "in_bottom",
    "cleared",
)


class CleanupEnvironment(Environment):
    """One cube on a table and a cabinet of three drawers, all open at the start. An
    open drawer blocks the one below it, so placing into a drawer needs every drawer
    above it closed first: the top drawer is two skills away (Pick, PlaceTop), the
    middle three and the bottom four.

    Every robot skill takes two parameters in [0, 1]. It succeeds when its preconditions
    hold and the parameters, after Gaussian execution noise (`noise_std` per axis), lie
    in the skill's success box: `box_half_width` either side of a centre drawn once per
    skill (`SUCCESS_BOX_SEED`). Every skill has the same box size and noise, so a skill
    differs from another only in where its box is. A failed skill changes nothing.

    Learning is not scripted: what improves is the method's learned sampler, which
    must find each box from the outcomes of its own draws."""

    box_half_width: float = Field(default=0.25, gt=0.0, le=0.5)
    noise_std: float = Field(default=0.1, ge=0.0)
    top_reward: float = Field(default=1.0, gt=0.0)
    middle_reward: float = Field(default=2.0, gt=0.0)
    bottom_reward: float = Field(default=4.0, gt=0.0)
    seed: int = 0
    last_error: str | None = None
    last_success: bool | None = None

    robot_type: ClassVar[Type] = Type(name="robot", feature_names=FEATURES)
    robot: ClassVar[Object] = Object(name="robot", type=robot_type)
    action_space: ClassVar[Box] = Box(
        low=np.array([NOOP_ID, 0.0, 0.0]),
        high=np.array([len(ROBOT_SKILL_NAMES) - 1, 1.0, 1.0]),
    )

    _rng: np.random.Generator = PrivateAttr()
    _before: Callable[[], None] | None = PrivateAttr(default=None)
    _after: Callable[[], None] | None = PrivateAttr(default=None)

    def model_post_init(self, __context: object) -> None:
        self._rng = np.random.default_rng(self.seed)

    @staticmethod
    def box_centres(*, half_width: float) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(SUCCESS_BOX_SEED)
        return {
            name: rng.uniform(half_width, 1.0 - half_width, size=PARAM_DIM)
            for name in ROBOT_SKILL_NAMES
        }

    def in_box(self, *, skill: str, params: np.ndarray) -> bool:
        centre = self.box_centres(half_width=self.box_half_width)[skill]
        return bool(np.all(np.abs(np.asarray(params) - centre) <= self.box_half_width))

    def initial_state(self) -> State:
        return self.build_state(
            top_open=True, middle_open=True, bottom_open=True, hand_empty=True, on_table=True
        )

    def build_state(self, **flags: bool) -> State:
        unknown = set(flags) - set(FEATURES)
        if unknown:
            raise ValueError(f"Unknown Cleanup features: {sorted(unknown)}")
        return State(
            data={self.robot: np.array([float(flags.get(name, False)) for name in FEATURES])}
        )

    def flags(self) -> dict[str, bool]:
        values = self.get_current_state()[self.robot]
        return {name: bool(v) for name, v in zip(FEATURES, values, strict=True)}

    def action_for(self, *, skill: str, params: np.ndarray) -> Action:
        if skill not in ROBOT_SKILL_NAMES:
            raise ValueError(f"Unknown skill: {skill}")
        values = np.asarray(params, dtype=float)
        if values.shape != (PARAM_DIM,):
            raise ValueError(f"{skill} takes {PARAM_DIM} parameters, got {values.shape}")
        return np.array([float(ROBOT_SKILL_NAMES.index(skill)), *values])

    @staticmethod
    def preconditions_hold(*, skill: str, flags: dict[str, bool]) -> bool:
        if skill == PICK:
            return flags["hand_empty"] and flags["on_table"]
        kind, drawer = (
            ("Place", skill[5:])
            if skill.startswith("Place")
            else ("Close", skill[5:])
            if skill.startswith("Close")
            else ("Open", skill[4:])
        )
        is_open = flags[f"{drawer.lower()}_open"]
        if kind == "Close":
            return flags["hand_empty"] and is_open
        if kind == "Open":
            return flags["hand_empty"] and not is_open
        above = DRAWERS[: DRAWERS.index(drawer)]
        return flags["holding"] and is_open and not any(flags[f"{d.lower()}_open"] for d in above)

    @staticmethod
    def successor(*, skill: str, flags: dict[str, bool]) -> dict[str, bool]:
        after = dict(flags)
        if skill == PICK:
            after.update(holding=True, hand_empty=False, on_table=False)
        elif skill.startswith("Place"):
            after.update({
                "holding": False,
                "hand_empty": True,
                "cleared": True,
                f"in_{skill[5:].lower()}": True,
            })
        elif skill.startswith("Close"):
            after[f"{skill[5:].lower()}_open"] = False
        else:
            after[f"{skill[4:].lower()}_open"] = True
        return after

    def set_control_step_observers(
        self, *, before: Callable[[], None] | None, after: Callable[[], None] | None
    ) -> None:
        self._before, self._after = before, after

    def take_action(self, *, action: Action) -> State:
        skill_id = int(round(float(action[0])))
        if skill_id == int(NOOP_ID):
            return self.get_current_state()
        skill = ROBOT_SKILL_NAMES[skill_id]
        # A step the budget refuses raises here, before anything has changed.
        if self._before is not None:
            self._before()
        self.last_error, self.last_success = None, False
        flags = self.flags()
        if not self.preconditions_hold(skill=skill, flags=flags):
            self.last_error = f"{skill}: preconditions do not hold"
        else:
            executed = np.asarray(action[1:], dtype=float) + self._rng.normal(
                0.0, self.noise_std, size=PARAM_DIM
            )
            if self.in_box(skill=skill, params=executed):
                self.last_success = True
                self.set_state(state=self.build_state(**self.successor(skill=skill, flags=flags)))
            else:
                self.last_error = f"{skill}: attempt failed"
        if self._after is not None:
            self._after()
        return self.get_current_state()

    def reset_movables(self, *, destination: str | None = None) -> bool:
        """The human's reset: cube back on the table, every drawer open."""
        if destination != HUMAN_RESET or not self.flags()["hand_empty"]:
            return False
        self.set_state(state=self.initial_state())
        return True

    def get_valid_actions(self) -> list[Action]:
        return [
            self.action_for(skill=skill, params=np.full(PARAM_DIM, 0.5))
            for skill in ROBOT_SKILL_NAMES
        ]

    def noop_action(self) -> Action:
        return np.array([NOOP_ID, 0.0, 0.0])

    def hard_reset(self) -> None:
        self.set_state(state=self.initial_state())
