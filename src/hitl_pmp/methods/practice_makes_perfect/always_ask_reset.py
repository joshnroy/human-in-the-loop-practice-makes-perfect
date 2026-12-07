"""The always-ask reset: a full human reset forced after every attempt at a skill with
continuous parameters, whenever the robot cannot plan to the goal on its own, and after
every practice session that was only a STOP.

A wrapper, not a planner. The method's own planner (EES, expectimax or determinized A*)
still chooses every robot action and learns from every outcome; this rule only inserts
a reset at three moments:

1. **Parameterized skill.** After the robot executes any skill with continuous
   parameters (`param_dim > 0`), whether it succeeded or failed. Read off the skill
   definitions, so no domain lists its trigger skills: on Tossing3D it is the toss, on
   SweepOffShelf3D the sweep.
2. **Stranded.** Whenever the goal is unreachable using the robot's own skills (no plan
   with no human reset offered). There is no cap: a reset that does not cure the
   stranding fires again on the next step, and each re-fire is logged with its run
   length so the need for a cap can be judged.
3. **STOP-only session.** After a practice session whose only act was a STOP, unless
   `after_stop_only_session` is off. The
   session is over, so the step protocol executes this one at the session's end
   (`EesMethod.stop_only_session_reset`); the session stays STOP-only, so it still
   counts toward `repeated_stop`.

Optionally, a fourth: **failed skill.** After a skill named in `failure_trigger_skills`
fails (its promised effects did not come true). On 3D Sweeping a failed gather leaves
the rack needing a reset that the robot could otherwise buy only with its own
`robot_reset`, while a successful one must go on to sweep5 (Josh, 2026-12-01).

The reset is the human *full* reset to a freshly sampled start state
(`HumanStartResetRequested`), priced by the practice-cost file's
`reset_to_sampled_start`, or by an explicit price when no costs file is configured.
"""

import logging

from pydantic import BaseModel, Field, PrivateAttr

from hitl_pmp.core.method.types import GroundSkill
from hitl_pmp.core.problem.human.types import (
    SAMPLED_START_RESET_DESTINATION,
    SAMPLED_START_RESET_SKILL_NAME,
)

logger = logging.getLogger(__name__)

PARAMETERIZED_SKILL = "parameterized_skill"
STRANDED = "stranded"
STOP_ONLY_SESSION = "stop_only_session"
FAILED_SKILL = "failed_skill"


class AlwaysAskReset(BaseModel):
    """Owes one reset after each parameterized-skill execution, and counts what it
    forced. A method holding one calls `observe_dispatch` for every robot skill it
    dispatches while practising, `take_owed` at the top of every practice step (after the
    previous skill's outcome was observed), and `record_forced` when it asks."""

    # An explicit price, used only when no practice-cost file prices the reset by name.
    cost: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    # When named, only these parameterized skills owe a reset (3D Sweeping: the sweeps,
    # not gather, whose reset would undo it before sweep5; Josh 2026-11-23).
    trigger_skills: frozenset[str] | None = None
    # These skills owe a reset only when they fail (3D Sweeping: gather; Josh,
    # 2026-12-01). None: no skill does.
    failure_trigger_skills: frozenset[str] | None = None
    # Trigger 3. Off, a STOP-only session owes nothing and the wrapper asks once per
    # parameterized attempt: the Tossing v13h always-ask runs (Josh, 14 Nov 2026), where
    # this trigger drove ~216 extra resets per run after STOP-only sessions.
    after_stop_only_session: bool = True
    # The human reset forced, by the name it is charged under: the full reset by
    # default; a domain that cannot re-sample its scene mid-practice names its own
    # (pouring's human_bulk_pour_back, Josh 2026-11-20), requested under that name.
    skill: str = SAMPLED_START_RESET_SKILL_NAME

    _owed: str | None = PrivateAttr(default=None)
    _awaiting_outcome: bool = PrivateAttr(default=False)
    _skill_attempts: int = PrivateAttr(default=0)
    _forced: dict[str, int] = PrivateAttr(default_factory=dict)
    _stranded_run: int = PrivateAttr(default=0)
    _longest_stranded_run: int = PrivateAttr(default=0)
    _events: list[dict[str, object]] = PrivateAttr(default_factory=list)

    def destination(self) -> str:
        """The reset destination the forced reset is requested under."""
        if self.skill == SAMPLED_START_RESET_SKILL_NAME:
            return SAMPLED_START_RESET_DESTINATION
        return self.skill

    @staticmethod
    def triggers(*, ground_skill: GroundSkill) -> bool:
        """Whether executing this skill owes a reset: it has continuous parameters."""
        return ground_skill.skill.param_dim > 0

    @property
    def owed(self) -> bool:
        return self._owed is not None

    @property
    def skill_attempts(self) -> int:
        return self._skill_attempts

    @property
    def forced(self) -> dict[str, int]:
        return dict(self._forced)

    @property
    def longest_stranded_run(self) -> int:
        return self._longest_stranded_run

    @property
    def events(self) -> list[dict[str, object]]:
        return list(self._events)

    def observe_dispatch(self, *, ground_skill: GroundSkill) -> None:
        if AlwaysAskReset.triggers(ground_skill=ground_skill) and (
            self.trigger_skills is None or ground_skill.skill.name in self.trigger_skills
        ):
            self._skill_attempts += 1
            self._owed = PARAMETERIZED_SKILL
        self._awaiting_outcome = (
            self.failure_trigger_skills is not None
            and ground_skill.skill.name in self.failure_trigger_skills
        )
        # A robot skill ran, so any run of back-to-back stranded resets is over.
        self._stranded_run = 0

    def observe_outcome(self, *, ground_skill: GroundSkill, success: bool) -> None:
        """The outcome of the skill last dispatched: a failed failure-trigger skill
        owes a reset."""
        awaiting, self._awaiting_outcome = self._awaiting_outcome, False
        if (
            awaiting
            and not success
            and self.failure_trigger_skills is not None
            and ground_skill.skill.name in self.failure_trigger_skills
            and self._owed is None
        ):
            self._owed = FAILED_SKILL

    def take_owed(self) -> str | None:
        """The reason a reset is owed, if one is, and clear it."""
        owed, self._owed = self._owed, None
        return owed

    def record_forced(self, *, reason: str) -> int:
        """Count a forced reset; returns how many stranded resets have now fired in a
        row (0 for a parameterized-skill reset)."""
        self._forced[reason] = self._forced.get(reason, 0) + 1
        if reason == STRANDED:
            self._stranded_run += 1
            self._longest_stranded_run = max(self._longest_stranded_run, self._stranded_run)
            if self._stranded_run > 1:
                logger.info(
                    "always-ask reset: stranded again after a reset (%d in a row)",
                    self._stranded_run,
                )
        else:
            self._stranded_run = 0
        consecutive = self._stranded_run if reason == STRANDED else 0
        self._events.append({"reason": reason, "consecutive_stranded": consecutive})
        return consecutive
