"""The always-ask wrapper's forced full reset, as the belief-space model sees it."""

from pydantic import BaseModel, ConfigDict

from hitl_pmp.core.method.types import Skill
from hitl_pmp.core.problem.tasks.types import GroundAtom


class ForcedStartReset(BaseModel):
    """After every skill with continuous parameters -- or, when `trigger_skills` names
    some, after those alone, as the wrapper does -- the human resets the scene to a
    freshly sampled start. A single symbolic destination: every sampled start abstracts
    to the same atoms on the domains that use it, so the destination distribution is
    one point at the model's level.

    No price: the planner sees the reset as free (Josh, 2026-12-01), so always-ask's
    choices do not move with the human-reset cost. The real reset is still charged."""

    model_config = ConfigDict(frozen=True)

    start_atoms: frozenset[GroundAtom]
    trigger_skills: frozenset[str] | None = None
    # Followed by the reset only in their failure branches, mirroring
    # `AlwaysAskReset.observe_outcome` (3D Sweeping's gather; Josh, 2026-12-01).
    failure_trigger_skills: frozenset[str] | None = None

    def follows(self, *, skill: Skill) -> bool:
        """Whether the reset follows an execution of `skill`, mirroring
        `AlwaysAskReset.observe_dispatch`."""
        return skill.param_dim > 0 and (
            self.trigger_skills is None or skill.name in self.trigger_skills
        )

    def follows_failure(self, *, skill: Skill) -> bool:
        """Whether the reset follows a failed execution of `skill`."""
        return self.failure_trigger_skills is not None and skill.name in self.failure_trigger_skills
