"""The always-ask wrapper's forced full reset, as the belief-space model sees it."""

from pydantic import BaseModel, ConfigDict

from hitl_pmp.core.problem.tasks.types import GroundAtom


class ForcedStartReset(BaseModel):
    """After every skill with continuous parameters the human resets the scene to a
    freshly sampled start. A single symbolic destination: every sampled start abstracts
    to the same atoms on the domains that use it, so the destination distribution is
    one point at the model's level.

    No price: the planner sees the reset as free (Josh, 2026-12-01), so always-ask's
    choices do not move with the human-reset cost. The real reset is still charged."""

    model_config = ConfigDict(frozen=True)

    start_atoms: frozenset[GroundAtom]
