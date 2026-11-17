"""`--two-routes`: the measured facts the two routes turn on.

Gathered is measured: every dumpling still on the rack lies, footprint and all, inside
the band the final sweep's blade covers, centred on the plate's centre line. A layout
can start that way, with no Gather run. Which route served the food is not in the
scene, so the environment remembers it from the sweep that served (`ServedBySweep3`,
`ServedByChain`); a sweep serves when any food reached the plate. A plain sweep drags
the dumplings outside its blade's band off the rack's front corners onto the counter
(measured 2026-11-17), so a spill does not undo what reached the plate.
"""

from collections.abc import Sequence

import numpy as np

from hitl_pmp.core.problem.tasks.types import Predicate

from .predicates import RackServing3DAtoms
from .semantics import FoodLocation

GATHERED = RackServing3DAtoms.predicate(name="Gathered", types=())
SERVED = RackServing3DAtoms.predicate(name="Served", types=())
SERVED_BY_SWEEP3 = RackServing3DAtoms.predicate(name="ServedBySweep3", types=())
SERVED_BY_CHAIN = RackServing3DAtoms.predicate(name="ServedByChain", types=())
ROUTE_PREDICATES: tuple[Predicate, ...] = (GATHERED, SERVED, SERVED_BY_SWEEP3, SERVED_BY_CHAIN)
SWEEP_ROUTES = {"Sweep3": SERVED_BY_SWEEP3.name, "Sweep5": SERVED_BY_CHAIN.name}


class RackRoutes:
    @staticmethod
    def gathered(
        *, on_rack_corners: Sequence[np.ndarray], center_y: float, blade_width: float
    ) -> bool:
        """Some food is on the rack, and all of it is inside the blade's band."""
        if not on_rack_corners:
            return False
        half = blade_width / 2
        return all(
            float(np.max(np.abs(np.asarray(corners)[:, 1] - center_y))) <= half
            for corners in on_rack_corners
        )

    @staticmethod
    def served(*, locations: Sequence[FoodLocation | None]) -> bool:
        """At least one dumpling on the plate, wherever the rest are."""
        return "OnTray" in locations
