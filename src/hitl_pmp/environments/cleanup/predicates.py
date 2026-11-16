from functools import lru_cache

from hitl_pmp.core.problem.environment.types import Object, State
from hitl_pmp.core.problem.tasks.types import Predicate

from .environment import DRAWERS, CleanupEnvironment

# Predicate name -> (state feature, whether it holds when the feature is set).
PREDICATE_FEATURES: dict[str, tuple[str, bool]] = {
    **{f"{d}Open": (f"{d.lower()}_open", True) for d in DRAWERS},
    **{f"{d}Closed": (f"{d.lower()}_open", False) for d in DRAWERS},
    "HandEmpty": ("hand_empty", True),
    "Holding": ("holding", True),
    "OnTable": ("on_table", True),
    **{f"In{d}": (f"in_{d.lower()}", True) for d in DRAWERS},
    "Cleared": ("cleared", True),
}


class CleanupPredicates:
    """One unary predicate per flag, and a `Closed` predicate per drawer so a skill
    can require a drawer above it to be shut."""

    @staticmethod
    def holds(
        *, state: State, objects: tuple[Object, ...], feature_name: str, when_set: bool
    ) -> bool:
        return bool(state.get(obj=objects[0], feature_name=feature_name)) == when_set

    @staticmethod
    def make(*, name: str, feature_name: str, when_set: bool) -> Predicate:
        return Predicate(
            name=name,
            types=(CleanupEnvironment.robot_type,),
            holds=lambda state, objects: CleanupPredicates.holds(
                state=state, objects=objects, feature_name=feature_name, when_set=when_set
            ),
        )

    @staticmethod
    @lru_cache(maxsize=1)
    def all() -> tuple[Predicate, ...]:
        return tuple(
            CleanupPredicates.make(name=name, feature_name=feature, when_set=when_set)
            for name, (feature, when_set) in PREDICATE_FEATURES.items()
        )

    @staticmethod
    def get(*, name: str) -> Predicate:
        return next(p for p in CleanupPredicates.all() if p.name == name)
