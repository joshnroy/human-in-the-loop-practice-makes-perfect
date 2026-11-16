from functools import lru_cache

from hitl_pmp.core.method.types import LiftedAtom, Skill, Variable

from .environment import DRAWERS, HUMAN_RESET, PARAM_DIM, PICK, CleanupEnvironment
from .predicates import PREDICATE_FEATURES, CleanupPredicates


class CleanupSkills:
    """The operators `CleanupEnvironment.preconditions_hold` and `successor` execute."""

    @staticmethod
    def build(
        *,
        name: str,
        pre: tuple[str, ...],
        add: tuple[str, ...],
        delete: tuple[str, ...],
        param_dim: int = PARAM_DIM,
    ) -> Skill:
        robot = Variable(name="robot", type=CleanupEnvironment.robot_type)

        def atoms(*, names: tuple[str, ...]) -> frozenset[LiftedAtom]:
            return frozenset(
                LiftedAtom(predicate=CleanupPredicates.get(name=n), variables=(robot,))
                for n in names
            )

        return Skill(
            name=name,
            parameters=(robot,),
            preconditions=atoms(names=pre),
            add_effects=atoms(names=add),
            delete_effects=atoms(names=delete),
            param_dim=param_dim,
        )

    @staticmethod
    @lru_cache(maxsize=1)
    def all() -> tuple[Skill, ...]:
        """The robot's skills, in the environment's action-id order."""
        places = tuple(
            CleanupSkills.build(
                name=f"Place{d}",
                pre=("Holding", f"{d}Open", *(f"{a}Closed" for a in DRAWERS[:i])),
                add=(f"In{d}", "Cleared", "HandEmpty"),
                delete=("Holding",),
            )
            for i, d in enumerate(DRAWERS)
        )
        closes = tuple(
            CleanupSkills.build(
                name=f"Close{d}",
                pre=("HandEmpty", f"{d}Open"),
                add=(f"{d}Closed",),
                delete=(f"{d}Open",),
            )
            for d in DRAWERS
        )
        opens = tuple(
            CleanupSkills.build(
                name=f"Open{d}",
                pre=("HandEmpty", f"{d}Closed"),
                add=(f"{d}Open",),
                delete=(f"{d}Closed",),
            )
            for d in DRAWERS
        )
        pick = CleanupSkills.build(
            name=PICK,
            pre=("HandEmpty", "OnTable"),
            add=("Holding",),
            delete=("HandEmpty", "OnTable"),
        )
        return (pick, *places, *closes, *opens)

    @staticmethod
    @lru_cache(maxsize=1)
    def human_reset() -> Skill:
        """The human puts the cube back on the table and opens every drawer."""
        initial = ("HandEmpty", "OnTable", *(f"{d}Open" for d in DRAWERS))
        return CleanupSkills.build(
            name=HUMAN_RESET,
            pre=("HandEmpty",),
            add=initial,
            delete=tuple(name for name in PREDICATE_FEATURES if name not in initial),
            param_dim=0,
        )
