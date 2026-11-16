from hitl_pmp.core.problem.tasks.tasks import Tasks
from hitl_pmp.core.problem.tasks.types import Goal, GroundAtom, Task

from .environment import CleanupEnvironment
from .predicates import CleanupPredicates


class CleanupTasks(Tasks):
    """One task: the table cleared, into any drawer. Which drawer is in the state
    (`InTop`/`InMiddle`/`InBottom`), so the reward can depend on it."""

    env: CleanupEnvironment

    def goal(self) -> Goal:
        return Goal(
            atoms=frozenset({
                GroundAtom(
                    predicate=CleanupPredicates.get(name="Cleared"), objects=(self.env.robot,)
                )
            })
        )

    def build_task(self) -> Task:
        return Task(initial_state=self.env.initial_state(), goal=self.goal())

    def sample_train_task(self) -> Task:
        return self.build_task()

    def sample_test_task(self) -> Task:
        return self.build_task()

    def sample_reset_start_task(self) -> Task:
        return self.build_task()

    def sample_train_task_in_place(self) -> Task:
        return Task(initial_state=self.env.get_current_state(), goal=self.goal())
