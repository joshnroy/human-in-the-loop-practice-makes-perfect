import numpy as np

from hitl_pmp.core.method.types import EpisodeTrace, Policy
from hitl_pmp.core.problem.problem import Problem
from hitl_pmp.core.problem.tasks.types import Task
from hitl_pmp.core.renderer.renderer import Renderer

from .environment import CleanupEnvironment
from .tasks import CleanupTasks

MAX_EPISODE_SKILLS = 8


class CleanupProblem(Problem):
    env: CleanupEnvironment
    tasks: CleanupTasks

    def run_task_episode(
        self, *, task: Task, policy: Policy, renderer: type[Renderer] | None = None
    ) -> tuple[bool, list[np.ndarray], EpisodeTrace]:
        """The policy's skills until the goal, a failure or a no-op: a failed skill
        ends the task, as an absorbing failure does in DP's task MDP."""
        del renderer
        state = self.reset_to_task(task=task)
        states, actions = [state], []
        for _ in range(MAX_EPISODE_SKILLS):
            labeled = policy(state)
            actions.append(labeled)
            if int(round(float(labeled.action[0]))) < 0:
                break
            state = self.env.take_action(action=labeled.action)
            states.append(state)
            if task.goal.is_satisfied(state=state) or not self.env.last_success:
                break
        return (
            task.goal.is_satisfied(state=state),
            [],
            EpisodeTrace(states=states, actions=actions),
        )
