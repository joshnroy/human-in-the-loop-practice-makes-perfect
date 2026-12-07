"""A histogram filter over one skill's cost: the same discretized Bayes filter the
competence belief uses, applied to cost, with a flat prior and Gaussian observation
noise (Josh, 2 Dec 2026).

With a flat prior the posterior over the grid is a discretized Gaussian centred on the
sample mean with standard deviation SIGMA / sqrt(n), so its mean is the running mean
the planner priced skills by before, independent of SIGMA, while that deviation stays
above the grid step and the costs stay well inside the support. The support is wide
enough for every cost in use (Table I's c = 100 included); before the first
observation the flat prior's mean, 0, is the price."""

from __future__ import annotations

from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

GRID: Final = np.linspace(-200.0, 200.0, 40_001)


class HistogramCostBelief(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    SIGMA: ClassVar[float] = 1.0
    log_weights: np.ndarray
    observations: int = Field(default=0, ge=0)

    @classmethod
    def flat(cls) -> Self:
        return cls(log_weights=np.full(len(GRID), -np.log(len(GRID))))

    def condition(self, *, observed_cost: float) -> Self:
        if not observed_cost >= 0.0:
            raise ValueError(f"a cost is never negative, got {observed_cost}")
        log_weights = self.log_weights - 0.5 * ((observed_cost - GRID) / self.SIGMA) ** 2
        return type(self)(
            log_weights=log_weights - np.logaddexp.reduce(log_weights),
            observations=self.observations + 1,
        )

    def price(self) -> float:
        """The posterior mean, floored at 0: the support reaches below 0 so the mean of
        costs near 0 is not biased upward by a truncated grid. The flat prior's mean is
        0 by symmetry; summing 40,001 terms would leave it at about 1e-14."""
        if self.observations == 0:
            return 0.0
        return max(0.0, float(np.exp(self.log_weights) @ GRID))
