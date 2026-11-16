"""CMA-ES as a skill's parameter learner: the Deliberate Practice paper's inner loop
(Vats et al., Sec. 4 and App.), an opt-in alternative to the learned sampler.

Each practice try of a skill evaluates one candidate drawn from the search
distribution N(mean, sigma^2 C); its binary outcome is the candidate's fitness. Every
`population` tries are one generation: the better half (ties broken at random)
updates the mean, step size and covariance by the standard (mu/mu_w, lambda) rules
(Hansen, "The CMA Evolution Strategy: A Tutorial", 2016, Table 1). A deployed or
otherwise non-exploring execution runs the current mean.

The paper reports N = 6 candidates per iteration and a Gaussian prior with a mean and
diagonal covariance, but not their values. Here the starting mean is drawn uniformly
in the unit box once per (seed, skill), and the starting covariance is
`initial_sigma`^2 times the identity. Candidates are clipped to the unit box, which
the parameter spaces this is used with are. The candidates a caller passes in are
ignored: CMA-ES proposes its own."""

import math

import numpy as np
from pydantic import PrivateAttr

from .wrapped_sampler import LearnedSkillSampler, SamplerChoice


class CmaesSkillSampler(LearnedSkillSampler):
    population: int = 6
    initial_sigma: float = 0.3

    _mean: np.ndarray = PrivateAttr()
    _sigma: float = PrivateAttr()
    _cov: np.ndarray = PrivateAttr()
    _path_c: np.ndarray = PrivateAttr()
    _path_sigma: np.ndarray = PrivateAttr()
    _generation: int = PrivateAttr(default=0)
    _batch: list[tuple[np.ndarray, bool]] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context: object) -> None:
        super().model_post_init(__context)
        # Its own stream, so the starting mean does not depend on how many draws the
        # shared `_rng` has made.
        start = np.random.default_rng([self.seed, *self.skill_name.encode()])
        self._mean = start.uniform(0.0, 1.0, size=self.param_dim)
        self._sigma = self.initial_sigma
        self._cov = np.eye(self.param_dim)
        self._path_c = np.zeros(self.param_dim)
        self._path_sigma = np.zeros(self.param_dim)

    @property
    def mean(self) -> np.ndarray:
        return self._mean.copy()

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def is_fitted(self) -> bool:
        return self._generation > 0

    def weights(self) -> np.ndarray:
        mu = self.population // 2
        raw = math.log((self.population + 1) / 2) - np.log(np.arange(1, mu + 1))
        return raw / raw.sum()

    def observe(self, *, sampler_input: list[float], success: bool) -> None:
        super().observe(sampler_input=sampler_input, success=success)
        params = np.asarray(sampler_input[-self.param_dim :], dtype=float)
        self._batch.append((params, bool(success)))
        if len(self._batch) >= self.population:
            self.update()

    def fit(self) -> None:
        """A generation is updated as soon as its last candidate is observed."""

    def score_inputs(self, *, sampler_inputs: list[list[float]]) -> list[float]:
        return [0.5] * len(sampler_inputs)

    def update(self) -> None:
        n = self.param_dim
        weights = self.weights()
        mu = len(weights)
        mu_eff = 1.0 / float(np.sum(weights**2))
        c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
        d_sigma = 1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma
        c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
        c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
        chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

        batch, self._batch = self._batch[: self.population], self._batch[self.population :]
        tiebreak = self._rng.random(len(batch))
        order = sorted(range(len(batch)), key=lambda i: (not batch[i][1], tiebreak[i]))
        ys = np.array([(batch[i][0] - self._mean) / self._sigma for i in order[:mu]])
        y_w = weights @ ys
        self._mean = self._mean + self._sigma * y_w

        eigenvalues, eigenvectors = np.linalg.eigh(self._cov)
        inv_sqrt = (
            eigenvectors @ np.diag(1 / np.sqrt(np.maximum(eigenvalues, 1e-20))) @ eigenvectors.T
        )
        self._path_sigma = (1 - c_sigma) * self._path_sigma + math.sqrt(
            c_sigma * (2 - c_sigma) * mu_eff
        ) * (inv_sqrt @ y_w)
        self._generation += 1
        norm = float(np.linalg.norm(self._path_sigma))
        h_sigma = (
            norm / math.sqrt(1 - (1 - c_sigma) ** (2 * self._generation))
            < (1.4 + 2 / (n + 1)) * chi_n
        )
        self._path_c = (1 - c_c) * self._path_c + h_sigma * math.sqrt(
            c_c * (2 - c_c) * mu_eff
        ) * y_w
        rank_mu = sum(w * np.outer(y, y) for w, y in zip(weights, ys, strict=True))
        delta = (1 - h_sigma) * c_c * (2 - c_c)
        self._cov = (
            (1 - c_1 - c_mu) * self._cov
            + c_1 * (np.outer(self._path_c, self._path_c) + delta * self._cov)
            + c_mu * rank_mu
        )
        self._sigma *= math.exp((c_sigma / d_sigma) * (norm / chi_n - 1))

    def sample(
        self,
        *,
        sampler_inputs: list[list[float]],
        candidates: list[np.ndarray],
        explore: bool,
        break_ties_among_best: bool = False,
    ) -> SamplerChoice:
        """A fresh candidate from the search distribution when exploring, the mean
        otherwise. The caller's candidates and rows are not used."""
        del sampler_inputs, candidates, break_ties_among_best
        if explore:
            eigenvalues, eigenvectors = np.linalg.eigh(self._cov)
            draw = eigenvectors @ (
                np.sqrt(np.maximum(eigenvalues, 0.0)) * self._rng.standard_normal(self.param_dim)
            )
            params = np.clip(self._mean + self._sigma * draw, 0.0, 1.0)
        else:
            params = np.clip(self._mean, 0.0, 1.0)
        return SamplerChoice(params=params, was_random=False, was_informed=self.is_fitted)
