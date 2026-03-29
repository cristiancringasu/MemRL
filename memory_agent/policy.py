"""
Memory write policy — learned via REINFORCE.

The policy is a small linear model:  π(store | features) = σ(w · x + b)
where features include novelty, study progress, memory usage, and item length.

Also implements deterministic baselines (store-all, store-none, heuristic).
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

@dataclass
class StepFeatures:
    """Features available to the write policy at each study step.

    Features are designed to be cheap to compute and informative:
    - ``novelty``: how different this item is from existing memory
    - ``step_frac``: study progress (0→1)
    - ``mem_frac``: memory usage (0→1)
    - ``item_length``: normalised token cost
    - ``has_definition``: 1.0 if item looks like a value definition (contains
      a digit), 0.0 otherwise.  Helps distinguish definitions from noise.
    """
    novelty: float        # 1 - max_sim to existing memory
    step_frac: float      # t / N
    mem_frac: float       # current_cost / (budget or expected)
    item_length: float    # normalised token cost
    has_definition: float # 1.0 if item contains a number (definition signal)

    def to_array(self) -> np.ndarray:
        return np.array(
            [self.novelty, self.step_frac, self.mem_frac,
             self.item_length, self.has_definition],
            dtype=np.float32,
        )

    @staticmethod
    def dim() -> int:
        return 5


# ---------------------------------------------------------------------------
# Abstract policy
# ---------------------------------------------------------------------------

class WritePolicy(ABC):
    """Decides whether to store a study item."""

    @abstractmethod
    def decide(self, features: StepFeatures, deterministic: bool = False) -> int:
        """Return 1 (store) or 0 (skip)."""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Deterministic baselines
# ---------------------------------------------------------------------------

class StoreAll(WritePolicy):
    """Always store."""
    def decide(self, features: StepFeatures, deterministic: bool = False) -> int:
        return 1


class StoreNone(WritePolicy):
    """Never store."""
    def decide(self, features: StepFeatures, deterministic: bool = False) -> int:
        return 0


class HeuristicNovelty(WritePolicy):
    """Store if novelty exceeds a threshold."""

    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold

    def decide(self, features: StepFeatures, deterministic: bool = False) -> int:
        return 1 if features.novelty > self.threshold else 0


class HeuristicTopN(WritePolicy):
    """Store the first *n* items only."""

    def __init__(self, n: int = 20):
        self.n = n
        self._count = 0

    def decide(self, features: StepFeatures, deterministic: bool = False) -> int:
        if self._count < self.n:
            self._count += 1
            return 1
        return 0

    def reset(self) -> None:
        self._count = 0


# ---------------------------------------------------------------------------
# Learned policy (REINFORCE)
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    x = max(min(x, 50.0), -50.0)  # clamp for numerical safety
    return 1.0 / (1.0 + math.exp(-x))


class LearnedPolicy(WritePolicy):
    """
    Linear Bernoulli policy trained with REINFORCE.

    π(a=1 | x) = σ(w·x + b)

    Parameters
    ----------
    lr : float
        Learning rate.
    entropy_coef : float
        Entropy regularisation coefficient (encourages exploration).
    """

    def __init__(self, lr: float = 0.05, entropy_coef: float = 0.01):
        dim = StepFeatures.dim()
        self.w = np.zeros(dim, dtype=np.float64)
        self.b = 0.0
        self.lr = lr
        self.entropy_coef = entropy_coef

        # Episode buffer
        self._log_probs: list[float] = []
        self._features: list[np.ndarray] = []
        self._actions: list[int] = []

        # Baseline (exponential moving average of returns)
        self._baseline: float = 0.0
        self._baseline_count: int = 0
        self._baseline_decay: float = 0.95

    # -- inference --

    def _prob_store(self, features: StepFeatures) -> float:
        x = features.to_array().astype(np.float64)
        logit = float(np.dot(self.w, x)) + self.b
        return _sigmoid(logit)

    def decide(self, features: StepFeatures, deterministic: bool = False) -> int:
        p = self._prob_store(features)
        if deterministic:
            return 1 if p >= 0.5 else 0
        # Sample
        a = 1 if np.random.random() < p else 0
        # Store for REINFORCE update
        log_p = math.log(p + 1e-8) if a == 1 else math.log(1 - p + 1e-8)
        self._log_probs.append(log_p)
        self._features.append(features.to_array().astype(np.float64))
        self._actions.append(a)
        return a

    # -- training --

    def begin_episode(self) -> None:
        """Clear episode buffers."""
        self._log_probs.clear()
        self._features.clear()
        self._actions.clear()

    def end_episode(self, reward: float) -> dict:
        """
        Update policy using REINFORCE with baseline.

        Parameters
        ----------
        reward : float
            Episode return  J = ExamScore - λ * MemoryCost

        Returns
        -------
        dict with training diagnostics.
        """
        if not self._log_probs:
            return {"grad_norm": 0.0}

        # Update baseline
        self._baseline_count += 1
        alpha = self._baseline_decay
        self._baseline = alpha * self._baseline + (1 - alpha) * reward

        advantage = reward - self._baseline

        # Compute policy gradient
        grad_w = np.zeros_like(self.w)
        grad_b = 0.0

        for x, a, lp in zip(self._features, self._actions, self._log_probs):
            p = _sigmoid(float(np.dot(self.w, x)) + self.b)
            # ∂ log π / ∂ logit = a - p  (for Bernoulli)
            d_logit = a - p
            grad_w += advantage * d_logit * x
            grad_b += advantage * d_logit

            # Entropy bonus gradient:  H = -p log p - (1-p) log(1-p)
            # ∂H/∂logit = p(1-p)(log(1-p) - log(p))   [approx]
            ent_grad = p * (1 - p) * (math.log(1 - p + 1e-8) - math.log(p + 1e-8))
            grad_w += self.entropy_coef * ent_grad * x
            grad_b += self.entropy_coef * ent_grad

        n = len(self._log_probs)
        grad_w /= n
        grad_b /= n

        # Gradient ascent
        self.w += self.lr * grad_w
        self.b += self.lr * grad_b

        grad_norm = float(np.linalg.norm(grad_w))
        return {"grad_norm": grad_norm, "advantage": advantage, "baseline": self._baseline}

    # -- persistence --

    def save(self, path: str | Path) -> None:
        data = {"w": self.w.tolist(), "b": self.b, "baseline": self._baseline}
        Path(path).write_text(json.dumps(data, indent=2))

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text())
        self.w = np.array(data["w"], dtype=np.float64)
        self.b = float(data["b"])
        self._baseline = float(data.get("baseline", 0.0))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_policy(name: str, **kwargs) -> WritePolicy:
    """Create a write policy by name."""
    policies = {
        "store_all": StoreAll,
        "store_none": StoreNone,
        "heuristic_novelty": HeuristicNovelty,
        "heuristic_topn": HeuristicTopN,
        "learned": LearnedPolicy,
    }
    if name not in policies:
        raise ValueError(f"Unknown policy: {name}. Choose from {list(policies)}")
    return policies[name](**kwargs)
