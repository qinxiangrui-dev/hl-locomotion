"""Policy interface and baseline registry for Ant-v5."""

from typing import Protocol

import numpy as np

from .baselines import SinePolicy, ZeroPolicy


class Policy(Protocol):
    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        """Return an action for the zero-based step index within an episode."""
        ...


POLICIES = {"zero": ZeroPolicy, "sine": SinePolicy}
