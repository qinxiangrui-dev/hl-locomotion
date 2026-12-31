import numpy as np
from gymnasium.spaces import Box


class ZeroPolicy:
    def __init__(self, action_space: Box) -> None:
        self._action = np.zeros(action_space.shape, dtype=action_space.dtype)

    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        return self._action


class SinePolicy:
    AMPLITUDE = 0.3
    PERIOD_STEPS = 20

    def __init__(self, action_space: Box) -> None:
        self._dtype = action_space.dtype
        self._phase = np.linspace(0, 2 * np.pi, action_space.shape[0], endpoint=False)

    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        angle = 2 * np.pi * step_index / self.PERIOD_STEPS
        return (self.AMPLITUDE * np.sin(angle + self._phase)).astype(self._dtype)
