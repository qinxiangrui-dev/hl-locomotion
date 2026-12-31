"""Observation-only gait for Ant-v5, in radians and environment steps."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gymnasium.spaces import Box

BEST_PATH = Path(__file__).with_name("best_gait.json")
# Observation leg index, lateral sign and fore/aft sign, in actuator order.
MOTOR_LEGS = ((3, -1, 1), (0, 1, 1), (1, 1, -1), (2, -1, -1))


@dataclass(frozen=True)
class Gait:
    period: float
    drive: float
    lift: float
    lag: float
    spread: float
    extension: float
    stiffness: float
    damping: float
    steering: float
    harmonic_cos: float = 0.0
    harmonic_sin: float = 0.0


class TrotPolicy:
    def __init__(self, action_space: Box, gait: Gait):
        self.space = action_space
        self.gait = gait

    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        g = self.gait
        phase = math.tau * step_index / g.period
        sweep = -math.cos(phase)
        push = math.sin(phase + g.lag)
        w, x, y, z = observation[1:5]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        turn = g.steering * max(-0.6, min(0.6, yaw))
        # Both diagonals share the second harmonic. It breaks the symmetry
        # between the loaded stroke and the unloaded return stroke.
        shaping = g.harmonic_cos * math.cos(2 * phase) + g.harmonic_sin * math.sin(2 * phase)
        action = np.empty(8, dtype=self.space.dtype)
        # Observation order 1,2,3,4. Motor order 4,1,2,3.
        for motor, (leg, side, front) in enumerate(MOTOR_LEGS):
            diagonal = side * front
            hip = 5 + 2 * leg
            ankle = hip + 1
            action[2 * motor] = (
                (side * g.drive + turn) * diagonal * sweep
                + side * shaping
                + g.stiffness * (diagonal * g.spread - observation[hip])
                - g.damping * observation[hip + 14]
            )
            action[2 * motor + 1] = (
                front * diagonal * g.lift * push
                + g.stiffness * (front * g.extension - observation[ankle])
                - g.damping * observation[ankle + 14]
            )
        return np.clip(action, self.space.low, self.space.high)


def load_gait() -> Gait:
    return Gait(**json.loads(BEST_PATH.read_text()))


def best_policy(action_space: Box) -> TrotPolicy:
    return TrotPolicy(action_space, load_gait())
