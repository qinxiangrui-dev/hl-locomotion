"""Observation-driven corrections to the round-three diagonal trot."""

import math
from dataclasses import dataclass

import numpy as np
from gymnasium.spaces import Box

from .gait import MOTOR_LEGS, Gait, TrotPolicy, load_gait


@dataclass(frozen=True)
class Corrections:
    brake: float = 0.0
    brake_pair: str = "both"
    rear_delay: float = 0.0
    coupling: float = 0.0
    launch: float | None = None
    retract: float = 0.0
    balance: float = 0.0


ROUND4 = Corrections(brake=0.6, rear_delay=0.75)


class AdaptiveTrot(TrotPolicy):
    def __init__(self, action_space: Box, gait: Gait, corrections: Corrections):
        super().__init__(action_space, gait)
        self.corrections = corrections

    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        action = super().__call__(observation, step_index)
        c = self.corrections
        g = self.gait
        phase = math.tau * step_index / g.period
        delayed = phase - math.tau * c.rear_delay / g.period
        w, x, y, z = observation[1:5]
        lateral_tilt = 2 * (w * x + y * z)
        for motor, (leg, side, front) in enumerate(MOTOR_LEGS):
            hip = 5 + 2 * leg
            # Positive velocity means the foot sweeps backwards on either side.
            q = side * observation[hip]
            speed = side * observation[hip + 14]
            pair = "front" if front > 0 else "rear"
            correction = 0.0
            if c.brake_pair in ("both", pair):
                # Predict one 50 ms control interval ahead. Brake only if the
                # projected swing would pass the virtual stop at -0.29 rad.
                correction = c.brake * max(0.0, -0.29 - q - 0.05 * speed)
            # After reversal, close the speed gap before the foot passes neutral.
            if c.launch is not None and q < 0 and speed > -1:
                correction += c.launch * min(1.0, -5 * q) * max(0.0, 7 - speed)
            if front < 0 and c.rear_delay:
                # Shift the rear hip drive and its harmonic together. Keep
                # ankle timing, yaw feedback and joint damping on the base clock.
                correction += (
                    side * g.drive * (math.cos(delayed) - math.cos(phase))
                    + g.harmonic_cos * (math.cos(2 * delayed) - math.cos(2 * phase))
                    + g.harmonic_sin * (math.sin(2 * delayed) - math.sin(2 * phase))
                )
            action[2 * motor] += side * correction
            extension = c.coupling * speed - c.balance * side * lateral_tilt
            if front < 0:
                extension -= c.retract * max(0.0, min(1.0, 5 * q))
            action[2 * motor + 1] += front * extension
        return np.clip(action, self.space.low, self.space.high)


def round4_policy(action_space: Box) -> AdaptiveTrot:
    return AdaptiveTrot(action_space, load_gait(), ROUND4)
