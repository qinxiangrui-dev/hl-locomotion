"""Diagonal hip coordination and the control variants tested in round five."""

from dataclasses import dataclass

import numpy as np
from gymnasium.spaces import Box

from .adaptive import round4_policy


@dataclass(frozen=True)
class Stride:
    period: float = 11
    compensate: bool = True
    heave: float = 0.0
    hip_bias: float = 0.0
    release: float = 0.0
    sync: float = 0.0
    rear_spring: float = 0.0
    catch_up: float = 0.0


ROUND5 = Stride(sync=0.065, rear_spring=0.85)

# Front motor, opposite rear motor, front side and rear observation index.
DIAGONALS = ((2, 6, 1, 9), (0, 4, -1, 7))


class StridePolicy:
    def __init__(self, action_space: Box, stride: Stride):
        self.base = round4_policy(action_space)
        self.stride = stride
        self.rate = self.base.gait.period / stride.period

    def _retimed_action(self, observation, step_index, velocity):
        rate = self.rate
        if rate == 1:
            return self.base(observation, step_index).astype(float)
        clock = step_index * rate
        if not self.stride.compensate:
            return self.base(observation, clock).astype(float)

        # Map measured velocities into the original gait's time coordinate.
        virtual = observation.copy()
        virtual[19:27] /= rate
        action = self.base(virtual, clock).astype(float)
        # Free-joint approximation q'' + q' = 150 u. Retiming scales
        # acceleration by rate^2, but viscous friction only by rate.
        return rate**2 * action + (1 - rate) * velocity / 150

    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        # Reorder joint velocities from legs 1,2,3,4 to actuator order 4,1,2,3.
        velocity = np.roll(observation[19:27], 2)
        action = self._retimed_action(observation, step_index, velocity)
        stride = self.stride
        if stride.hip_bias:
            action[::2] += (-stride.hip_bias, stride.hip_bias) * 2
        if stride.heave:
            # Common leg-length feedback. Rear ankle axes have opposite signs.
            action[1:4:2] += stride.heave * observation[15]
            action[5::2] -= stride.heave * observation[15]
        for front, rear, side, rear_angle in DIAGONALS:
            front_speed = side * velocity[front]
            rear_speed = -side * velocity[rear]
            if front_speed > 0 and rear_speed > 0:
                # Couple diagonal hips during the propulsive sweep.
                action[rear] -= side * stride.sync * (front_speed - rear_speed)
                if stride.catch_up:
                    gap = max(0.0, 1.15 * front_speed - rear_speed)
                    action[rear] -= side * stride.catch_up * gap
                if stride.release:
                    load = max(0.0, min(1.0, (0.49 - observation[0]) / 0.04))
                    action[front] += stride.release * load * velocity[front]
                    action[rear] += stride.release * load * velocity[rear]
            # Mirror left and right so positive angle is a forward swing.
            angle = side * observation[rear_angle]
            action[rear] -= side * stride.rear_spring * max(0.0, angle - 0.32)
        return np.clip(action, -1, 1).astype(self.base.space.dtype)


def round5_policy(action_space: Box) -> StridePolicy:
    return StridePolicy(action_space, ROUND5)
