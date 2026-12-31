"""Leg-pair timing and body feedback on top of the round-five policy."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gymnasium.spaces import Box

from .gait import MOTOR_LEGS
from .stride import round5_policy


@dataclass(frozen=True)
class Control:
    front_lift: float = 0.0
    rear_lift: float = 0.0
    front_lead: float = 0.0
    rear_lead: float = 0.0
    front_height: float = 0.0
    rear_height: float = 0.0
    front_drive: float = 0.0
    rear_drive: float = 0.0
    front_spread: float = 0.0
    rear_spread: float = 0.0
    yaw_rate: float = 0.0
    drift: float = 0.0
    front_sweep: float = 0.0
    rear_sweep: float = 0.0
    front_push: float = 0.0
    rear_push: float = 0.0
    front_return: float = 0.0
    rear_return: float = 0.0
    front_pulse: float = 0.0
    rear_pulse: float = 0.0
    front_coast: float = 0.0
    rear_coast: float = 0.0
    landing: float = 0.0
    takeoff: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    pitch_rate: float = 0.0
    roll_rate: float = 0.0
    front_stance: float = 0.0
    rear_stance: float = 0.0
    front_flight: float = 0.0
    rear_flight: float = 0.0
    front_clearance: float = 0.0
    rear_clearance: float = 0.0
    body_rate: float = 0.0
    preload: float = 0.0


class CoordinatedTrot:
    def __init__(self, action_space: Box, control: Control):
        self.base = round5_policy(action_space)
        self.control = control
        self.period = self.base.base.gait.period
        self.dtype = action_space.dtype

    def __call__(self, observation: np.ndarray, step_index: int) -> np.ndarray:
        p = self.control
        phase = math.tau * (step_index % self.period) / self.period
        sine, cosine = math.sin(phase), math.cos(phase)
        sin2, cos2 = math.sin(2 * phase), math.cos(2 * phase)
        sin3, cos3 = math.sin(3 * phase), math.cos(3 * phase)
        action = self.base(observation, step_index).astype(float)
        turning = p.yaw_rate * observation[18] + p.drift * observation[14]
        w, x, y, z = observation[1:5]
        pitch = p.pitch * 2 * (w * y - x * z) + p.pitch_rate * observation[17]
        roll = p.roll * 2 * (w * x + y * z) + p.roll_rate * observation[16]
        # Blend damping over the descent instead of switching on a binary
        # contact signal. At low torso height both feet can still be airborne.
        low = max(0.0, min(1.0, (0.51 - observation[0]) / 0.06))
        for motor, (leg, side, front) in enumerate(MOTOR_LEGS):
            diagonal = side * front
            if front > 0:
                lift, lead, height = p.front_lift, p.front_lead, p.front_height
                drive, spread = p.front_drive, p.front_spread
                sweep = p.front_sweep
                even = p.front_push * cos2 + p.front_return * sin2
                odd = p.front_pulse * cos3 + p.front_coast * sin3
                stance, flight, clearance = p.front_stance, p.front_flight, p.front_clearance
            else:
                lift, lead, height = p.rear_lift, p.rear_lead, p.rear_height
                drive, spread = p.rear_drive, p.rear_spread
                sweep = p.rear_sweep
                even = p.rear_push * cos2 + p.rear_return * sin2
                odd = p.rear_pulse * cos3 + p.rear_coast * sin3
                stance, flight, clearance = p.rear_stance, p.rear_flight, p.rear_clearance
            # Independent sine/cosine terms move the front and rear ankle
            # extension peaks without changing the clock driving the hips.
            extension = height + diagonal * (lift * sine + lead * cosine)
            extension += p.landing * cos2 + p.takeoff * sin2
            hip = diagonal * (spread - (side * drive + turning) * cosine)
            # A half-cycle shift between diagonals reverses only odd modes.
            hip += side * (even + diagonal * (sweep * sine + odd))
            speed = observation[19 + 2 * leg]
            hip += speed * (flight + low * (stance - flight))
            extension += front * pitch - side * roll + p.body_rate * observation[15]
            extension += clearance * side * speed + p.preload * (low - 0.5)
            action[2 * motor] += hip
            action[2 * motor + 1] += front * extension
        return np.clip(action, -1, 1).astype(self.dtype)


def refined_policy(action_space: Box, number: int | None = None) -> CoordinatedTrot:
    checkpoint = json.loads(Path(__file__).with_name("refined.json").read_text())
    selected = number if number is not None else checkpoint["best"]
    return CoordinatedTrot(action_space, Control(**checkpoint["controls"][str(selected)]))
