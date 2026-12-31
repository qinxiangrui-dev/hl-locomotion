"""Run one batch of five-episode experiments, retaining every candidate."""

import argparse
import cmath
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np

from ant_eval import ENV_ID, EPISODE_SEEDS, MAX_EPISODE_STEPS, evaluate_policy
from policies.gait import BEST_PATH, Gait, TrotPolicy


RESULTS = Path("results/heuristic")


def evaluate(job):
    gait, seeds = job
    with gym.make(ENV_ID, max_episode_steps=MAX_EPISODE_STEPS) as env:
        episodes = evaluate_policy(env, TrotPolicy(env.action_space, gait), seeds, MAX_EPISODE_STEPS)
    return {
        "parameters": asdict(gait),
        "mean_episode_return": mean(ep.episode_return for ep in episodes),
        "environment_steps": episodes[-1].cumulative_environment_steps,
        "episodes": [asdict(ep) for ep in episodes],
    }


def initial_gaits(rng):
    for period in (8, 10, 12, 14, 16, 18, 20, 22):
        for _ in range(8):
            yield Gait(
                period=period,
                drive=rng.uniform(0.18, 0.52),
                lift=rng.uniform(0.05, 0.26),
                lag=rng.uniform(-1, 1),
                spread=rng.uniform(0.0, 0.28),
                extension=rng.uniform(0.69, 1.03),
                stiffness=rng.uniform(0.5, 1.35),
                damping=rng.uniform(0.05, 0.12),
                steering=rng.uniform(0.1, 0.5),
            )


def round_report(number):
    return json.loads((RESULTS / f"round_{number}.json").read_text())


def previous_winner(number):
    report = round_report(number)
    return Gait(**report["trials"][report["winner_index"]]["parameters"])


def drive_per_radian(period, stiffness, damping):
    # Approximate each free joint as q'' + q' = 150 u. For a drive held over
    # 0.05 s, estimate the sinusoidal input needed for one radian of motion.
    dt = 0.05
    decay = math.exp(-dt)
    impulse = 1 - decay
    rotation = cmath.exp(1j * math.tau / period)
    velocity = (rotation - 1) / (impulse + (dt - impulse) * (rotation - decay) / impulse)
    torque = (rotation - decay) * velocity / (150 * impulse)
    return abs(stiffness + damping * velocity + torque)


def faster_gaits(rng):
    yield previous_winner(1)
    for period in (7, 8, 9, 10, 11, 12, 13, 14):
        for _ in range(16):
            stiffness = rng.uniform(0.55, 1.25)
            damping = rng.uniform(0.054, 0.10)
            gain = drive_per_radian(period, stiffness, damping)
            yield Gait(
                period=period,
                drive=gain * rng.uniform(0.31, 0.58),
                lift=gain * rng.uniform(0.065, 0.25),
                lag=rng.uniform(-1.55, -0.25),
                spread=rng.uniform(0.04, 0.29),
                extension=rng.uniform(0.62, 0.86),
                stiffness=stiffness,
                damping=damping,
                steering=gain * rng.uniform(0.12, 0.45),
            )


def shaped_gaits(rng):
    parent = previous_winner(2)
    yield parent
    parent_gain = drive_per_radian(parent.period, parent.stiffness, parent.damping)
    for period in (9, 10, 11, 12):
        for i in range(60):
            stiffness = rng.uniform(0.72, 1.12)
            damping = rng.uniform(0.054, 0.084)
            gain = drive_per_radian(period, stiffness, damping)
            strength = 0 if i < 12 else rng.uniform(0.03, 0.24)
            angle = rng.uniform(-math.pi, math.pi)
            yield Gait(
                period=period,
                drive=gain * parent.drive / parent_gain * rng.uniform(0.79, 1.2),
                lift=gain * parent.lift / parent_gain * rng.uniform(0.42, 1.02),
                lag=parent.lag + rng.uniform(-0.48, 0.46),
                spread=parent.spread + rng.uniform(-0.08, 0.075),
                extension=parent.extension + rng.uniform(-0.07, 0.09),
                stiffness=stiffness,
                damping=damping,
                steering=parent.steering * gain / parent_gain,
                harmonic_cos=strength * math.cos(angle),
                harmonic_sin=strength * math.sin(angle),
            )


def run_round(number, gaits, change):
    path = RESULTS / f"round_{number}.json"
    seeds = tuple(range(number * 100, number * 100 + len(EPISODE_SEEDS)))
    cumulative = 0
    if number > 1:
        previous = round_report(number - 1)
        cumulative = previous["cumulative_environment_steps"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        trials = list(pool.map(evaluate, ((gait, seeds) for gait in gaits)))
    best = max(trials, key=lambda trial: trial["mean_episode_return"])
    official = evaluate((Gait(**best["parameters"]), EPISODE_SEEDS))
    steps = sum(trial["environment_steps"] for trial in trials) + official["environment_steps"]
    report = {
        "round": number,
        "change": change,
        "env_id": ENV_ID,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "development_seeds": seeds,
        "winner_index": trials.index(best),
        "official": official,
        "environment_steps": steps,
        "cumulative_environment_steps": cumulative + steps,
        "trials": trials,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("development", best["mean_episode_return"], "official", official)
    print("round steps", steps, "cumulative", cumulative + steps)


def select_best():
    validation_seeds = tuple(range(1000, 1005))
    holdout_seeds = tuple(range(2000, 2005))
    rounds = []
    for number in (1, 2, 3):
        report = round_report(number)
        winner = report["trials"][report["winner_index"]]
        validation = evaluate((Gait(**winner["parameters"]), validation_seeds))
        rounds.append({
            "round": number,
            "change": report["change"],
            "candidate_count": len(report["trials"]),
            "development_mean": winner["mean_episode_return"],
            "official": report["official"],
            "environment_steps": report["environment_steps"],
            "cumulative_environment_steps": report["cumulative_environment_steps"],
            "validation": validation,
        })
    best = max(rounds, key=lambda item: item["validation"]["mean_episode_return"])
    parameters = best["validation"]["parameters"]
    holdout = evaluate((Gait(**parameters), holdout_seeds))
    validation_steps = sum(item["validation"]["environment_steps"] for item in rounds)
    search_steps = rounds[-1]["cumulative_environment_steps"]
    summary = {
        "env_id": ENV_ID,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("gymnasium", "mujoco", "numpy")},
        },
        "rounds": rounds,
        "selection_metric": "validation mean_episode_return",
        "best_round": best["round"],
        "holdout": holdout,
        "search_and_official_steps": search_steps,
        "validation_steps": validation_steps,
        "total_environment_steps": search_steps + validation_steps + holdout["environment_steps"],
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    BEST_PATH.write_text(json.dumps(parameters, indent=2, allow_nan=False) + "\n")
    print("best round", best["round"], "holdout", holdout)
    print("total steps", summary["total_environment_steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    rng = np.random.default_rng(7100 + args.round)
    if args.round == 1:
        run_round(1, initial_gaits(rng), "Diagonal trot with joint damping and yaw steering")
    elif args.round == 2:
        run_round(2, faster_gaits(rng), "Scale drive with cadence and delay ankle extension")
    else:
        run_round(3, shaped_gaits(rng), "Refine stride and add a second hip harmonic")
        select_best()
