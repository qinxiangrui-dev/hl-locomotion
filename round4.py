"""Budgeted controller comparison using the original five-episode evaluator."""

import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np

from ant_eval import ENV_ID, EPISODE_SEEDS, MAX_EPISODE_STEPS, evaluate_policy
from policies.adaptive import ROUND4, AdaptiveTrot, Corrections, round4_policy
from policies.gait import BEST_PATH, best_policy, load_gait


DEV = (4193, 4517, 4861, 5099, 5521)
VALIDATION = (6343, 6481, 6737, 7027, 7523)
TEST = (8137, 8311, 8597, 8819, 9341)
BUDGET = 100_000
OUTPUT = Path("results/round4")


def trial(name, **changes):
    gait = load_gait()
    corrections = Corrections(**changes)
    return run(name, lambda space: AdaptiveTrot(space, gait, corrections), DEV, changes)


def run(name, policy_factory, seeds, parameters, *, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "report.json"
    if path.exists():
        report = json.loads(path.read_text())
    else:
        report = {
            "env_id": ENV_ID,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "versions": {
                "python": platform.python_version(),
                **{pkg: version(pkg) for pkg in ("gymnasium", "mujoco", "numpy")},
            },
            "base_gait": json.loads(BEST_PATH.read_text()),
            "budget": BUDGET,
            "total_environment_steps": 0,
            "runs": {},
        }
    if report["base_gait"] != asdict(load_gait()):
        raise ValueError("The recorded runs use different base gait parameters")
    if name in report["runs"]:
        previous = report["runs"][name]
        recorded_seeds = tuple(ep["seed"] for ep in previous["episodes"])
        if previous["parameters"] != parameters or recorded_seeds != seeds:
            raise ValueError(f"Existing run has different settings: {name}")
        print(name, "recorded", round(previous["mean_episode_return"], 2))
        return previous
    if report["total_environment_steps"] + len(seeds) * MAX_EPISODE_STEPS > BUDGET:
        raise ValueError("Insufficient step budget for five episodes")

    observations, actions = [], []
    with gym.make(ENV_ID, max_episode_steps=MAX_EPISODE_STEPS) as env:
        policy = policy_factory(env.action_space)

        def collect(observation, step_index):
            action = policy(observation, step_index)
            observations.append(observation.copy())
            actions.append(action.copy())
            return action

        episodes = evaluate_policy(env, collect, seeds, MAX_EPISODE_STEPS)

    obs = np.asarray(observations)
    act = np.asarray(actions, dtype=float)
    steps = episodes[-1].cumulative_environment_steps
    report["total_environment_steps"] += steps
    result = {
        "parameters": parameters,
        "mean_episode_return": mean(ep.episode_return for ep in episodes),
        "environment_steps": steps,
        "cumulative_environment_steps": report["total_environment_steps"],
        "episodes": [asdict(ep) for ep in episodes],
        "mean_observed_vx": float(obs[:, 13].mean()),
        "rms_vy": float(np.sqrt(np.mean(obs[:, 14] ** 2))),
        "mean_hip_cost": float(0.5 * np.sum(act[:, ::2] ** 2, axis=1).mean()),
        "mean_ankle_cost": float(0.5 * np.sum(act[:, 1::2] ** 2, axis=1).mean()),
    }
    report["runs"][name] = result
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    np.savez_compressed(output / f"{name}.npz", obs=obs, act=act)
    print(
        name, round(result["mean_episode_return"], 2), report["total_environment_steps"],
        [round(ep.episode_return) for ep in episodes], flush=True,
    )
    return result


def development():
    run("r3_dev", best_policy, DEV, {})
    trial("brake", brake=0.6)
    trial("delay", rear_delay=0.75)
    trial("couple", coupling=0.007)
    trial("lead", coupling=-0.004)
    pair = {"rear_delay": 0.75, "brake": 0.6}
    trial("delayed_brake", **pair)
    trial("strong_brake", brake=1.4)
    trial("launch", **pair, launch=0.025)
    trial("fast_launch", **pair, launch=0.05)
    trial("launch_only", rear_delay=0.75, launch=0.04)
    # These probes ran with the launch term present at zero gain. Preserve
    # its NumPy scalar promotion for bitwise replay of the float32 actions.
    probes = dict(pair, launch=0.0)
    trial("retract", **probes, retract=0.06)
    trial("balance", **probes, balance=0.35)
    trial("rear_drive", **probes, retract=-0.06)
    trial("brake_rear", **probes, brake_pair="rear")
    trial("brake_front", **probes, brake_pair="front")


def confirm():
    # Replay the frozen development winner. None of these scores feed back
    # into the controller or the development experiments.
    run("r3_validation", best_policy, VALIDATION, {})
    run("r4_validation", round4_policy, VALIDATION, asdict(ROUND4))
    run("r4_official", round4_policy, EPISODE_SEEDS, asdict(ROUND4))
    run("r3_test", best_policy, TEST, {})
    run("r4_test", round4_policy, TEST, asdict(ROUND4))


if __name__ == "__main__":
    development()
    confirm()
