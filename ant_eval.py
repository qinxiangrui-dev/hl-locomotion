import argparse
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np

from policies import POLICIES, Policy, SinePolicy


ENV_ID = "Ant-v5"
EPISODE_SEEDS = (0, 1, 2, 3, 4)
MAX_EPISODE_STEPS = 1_000


@dataclass
class EpisodeResult:
    seed: int
    episode_return: float
    environment_steps: int
    cumulative_environment_steps: int
    terminated: bool
    truncated: bool


def evaluate_policy(
    env: gym.Env[np.ndarray, np.ndarray],
    policy: Policy,
    seeds: tuple[int, ...],
    max_episode_steps: int,
) -> list[EpisodeResult]:
    results = []
    cumulative_steps = 0
    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        episode_return = 0.0
        for step_index in range(max_episode_steps):
            action = policy(observation, step_index)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            if terminated or truncated:
                break

        environment_steps = step_index + 1
        cumulative_steps += environment_steps
        results.append(
            EpisodeResult(
                seed=seed,
                episode_return=episode_return,
                environment_steps=environment_steps,
                cumulative_environment_steps=cumulative_steps,
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Ant-v5 baseline policies.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/baseline.json"),
        help="Path to the JSON report (default: results/baseline.json)",
    )
    args = parser.parse_args()

    config = {
        "env_id": ENV_ID,
        "episodes_per_policy": len(EPISODE_SEEDS),
        "episode_seeds": EPISODE_SEEDS,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "render_mode": None,
        "policy_parameters": {
            "zero": {"action_value": 0.0},
            "sine": {
                "amplitude": SinePolicy.AMPLITUDE,
                "period_steps": SinePolicy.PERIOD_STEPS,
                "phase": "Evenly spaced in [0, 2*pi) in actuator order",
            },
        },
        "versions": {
            "python": platform.python_version(),
            **{package: version(package) for package in ("gymnasium", "mujoco", "numpy")},
        },
    }
    policy_results = {}
    total_environment_steps = 0
    for name, policy_factory in POLICIES.items():
        with gym.make(ENV_ID, max_episode_steps=MAX_EPISODE_STEPS) as env:
            episodes = evaluate_policy(
                env, policy_factory(env.action_space), EPISODE_SEEDS, MAX_EPISODE_STEPS
            )

        mean_episode_return = mean(episode.episode_return for episode in episodes)
        policy_steps = episodes[-1].cumulative_environment_steps
        policy_results[name] = {
            "mean_episode_return": mean_episode_return,
            "total_environment_steps": policy_steps,
            "episodes": [asdict(episode) for episode in episodes],
        }
        total_environment_steps += policy_steps
        print(f"{name}: mean_episode_return={mean_episode_return:.4f} steps={policy_steps}")
        for episode in episodes:
            print(
                f"  seed={episode.seed} episode_return={episode.episode_return:.4f} "
                f"steps={episode.environment_steps} "
                f"cumulative_steps={episode.cumulative_environment_steps}"
            )

    report = {
        "config": config,
        "policies": policy_results,
        "total_environment_steps": total_environment_steps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"total_environment_steps={total_environment_steps}")
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
