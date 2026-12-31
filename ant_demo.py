import argparse
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo

from policies import POLICIES
from policies.adaptive import round4_policy
from policies.coordinated import refined_policy
from policies.gait import best_policy as round3_policy
from policies.stride import round5_policy

GAITS = {
    "r3": round3_policy,
    "r4": round4_policy,
    "r5": round5_policy,
    "r6": partial(refined_policy, number=6),
    "r7": partial(refined_policy, number=7),
    "r8": partial(refined_policy, number=8),
    "best": refined_policy,
}
DEMO_POLICIES = {**POLICIES, **GAITS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Ant-v5 test rollout.")
    parser.add_argument("--steps", type=int, default=200, help="Maximum number of steps")
    parser.add_argument("--seed", type=int, default=0, help="Initial state seed")
    parser.add_argument("--action", choices=DEMO_POLICIES, default="sine")
    parser.add_argument("--video-dir", type=Path, help="Directory for an optional MP4")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    env = gym.make(
        "Ant-v5",
        render_mode="rgb_array" if args.video_dir else None,
        camera_name="track" if args.video_dir and args.action in GAITS else None,
    )
    try:
        if args.video_dir:
            env = RecordVideo(
                env,
                video_folder=str(args.video_dir),
                episode_trigger=lambda episode: episode == 0,
                name_prefix="ant-v5",
                disable_logger=True,
            )

        observation, _ = env.reset(seed=args.seed)
        print(f"observation_space = {env.observation_space}")
        print(f"action_space = {env.action_space}")
        print(f"observation[:8] (reset) = {observation[:8].round(4).tolist()}")

        policy = DEMO_POLICIES[args.action](env.action_space)
        total_reward = 0.0

        for step in range(1, args.steps + 1):
            action = policy(observation, step - 1)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            if step == 1 or step % 25 == 0 or done or step == args.steps:
                print(
                    f"step={step} reward={reward:+.4f} "
                    f"x_position={info['x_position']:+.4f} "
                    f"action={np.round(action.astype(float), 3).tolist()}"
                )
            if done:
                break

        print(f"observation[:8] (final) = {observation[:8].round(4).tolist()}")
        print(
            f"steps={step} total_reward={total_reward:+.4f} "
            f"terminated={terminated} truncated={truncated}"
        )
    finally:
        env.close()

    if args.video_dir:
        print(f"video = {args.video_dir / 'ant-v5-episode-0.mp4'}")


if __name__ == "__main__":
    main()
