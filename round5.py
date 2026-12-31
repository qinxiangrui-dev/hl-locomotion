"""Reproduce the final round with a separate 100,000-step ledger."""

import argparse
from dataclasses import asdict
from pathlib import Path

from ant_eval import EPISODE_SEEDS
from policies.adaptive import ROUND4, round4_policy
from policies.stride import ROUND5, Stride, StridePolicy, round5_policy
from round4 import run


OUTPUT = Path("results/round5")
DEV = (12143, 13627, 14557, 16183, 17389)
VALIDATION = (20411, 22639, 24851, 26317, 28559)
HOLDOUT = (31547, 33533, 35491, 37123, 39883)


def baseline(name, seeds):
    return run(name, round4_policy, seeds, asdict(ROUND4), output=OUTPUT)


def trial(name, **params):
    stride = Stride(**params)
    return run(name, lambda space: StridePolicy(space, stride), DEV, params, output=OUTPUT)


def development():
    baseline("r4_dev", DEV)
    trial("clock", period=10, compensate=False)
    trial("retime10", period=10)
    trial("retime9", period=9)
    trial("heave", heave=0.035)
    trial("damp", heave=-0.035)
    trial("spread", hip_bias=0.075)
    trial("release", release=0.021)
    trial("sync", sync=0.065)
    trial("rear_spring", rear_spring=0.85)
    trial("spring_sync", rear_spring=0.85, sync=0.065)
    trial("spring_release", rear_spring=0.85, release=0.021)
    trial("clutch", catch_up=0.065)
    trial("spring_clutch", rear_spring=0.85, catch_up=0.065)


def confirm():
    # The development winner is frozen before running these three pairs.
    for group, seeds in (
        ("validation", VALIDATION),
        ("official", EPISODE_SEEDS),
        ("holdout", HOLDOUT),
    ):
        baseline(f"r4_{group}", seeds)
        run(f"r5_{group}", round5_policy, seeds, asdict(ROUND5), output=OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", action="store_true", help="Score the final policy only")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="Reuse matching runs here")
    args = parser.parse_args()
    OUTPUT = args.output_dir
    if args.official:
        result = run("r5_official", round5_policy, EPISODE_SEEDS, asdict(ROUND5), output=OUTPUT)
        print(f"mean_episode_return={result['mean_episode_return']:.4f}")
    else:
        development()
        confirm()
