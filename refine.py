"""Three successive non-neural gait experiments, each evaluated in groups of five."""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np

from ant_eval import ENV_ID, EPISODE_SEEDS, MAX_EPISODE_STEPS, evaluate_policy
from policies.coordinated import Control, CoordinatedTrot, refined_policy


SCALES = {
    6: {
        "front_lift": 0.009, "rear_lift": 0.009,
        "front_lead": 0.009, "rear_lead": 0.009,
        "front_height": 0.018, "rear_height": 0.018,
        "front_drive": 0.028, "rear_drive": 0.028,
        "front_spread": 0.028, "rear_spread": 0.028,
        "yaw_rate": 0.012, "drift": 0.012,
    },
    7: {
        "front_sweep": 0.024, "rear_sweep": 0.024,
        "front_push": 0.036, "rear_push": 0.036,
        "front_return": 0.036, "rear_return": 0.036,
        "front_pulse": 0.046, "rear_pulse": 0.046,
        "front_coast": 0.046, "rear_coast": 0.046,
        "landing": 0.009, "takeoff": 0.009,
    },
    8: {
        "pitch": 0.095, "roll": 0.095,
        "pitch_rate": 0.009, "roll_rate": 0.009,
        "front_stance": 0.007, "rear_stance": 0.007,
        "front_flight": 0.005, "rear_flight": 0.005,
        "front_clearance": 0.0011, "rear_clearance": 0.0011,
        "body_rate": 0.007, "preload": 0.012,
        "front_drive": 0.015, "rear_drive": 0.015,
        "front_spread": 0.015, "rear_spread": 0.015,
    },
}


def evaluate(job):
    control, seeds = job
    with gym.make(ENV_ID, max_episode_steps=MAX_EPISODE_STEPS) as env:
        policy = CoordinatedTrot(env.action_space, control)
        episodes = evaluate_policy(env, policy, seeds, MAX_EPISODE_STEPS)
    return {
        "control": {k: v for k, v in asdict(control).items() if v},
        "seeds": seeds,
        "scores": [ep.episode_return for ep in episodes],
        "steps": [ep.environment_steps for ep in episodes],
        "terminated": [ep.terminated for ep in episodes],
        "truncated": [ep.truncated for ep in episodes],
        "mean": mean(ep.episode_return for ep in episodes),
    }


def seed_group(number, group):
    start = 100_000 * number + 100 * group
    return tuple(range(start, start + len(EPISODE_SEEDS)))


def experiment(number, output):
    output.mkdir(exist_ok=True, parents=True)
    parent = Control()
    if number > 6:
        prior = json.loads((output / f"round{number - 1}.json").read_text())
        parent = Control(**prior["selected"])
    rng = np.random.default_rng(8730 + number)
    scales = SCALES[number]
    widths = np.array(list(scales.values()))
    center = np.zeros_like(widths)
    champion = center.copy()
    ranked = []
    steps = 0
    ledger = output / f"round{number}.jsonl"

    def policy(vector):
        changes = {
            key: getattr(parent, key) + float(delta)
            for key, delta in zip(scales, widths * vector, strict=True)
        }
        return replace(parent, **changes)

    with ledger.open("x") as log, ProcessPoolExecutor(max_workers=6) as pool:
        def batch(label, controls, seeds):
            nonlocal steps
            results = list(pool.map(evaluate, [(control, seeds) for control in controls]))
            for result in results:
                steps += sum(result["steps"])
                result.update(stage=label, cumulative_steps=steps)
                log.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
            log.flush()
            return results

        # Mirror perturbations around the current center. All contenders
        # in one generation face the same five new initial states.
        generations = 28 if number == 8 else 16
        for generation in range(generations):
            radius = (0.945 if number == 8 else 0.92) ** generation
            noise = rng.normal(size=(5, len(center))) * radius
            population = np.vstack([champion, center, center + noise, center - noise])
            if np.array_equal(champion, center):
                population = population[1:]
            results = batch(f"dev_{generation}", map(policy, population),
                            seed_group(number, generation))
            scores = np.array([r["mean"] for r in results])
            elite = scores.argsort()[::-1][:3]
            champion = population[elite[0]]
            center = np.average(population[elite], axis=0, weights=[3, 2, 1])
            ranked.append((scores[elite[0]], policy(champion)))
            print(number, generation, round(max(scores), 2), steps, flush=True)

        candidates = [parent]
        for _, contender in sorted(ranked, key=lambda pair: -pair[0]):
            if contender not in candidates:
                candidates.append(contender)
            if len(candidates) == 5:
                break
        validation = batch("validation", candidates, seed_group(number, 50))
        winner = max(validation, key=lambda item: item["mean"])
        finalists = [parent, Control(**winner["control"])]
        official = batch("official", finalists, EPISODE_SEEDS)
        holdout = batch("holdout", finalists, seed_group(number, 60))

    summary = {
        "round": number,
        "selected": winner["control"],
        "validation": validation,
        "official": official,
        "holdout": holdout,
        "environment_steps": steps,
    }
    (output / f"round{number}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("official", [r["mean"] for r in official], "holdout", [r["mean"] for r in holdout])


def compare(output):
    """Compare frozen policies on three new groups, then verify on a fourth."""
    rounds = {
        number: json.loads((output / f"round{number}.json").read_text())
        for number in SCALES
    }
    settings = {5: {}, **{number: report["selected"] for number, report in rounds.items()}}
    totals = {number: [] for number in settings}
    steps = sum(report["environment_steps"] for report in rounds.values())
    comparison = {
        "env_id": ENV_ID,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("gymnasium", "mujoco", "numpy")},
        },
        "round_steps": {n: report["environment_steps"] for n, report in rounds.items()},
        "selection": [],
        "holdout": [],
    }
    with (output / "comparison.json").open("x") as log:
        for group in range(3):
            for number, params in settings.items():
                result = evaluate((Control(**params), seed_group(9, group)))
                steps += sum(result["steps"])
                result.update(round=number, cumulative_steps=steps)
                comparison["selection"].append(result)
                totals[number].extend(result["scores"])
        averages = {number: mean(scores) for number, scores in totals.items()}
        best = max(averages, key=averages.get)
        comparison.update(means=averages, best=best)
        for number in dict.fromkeys([5, best]):
            result = evaluate((Control(**settings[number]), seed_group(9, 60)))
            steps += sum(result["steps"])
            result.update(round=number, cumulative_steps=steps)
            comparison["holdout"].append(result)
        comparison["total_environment_steps"] = steps
        json.dump(comparison, log, indent=2, allow_nan=False)
        log.write("\n")
    checkpoint = {"best": best, "controls": settings}
    (output / "refined.json").write_text(json.dumps(checkpoint, indent=2) + "\n")
    print("selection", averages, "holdout", [r["mean"] for r in comparison["holdout"]])


def official():
    with gym.make(ENV_ID, max_episode_steps=MAX_EPISODE_STEPS) as env:
        results = evaluate_policy(
            env, refined_policy(env.action_space), EPISODE_SEEDS, MAX_EPISODE_STEPS
        )
    for ep in results:
        print(f"seed={ep.seed} steps={ep.environment_steps} return={ep.episode_return:.4f}")
    print(f"mean_episode_return={mean(ep.episode_return for ep in results):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=("6", "7", "8", "compare", "official"))
    parser.add_argument("--output", type=Path, default=Path("results/refine"))
    args = parser.parse_args()
    if args.round == "official":
        official()
    elif args.round == "compare":
        compare(args.output)
    else:
        experiment(int(args.round), args.output)
