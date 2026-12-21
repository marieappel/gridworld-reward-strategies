"""
Training script for the experiments.

Trains a PPO agent on the GridWorld environment for every combination of
reward mode ("sparse", "pbrs") and random seed. For each run, the episode
statistics (Monitor log) and the trained model are saved to
<output>/<mode>/seed_<seed>/. A config.json with the experiment settings
and library versions is written to <output>/ for reproducibility.

Usage examples:
    python experiment.py                        # all modes, all seeds
    python experiment.py --mode pbrs --seed 10  # single run
    python experiment.py --steps 50000 --output results/test
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import gymnasium
import numpy
import stable_baselines3
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from gymnasium_env.envs.grid_world import GridWorldEnv


# Experiment settings
SEEDS = [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]  # Random seeds (one training run per seed and mode)
MODES = ["sparse", "pbrs"]                           # Reward modes to compare

TOTAL_STEPS = 500_000  # Number of environment steps per training run
LAST_N = 100           # Number of final episodes used for evaluation (stored in config.json and used in analyze.py)
WINDOW = 100           # Moving-average window for the learning curves: used in analyze.py

def train(mode, seed, steps, output):
    """
    Train one PPO agent with the given reward mode and seed.

    Args:
        mode:   Reward mode of the environment ("sparse" or "pbrs").
        seed:   Random seed for the environment and the PPO agent.
        steps:  Total number of environment steps to train for.
        output: Base output directory (Path).

    Saves the Monitor log (training.monitor.csv) and the trained model (model.zip) to <output>/<mode>/seed_<seed>/.
    """
    folder = output / mode / f"seed_{seed}"

    # Do not overwrite existing results
    if folder.exists():
        raise FileExistsError(
            f"Ordner existiert bereits: {folder}\n"
            "Wähle einen neuen Ausgabeordner."
        )

    folder.mkdir(parents=True)

    env = GridWorldEnv(reward_mode=mode)

    # The Monitor wrapper logs reward, length and the given info keys
    # of every finished episode to a CSV file
    env = Monitor(
        env,
        filename=str(folder / "training"),
        info_keywords=("is_success", "switch_activated"),
    )


    # Seed the environment so that the episode sequence is reproducible
    env.reset(seed=seed)

    # PPO agent with a multilayer perceptron policy using default hyperparameters.
    # Training runs on the CPU, which is usually faster than a GPU for small MLPs.
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        device="cpu",
    )

    try:
        print(
            f"\nTraining: {mode}, "
            f"Seed: {seed}, "
            f"Schritte: {steps}"
        )

        # Train the agent for the given number of environment steps
        model.learn(total_timesteps=steps)

        # Save the trained model
        model.save(str(folder / "model"))

    finally:
        # Always close the environment, even if training fails
        env.close()


def main():
    """Parse the command-line arguments and run all requested training runs."""
    parser = argparse.ArgumentParser()

    # Reward mode to train: a single mode or both
    parser.add_argument(
        "--mode",
        choices=["sparse", "pbrs", "both"],
        default="both",
    )

    # Single seed to train. If omitted, all seeds in SEEDS are used
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    # Number of environment steps per training run
    parser.add_argument(
        "--steps",
        type=int,
        default=TOTAL_STEPS,
    )

    # Base directory for all results
    parser.add_argument(
        "--output",
        default="results/main",
    )

    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("--steps muss positiv sein.")

    output = Path(args.output)

    # Determine which modes and seeds to run
    modes = MODES if args.mode == "both" else [args.mode]
    seeds = SEEDS if args.seed is None else [args.seed]

    # Check all output folders before training starts, so that the script
    # does not  stop halfway through because of an existing folder
    for mode in modes:
        for seed in seeds:
            folder = output / mode / f"seed_{seed}"
            if folder.exists():
                parser.error(
                    f"{folder} existiert bereits. "
                    "Bitte anderen Ausgabeordner wählen."
                )

    output.mkdir(parents=True, exist_ok=True)

    # Store the experiment settings and software versions for reproducibility
    config = {
        "modes": modes,
        "seeds": seeds,
        "total_timesteps_requested": args.steps,
        "last_n": LAST_N,
        "learning_curve_window": WINDOW,
        "python": sys.version,
        "platform": platform.platform(),
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "numpy": numpy.__version__,
        "torch": torch.__version__,
    }

    (output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    # Run one training per combination of reward mode and seed
    for mode in modes:
        for seed in seeds:
            train(mode, seed, args.steps, output)

    print("\nAlle Trainingsläufe abgeschlossen.")

if __name__ == "__main__":
    main()
