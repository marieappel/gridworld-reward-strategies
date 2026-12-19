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


# Vorläufige Einstellungen für die Bachelorarbeit
SEEDS = [10, 15, 23, 35, 42, 135, 143, 256, 512, 1024]
MODES = ["sparse", "pbrs"]

TOTAL_STEPS = 500_000
LAST_N = 100
WINDOW = 100

def train(mode, seed, steps, output):
    folder = output / mode / f"seed_{seed}"

    # Bestehende Ergebnisse nicht überschreiben.
    if folder.exists():
        raise FileExistsError(
            f"Ordner existiert bereits: {folder}\n"
            "Wähle einen neuen Ausgabeordner."
        )

    folder.mkdir(parents=True)

    env = GridWorldEnv(reward_mode=mode)

    # Monitor speichert jede abgeschlossene Episode.
    env = Monitor(
        env,
        filename=str(folder / "training"),
        info_keywords=("is_success", "switch_activated"),
    )


    env.reset(seed=seed)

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

        model.learn(total_timesteps=steps)

        model.save(str(folder / "model"))

    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["sparse", "pbrs", "both"],
        default="both",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=TOTAL_STEPS,
    )

    parser.add_argument(
        "--output",
        default="results/main",
    )

    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("--steps muss positiv sein.")

    output = Path(args.output)

    modes = MODES if args.mode == "both" else [args.mode]
    seeds = SEEDS if args.seed is None else [args.seed]

    # Vor dem Training alle Ausgabeordner prüfen.
    for mode in modes:
        for seed in seeds:
            folder = output / mode / f"seed_{seed}"
            if folder.exists():
                parser.error(
                    f"{folder} existiert bereits. "
                    "Bitte anderen Ausgabeordner wählen."
                )

    output.mkdir(parents=True, exist_ok=True)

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

    for mode in modes:
        for seed in seeds:
            train(mode, seed, args.steps, output)

    print("\nAlle Trainingsläufe abgeschlossen.")

if __name__ == "__main__":
    main()
