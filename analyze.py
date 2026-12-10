
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


def read_episodes(path):
    # Monitor schreibt zuerst eine Metadatenzeile.
    with path.open(encoding="utf-8") as file:
        next(file)
        rows = list(csv.DictReader(file))

    return rows


def statistics(values):
    values = np.asarray(values, dtype=float)

    mean = float(np.mean(values))

    if len(values) < 2:
        return mean, float("nan"), float("nan"), float("nan")

    sd = float(np.std(values, ddof=1))
    margin = float(
        t.ppf(0.975, len(values) - 1)
        * sd / np.sqrt(len(values))
    )

    return mean, sd, mean - margin, mean + margin


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)


def analyze(folder):
    config = json.loads(
        (folder / "config.json").read_text(
            encoding="utf-8"
        )
    )

    n = config["last_n"]
    window = config["learning_curve_window"]

    results = []
    curves = {}

    for mode in config["modes"]:
        curves[mode] = []

        for seed in config["seeds"]:
            path = (
                folder / mode / f"seed_{seed}"
                / "training.monitor.csv"
            )

            episodes = read_episodes(path)

            if len(episodes) < n:
                raise ValueError(
                    f"{path}: Nur {len(episodes)} Episoden. "
                    f"Mindestens {n} werden benötigt."
                )

            success = np.array(
                [int(row["is_success"]) for row in episodes]
            )

            lengths = np.array(
                [int(row["l"]) for row in episodes]
            )

            # Letzte N abgeschlossene Trainingsepisoden
            last_success = success[-n:]
            last_lengths = lengths[-n:]

            success_rate = float(
                np.mean(last_success)
            )

            successful_steps = last_lengths[
                last_success == 1
            ]

            mean_steps = (
                float(np.mean(successful_steps))
                if len(successful_steps) > 0
                else float("nan")
            )

            results.append({
                "mode": mode,
                "seed": seed,
                "episodes": len(episodes),
                "success_rate_last_n": success_rate,
                "mean_steps_successful": mean_steps,
                "successful_episodes_last_n": int(
                    np.sum(last_success)
                ),
            })

            # Trainingsschritte bis zum Episodenende.
            training_steps = np.cumsum(lengths)

            # Gleitende Erfolgsquote über N Episoden.
            rolling_rate = np.array([
                np.mean(success[max(0, i - window + 1):i + 1])
                for i in range(len(success))
            ])

            curves[mode].append(
                (training_steps, rolling_rate)
            )

    save_csv(
        folder / "per_seed_summary.csv",
        results,
    )

    # Statistik über unabhängige Seeds.
    summary = []

    for mode in config["modes"]:
        mode_results = [
            row for row in results
            if row["mode"] == mode
        ]

        for metric in [
            "success_rate_last_n",
            "mean_steps_successful",
        ]:
            values = [
                row[metric]
                for row in mode_results
                if np.isfinite(row[metric])
            ]

            if not values:
                summary.append({
                    "mode": mode,
                    "metric": metric,
                    "n_seeds": 0,
                    "mean": "",
                    "sd": "",
                    "ci95_lower": "",
                    "ci95_upper": "",
                })
                continue

            mean, sd, lower, upper = statistics(values)

            summary.append({
                "mode": mode,
                "metric": metric,
                "n_seeds": len(values),
                "mean": mean,
                "sd": sd,
                "ci95_lower": lower,
                "ci95_upper": upper,
            })

    save_csv(
        folder / "group_summary.csv",
        summary,
    )

    # Lernkurven: zunächst ein Verlauf pro Seed.
    plt.figure(figsize=(10, 6))

    colors = {
        "sparse": "tab:blue",
        "pbrs": "tab:orange",
    }

    for mode, runs in curves.items():
        for i, (steps, rates) in enumerate(runs):
            plt.plot(
                steps,
                rates,
                color=colors[mode],
                alpha=0.35,
                label=mode if i == 0 else None,
            )

    plt.xlabel("Trainingsschritte")
    plt.ylabel("Gleitende Erfolgsquote")
    plt.title(
        f"Erfolgsquote während des Trainings "
        f"(Fenster: {window} Episoden)"
    )
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        folder / "learning_curves.png",
        dpi=200,
    )

    plt.close()

    print("\nAuswertung abgeschlossen.")
    print(f"Ergebnisse gespeichert in: {folder.resolve()}")

    for row in summary:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="results/main",
    )

    args = parser.parse_args()

    analyze(Path(args.input))
