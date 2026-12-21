"""
Evaluation script for the bachelor thesis experiments.

Reads the Monitor logs written by experiment.py and computes, for every
training run (reward mode x seed):
    - the success rate over the last N completed episodes (in %),
    - the mean episode length of the successful episodes among them.

The per-run values are then summarised per reward mode by mean, standard
deviation and a 95 % bootstrap confidence interval for the mean
(percentile method, as recommended by Agarwal et al., 2021).

Additionally, learning curves are created: at fixed checkpoints every
EVAL_INTERVAL interaction steps, the success rate over the last N episodes
completed up to that checkpoint is computed for every run and averaged per
reward mode. The curves start at the first checkpoint at which all runs
have completed at least N episodes.

Output files (written to the input folder):
    per_seed_summary.csv     results of every single training run
    group_summary.csv        mean, SD and bootstrap CI per reward mode
    learning_curves.csv      success rate of every run at every checkpoint
    learning_curves.png      averaged learning curves of both reward modes
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import bootstrap


# Evaluation settings
EVAL_INTERVAL = 5_000    # Distance between two learning-curve checkpoints (in interaction steps)
N_BOOTSTRAP = 10_000     # Number of bootstrap resamples
CONFIDENCE = 0.95        # Confidence level of the intervals
BOOTSTRAP_SEED = 0       # Fixed seed so that the bootstrap intervals are reproducible

LABELS = {"sparse": "Sparse", "pbrs": "PBRS"}
COLORS = {"sparse": "tab:blue", "pbrs": "tab:orange"}


def load_run(path):
    """
    Load the Monitor log of one training run.

    The Monitor only writes completed episodes, so an episode that was still
    running when training stopped is automatically not included.
    """
    df = pd.read_csv(path, comment="#")

    # Convert the logged success flag to True/False
    df["is_success"] = (
        df["is_success"].astype(str).str.strip().str.lower() == "true"
    )

    # Interaction step at which each episode ended (episodes run back to back)
    df["end_step"] = df["l"].cumsum()

    return df


def bootstrap_ci(values):
    """
    95 % bootstrap confidence interval (percentile method) for the mean.

    Returns (nan, nan) if fewer than two values are available.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < 2:
        return np.nan, np.nan

    result = bootstrap(
        (values,),
        np.mean,
        n_resamples=N_BOOTSTRAP,
        confidence_level=CONFIDENCE,
        method="percentile",
        rng=np.random.default_rng(BOOTSTRAP_SEED),
    )
    return result.confidence_interval.low, result.confidence_interval.high


def learning_curve(df, n, checkpoints):
    """
    Success rate (in %) over the last n completed episodes at every checkpoint.

    Only episodes that ended at or before the checkpoint are used. If fewer
    than n episodes have been completed, the value is NaN.
    """
    end_steps = df["end_step"].to_numpy()
    success = df["is_success"].to_numpy()

    rates = []
    for step in checkpoints:
        # Number of episodes completed up to this checkpoint
        k = np.searchsorted(end_steps, step, side="right")
        if k < n:
            rates.append(np.nan)
        else:
            rates.append(success[k - n:k].mean() * 100)

    return np.array(rates)


def summarise(results, metric):
    """Mean, SD and bootstrap CI of one metric across the runs of each reward mode."""
    rows = []
    for mode, group in results.groupby("mode", sort=False):
        values = group[metric].dropna()
        low, high = bootstrap_ci(values)

        rows.append({
            "mode": mode,
            "metric": metric,
            "n_runs": len(values),                         # runs included in the statistics
            "n_runs_excluded": len(group) - len(values),   # runs without a value (no successful episode)
            "mean": values.mean(),
            "sd": values.std(),                            # sample standard deviation (ddof = 1)
            "ci95_lower": low,
            "ci95_upper": high,
        })
    return rows


def analyze(folder):
    # Load the experiment settings
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    n = config["last_n"]
    total_steps = config["total_timesteps_requested"]

    # Learning-curve checkpoints: every EVAL_INTERVAL steps up to the training length
    checkpoints = np.arange(EVAL_INTERVAL, total_steps + 1, EVAL_INTERVAL)

    results = []
    curves = []

    # Evaluate every training run
    for mode in config["modes"]:
        for seed in config["seeds"]:
            path = folder / mode / f"seed_{seed}" / "training.monitor.csv"
            df = load_run(path)

            if len(df) < n:
                raise ValueError(f"{path}: Weniger als {n} Episoden vorhanden.")

            # Last N completed episodes of this run
            last = df.tail(n)
            successful = last[last["is_success"]]

            results.append({
                "mode": mode,
                "seed": seed,
                "episodes": len(df),
                "success_rate_last_n_pct": last["is_success"].mean() * 100,
                "successful_episodes_last_n": len(successful),
                # NaN if the run has no successful episode among the last N
                "mean_steps_successful": successful["l"].mean(),
            })

            rates = learning_curve(df, n, checkpoints)
            curves.append(pd.DataFrame({
                "step": checkpoints,
                "mode": mode,
                "seed": seed,
                "success_rate_pct": rates,
            }))

    # Per-run results
    results = pd.DataFrame(results)
    results.to_csv(folder / "per_seed_summary.csv", index=False)

    # Group statistics per reward mode
    summary = pd.DataFrame(
        summarise(results, "success_rate_last_n_pct")
        + summarise(results, "mean_steps_successful")
    )
    summary.to_csv(folder / "group_summary.csv", index=False)

    # Learning curves: start at the first checkpoint at which every run
    # (of both reward modes) has completed at least N episodes
    curves = pd.concat(curves, ignore_index=True)
    complete = curves.groupby("step")["success_rate_pct"].apply(lambda r: r.notna().all())
    first_step = complete[complete].index.min()
    curves = curves[curves["step"] >= first_step]
    curves.to_csv(folder / "learning_curves.csv", index=False)

    # Average the runs of each reward mode at every checkpoint
    mean_curves = (
        curves.groupby(["mode", "step"])["success_rate_pct"].mean().reset_index()
    )

    plt.figure(figsize=(10, 6))
    for mode in config["modes"]:
        curve = mean_curves[mean_curves["mode"] == mode]
        plt.plot(
            curve["step"],
            curve["success_rate_pct"],
            color=COLORS.get(mode),
            linewidth=2,
            label=f"{LABELS.get(mode, mode)} (Mittelwert über {len(config['seeds'])} Läufe)",
        )

    plt.xlabel("Interaktionsschritte pro Trainingslauf")
    plt.ylabel("Durchschnittliche Erfolgsquote (%)")
    plt.title(
        f"Lernkurven: Erfolgsquote der letzten {n} Episoden "
        f"(Messintervall: {EVAL_INTERVAL:,} Schritte)".replace(",", ".")
    )
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(folder / "learning_curves.png", dpi=200)
    plt.close()

    print("\nAuswertung abgeschlossen.")
    print(f"Ergebnisse gespeichert in: {folder.resolve()}")
    print(f"Lernkurven beginnen bei Schritt {first_step}.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/main")
    args = parser.parse_args()

    analyze(Path(args.input))
