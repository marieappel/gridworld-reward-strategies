import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

def analyze(folder):
    # Einstellungen des Experiments laden
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    n = config["last_n"]
    window = config["learning_curve_window"]

    results = []

    # Lernkurven vorbereiten
    plt.figure(figsize=(10, 6))

    colors = {
        "sparse": "tab:blue",
        "pbrs": "tab:orange",
    }

    # Alle Trainingsläufe auswerten
    for mode in config["modes"]:
        for i, seed in enumerate(config["seeds"]):
            path = folder / mode / f"seed_{seed}" / "training.monitor.csv"

            # Monitor-Datei einlesen
            df = pd.read_csv(path, comment="#")

            if len(df) < n:
                raise ValueError(f"{path}: Weniger als {n} Episoden vorhanden.")

            # Erfolgswerte in True/False umwandeln
            df["is_success"] = (
                df["is_success"].astype(str).str.strip().str.lower() == "true"
            )

            # Letzte N Trainingsepisoden
            last = df.tail(n)
            successful = last[last["is_success"]]

            # Kennzahlen für diesen Seed speichern
            results.append({
                "mode": mode,
                "seed": seed,
                "episodes": len(df),
                "success_rate_last_n": last["is_success"].mean(),
                "mean_steps_successful": successful["l"].mean(),
                "successful_episodes_last_n": len(successful),
            })

            # Lernkurve: gleitende Erfolgsquote über Trainingsschritte
            steps = df["l"].cumsum()
            rates = df["is_success"].rolling(window, min_periods=1).mean()

            plt.plot(
                steps,
                rates,
                color=colors[mode],
                alpha=0.35,
                label=mode if i == 0 else None,
            )

    # Einzelergebnisse speichern
    results = pd.DataFrame(results)
    results.to_csv(folder / "per_seed_summary.csv", index=False)

    # Statistik über die unabhängigen Seeds
    summary = (
        results.melt(
            id_vars=["mode", "seed"],
            value_vars=["success_rate_last_n", "mean_steps_successful"],
            var_name="metric",
            value_name="value",
        )
        .groupby(["mode", "metric"])["value"]
        .agg(n_seeds="count", mean="mean", sd="std")
        .reset_index()
    )

    # 95-%-Konfidenzintervalle mit der t-Verteilung
    margin = (
        t.ppf(0.975, summary["n_seeds"] - 1)
        * summary["sd"]
        / np.sqrt(summary["n_seeds"])
    )

    summary["ci95_lower"] = summary["mean"] - margin
    summary["ci95_upper"] = summary["mean"] + margin

    # Gruppenergebnisse speichern
    summary.to_csv(folder / "group_summary.csv", index=False)

    # Lernkurven beschriften und speichern
    plt.xlabel("Trainingsschritte")
    plt.ylabel("Gleitende Erfolgsquote")
    plt.title(f"Erfolgsquote während des Trainings (Fenster: {window} Episoden)")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(folder / "learning_curves.png", dpi=200)
    plt.close()

    print("\nAuswertung abgeschlossen.")
    print(f"Ergebnisse gespeichert in: {folder.resolve()}")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/main")
    args = parser.parse_args()

    analyze(Path(args.input))