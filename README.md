# Simulationsumgebung: Sparse Reward vs. Potential-Based Reward Shaping

Quellcode und Ergebnisse zur Bachelorarbeit „Entwicklung und Evaluation einer spielbasierten
Simulationsumgebung zur Untersuchung des Einflusses von Belohnungsstrategien auf das
Lernverhalten von Deep-Reinforcement-Learning-Agenten“.

Ein PPO-Agent (Stable-Baselines3) muss in einer 11×11-GridWorld zuerst einen Schalter
aktivieren, der 3 Türen öffnet, und danach das Ziel erreichen. Verglichen werden eine
sparse Belohnung und Potential-Based Reward Shaping (PBRS).

## Installation (Python 3.13.9)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ausführung (im Projektordner)

```bash
python3 test_funktionspruefung.py   # Funktionstests
python3 experiment.py               # Training, Ergebnisse in results/main
python3 analyze.py                  # Auswertung von results/main
```

## Ergebnisse

- `results/main/`: Hauptexperiment (Seeds 1000–1009)
- `results/vorversuche/`: Vorversuche, thematisch geordnet
