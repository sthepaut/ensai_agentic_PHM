"""Evaluate the threshold + persistence baseline against the hidden labels.

EVALUATOR ONLY: this script reads the `event` field of the pickles (true
scenario and event start). Never give this script, its outputs or the labels
to the agent.

Split by whole trajectory:
  - development : trajectories 0-199, used to choose the parameters
  - test        : trajectories 200-299, used once with the frozen parameters

Usage (from the repository root):
    uv run python evaluation/evaluate_baseline.py
    uv run python evaluation/evaluate_baseline.py --max-false-alarm 0.10
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ensai_agentic_student.tools.baseline import premiere_alerte

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "trajectories"
RESULTS_DIR = ROOT / "evaluation" / "results"

DEV_IDS = range(0, 200)
TEST_IDS = range(200, 300)

SEUILS = [5.0, 7.5, 10.0, 11.5, 12.5, 14.0, 16.0, 18.0, 20.0]
PERSISTANCES = [1, 3, 5, 10, 20]


def charger(ids):
    """Load observations and hidden labels (evaluator side only)."""
    cas = []
    for i in ids:
        data = pd.read_pickle(DATA_DIR / f"trajectory_{i:06d}.pkl")
        cas.append({
            "id": i,
            "observations": data["observations"],
            "scenario": data["event"]["scenario"],
            "event_start": data["event"]["event_start"],
        })
    return cas


def evaluer(cas, seuil, persistance):
    """One row per trajectory: first alert time and its interpretation."""
    lignes = []
    for c in cas:
        t_alerte = premiere_alerte(
            c["observations"], seuil_marge=seuil, persistance=persistance
        )
        start = c["event_start"]
        lignes.append({
            "id": c["id"],
            "scenario": c["scenario"],
            "event_start": start,
            "premiere_alerte": t_alerte,
            "alerte": t_alerte is not None,
            # alert raised before the anomaly actually started
            "alerte_precoce": t_alerte is not None and start is not None and t_alerte < start,
            "retard": (t_alerte - start) if (t_alerte is not None and start is not None
                                             and t_alerte >= start) else np.nan,
        })
    return pd.DataFrame(lignes)


def resumer(df, seuil, persistance):
    fouling = df[df.scenario == "fouling"]
    normal = df[df.scenario == "normal"]
    drift = df[df.scenario == "sensor_drift"]
    detecte = fouling[fouling.alerte & ~fouling.alerte_precoce]
    return {
        "seuil_marge": seuil,
        "persistance": persistance,
        # fouling: an engine inspection is the expected action
        "fouling_detection": round(len(detecte) / max(len(fouling), 1), 3),
        "fouling_alerte_precoce": round(fouling.alerte_precoce.mean(), 3),
        "fouling_retard_median": fouling.retard.median(),
        "fouling_retard_moyen": round(fouling.retard.mean(), 1),
        # normal ageing: any alert is a false alarm
        "normal_fausse_alerte": round(normal.alerte.mean(), 3),
        "normal_t_alerte_median": normal.premiere_alerte.dropna().median(),
        # sensor drift: an engine inspection is the wrong action (sensor check expected)
        "drift_alerte": round(drift.alerte.mean(), 3),
    }


def balayage(cas):
    return pd.DataFrame([
        resumer(evaluer(cas, s, p), s, p)
        for s in SEUILS for p in PERSISTANCES
    ])


def choisir(grille, max_fausse_alerte):
    """Pick the setting with the best fouling detection under a false-alarm budget,
    breaking ties with the shortest median delay."""
    ok = grille[grille.normal_fausse_alerte <= max_fausse_alerte]
    if ok.empty:
        raise SystemExit(f"No setting has a false-alarm rate <= {max_fausse_alerte}.")
    return ok.sort_values(
        ["fouling_detection", "fouling_retard_median"], ascending=[False, True]
    ).iloc[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-false-alarm", type=float, default=0.05,
                        help="false-alarm budget on normal engines (dev set)")
    args = parser.parse_args()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev = charger(DEV_IDS)
    test = charger(TEST_IDS)

    grille = balayage(dev)
    grille.to_csv(RESULTS_DIR / "baseline_grid_dev.csv", index=False)
    print("=== Development set (trajectories 0-199): threshold x persistence ===")
    print(grille.to_string(index=False))

    choix = choisir(grille, args.max_false_alarm)
    s, p = float(choix.seuil_marge), int(choix.persistance)
    print(f"\nChosen on dev (false alarms <= {args.max_false_alarm:.0%}): "
          f"threshold = {s} K, persistence = {p}")

    print("\n=== Test set (trajectories 200-299), parameters frozen ===")
    lignes = [
        resumer(evaluer(test, 11.5, 1), 11.5, 1),
        resumer(evaluer(test, 11.5, 3), 11.5, 3),
        resumer(evaluer(test, s, p), s, p),
    ]
    resultat_test = pd.DataFrame(lignes).drop_duplicates(["seuil_marge", "persistance"])
    print(resultat_test.to_string(index=False))
    resultat_test.to_csv(RESULTS_DIR / "baseline_test.csv", index=False)

    detail = evaluer(test, s, p)
    detail.to_csv(RESULTS_DIR / "baseline_test_per_trajectory.csv", index=False)
    print(f"\nResults saved in {RESULTS_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
