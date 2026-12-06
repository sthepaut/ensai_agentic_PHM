"""Deterministic baseline: thermal-margin threshold with a persistence rule.

Rule (suggested by the supervisors): raise an alert when the EGT margin
(1150 K - LPT_Tin) falls below a threshold of 11.5 K. To avoid alerting on a
single noisy flight, the margin must stay below the threshold for
`persistance` consecutive usable observations.

This is a working assumption for comparison purposes, not a manufacturer rule.
It does not use an LLM and only uses the observations it is given: the caller
must remove every timestep after the decision time.
"""
import numpy as np
import pandas as pd

from .marge_egt import marge_EGT

TEMPERATURE_LIMITE = 1150.0
SEUIL_MARGE = 11.5
PERSISTANCE = 3


def alerte_marge_EGT(
    observations,
    temperature_limite=TEMPERATURE_LIMITE,
    seuil_marge=SEUIL_MARGE,
    persistance=PERSISTANCE,
    capteur="LPT_Tin",
):
    """Apply the threshold + persistence rule at every timestep.

    observations : DataFrame returned by get_measure (already cut at the decision time).
    temperature_limite : educational limit in K (1150 K).
    seuil_marge : alert when the margin is below this value, in K (11.5 K).
    persistance : number of consecutive usable observations below the threshold
        needed to raise the alert (1 = alert on the first crossing).

    Returns: the marge_EGT DataFrame plus
      - sous_seuil : margin below the threshold (False for unusable rows),
      - compteur : current run of consecutive usable observations below the threshold,
      - alerte : True from the first timestep where the rule fires (the alert latches).
    Unusable observations neither count towards nor reset the run.
    """
    if int(persistance) < 1:
        raise ValueError("persistance must be at least 1.")
    persistance = int(persistance)

    resultat = marge_EGT(observations, temperature_limite, capteur=capteur)
    marge = resultat["marge_EGT"].to_numpy(dtype=float)

    sous_seuil = np.zeros(len(marge), dtype=bool)
    compteur = np.zeros(len(marge), dtype=int)
    alerte = np.zeros(len(marge), dtype=bool)
    run, declenchee = 0, False
    for i, m in enumerate(marge):
        if np.isfinite(m):
            if m < seuil_marge:
                sous_seuil[i] = True
                run += 1
            else:
                run = 0
        compteur[i] = run
        if run >= persistance:
            declenchee = True
        alerte[i] = declenchee

    resultat["sous_seuil"] = sous_seuil
    resultat["compteur"] = compteur
    resultat["alerte"] = alerte
    return resultat


def premiere_alerte(observations, **parametres):
    """Return the first timestep where the baseline alerts, or None."""
    resultat = alerte_marge_EGT(observations, **parametres)
    alertes = resultat.loc[resultat["alerte"]]
    if alertes.empty:
        return None
    if "timestep" in alertes.columns:
        return int(alertes["timestep"].iloc[0])
    return alertes.index[0]


def decision_baseline(observations, **parametres):
    """Baseline recommendation at the last timestep of `observations`.

    Returns a dict that the agent or the evaluation can use directly.
    The baseline can only say "continue monitoring" or "request an
    inspection": it cannot distinguish an engine anomaly from a sensor fault.
    """
    resultat = alerte_marge_EGT(observations, **parametres)
    valides = resultat["marge_EGT"].dropna()
    derniere = resultat.iloc[-1]
    alerte = bool(derniere["alerte"])
    return {
        "timestep_decision": int(derniere["timestep"]) if "timestep" in resultat else None,
        "observations_utilisables": int(valides.size),
        "observations_totales": int(len(resultat)),
        "marge_derniere": float(valides.iloc[-1]) if not valides.empty else None,
        "marge_min": float(valides.min()) if not valides.empty else None,
        "seuil_marge": float(parametres.get("seuil_marge", SEUIL_MARGE)),
        "persistance": int(parametres.get("persistance", PERSISTANCE)),
        "compteur_sous_seuil": int(derniere["compteur"]),
        "alerte": alerte,
        "premiere_alerte": premiere_alerte(observations, **parametres),
        "recommandation": "request an engine inspection" if alerte else "continue monitoring",
    }
