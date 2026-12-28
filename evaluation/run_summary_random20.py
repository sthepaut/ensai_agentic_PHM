"""20 random development engines: raw tool output vs summaries with a verdict line.

Engines: 7 normal, 7 fouling, 6 sensor drift drawn at random (seed 2026) from the
development set 6-199 (0-5 were used for the prompt grid; 200+ is the test set).
Same model and settings as the prompt grid (qwen3:8b, think off, ctx 32768, t = 250).
Arms, run one after the other for each engine:
  - raw     : prompt P5, tools return CSV rows (windows of at most 30 timesteps)
  - summary : prompt P5 with only the window rules adapted, tools return summaries + verdict
Resumable. Scoring uses the notebook-02 checks with two fixes for summary output
(its text was parsed as a CSV, so numbers copied from it counted as unsupported, and
the windows read were not recognised).

    uv run python evaluation/run_summary_random20.py               # runs, then scores
    uv run python evaluation/run_summary_random20.py --score-only
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = json.loads((ROOT / "notebooks" / "02_prompt_optimization.ipynb").read_text(encoding="utf-8"))
code = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]
ns = {}
for src in code[:3]:
    exec(src, ns)
exec(code[4], ns)
exec(code[7].split("lignes = []")[0], ns)
ag, T, RESULTS_DIR, BLOCS = ns["ag"], ns["T_DECISION"], ns["RESULTS_DIR"], ns["BLOCS"]

# ---- prompt blocks: original (raw) and adapted (summary) ----
BLOCS_RAW = dict(BLOCS)
BLOCS_SUM = dict(BLOCS)
BLOCS_SUM["instructions"] = BLOCS["instructions"].replace(
    """- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut={t0}, fin={t}.""",
    """- Each tool returns a SUMMARY of the requested window: the mean in 3 consecutive sub-windows,
  the total change, the rate of change per 100 flights in each sub-window, a shape label
  (steady, ACCELERATING, slowing down, flat) and a final Verdict line. A call may cover the whole
  history: debut=0, fin={t}. Narrower windows (for example {t0}-{t}) show the recent behaviour in more detail.""")
BLOCS_SUM["read_data"] = BLOCS["read_data"].replace(
    "call lire_observations on the oldest window (0-29) and on the most recent window ({t0}-{t})",
    "call lire_observations on the whole history (0-{t}) and on the most recent window ({t0}-{t})")
BLOCS_SUM["all_tools"] = BLOCS["all_tools"].replace(
    "Call each of them at least on the oldest and on the most recent window.",
    "Call each of them at least on the whole history and on the most recent window.")
assert "SUMMARY" in BLOCS_SUM["instructions"] and "whole history" in BLOCS_SUM["read_data"]
ARMS = {"P5_raw": (BLOCS_RAW, "brut"), "P5_summary_verdict": (BLOCS_SUM, "resume")}

# ---- engines ----
SEED = 2026
scen = {i: pd.read_pickle(ROOT / "data" / "trajectories" / f"trajectory_{i:06d}.pkl")["event"]["scenario"]
        for i in range(200)}
rng = np.random.default_rng(SEED)
CAS = []
for s, n in [("normal", 7), ("fouling", 7), ("sensor_drift", 6)]:
    ids = np.array([i for i, v in scen.items() if v == s and i >= 6])
    CAS += rng.choice(ids, n, replace=False).tolist()
rng.shuffle(CAS)          # mix the scenarios so partial results stay balanced
CAS = [int(i) for i in CAS]

PATH = RESULTS_DIR / f"traces_qwen3_8b_t{T}_random20.jsonl"
faits = {(t["config"], t["trajectory_id"]) for t in map(json.loads, PATH.open())} if PATH.exists() else set()
a_faire = [] if "--score-only" in sys.argv else [(c, i) for i in CAS for c in ARMS if (c, i) not in faits]
print(f"engines {CAS}\n{len(a_faire)} runs to do", flush=True)
for k, (conf, cid) in enumerate(a_faire, 1):
    blocs, mode = ARMS[conf]
    BLOCS.clear(); BLOCS.update(blocs)
    prompt = ns["construire_prompt"]("P5_no_hallucination")
    print(f"[{time.strftime('%H:%M:%S')}] ({k}/{len(a_faire)}) {conf} | engine {cid} ({scen[cid]})", flush=True)
    trace = ag.lancer_agent(cid, T, modele=ns["MODELE"], num_ctx=ns["NUM_CTX"], think=False,
                            recursion_limit=ns["RECURSION_LIMIT"], prompt=prompt, mode_sortie=mode)
    trace["prompt"], trace["config"] = "P5_no_hallucination", conf
    with PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
    print(f"    -> {trace['recommandation']}, {trace['nb_appels_outils']} calls, {trace['duree_s']} s"
          + (f", ERROR {str(trace['erreur'])[:150]}" if trace["erreur"] else ""), flush=True)

# ---- scoring (notebook-02 checks + fixes for summary text) ----
RESUME = ("Observation summary", "Health-delta summary", "Thermal-margin summary")
table_originale = ns["table_resultat"]


def table_resultat(contenu):
    return None if str(contenu).startswith(RESUME) else table_originale(contenu)


ns["table_resultat"] = table_resultat      # the checks look this name up in ns


def verifier(t):
    r = ns["verifier_trace"](t)
    if t.get("mode_sortie") == "resume":
        lus = []
        for e in t.get("etapes", []):
            if e["type"] == "resultat" and e["nom"] == "lire_observations" and str(e["contenu"]).startswith(RESUME):
                m = re.search(r"flights (\d+)-(\d+)", e["contenu"])
                if m:
                    lus.append((int(m[1]), int(m[2])))
        r["lit_ancien"] = any(d <= 29 for d, f in lus)
        r["lit_recent"] = any(f >= T - 5 for d, f in lus)
        r["lit_donnees"] = r["lit_ancien"] and r["lit_recent"]
        r["fenetres_distinctes"] = len(set(lus))
    return r


lignes = []
for t in (map(json.loads, PATH.open(encoding="utf-8")) if PATH.exists() else []):
    scenario, start, attendue, acceptables = ns["action_attendue"](t["trajectory_id"], t["instant_decision"])
    reco, format_ok = ag.analyser_reponse(t.get("conclusion"))
    lignes.append({
        "config": t["config"], "trajectory_id": t["trajectory_id"], "scenario": scenario,
        "event_start": start, "attendue": attendue, "recommandation": reco,
        "note": ns["noter"](reco, attendue, acceptables, t["nb_appels_outils"]),
        "format_respecte": format_ok, "nb_appels_outils": t["nb_appels_outils"],
        "duree_s": t["duree_s"], "tokens_entree_max": t.get("tokens_entree_max"),
        "erreur": t["erreur"], **verifier(t),
    })
if lignes:
    res = pd.DataFrame(lignes).sort_values(["trajectory_id", "config"])
    res.to_csv(RESULTS_DIR / "random20_per_run.csv", index=False)
    print(res.groupby(["config", "scenario"])["note"].value_counts().unstack(fill_value=0).to_string())
    print(res.groupby("config")["note"].value_counts().unstack(fill_value=0).to_string())
