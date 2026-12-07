"""Check the prompt results on 6 engines drawn at random from the development set.

The main grid (notebook 02) used the first two engines of each scenario (0-5).
This script draws 2 normal, 2 fouling and 2 sensor-drift engines at random from
trajectories 0-199 (excluding 0-5, fixed seed) and runs:
  - P0_original                    (reference)
  - P5_no_hallucination            (best prompt of the main grid)
  - P5_no_hallucination + the threshold rule as a tool
Same prompts, settings and checks as the notebook. Resumable.

    uv run python evaluation/run_random_check.py               # runs, then scores
    uv run python evaluation/run_random_check.py --score-only
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = json.loads((ROOT / "notebooks" / "02_prompt_optimization.ipynb").read_text(encoding="utf-8"))
code = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]
ns = {}
for src in code[:3]:          # imports, config, prompt blocks
    exec(src, ns)
exec(code[4], ns)                                  # verifier_trace and helpers
exec(code[7].split("lignes = []")[0], ns)          # action_attendue, noter
ag, T, RESULTS_DIR = ns["ag"], ns["T_DECISION"], ns["RESULTS_DIR"]

SEED = 2026
DATA_DIR = ROOT / "data" / "trajectories"
scen = {i: pd.read_pickle(DATA_DIR / f"trajectory_{i:06d}.pkl")["event"]["scenario"] for i in range(200)}
rng = np.random.default_rng(SEED)
CAS = []
for s in ["normal", "fouling", "sensor_drift"]:
    ids = np.array([i for i, v in scen.items() if v == s and i >= 6])
    CAS += sorted(rng.choice(ids, 2, replace=False).tolist())

CONFIGS = {                    # name: (prompt, avec_baseline)
    "P0_original": ("P0_original", False),
    "P5_no_hallucination": ("P5_no_hallucination", False),
    "P5_plus_rule": ("P5_no_hallucination", True),
}
PATH = RESULTS_DIR / f"traces_qwen3_8b_t{T}_random_engines.jsonl"

faits = {(t["config"], t["trajectory_id"]) for t in map(json.loads, PATH.open())} if PATH.exists() else set()
a_faire = [(c, i) for c in CONFIGS for i in CAS if (c, i) not in faits]
if "--score-only" in sys.argv:
    a_faire = []
print(f"engines {CAS}; {len(a_faire)} runs to do", flush=True)
for k, (conf, cid) in enumerate(a_faire, 1):
    prompt_name, base = CONFIGS[conf]
    ns["AVEC_BASELINE"] = base           # read by the prompt builder (tool list)
    prompt = ns["construire_prompt"](prompt_name)
    print(f"[{time.strftime('%H:%M:%S')}] ({k}/{len(a_faire)}) {conf} | engine {cid}", flush=True)
    trace = ag.lancer_agent(cid, T, modele=ns["MODELE"], num_ctx=ns["NUM_CTX"], think=False,
                            avec_baseline=base, recursion_limit=ns["RECURSION_LIMIT"], prompt=prompt)
    trace["prompt"], trace["config"] = prompt_name, conf
    with PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
    print(f"    -> {trace['recommandation']}, {trace['nb_appels_outils']} calls, {trace['duree_s']} s"
          + (f", ERROR {str(trace['erreur'])[:150]}" if trace["erreur"] else ""), flush=True)

# ---- scoring ----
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
        "erreur": t["erreur"], **ns["verifier_trace"](t),
    })
if lignes:
    res = pd.DataFrame(lignes)
    res.to_csv(RESULTS_DIR / "random_engines_per_run.csv", index=False)
    print(res[["config", "trajectory_id", "scenario", "attendue", "recommandation", "note",
               "nb_appels_outils", "duree_s"]].to_string(index=False))
