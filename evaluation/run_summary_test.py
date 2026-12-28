"""Small test: raw tool output vs summarised tool output (qwen3:8b, P5 prompt, t=250).

Same 6 development engines, model and settings as the prompt grid (notebook 02).
  - raw      : the P5 traces already in evaluation/results/prompt_optimization/traces_qwen3_8b_t250.jsonl
  - summary  : mode_sortie="resume" with P5 where only the window rules are adapted
               (a call may cover the whole history instead of 30 timesteps).
Resumable.

    uv run python evaluation/run_summary_test.py               # runs, then scores
    uv run python evaluation/run_summary_test.py --score-only
"""
import json
import sys
import time
from pathlib import Path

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

# --- P5 adapted to summary outputs: only the window rules change ---
BLOCS["instructions"] = BLOCS["instructions"].replace(
    """- Each call covers at most 30 timesteps, both endpoints included: always use fin = debut + 29
  (or less). The oldest window is debut=0, fin=29. The most recent window is debut={t0}, fin={t}.""",
    """- Each tool returns a SUMMARY of the requested window: the mean in 3 consecutive sub-windows,
  the total change, the rate of change per 100 flights in each sub-window and a shape label
  (steady, ACCELERATING, slowing down, flat). A call may cover the whole history:
  debut=0, fin={t}. Narrower windows (for example {t0}-{t}) show the recent behaviour in more detail.""")
BLOCS["read_data"] = BLOCS["read_data"].replace(
    "call lire_observations on the oldest window (0-29) and on the most recent window ({t0}-{t})",
    "call lire_observations on the whole history (0-{t}) and on the most recent window ({t0}-{t})")
BLOCS["all_tools"] = BLOCS["all_tools"].replace(
    "Call each of them at least on the oldest and on the most recent window.",
    "Call each of them at least on the whole history and on the most recent window.")
assert "SUMMARY" in BLOCS["instructions"] and "whole history" in BLOCS["read_data"]

CAS = ns["CAS"]
# --tag verdict: second round, same prompt, summaries now end with a "Verdict:" line.
# The first round (no verdict line) is kept in the *_summary_test.jsonl file.
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
CONFIG = "P5_summary" + (f"_{TAG}" if TAG else "")
PATH = RESULTS_DIR / f"traces_qwen3_8b_t{T}_summary_test{'_' + TAG if TAG else ''}.jsonl"
FIRST_ROUND = RESULTS_DIR / f"traces_qwen3_8b_t{T}_summary_test.jsonl"
RAW = RESULTS_DIR / f"traces_qwen3_8b_t{T}.jsonl"
faits = {t["trajectory_id"] for t in map(json.loads, PATH.open())} if PATH.exists() else set()
a_faire = [] if "--score-only" in sys.argv else [i for i in CAS if i not in faits]
prompt = ns["construire_prompt"]("P5_no_hallucination")
print(f"{len(a_faire)} runs to do", flush=True)
for k, cid in enumerate(a_faire, 1):
    print(f"[{time.strftime('%H:%M:%S')}] ({k}/{len(a_faire)}) summary | engine {cid}", flush=True)
    trace = ag.lancer_agent(cid, T, modele=ns["MODELE"], num_ctx=ns["NUM_CTX"], think=False,
                            recursion_limit=ns["RECURSION_LIMIT"], prompt=prompt, mode_sortie="resume")
    trace["prompt"], trace["config"] = "P5_summary", CONFIG
    with PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
    print(f"    -> {trace['recommandation']}, {trace['nb_appels_outils']} calls, {trace['duree_s']} s"
          + (f", ERROR {str(trace['erreur'])[:150]}" if trace["erreur"] else ""), flush=True)

# ---- scoring ----
traces = []
for t in map(json.loads, RAW.open(encoding="utf-8")):
    if t["prompt"] == "P5_no_hallucination" and t["trajectory_id"] in CAS:
        t["config"] = "P5_raw"
        traces.append(t)
for chemin in dict.fromkeys([FIRST_ROUND, PATH]):
    traces += list(map(json.loads, chemin.open(encoding="utf-8"))) if chemin.exists() else []
lignes = []
for t in traces:
    scenario, start, attendue, acceptables = ns["action_attendue"](t["trajectory_id"], t["instant_decision"])
    reco, format_ok = ag.analyser_reponse(t.get("conclusion"))
    lignes.append({
        "config": t["config"], "trajectory_id": t["trajectory_id"], "scenario": scenario,
        "attendue": attendue, "recommandation": reco,
        "note": ns["noter"](reco, attendue, acceptables, t["nb_appels_outils"]),
        "format_respecte": format_ok, "nb_appels_outils": t["nb_appels_outils"],
        "duree_s": t["duree_s"], "tokens_entree_max": t.get("tokens_entree_max"),
        "erreur": t["erreur"], **ns["verifier_trace"](t),
    })
res = pd.DataFrame(lignes).sort_values(["trajectory_id", "config"])
res.to_csv(RESULTS_DIR / f"summary_test_per_run{'_' + TAG if TAG else ''}.csv", index=False)
print(res.drop(columns=["format_respecte"]).to_string(index=False))
