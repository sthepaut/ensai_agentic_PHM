"""Re-run the best prompt (P5) with the baseline rule as a tool and/or qwen3 thinking mode.

Reuses the code cells of notebooks/02_prompt_optimization.ipynb (config, prompt blocks,
checks) so the prompts and the metrics are exactly the same as in the main grid.
Traces go to one jsonl per variant; runs already logged are skipped (resumable).

    uv run python evaluation/run_prompt_variants.py               # runs, then scores
    uv run python evaluation/run_prompt_variants.py --score-only  # scores the traces only
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = json.loads((ROOT / "notebooks" / "02_prompt_optimization.ipynb").read_text(encoding="utf-8"))
code = [("".join(c["source"])) for c in NB["cells"] if c["cell_type"] == "code"]
ns = {}
for src in code[:3]:          # imports, config, prompt blocks
    exec(src, ns)

PROMPT = "P5_no_hallucination"
VARIANTES = {                  # name: (think, avec_baseline)
    "baseline": (False, True),
    "think": (True, False),
    "think_baseline": (True, True),
}
CAS, T, ag = ns["CAS"], ns["T_DECISION"], ns["ag"]
RESULTS_DIR = ns["RESULTS_DIR"]

a_faire = []
for var, (think, base) in VARIANTES.items():
    path = RESULTS_DIR / f"traces_qwen3_8b_t{T}_{var}.jsonl"
    faits = {json.loads(l)["trajectory_id"] for l in path.open()} if path.exists() else set()
    a_faire += [(var, think, base, path, c) for c in CAS if c not in faits]

print(f"{len(a_faire)} runs to do", flush=True)
if "--score-only" in sys.argv:
    a_faire = []
for k, (var, think, base, path, cid) in enumerate(a_faire, 1):
    ns["AVEC_BASELINE"] = base           # read by the prompt builder (tool list)
    prompt = ns["construire_prompt"](PROMPT)
    print(f"[{time.strftime('%H:%M:%S')}] ({k}/{len(a_faire)}) {var} | engine {cid}", flush=True)
    trace = ag.lancer_agent(cid, T, modele=ns["MODELE"], num_ctx=ns["NUM_CTX"], think=think,
                            avec_baseline=base, recursion_limit=ns["RECURSION_LIMIT"], prompt=prompt)
    trace["prompt"] = PROMPT
    trace["variante"] = var
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
    print(f"    -> {trace['recommandation']}, {trace['nb_appels_outils']} calls, {trace['duree_s']} s, "
          f"max {trace['tokens_entree_max']} tokens"
          + (f", ERROR {str(trace['erreur'])[:150]}" if trace["erreur"] else ""), flush=True)


# ---- scoring: same checks and grading as the notebook (sections 3 and 5) ----
import pandas as pd

exec(code[4], ns)                                  # verifier_trace and helpers
exec(code[7].split("lignes = []")[0], ns)          # action_attendue, noter

lignes = []
for var in VARIANTES:
    path = RESULTS_DIR / f"traces_qwen3_8b_t{T}_{var}.jsonl"
    if not path.exists():
        continue
    for t in map(json.loads, path.open(encoding="utf-8")):
        scenario, start, attendue, acceptables = ns["action_attendue"](t["trajectory_id"], t["instant_decision"])
        reco, format_ok = ag.analyser_reponse(t.get("conclusion"))
        lignes.append({
            "variante": var, "prompt": t["prompt"], "think": t["think"], "avec_baseline": t["avec_baseline"],
            "trajectory_id": t["trajectory_id"], "scenario": scenario, "event_start": start,
            "attendue": attendue, "recommandation": reco,
            "note": ns["noter"](reco, attendue, acceptables, t["nb_appels_outils"]),
            "format_respecte": format_ok, "nb_appels_outils": t["nb_appels_outils"],
            "duree_s": t["duree_s"], "tokens_entree_max": t.get("tokens_entree_max"),
            "erreur": t["erreur"], **ns["verifier_trace"](t),
        })
res = pd.DataFrame(lignes)
res.to_csv(RESULTS_DIR / "variants_per_run.csv", index=False)
resume = res.groupby("variante", sort=False).agg(
    runs=("note", "size"),
    correct=("note", lambda s: (s == "correct").sum()),
    acceptable=("note", lambda s: (s == "acceptable").sum()),
    wrong=("note", lambda s: (s == "wrong").sum()),
    no_answer=("note", lambda s: s.isin(["no_answer", "no_tools"]).sum()),
    tous_outils=("tous_outils", "mean"),
    lecture_adaptative=("lecture_adaptative", "mean"),
    appels=("nb_appels_outils", "mean"),
    erreurs_outils=("erreurs_outils", "mean"),
    nombres_cites=("nombres_cites", "sum"),
    nombres_non_appuyes=("nombres_non_appuyes", "sum"),
    timesteps_futurs=("timesteps_futurs", "sum"),
    docs_critiques=("docs_critiques_cites", "sum"),
    duree_min=("duree_s", lambda s: round(s.mean() / 60, 2)),
    tokens_max=("tokens_entree_max", "max"),
)
resume.to_csv(RESULTS_DIR / "variants_summary.csv")
print(resume.to_string())
print(res[["variante", "trajectory_id", "scenario", "attendue", "recommandation", "note",
           "nb_appels_outils", "duree_s"]].to_string(index=False))
