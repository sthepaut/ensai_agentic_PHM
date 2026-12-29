"""Reusable single agent (LangChain + Ollama) with the project tools.

Based on examples/agent_minimal.py. The default rules of the agent are written in
prompts/agent_rules.md. The system prompt and the question can be replaced
(see `lancer_agent`), e.g. to compare prompt variants in
notebooks/02_prompt_optimization.ipynb.

The agent only sees observations up to the decision timestep, the documents in
docs/ and the tools below. It never receives labels or event times.
"""
import re
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama

from .tools.baseline import decision_baseline
from .tools.data import get_measure
from .tools.estimation import estimation_indicateurs_mlp
from .tools.marge_egt import marge_EGT
from .tools.summary import resumer_fenetre

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"
REGLES_PATH = ROOT / "prompts" / "agent_rules.md"
FENETRE_MAX = 30

RECOMMANDATIONS = {
    "continue monitoring": "continue_monitoring",
    "intensify monitoring": "intensify_monitoring",
    "request an engine inspection": "engine_inspection",
    "request a sensor check": "sensor_check",
    "request additional data": "additional_data",
}


def charger_documents(docs_dir=DOCS_DIR):
    fichiers = sorted(Path(docs_dir).glob("*.md"))
    if not fichiers:
        raise FileNotFoundError(f"No documentation found in {docs_dir}.")
    return "\n\n".join(
        f"DOCUMENT: {p.name}\n{p.read_text(encoding='utf-8')}" for p in fichiers
    )


def renvoyer_erreurs(fonction):
    """Return tool errors to the model as text instead of crashing the run,
    so it can correct its request (e.g. a window past the decision time)."""
    import functools

    @functools.wraps(fonction)
    def enveloppe(*args, **kwargs):
        try:
            return fonction(*args, **kwargs)
        except Exception as exc:
            return f"TOOL ERROR: {exc}"

    return enveloppe


def en_csv(table):
    """Compact text for the model: CSV with 6 significant digits.

    JSON records repeat every column name on every row and roughly double the
    number of tokens; with several windows the context overflowed and Ollama
    silently dropped the start of the conversation (system prompt included).
    """
    return table.to_csv(index=False, float_format="%.6g")


MESURES = ["HPC_Tout", "HP_Nmech", "HPC_Tin", "LPT_Tin", "Fuel_flow", "HPC_Pout_st"]
CONDITIONS = ["DTAMB", "ALT", "MACH", "COMMAND"]
NOMS_SANTE = {
    "deg_CmpH_s_mapEff_in": "HPC efficiency delta",
    "deg_CmpH_s_mapWc_in": "HPC corrected-flow delta",
    "deg_TrbH_s_mapEff_in": "HPT efficiency delta",
    "deg_TrbH_s_mapWc_in": "HPT corrected-flow delta",
    "deg_TrbL_s_mapEff_in": "LPT efficiency delta",
    "deg_TrbL_s_mapWc_in": "LPT corrected-flow delta",
}
GROUPES_SANTE = [
    ("HPC efficiency and corrected flow", ["deg_CmpH_s_mapEff_in", "deg_CmpH_s_mapWc_in"]),
    ("HPT efficiency and corrected flow", ["deg_TrbH_s_mapEff_in", "deg_TrbH_s_mapWc_in"]),
    ("LPT efficiency and corrected flow", ["deg_TrbL_s_mapEff_in", "deg_TrbL_s_mapWc_in"]),
]


def construire_outils(observations, instant_decision, avec_baseline=False,
                      refuser_repetitions=True, mode_sortie="brut"):
    """Tools bound to one trajectory, already cut at the decision timestep.

    refuser_repetitions : a second call with the same tool and the same window
        returns a short reminder instead of the same data again (models tend to
        loop on identical calls, which fills the context).
    mode_sortie : what the data tools return.
        "brut"   : CSV rows (original behaviour, windows of at most FENETRE_MAX).
        "resume" : per-variable statistics and sentences (mean per sub-window, slope,
                   change between sub-windows, noise check); the window may then span
                   the whole authorised history because the output size is constant.
        "les_deux": the summary followed by the raw CSV (windows of at most FENETRE_MAX).
    """
    resume = mode_sortie in ("resume", "les_deux")
    brut = mode_sortie in ("brut", "les_deux")
    maximum = FENETRE_MAX if brut else instant_decision + 1
    deja_servis = set()

    def unique(nom, debut, fin):
        if refuser_repetitions:
            if (nom, debut, fin) in deja_servis:
                raise ValueError(
                    f"{nom} already returned the window {debut}-{fin} earlier in this "
                    "conversation. Reuse that result; do not request the same window again."
                )
            deja_servis.add((nom, debut, fin))

    def fenetre(debut, fin):
        # Error messages say how to fix the call: small models repeat a failing
        # call when the message does not give the corrected arguments.
        if not 0 <= debut <= fin <= instant_decision:
            d = min(max(debut, 0), max(instant_decision - maximum + 1, 0))
            f = min(d + maximum - 1, instant_decision)
            raise ValueError(
                f"Window {debut}-{fin} is outside the authorized history [0, {instant_decision}]. "
                f"For example use debut={d}, fin={f}."
            )
        if fin - debut >= maximum:
            raise ValueError(
                f"Window {debut}-{fin} contains {fin - debut + 1} timesteps (both ends included); "
                f"the maximum is {maximum}. Use fin = debut + {maximum - 1}, "
                f"for example debut={debut}, fin={debut + maximum - 1}."
            )
        lignes = observations.loc[observations["timestep"].between(debut, fin)].copy()
        if lignes.empty:
            raise ValueError("No observations in this window.")
        return lignes

    @tool
    @renvoyer_erreurs
    def lire_observations(debut: int, fin: int) -> str:
        """Read measurements, conditions, and quality for up to 30 timesteps, inclusive."""
        colonnes = [
            "timestep", "DTAMB", "ALT", "MACH", "COMMAND",
            "HPC_Tout", "HP_Nmech", "HPC_Tin", "LPT_Tin",
            "Fuel_flow", "HPC_Pout_st", "usable",
        ]
        donnees = fenetre(debut, fin)
        unique("lire_observations", debut, fin)
        sortie = []
        if resume:
            sortie.append(resumer_fenetre(donnees, MESURES, "Observation summary", conditions=CONDITIONS))
        if brut:
            sortie.append(en_csv(donnees[colonnes]))
        return "\n\n".join(sortie)

    @tool
    @renvoyer_erreurs
    def estimer_sante(debut: int, fin: int) -> str:
        """Estimate the six health deltas over a historical window of up to 30 timesteps."""
        donnees = fenetre(debut, fin)
        unique("estimer_sante", debut, fin)
        resultat = estimation_indicateurs_mlp(donnees)
        resultat.insert(0, "timestep", donnees["timestep"].to_numpy())
        sortie = []
        if resume:
            resultat["usable"] = donnees["usable"].to_numpy()
            sortie.append(resumer_fenetre(resultat, list(NOMS_SANTE), "Health-delta summary",
                                          noms=NOMS_SANTE, groupes=GROUPES_SANTE))
            resultat = resultat.drop(columns="usable")
        if brut:
            sortie.append(en_csv(resultat))
        return "\n\n".join(sortie)

    @tool
    @renvoyer_erreurs
    def calculer_marge(debut: int, fin: int) -> str:
        """Calculate the educational thermal margin against 1150 K for up to 30 timesteps."""
        donnees = fenetre(debut, fin)
        unique("calculer_marge", debut, fin)
        marge = marge_EGT(donnees, temperature_limite=1150.0)
        sortie = []
        if resume:
            sortie.append(resumer_fenetre(marge, ["marge_EGT"], "Thermal-margin summary (K, limit 1150 K)",
                                          noms={"marge_EGT": "EGT margin"}))
        if brut:
            sortie.append(en_csv(marge))
        return "\n\n".join(sortie)

    outils = [lire_observations, estimer_sante, calculer_marge]
    if not brut:    # the 30-timestep limit of the docstrings only applies to raw rows
        for o in outils:
            o.description = o.description.replace(
                "up to 30 timesteps", "up to the whole authorized history")

    if avec_baseline:
        @tool
        @renvoyer_erreurs
        def regle_seuil_marge() -> str:
            """Deterministic rule over the whole authorized history: alert when the EGT
            margin stays below 11.5 K for 3 consecutive usable flights."""
            return str(decision_baseline(observations, seuil_marge=11.5, persistance=3))

        outils.append(regle_seuil_marge)

    return outils


def prompt_regles(instant_decision, documents, chemin=REGLES_PATH):
    """System prompt built from the rules in prompts/agent_rules.md.

    The rules describe the summary outputs (mode_sortie="resume"). Placeholders:
    {t} decision timestep, {t0} start of the last 30 flights, {tm} middle of the
    history, {choix} allowed recommendations.
    """
    regles = Path(chemin).read_text(encoding="utf-8")
    valeurs = {
        "t": instant_decision,
        "t0": max(instant_decision - FENETRE_MAX + 1, 0),
        "tm": instant_decision // 2,
        "choix": "; ".join(RECOMMANDATIONS),
    }
    for nom, valeur in valeurs.items():
        regles = regles.replace("{" + nom + "}", str(valeur))
    return regles + "\n\n# Documents\n\n" + documents


def prompt_systeme(instant_decision, documents):
    """Original prompt, kept as the P0 reference of notebook 02."""
    choix = "; ".join(RECOMMANDATIONS)
    return (
        "You are an aircraft engine analysis assistant for an educational exercise. "
        f"The decision timestep is {instant_decision}. "
        "Use the tools to obtain facts. "
        f"Windows contain at most {FENETRE_MAX} timesteps, including both endpoints. "
        "The exposed tools wrap the Python functions described in the documents. "
        "Distinguish findings, hypotheses, and recommendations; cite your sources.\n"
        "End your answer with exactly one final line of the form\n"
        "RECOMMENDATION: <one of: " + choix + ">\n\n"
        + documents
    )


QUESTION = (
    "Analyze the engine's evolution using the available history. "
    "Compare at least one earlier window and one recent window. "
    "Justify whether to continue monitoring or request a check. "
    "Explain any ambiguities."
)


def _categorie(choix):
    choix = choix.lower()
    # first category mentioned in the line wins ("intensify ...; sensor check if ...")
    trouves = [(choix.find(l), code) for l, code in RECOMMANDATIONS.items() if l in choix]
    if trouves:
        return min(trouves)[1]
    for mot, code in [("sensor", "sensor_check"), ("inspection", "engine_inspection"),
                      ("intensif", "intensify_monitoring"), ("additional", "additional_data"),
                      ("continue", "continue_monitoring")]:
        if mot in choix:
            return code
    return None


def analyser_reponse(texte):
    """Return (category, format_respected).

    format_respected is True only when the answer ends with the requested
    'RECOMMENDATION: ...' line. Otherwise a fallback looks for a 'Final answer'
    line, then for the last recommendation phrase in the end of the text.
    """
    texte = re.sub(r"<think>.*?</think>", "", texte or "", flags=re.DOTALL)
    lignes = re.findall(r"RECOMMENDATION\W*?:\W*(.+)", texte, flags=re.IGNORECASE)
    if lignes:
        code = _categorie(lignes[-1])
        if code:
            return code, True
    final = re.findall(r"final answer\W*?:?\W*\n?\s*(.+)", texte, flags=re.IGNORECASE)
    if final and _categorie(final[-1]):
        return _categorie(final[-1]), False
    fin = texte[-800:].lower()
    positions = [(fin.rfind(l), code) for l, code in RECOMMANDATIONS.items() if l in fin]
    if positions:
        return max(positions)[1], False
    return None, False


def extraire_recommandation(texte):
    """Map the final answer to a recommendation category (None if missing)."""
    return analyser_reponse(texte)[0]


def lancer_agent(
    trajectory_id,
    instant_decision,
    modele="qwen3:8b",
    num_ctx=32768,
    think=None,
    avec_baseline=False,
    recursion_limit=40,
    afficher=None,
    prompt=None,
    question=None,
    refuser_repetitions=True,
    mode_sortie=None,
):
    """Run the agent on one case and return a trace dictionary.

    prompt : None for the rules of prompts/agent_rules.md (`prompt_regles`), or a function
        (instant_decision, documents) -> system prompt string.
    question : user message; None for the default QUESTION.
    mode_sortie : "brut" (CSV rows), "resume" (statistics + sentences) or "les_deux".
        None: "resume" with the default prompt, "brut" with a custom prompt (as in the
        earlier experiments).
    """
    if mode_sortie is None:
        mode_sortie = "resume" if prompt is None else "brut"
    observations = get_measure(trajectory_id)
    observations = observations.loc[observations["timestep"] <= instant_decision].copy()

    llm = ChatOllama(
        model=modele,
        base_url="http://localhost:11434",
        temperature=0,
        num_ctx=num_ctx,
        reasoning=think,
        validate_model_on_init=True,
    )
    agent = create_agent(
        model=llm,
        tools=construire_outils(observations, instant_decision, avec_baseline,
                                refuser_repetitions, mode_sortie),
        system_prompt=(prompt or prompt_regles)(instant_decision, charger_documents()),
    )
    question = question or QUESTION

    trace = {
        "trajectory_id": trajectory_id,
        "instant_decision": instant_decision,
        "modele": modele,
        "num_ctx": num_ctx,
        "think": think,
        "avec_baseline": avec_baseline,
        "refuser_repetitions": refuser_repetitions,
        "mode_sortie": mode_sortie,
        "erreur": None,
        "appels_outils": [],
        "conclusion": None,
        "recommandation": None,
    }
    debut = time.perf_counter()
    trace["etapes"] = []
    trace["tokens_entree_max"] = 0
    dernier = None
    try:
        # Stream the agent loop so each step can be shown live and kept in the trace.
        for mise_a_jour in agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": recursion_limit},
            stream_mode="updates",
        ):
            for noeud in mise_a_jour.values():
                for message in (noeud or {}).get("messages", []):
                    t = round(time.perf_counter() - debut, 1)
                    appels = getattr(message, "tool_calls", None) or []
                    usage = getattr(message, "usage_metadata", None) or {}
                    trace["tokens_entree_max"] = max(trace["tokens_entree_max"],
                                                     usage.get("input_tokens") or 0)
                    for appel in appels:
                        trace["appels_outils"].append({"nom": appel["name"], "args": appel["args"]})
                        trace["etapes"].append({"t_s": t, "type": "appel", "nom": appel["name"],
                                                "args": appel["args"], "id": appel.get("id")})
                        if afficher:
                            afficher(f"  [{t:7.1f}s] CALL   {appel['name']}({appel['args']})")
                    if message.type == "tool":
                        contenu = str(message.content)
                        trace["etapes"].append({"t_s": t, "type": "resultat", "nom": message.name,
                                                "id": getattr(message, "tool_call_id", None),
                                                "contenu": contenu})
                        if afficher:
                            afficher(f"  [{t:7.1f}s] RESULT {message.name}: {contenu[:150]}...")
                    elif message.type == "ai" and not appels:
                        dernier = message
                        if afficher:
                            afficher(f"  [{t:7.1f}s] ANSWER ({len(str(message.content))} characters)")
        trace["conclusion"] = dernier.content if dernier is not None else None
        trace["recommandation"], trace["format_respecte"] = analyser_reponse(trace["conclusion"])
    except Exception as exc:  # recursion limit, context overflow, tool errors, ...
        trace["erreur"] = f"{type(exc).__name__}: {exc}"
    trace["duree_s"] = round(time.perf_counter() - debut, 1)
    trace["nb_appels_outils"] = len(trace["appels_outils"])
    return trace
