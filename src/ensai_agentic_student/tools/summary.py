"""Summarise a table of per-flight values into window statistics and sentences.

Why: a 30-row table of six noisy columns is hard for a small LLM to read (it
mis-reads minima/maxima and cannot tell noise from a trend), and a call can
only cover 30 flights. Here the tool does the arithmetic and returns, per
variable: mean per sub-window, least-squares slope, the change between
consecutive sub-windows and whether that change is larger than the noise.

The output size does not depend on the window length, so a summary call can
cover the whole authorised history.
"""
import numpy as np
import pandas as pd

Z_SEUIL = 3.0       # |z| below this: a slope / change is called "within noise"
FACTEUR_FORME = 2.0  # last-window slope >= 2x first-window slope: "accelerating"


def _stats(x, y):
    """Mean, OLS slope per flight, slope z-score and residual std of one sub-window."""
    n = len(y)
    out = {"n": n, "debut": int(x.min()) if n else None, "fin": int(x.max()) if n else None,
           "moy": np.nan, "pente": np.nan, "z_pente": np.nan, "std": np.nan}
    if n == 0:
        return out
    out["moy"] = float(np.mean(y))
    if n >= 3:
        pente, ordonnee = np.polyfit(x, y, 1)
        residus = y - (pente * x + ordonnee)
        s = float(np.sqrt(np.sum(residus**2) / (n - 2)))
        sxx = float(np.sum((x - x.mean()) ** 2))
        out["pente"] = float(pente)
        out["std"] = s
        out["z_pente"] = float(pente / (s / np.sqrt(sxx))) if s > 0 and sxx > 0 else np.nan
    return out


def _nombre(v):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.4g}"


def _signe(v):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:+.4g}"


def _decouper(timesteps, n_fenetres):
    """Split the sorted timesteps into n consecutive groups of (almost) equal length."""
    return [g for g in np.array_split(np.sort(timesteps), n_fenetres) if len(g)]


def resumer_colonnes(table, colonnes, noms=None, n_fenetres=3, unite_pente=100):
    """Summarise `colonnes` of `table` (must contain `timestep`, optional `usable`).

    Returns a dict {"resume": [per-variable dicts], "texte": str}.
    Rows with usable == False or non-finite values are ignored (and counted).
    """
    noms = noms or {}
    table = table.sort_values("timestep")
    rows = []
    n_total = len(table)
    for col in colonnes:
        valides = np.isfinite(table[col].astype(float))
        if "usable" in table.columns:
            valides &= table["usable"].eq(True).fillna(False)
        t = table.loc[valides, "timestep"].to_numpy(float)
        y = table.loc[valides, col].to_numpy(float)
        n_ignorees = n_total - len(t)
        n_f = n_fenetres if len(t) >= 3 * n_fenetres else max(1, len(t) // 3)
        groupes = _decouper(t, n_f) if len(t) else []
        fenetres = []
        for g in groupes:
            masque = np.isin(t, g)
            fenetres.append(_stats(t[masque], y[masque]))
        global_ = _stats(t, y)
        changements = []
        for a, b in zip(fenetres[:-1], fenetres[1:]):
            diff = b["moy"] - a["moy"]
            se = np.sqrt(a["std"] ** 2 / a["n"] + b["std"] ** 2 / b["n"]) if a["n"] > 2 and b["n"] > 2 else np.nan
            z = diff / se if np.isfinite(se) and se > 0 else np.nan
            changements.append({"de": (a["debut"], a["fin"]), "vers": (b["debut"], b["fin"]),
                                "diff": float(diff), "z": float(z) if np.isfinite(z) else np.nan})
        rows.append({"variable": col, "nom": noms.get(col, col), "ignorees": n_ignorees,
                     "fenetres": fenetres, "global": global_, "changements": changements})
    return {"resume": rows, "texte": _vers_texte(rows, unite_pente)}


def _forme(fenetres):
    """Describe how the rate of change evolves across sub-windows."""
    pentes = [w for w in fenetres if np.isfinite(w["pente"])]
    if len(pentes) < 2:
        return "shape n/a"
    if all(not np.isfinite(w["z_pente"]) or abs(w["z_pente"]) < Z_SEUIL for w in pentes):
        return "flat (within noise)"
    sig_dernier = np.isfinite(pentes[-1]["z_pente"]) and abs(pentes[-1]["z_pente"]) >= Z_SEUIL
    sig_premier = np.isfinite(pentes[0]["z_pente"]) and abs(pentes[0]["z_pente"]) >= Z_SEUIL
    a, b = pentes[0]["pente"], pentes[-1]["pente"]
    total = fenetres[-1]["moy"] - fenetres[0]["moy"]
    # Acceleration needs a clear trend in the last sub-window AND a last rate at least
    # FACTEUR_FORME times the first, in the direction of the total change. The earlier
    # rule also accepted "no clear trend at first", which fired on 36 % of normal
    # engines for the thermal margin (see the calibration in the report).
    if sig_dernier and abs(b) >= FACTEUR_FORME * abs(a) and b * total > 0:
        return f"ACCELERATING (last rate {abs(b / a) if a else np.inf:.1f}x the first)"
    if sig_premier and sig_dernier and a * b < 0:
        return "direction reverses"
    if sig_premier and not sig_dernier:
        return "slowing down (clear trend at first, within noise in the last sub-window)"
    if sig_premier and abs(b) <= abs(a) / FACTEUR_FORME:
        return "slowing down"
    if sig_premier or sig_dernier:
        return "steady (roughly constant rate)"
    return "flat (no sub-window trend above the noise)"


def _vers_texte(rows, unite_pente):
    lignes = []
    for r in rows:
        g = r["global"]
        if g["n"] == 0:
            lignes.append(f"- {r['nom']}: no usable observation in this window.")
            continue
        ws = r["fenetres"]
        moyennes = " -> ".join(_nombre(w["moy"]) for w in ws)
        total = ws[-1]["moy"] - ws[0]["moy"]
        phrase = f"- {r['nom']}: mean {moyennes}"
        if len(ws) > 1:
            entre = ", ".join(_signe(c["diff"]) for c in r["changements"])
            phrase += f"; change between sub-windows {entre} (total {_signe(total)})"
            pentes = ", ".join(_signe(w["pente"] * unite_pente) for w in ws)
            phrase += f"; rate per {unite_pente} flights {pentes}: {_forme(ws)}"
        if r["ignorees"]:
            phrase += f" ({r['ignorees']} unusable flight(s) ignored)"
        lignes.append(phrase + ".")
    return "\n".join(lignes)


def _code_forme(r):
    """Shape code of one summarised variable: accelerating, slowing, reverses, steady, flat or na."""
    if r["global"]["n"] == 0:
        return "na"
    texte = _forme(r["fenetres"]) if len(r["fenetres"]) > 1 else "shape n/a"
    for prefixe, code in [("ACCELERATING", "accelerating"), ("slowing", "slowing"),
                          ("direction", "reverses"), ("steady", "steady"), ("flat", "flat")]:
        if texte.startswith(prefixe):
            return code
    return "na"


def _sens(r):
    ws = r["fenetres"]
    return "rising" if ws[-1]["moy"] > ws[0]["moy"] else "falling"


def verdict(rows, groupes=()):
    """One line that names the variables whose rate of change is increasing.

    groupes : [(label, [columns])]: when every column of a group accelerates they are
        reported together, e.g. "HPC efficiency and corrected flow both falling and accelerating".
    """
    par_col = {r["variable"]: r for r in rows}
    code = {c: _code_forme(r) for c, r in par_col.items()}
    dits, vus = [], set()
    for label, cols in groupes:
        cols = [c for c in cols if c in par_col]
        if len(cols) > 1 and all(code[c] == "accelerating" for c in cols):
            sens = {_sens(par_col[c]) for c in cols}
            mot = "both" if len(cols) == 2 else "all"
            dits.append(f"{label} {mot} {'/'.join(sorted(sens))} and accelerating")
            vus.update(cols)
    for c, r in par_col.items():
        if code[c] == "accelerating" and c not in vus:
            dits.append(f"{r['nom']} {_sens(r)} and accelerating")
    if dits:
        reste = [r["nom"] for c, r in par_col.items() if code[c] != "accelerating"]
        fin = f" Not accelerating: {len(reste)} other variable(s)." if reste else ""
        return "Verdict: " + "; ".join(dits) + "." + fin
    stables = [f"{r['nom']} {_sens(r)}" for c, r in par_col.items() if code[c] == "steady"]
    base = "Verdict: no variable is accelerating."
    if stables:
        return base + " Steady drift (constant rate): " + ", ".join(stables) + "."
    return base + " All others are flat within noise, slowing down or reversing."


def _phrase_conditions(rows, noms):
    """One line: are the operating conditions comparable between sub-windows?"""
    bouge = []
    for r in rows:
        zs = [abs(c["z"]) for c in r["changements"] if np.isfinite(c["z"])]
        if zs and max(zs) >= Z_SEUIL:
            bouge.append(r["nom"])
    if bouge:
        return "Operating conditions that changed between sub-windows: " + ", ".join(bouge) + "."
    return "Operating conditions (" + ", ".join(r["nom"] for r in rows) + ") are stable across sub-windows."


def resumer_fenetre(table, colonnes, titre, noms=None, n_fenetres=3, conditions=None, groupes=()):
    """Text block for the model: header + one sentence per variable.

    conditions : optional columns summarised in a single stability sentence.
    groupes : optional [(label, [columns])] passed to `verdict`.
    """
    r = resumer_colonnes(table, colonnes, noms=noms, n_fenetres=n_fenetres)
    t = table["timestep"]
    n_f = len(r["resume"][0]["fenetres"])
    fenetres = ", ".join(f"{w['debut']}-{w['fin']}" for w in r["resume"][0]["fenetres"])
    entete = (f"{titre}: flights {int(t.min())}-{int(t.max())}, {n_f} consecutive "
              f"sub-windows ({fenetres}). Means are listed in that order; "
              f"'within noise' = less than {Z_SEUIL:g}x the flight-to-flight scatter.")
    texte = entete + "\n" + r["texte"]
    if conditions:
        texte += "\n" + _phrase_conditions(
            resumer_colonnes(table, conditions, noms=noms, n_fenetres=n_fenetres)["resume"], noms)
    texte += "\n" + verdict(r["resume"], groupes)
    return texte
