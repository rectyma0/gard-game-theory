"""
Builds the LaTeX tables of Part E from the saved runs (no re-execution).

    python -m gard.experiments.make_tables
    -> results/tables_E.tex   (to \\input in the report, or to paste into Part E)

Tables produced, for each family (TSP, continuous) found in results/raw:
    1. mean +- std of the final error (gap % for TSP, f - f* for continuous), best mean in bold
    2. best value found
    3. success rate and mean evaluations to reach the target (successful runs only)
    4. Wilcoxon test, GA-RD against each reference: + / = / - after Holm correction
and, once for all instances:
    5. time cost of the game component
    6. sensitivity study (if results/sensitivity_summary.csv exists)
"""
import argparse
import csv
import os

import numpy as np

from . import config as cfg
from .stats import load_runs, summarise, compare_to_reference

REFS = ["fixed_0", "fixed_1", "fixed_2", "fixed_3", "fixed_4", "uniform", "pm", "ap", "rd0"]
ALL = REFS + ["rd"]
ORDER = {"tsp": ["eil51", "berlin52", "st70", "kroA100"],
         "continuous": ["rastrigin_10", "rastrigin_30", "rosenbrock_10", "rosenbrock_30",
                        "ackley_10", "ackley_30"]}
CHUNK = {"tsp": 4, "continuous": 3}
FAMILY_NAME = {"tsp": "TSP", "continuous": "Fonctions continues"}


# ------------------------------------------------------------------ formatting helpers
def esc(text):
    return str(text).replace("_", "\\_")


def sci(v):
    if v == 0:
        return "0"
    if 1e-2 <= abs(v) < 1e3:
        return "%.3g" % v
    m, e = ("%.1e" % v).split("e")
    return "$%s\\!\\times\\!10^{%d}$" % (m, int(e))


def num(v, family):
    return "%.2f" % v if family == "tsp" else sci(v)


def inst_label(name):
    if "_" in name and name.split("_")[0] in ("rastrigin", "rosenbrock", "ackley"):
        f, d = name.split("_")
        return "%s $D{=}%s$" % (f.capitalize(), d)
    return esc(name)


def method_label(m, ops):
    if m.startswith("fixed_"):
        return "%s seul" % esc(ops[int(m.split("_")[1])])
    return {"uniform": "Uniforme", "pm": "PM", "ap": "AP",
            "rd0": "GA-RD ($\\lambda=0$)", "rd": "\\textbf{GA-RD}"}[m]


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def table(caption, label, header, rows, spec):
    lines = ["\\begin{table}[!htbp]", "\\centering", "\\scriptsize",
             "\\begin{tabular}{%s}" % spec, "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\caption{%s}" % caption,
              "\\label{%s}" % label, "\\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ data
def collect(raw_dir):
    data = load_runs(raw_dir)
    out = {}
    for inst, tags in data.items():
        problem = cfg.get_problem(inst)
        summ = {t: summarise(problem, runs) for t, runs in tags.items()}
        any_run = next(iter(tags.values()))[0]
        out[inst] = dict(problem=problem, summ=summ, ops=[str(o) for o in any_run["operator_names"]],
                         n_runs=len(next(iter(tags.values()))),
                         tests=(compare_to_reference(summ, "rd") if "rd" in summ and len(summ) > 1 else []))
    return out


def ordered(instances, family, info):
    names = [i for i in instances if info[i]["problem"].family == family]
    known = [i for i in ORDER[family] if i in names]
    return known + sorted(i for i in names if i not in known)


# ------------------------------------------------------------------ tables
def t_mean_std(family, insts, info):
    ops = info[insts[0]]["ops"]
    out = []
    for k, cols in enumerate(chunks(insts, CHUNK[family]), 1):
        best = {i: min(info[i]["summ"][m]["mean"] for m in ALL if m in info[i]["summ"]) for i in cols}
        rows = []
        for m in ALL:
            cells = []
            for i in cols:
                s = info[i]["summ"].get(m)
                if s is None:
                    cells.append("--")
                    continue
                txt = "%s $\\pm$ %s" % (num(s["mean"], family), num(s["std"], family))
                cells.append("\\textbf{%s}" % txt if s["mean"] == best[i] else txt)
            rows.append([method_label(m, ops)] + cells)
        unit = "écart à l'optimum (\\%)" if family == "tsp" else "erreur $f-f^\\ast$"
        out.append(table("%s : moyenne $\\pm$ écart-type de l'%s sur %d exécutions (%s). En gras : meilleure moyenne."
                         % (FAMILY_NAME[family], unit.split(" (")[0], info[cols[0]]["n_runs"], unit),
                         "tab:E_meanstd_%s_%d" % (family, k),
                         ["Méthode"] + [inst_label(i) for i in cols], rows, "l" + "c" * len(cols)))
    return "\n".join(out)


def t_best(family, insts, info):
    ops = info[insts[0]]["ops"]
    rows = [[method_label(m, ops)] + [num(info[i]["summ"][m]["best"], family) if m in info[i]["summ"] else "--"
                                      for i in insts] for m in ALL]
    unit = "écart à l'optimum (\\%)" if family == "tsp" else "erreur $f-f^\\ast$"
    return table("%s : meilleure valeur trouvée (%s) sur l'ensemble des exécutions." %
                 (FAMILY_NAME[family], unit), "tab:E_best_%s" % family,
                 ["Méthode"] + [inst_label(i) for i in insts], rows, "l" + "c" * len(insts))


def t_success(family, insts, info):
    ops = info[insts[0]]["ops"]
    rows = []
    for m in ALL:
        cells = []
        for i in insts:
            s = info[i]["summ"].get(m)
            if s is None or np.isnan(s["success"]):
                cells.append("--")
            elif np.isnan(s["fe_target"]):
                cells.append("%.2f" % s["success"] if s["success"] > 0 else "0")
            else:
                cells.append("%.2f (%.1fk)" % (s["success"], s["fe_target"] / 1000.0))
        rows.append([method_label(m, ops)] + cells)
    thr = ("écart $\\le %g\\,\\%%$" % cfg.SUCCESS_TSP_GAP if family == "tsp" else
           "erreur $\\le$ seuil par fonction (Rastrigin et Ackley : $10^{-4}$, Rosenbrock : $10$)")
    return table("%s : taux de succès (%s) et, entre parenthèses, nombre moyen d'évaluations (en milliers) "
                 "pour atteindre le seuil, calculé sur les exécutions réussies. « 0 » : aucun succès."
                 % (FAMILY_NAME[family], thr), "tab:E_success_%s" % family,
                 ["Méthode"] + [inst_label(i) for i in insts], rows, "l" + "c" * len(insts))


def t_wilcoxon(family, insts, info):
    ops = info[insts[0]]["ops"]
    sym = {"better": "$+$", "worse": "$-$", "no sig. diff.": "$=$"}
    rows = []
    for ref in REFS:
        cells, w, t, l = [], 0, 0, 0
        for i in insts:
            v = {r["vs"]: r["verdict"] for r in info[i]["tests"]}.get(ref)
            if v is None:
                cells.append("--")
                continue
            cells.append(sym[v])
            w, t, l = w + (v == "better"), t + (v == "no sig. diff."), l + (v == "worse")
        rows.append([method_label(ref, ops)] + cells + ["%d/%d/%d" % (w, t, l)])
    return table("%s : test de Wilcoxon apparié de GA-RD contre chaque référence, avec correction de Holm "
                 "(niveau $0{,}05$). $+$ : GA-RD significativement meilleur ; $=$ : pas de différence significative ; "
                 "$-$ : GA-RD significativement moins bon. Dernière colonne : nombre de $+/=/-$." %
                 FAMILY_NAME[family], "tab:E_wilcoxon_%s" % family,
                 ["Référence"] + [inst_label(i) for i in insts] + ["$+/=/-$"], rows,
                 "l" + "c" * len(insts) + "c")


def t_time(insts, info):
    rows = []
    for i in insts:
        s = info[i]["summ"]
        if "uniform" not in s or "rd" not in s:
            continue
        share = 100.0 * s["rd"]["t_alloc"] / s["rd"]["time"] if s["rd"]["time"] > 0 else float("nan")
        rows.append([inst_label(i), "%.2f" % s["uniform"]["time"], "%.2f" % s["rd"]["time"],
                     "%.3f" % s["rd"]["t_alloc"], "%.2f" % share])
    return table("Temps de calcul moyen par exécution (secondes) et surcoût du composant jeu. "
                 "\\og Jeu \\fg{} : temps passé dans la mise à jour de l'allocateur de GA-RD. Les temps totaux "
                 "ont été mesurés avec plusieurs exécutions en parallèle et sont donc approximatifs ; "
                 "la dernière colonne est la part du jeu dans le temps de GA-RD.",
                 "tab:E_time", ["Instance", "Uniforme (s)", "GA-RD (s)", "Jeu (s)", "Jeu / GA-RD (\\%)"],
                 rows, "lcccc")


def t_sensitivity(path):
    if not os.path.exists(path):
        return "% (no sensitivity file found: run gard.experiments.sensitivity first)\n"
    with open(path) as fh:
        rows_csv = list(csv.DictReader(fh))
    insts = []
    for r in rows_csv:
        if r["instance"] not in insts:
            insts.append(r["instance"])
    fam = {i: cfg.get_problem(i).family for i in insts}
    cur = cfg.method_params("rd")
    names = {"lam": "$\\lambda$", "eta": "$\\eta$", "p_min": "$p_{\\min}$", "alpha": "$\\alpha$"}
    rows = []
    for p in ("lam", "eta", "p_min", "alpha"):
        for r in [x for x in rows_csv if x["param"] == p and x["instance"] == insts[0]]:
            v = float(r["value"])
            mark = "$^\\ast$" if abs(v - cur[p]) < 1e-12 else ""
            cells = []
            for i in insts:
                m = next(x for x in rows_csv if x["param"] == p and x["instance"] == i
                         and abs(float(x["value"]) - v) < 1e-12)
                cells.append("%s $\\pm$ %s" % (num(float(m["mean"]), fam[i]), num(float(m["std"]), fam[i])))
            rows.append([names[p], "%g%s" % (v, mark)] + cells)
    return table("Étude de sensibilité de GA-RD : moyenne $\\pm$ écart-type de l'erreur finale (écart en \\% pour le TSP) "
                 "quand un seul paramètre varie, les autres gardant leur valeur retenue ($^\\ast$).",
                 "tab:E_sensitivity", ["Paramètre", "Valeur"] + [inst_label(i) for i in insts], rows,
                 "ll" + "c" * len(insts))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(cfg.RESULTS_DIR, "raw"))
    ap.add_argument("--sens", default=os.path.join(cfg.RESULTS_DIR, "sensitivity_summary.csv"))
    ap.add_argument("--out", default=os.path.join(cfg.RESULTS_DIR, "tables_E.tex"))
    args = ap.parse_args()

    info = collect(args.raw)
    parts = ["%% Generated by gard.experiments.make_tables : do not edit by hand.\n"
             "%% Needs the packages already used by the report (booktabs, amsmath)."]
    for family in ("tsp", "continuous"):
        insts = ordered(list(info), family, info)
        if not insts:
            continue
        parts += ["\n%% ---------------- %s ----------------" % FAMILY_NAME[family],
                  t_mean_std(family, insts, info), t_best(family, insts, info),
                  t_success(family, insts, info), t_wilcoxon(family, insts, info)]
    parts += ["\n%% ---------------- time ----------------", t_time(sorted(info), info),
              "\n%% ---------------- sensitivity ----------------", t_sensitivity(args.sens)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf8") as fh:
        fh.write("\n".join(parts))
    print("written", os.path.abspath(args.out))


if __name__ == "__main__":
    main()