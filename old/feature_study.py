"""Qué variables de la tabla de la placa sirven más a cada modelo (RF, GB, SVM).

    .venv/bin/python feature_study.py --data data/real/old/dataset_total_16_11.csv

Usa exactamente los mismos 30 tests que cross_validate.py (5 pliegues por sesiones x 6
repeticiones, semilla 0) y prueba muchos subconjuntos de variables:

  solo        cada variable sola
  grupos      todas las combinaciones de los grupos energía, posición, RX y detector
  quitar_una  el modelo completo quitando cada variable (con las 8 del CIR y con las 14)
  adelante    selección hacia delante: se añade cada vez la variable que más mejora
              (con las 14 candidatas y solo con las 8 del CIR)
  regla       sin ML: INSIDE si el detector ve a alguien a menos de 1,5 m

Sobre las variables del detector (dist_detector_m, pendiente_m_s, score_*...): en las sesiones
mixtas (B11-B18, las que tienen DUDOSO) la etiqueta se sacó de dist_detector_m con un umbral de
1,5 m. Medir el acierto en esas sesiones con esas variables sería medir si el modelo copia la regla
con la que se etiquetó. Por eso la métrica principal se calcula solo en las sesiones "limpias"
(etiquetadas por escenario). En entrenamiento sí entran todas las sesiones.

Guarda en --out (por defecto results/variables_<DD_MM>/): resultados.csv (una fila por modelo,
subconjunto y test), resumen.csv, solo.png, grupos.png, quitar_una.png, adelante.png e informe.txt.
No toca results/historial.csv.
"""
import argparse
import itertools
import re
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from cross_validate import folds
from uwb import config, plots
from uwb.board_table import build_board_table, read_board_table
from uwb.models import MODULES

# Una "variable" puede ser varias columnas: la fase va como seno y coseno
VARIABLES = {
    "energia_cerca_db": ["energia_cerca_db"],
    "energia_lejos_db": ["energia_lejos_db"],
    "pico_residuo_db": ["pico_residuo_db"],
    "tap_pico_residuo_m": ["tap_pico_residuo_m"],
    "tap_fuerte_m": ["tap_fuerte_m"],
    "coherencia_RX": ["coherencia_RX"],
    "ratio_potencia_RX_db": ["ratio_potencia_RX_db"],
    "fase_RX": ["fase_sin", "fase_cos"],
    "dist_detector_m": ["dist_detector_m"],
    "pendiente_m_s": ["pendiente_m_s"],
    "dist_std_m": ["dist_std_m"],
    "detector_presente": ["detector_presente"],
    "score_medio": ["score_medio"],
    "score_max": ["score_max"],
}
GROUPS = {
    "energía": ["energia_cerca_db", "energia_lejos_db", "pico_residuo_db"],
    "posición": ["tap_pico_residuo_m", "tap_fuerte_m"],
    "RX": ["coherencia_RX", "ratio_potencia_RX_db", "fase_RX"],
    "detector": ["dist_detector_m", "pendiente_m_s", "dist_std_m", "detector_presente", "score_medio", "score_max"],
}
CIR = GROUPS["energía"] + GROUPS["posición"] + GROUPS["RX"]   # las 8 que se usan ahora
ALL = CIR + GROUPS["detector"]
DETECTOR = set(GROUPS["detector"])
CLASSES = ["DENTRO", "FUERA_NO_ZONA_O_NADIE", "FUERA_ZONA"]


def short(subset):
    return "+".join(subset)


def mixed_sessions(path):
    """Sesiones con más de una etiqueta (o con DUDOSO): las etiquetadas con la distancia del detector."""
    raw = read_board_table(path)
    labels = raw["etiqueta"].astype(str).str.strip().str.upper()
    per_session = labels.groupby(raw["sesion"].astype(str)).agg(lambda s: set(s))
    return sorted(s for s, values in per_session.items() if len(values) > 1 or "DUDOSO" in values)


def build(name):
    model = MODULES[name].build()
    if name == "svm":   # predict() de SVC no usa las probabilidades: mismas predicciones, 6 veces más rápido
        model.set_params(svc__probability=False)
    if name == "rf":    # el paralelismo va por tests
        model.set_params(n_jobs=1)
    return model


def rates(y, pred):
    inside, pred_inside = y == config.POSITIVE, pred == config.POSITIVE
    return (balanced_accuracy_score(y, pred), float(np.mean(pred_inside[~inside])), float(np.mean(~pred_inside[inside])))


def score(table, test, clean, pred):
    """Métricas de un test: en todas las sesiones de test y solo en las limpias, y acierto por situación."""
    y = table["label"].to_numpy()[test]
    row = dict(zip(["bal_todas", "falsos_inside_todas", "no_detectados_todas"], rates(y, pred)))
    keep = clean[test]
    row.update(zip(["bal", "falsos_inside", "no_detectados"], rates(y[keep], pred[keep])))
    raw = table["raw_label"].to_numpy()[test][keep]
    for c in CLASSES:
        row[f"acierto {c}"] = float(np.mean(pred[keep][raw == c] == y[keep][raw == c])) if (raw == c).any() else np.nan
    return row


def fit_one(name, X, y, train, test):
    return build(name).fit(X[train], y[train]).predict(X[test])


class Study:
    def __init__(self, table, clean, splits, n_jobs):
        self.table, self.clean, self.splits, self.n_jobs = table, clean, splits, n_jobs
        self.y = table["label"].to_numpy()
        self.cache, self.rows = {}, []

    def run(self, name, subset):
        """Media de los 30 tests de un modelo con un subconjunto (se guarda para no repetirlo)."""
        key = (name, tuple(sorted(subset)))
        if key not in self.cache:
            X = self.table[[c for v in subset for c in VARIABLES[v]]].to_numpy(float)
            preds = Parallel(n_jobs=self.n_jobs)(
                delayed(fit_one)(name, X, self.y, train, test) for _, _, train, test in self.splits)
            rows = []
            for (split, _, _, test), pred in zip(self.splits, preds):
                row = {"modelo": name, "subconjunto": short(sorted(subset)), "n_variables": len(subset),
                       "detector": bool(DETECTOR & set(subset)), "split": split}
                row.update(score(self.table, test, self.clean, pred))
                rows.append(row)
            self.rows += rows
            self.cache[key] = pd.DataFrame(rows)
        return self.cache[key]

    def mean(self, name, subset, metric="bal"):
        return self.run(name, subset)[metric].mean()

    def forward(self, name, candidates):
        """Camino completo de selección hacia delante: [(variable añadida, resultado de los 30 tests)]."""
        chosen, path = [], []
        while len(chosen) < len(candidates):
            rest = [v for v in candidates if v not in chosen]
            best = max(rest, key=lambda v: self.mean(name, chosen + [v]))
            chosen.append(best)
            path.append((best, self.run(name, chosen)))
            print(f"    {name} {len(chosen):2d}: + {best:<22} {path[-1][1]['bal'].mean():.4f}", flush=True)
        return path


def rule_baseline(table, clean, splits):
    """Sin ML: INSIDE si el detector ve a alguien a menos de 1,5 m (la regla con la que se etiquetó B11-B18)."""
    pred_all = np.where((table["detector_presente"] > 0) & (table["dist_detector_m"] >= 0)
                        & (table["dist_detector_m"] < config.UNLOCK_ZONE_M), config.POSITIVE, "outside")
    rows = []
    for split, _, _, test in splits:
        row = {"modelo": "regla", "subconjunto": "dist_detector_m < 1,5 m", "n_variables": 1, "detector": True,
               "split": split}
        row.update(score(table, test, clean, pred_all[test]))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- gráficas

def label(v):
    return f"{v}  ·det" if v in DETECTOR else v


def dot_panels(frames, title, xlabel, out, zero=None, xlim=None):
    """Un panel por modelo: un punto por fila con la media y una barra con la desviación de los 30 tests."""
    order = frames[plots.MODEL_ORDER[0]].index
    fig, axes = plt.subplots(1, len(frames), figsize=(3.3 * len(frames) + 1.6, 0.34 * len(order) + 1.4), sharey=True)
    for ax, name in zip(axes, plots.MODEL_ORDER):
        part = frames[name].loc[order]
        ypos = np.arange(len(order))[::-1]
        ax.errorbar(part["mean"], ypos, xerr=part["std"], fmt="o", color=plots.model_color(name),
                    ecolor=plots.GRID, elinewidth=2, markersize=6, capsize=0)
        if zero is not None:
            ax.axvline(zero, color=plots.TEXT_2, linewidth=0.8)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_yticks(ypos, [label(v) for v in order])
        ax.set_title(MODULES[name].TITLE, fontsize=10, loc="left")
        ax.grid(axis="x", color=plots.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def forward_plot(paths, rule, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, [("ALL", "Candidatas: las 14 variables"), ("CIR", "Candidatas: solo las 8 del CIR")]):
        for name in plots.MODEL_ORDER:
            path = paths[key][name]
            means = [r["bal"].mean() for _, r in path]
            n = np.arange(1, len(path) + 1)
            ax.plot(n, means, "-o", color=plots.model_color(name), linewidth=2, markersize=5, label=MODULES[name].TITLE)
        ax.axhline(rule, color=plots.TEXT_2, linestyle="--", linewidth=1)
        ax.text(1, rule, "regla del detector (sin ML)", va="bottom", ha="left", fontsize=8, color=plots.TEXT_2)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("número de variables")
        ax.set_xticks(n)
        ax.grid(color=plots.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    axes[0].set_ylabel("exactitud equilibrada (sesiones limpias)")
    axes[0].legend(frameon=False, loc="center right")
    fig.suptitle("Selección hacia delante: se añade cada vez la variable que más mejora", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def groups_plot(summary, out):
    combos = group_combos()
    names = [" + ".join(c) for c in combos]
    grid = np.array([[summary[(m, short(sorted(v for g in c for v in GROUPS[g])))]["bal"] for m in plots.MODEL_ORDER]
                     for c in combos])
    order = np.argsort(-grid.mean(axis=1))
    grid, names = grid[order], [names[i] for i in order]
    fig, ax = plt.subplots(figsize=(6.2, 0.36 * len(names) + 1.2))
    ax.imshow(grid, cmap=matplotlib.colors.ListedColormap(plots.SEQUENTIAL), vmin=0.6, vmax=1.0, aspect="auto")
    for i in range(len(names)):
        for j in range(len(plots.MODEL_ORDER)):
            ax.text(j, i, f"{grid[i, j]:.1%}", ha="center", va="center", fontsize=9,
                    color="white" if grid[i, j] > 0.88 else plots.TEXT)
    ax.set_xticks(range(3), [MODULES[m].TITLE for m in plots.MODEL_ORDER])
    ax.set_yticks(range(len(names)), names)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Exactitud equilibrada por grupos de variables (sesiones limpias)", fontsize=11, loc="left", pad=24)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def group_combos():
    keys = list(GROUPS)
    return [list(c) for k in range(1, len(keys) + 1) for c in itertools.combinations(keys, k)]


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--out")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()

    match = re.search(r"(\d{1,2}_\d{1,2})", Path(args.data).stem)
    out = Path(args.out) if args.out else Path("results") / f"variables_{match.group(1) if match else Path(args.data).stem}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    table = build_board_table(args.data, with_detector=True)
    mixed = mixed_sessions(args.data)
    clean = ~table["session"].isin(mixed).to_numpy()
    splits = list(folds(table, args.folds, args.repeats, args.seed))
    print(f"{len(table)} ventanas, {table['session'].nunique()} sesiones; métrica principal en las "
          f"{table.loc[clean, 'session'].nunique()} limpias (fuera: {', '.join(mixed)})\n")
    study = Study(table, clean, splits, args.jobs)

    print("solo / grupos / quitar una...", flush=True)
    for name in plots.MODEL_ORDER:
        for v in ALL:
            study.run(name, [v])
        for combo in group_combos():
            study.run(name, [v for g in combo for v in GROUPS[g]])
        for base in (CIR, ALL):
            for v in base:
                study.run(name, [x for x in base if x != v])
    print("selección hacia delante...", flush=True)
    paths = {"ALL": {}, "CIR": {}}
    for key, candidates in (("CIR", CIR), ("ALL", ALL)):
        for name in plots.MODEL_ORDER:
            paths[key][name] = study.forward(name, candidates)

    rule = rule_baseline(table, clean, splits)
    results = pd.concat([pd.DataFrame(study.rows), rule], ignore_index=True)
    results.to_csv(out / "resultados.csv", index=False)
    metrics = ["bal", "falsos_inside", "no_detectados", "bal_todas", "falsos_inside_todas", "no_detectados_todas"] + \
              [f"acierto {c}" for c in CLASSES]
    agg = results.groupby(["modelo", "subconjunto", "n_variables", "detector"])[metrics].agg(["mean", "std"]).round(4)
    agg.columns = [f"{m}_{s}" if s == "std" else m for m, s in agg.columns]
    agg.reset_index().sort_values(["modelo", "bal"], ascending=[True, False]).to_csv(out / "resumen.csv", index=False)
    summary = {(m, s): r for (m, s), r in results.groupby(["modelo", "subconjunto"])[metrics].mean().iterrows()}

    def stats(name, subset):
        r = study.run(name, subset)
        return pd.Series({"mean": r["bal"].mean(), "std": r["bal"].std()})

    def delta(name, base, subset):
        """Cambio respecto a base, emparejado test a test (los mismos 30 tests)."""
        d = study.run(name, subset)["bal"].to_numpy() - study.run(name, base)["bal"].to_numpy()
        return pd.Series({"mean": d.mean(), "std": d.std(ddof=1), "mejor": int((d > 0).sum()), "peor": int((d < 0).sum())})

    solo = {n: pd.DataFrame({v: stats(n, [v]) for v in ALL}).T for n in plots.MODEL_ORDER}
    order = pd.concat(solo.values(), axis=1)["mean"].mean(axis=1).sort_values(ascending=False).index
    solo = {n: f.loc[order] for n, f in solo.items()}
    dot_panels(solo, f"Cada variable sola (media y desviación en {len(splits)} tests, sesiones limpias)",
               "exactitud equilibrada", out / "solo.png", zero=0.5, xlim=(0.3, 1.02))

    drops = {}
    for tag, base in (("CIR", CIR), ("ALL", ALL)):
        frames = {n: pd.DataFrame({v: delta(n, base, [x for x in base if x != v]) for v in base}).T for n in plots.MODEL_ORDER}
        o = pd.concat(frames.values(), axis=1)["mean"].mean(axis=1).sort_values().index
        drops[tag] = {n: f.loc[o] for n, f in frames.items()}
    fig_rows = []
    for tag, title in (("CIR", "las 8 del CIR"), ("ALL", "las 14 variables")):
        path = out / f"quitar_una_{tag.lower()}.png"
        dot_panels(drops[tag], f"Cambio al quitar cada variable del modelo con {title} (mismos {len(splits)} tests)",
                   "cambio de exactitud equilibrada", path, zero=0.0)
        fig_rows.append(path)
    groups_plot(summary, out / "grupos.png")
    rule_bal = rule["bal"].mean()
    forward_plot(paths, rule_bal, out / "adelante.png")

    # ---------------- informe de texto
    lines = [f"Datos: {args.data} — {len(table)} ventanas, {table['session'].nunique()} sesiones",
             f"Métrica principal: exactitud equilibrada en las {table.loc[clean, 'session'].nunique()} sesiones limpias "
             f"(sin {', '.join(mixed)}), media de {len(splits)} tests", ""]
    ref = {n: stats(n, CIR) for n in plots.MODEL_ORDER}
    lines.append("REFERENCIA (las 8 del CIR, lo que se usa ahora) / CON LAS 14:")
    for n in plots.MODEL_ORDER:
        a, b = summary[(n, short(sorted(CIR)))], summary[(n, short(sorted(ALL)))]
        lines.append(f"  {MODULES[n].TITLE:<18} CIR {a['bal']:.3f} (falsos INSIDE {a['falsos_inside']:.3f}, no detectados "
                     f"{a['no_detectados']:.3f}) | 14 vars {b['bal']:.3f} (falsos INSIDE {b['falsos_inside']:.3f}, "
                     f"no detectados {b['no_detectados']:.3f})")
    r = rule.mean(numeric_only=True)
    lines.append(f"  Regla del detector  {r['bal']:.3f} (falsos INSIDE {r['falsos_inside']:.3f}, no detectados "
                 f"{r['no_detectados']:.3f}); acierto DENTRO {r['acierto DENTRO']:.3f}, FUERA_ZONA "
                 f"{r['acierto FUERA_ZONA']:.3f}, FUERA_NO_ZONA {r['acierto FUERA_NO_ZONA_O_NADIE']:.3f}")
    lines += ["", "CADA VARIABLE SOLA (media ± desviación):"]
    for v in order:
        lines.append(f"  {label(v):<28}" + "  ".join(f"{MODULES[n].TITLE[:6]} {solo[n].loc[v, 'mean']:.3f}±{solo[n].loc[v, 'std']:.3f}"
                                                  for n in plots.MODEL_ORDER))
    for tag, title in (("CIR", "8 del CIR"), ("ALL", "14 variables")):
        lines += ["", f"QUITAR UNA ({title}); cambio medio, y en cuántos de los tests mejora/empeora:"]
        for v in drops[tag][plots.MODEL_ORDER[0]].index:
            lines.append(f"  {label(v):<28}" + "  ".join(
                f"{MODULES[n].TITLE[:6]} {drops[tag][n].loc[v, 'mean']:+.3f} ({drops[tag][n].loc[v, 'mejor']:.0f}/"
                f"{drops[tag][n].loc[v, 'peor']:.0f})" for n in plots.MODEL_ORDER))
    lines += ["", "GRUPOS:"]
    for combo in sorted(group_combos(), key=lambda c: -np.mean([summary[(n, short(sorted(v for g in c for v in GROUPS[g])))]["bal"]
                                                                for n in plots.MODEL_ORDER])):
        key = short(sorted(v for g in combo for v in GROUPS[g]))
        lines.append(f"  {' + '.join(combo):<34}" + "  ".join(f"{MODULES[n].TITLE[:6]} {summary[(n, key)]['bal']:.3f}"
                                                               for n in plots.MODEL_ORDER))
    for key, title in (("CIR", "solo las 8 del CIR"), ("ALL", "las 14")):
        lines += ["", f"SELECCIÓN HACIA DELANTE ({title}):"]
        for n in plots.MODEL_ORDER:
            path = paths[key][n]
            means = np.array([p[1]["bal"].mean() for p in path])
            best = int(np.argmax(means))
            small = int(np.argmax(means >= means[best] - 0.005))   # el más pequeño a menos de 0,5 puntos del mejor
            chosen = [p[0] for p in path]
            br = path[small][1].mean(numeric_only=True)
            lines.append(f"  {MODULES[n].TITLE}: " + " → ".join(f"{v} {m:.3f}" for v, m in zip(chosen, means)))
            lines.append(f"     mejor {means[best]:.3f} con {best + 1}; recomendado (≤0,5 puntos del mejor): "
                         f"{', '.join(chosen[:small + 1])} → {means[small]:.3f}, falsos INSIDE {br['falsos_inside']:.3f}, "
                         f"no detectados {br['no_detectados']:.3f}, DENTRO {br['acierto DENTRO']:.3f}")
            d = delta(n, CIR, chosen[:small + 1])
            lines.append(f"     frente a las 8 del CIR: {d['mean']:+.3f}, mejor en {d['mejor']:.0f}/{len(splits)} tests, peor en {d['peor']:.0f}")
    lines += ["", f"{len(study.cache)} combinaciones modelo×subconjunto, {len(study.cache) * len(splits)} entrenamientos, "
              f"{(time.time() - t0) / 60:.1f} min"]
    (out / "informe.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nGuardado en {out}/")


if __name__ == "__main__":
    main()
