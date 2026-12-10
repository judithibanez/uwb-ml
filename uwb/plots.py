"""Gráficas que guardan los scripts de entrenamiento y comparación."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paleta categórica en orden fijo: cada modelo conserva siempre su color
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_ORDER = ["rf", "gb", "svm"]
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "text.color": TEXT, "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10,
})


def model_color(name):
    index = MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER)
    return SERIES[index % len(SERIES)]


def confusion(matrix, classes, title, out, note=None):
    """Matriz de confusión con recuentos y porcentaje por fila (lo que había de verdad).

    note: texto debajo de la matriz (por ejemplo, las métricas que salen en la tabla de resultados).
    """
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.8 + (0.18 * (note.count("\n") + 1) + 0.25 if note else 0)))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ink = "white" if share[i, j] > 0.6 else TEXT
            ax.text(j, i, f"{matrix[i, j]}\n{share[i, j]:.1%}", ha="center", va="center", color=ink)
    ax.set_xticks(range(len(classes)), [f"pred. {c}" for c in classes])
    ax.set_yticks(range(len(classes)), [f"real {c}" for c in classes])
    ax.set_title(title, fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if note:
        fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8, color=TEXT_2)
        fig.tight_layout(rect=(0, 0.06 + 0.045 * note.count("\n"), 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def importance(ranking, title, out, top=15):
    """Barras horizontales con la caída de acierto al desordenar cada característica."""
    ranking = ranking.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(ranking) + 1.2))
    ax.barh(ranking.index, ranking.values, height=0.6, color=SERIES[0])
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel("Caída de exactitud al desordenarla")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def comparison(summary, metrics, labels, out):
    """Barras agrupadas: una por modelo dentro de cada métrica."""
    names = list(summary.index)
    width = 0.8 / len(names)
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for k, name in enumerate(names):
        values = summary.loc[name, metrics].to_numpy(float)
        bars = ax.bar(x + (k - (len(names) - 1) / 2) * width, values, width * 0.92,
                      color=model_color(name), label=summary.loc[name, "title"])
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in values], fontsize=7.5, color=TEXT_2, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


SCENARIO_LABELS = {
    # Datos sintéticos (inside = alguien dentro de la sala)
    "dentro/walking": "Dentro andando (inside)", "dentro/still": "Dentro quieto (inside)",
    "fuera/walking": "Fuera andando (outside)", "fuera/still": "Fuera quieto (outside)",
    "vacia/none": "Sala vacía (outside)",
    # Tabla de la placa (inside = fuera de la puerta, en el rango de 1,5 m)
    "fuera_zona": "Fuera, a menos de 1,5 m (INSIDE)",
    "fuera_no_zona_o_nadie": "Fuera, a más de 1,5 m o nadie (OUTSIDE)",
    "dentro": "Dentro de la habitación (OUTSIDE)",
}

# Rampa secuencial azul (de casi cero a mucho) para el mapa de calor
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


# Los dos errores del clasificador INSIDE / OUTSIDE
TERMS = {"fa": "Falso INSIDE", "fa_plural": "falsos INSIDE", "fa_long": "dice INSIDE y era OUTSIDE",
         "miss": "INSIDE no detectado", "miss_long": "era INSIDE y dice OUTSIDE",
         "tpr": "INSIDE detectados (era INSIDE y dice INSIDE)"}


def _pct(v):
    return f"{v:.1%}"


def _short(title):
    return title.replace(" (RBF)", "").replace(" ", "\n", 1)


def _style_pct_axis(ax, axis="y"):
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    target.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _strip(ax, runs, names, column, title, lower_is_better):
    """Cada punto es un pliegue; al lado, la media ± desviación de los pliegues (las cifras de la tabla)."""
    rng = np.random.default_rng(0)
    for k, (name, part) in enumerate(names):
        values = part[column].to_numpy(float)
        values = values[np.isfinite(values)]
        ax.scatter(k + rng.uniform(-0.16, 0.16, len(values)), values, s=18, color=model_color(name),
                   alpha=0.6, linewidths=0)
        mean, sd = values.mean(), values.std(ddof=1)
        lo, hi = max(mean - sd, 0), min(mean + sd, 1)
        ax.plot([k + 0.3, k + 0.3], [lo, hi], color=TEXT, linewidth=1.2, solid_capstyle="round")
        ax.scatter([k + 0.3], [mean], s=42, color=TEXT, zorder=3, edgecolors="white", linewidths=1.5)
        ax.text(k + 0.36, mean, f"{_pct(mean)}\n± {sd * 100:.1f}", va="center", fontsize=8, color=TEXT,
                linespacing=1.1)
    ax.set_xticks(range(len(names)), [_short(p["title"].iloc[0]) for _, p in names])
    ax.set_xlim(-0.45, len(names) - 0.2)
    _style_pct_axis(ax)
    arrow = "más bajo es mejor" if lower_is_better else "más alto es mejor"
    ax.set_title(f"{title}\n({arrow})", fontsize=10, loc="left")


def _tradeoff(ax, preds, names, terms):
    """Curva al mover el umbral de probabilidad: falsos INSIDE frente a INSIDE detectados."""
    from sklearn.metrics import roc_curve
    note = []
    for name, _ in names:
        part = preds[preds["model"] == name]
        if part["p_inside"].isna().all():
            continue
        positive = (part["label"] == "inside").to_numpy()
        fpr, tpr, _ = roc_curve(positive, part["p_inside"].to_numpy(float))
        color = model_color(name)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=part["title"].iloc[0])
        # Punto en el que trabaja el modelo tal cual (su predict)
        pred_in = (part["pred"] == "inside").to_numpy()
        op = (pred_in[~positive].mean(), pred_in[positive].mean())
        ax.scatter(*op, s=60, color=color, edgecolors="white", linewidths=2, zorder=4)
        note.append((name, part["title"].iloc[0], float(np.interp(0.01, fpr, tpr))))
    ax.set_xlim(0, 0.15)
    ax.set_ylim(0.6, 1.0)
    ax.axvline(0.01, color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(0.0105, 0.605, "1 % de\n" + terms["fa_plural"], fontsize=7.5, color=TEXT_2, va="bottom")
    text = f"Con 1 % de {terms['fa_plural']}, INSIDE detectados:\n" + "\n".join(
        f"{title.replace(' (RBF)', '')}: {_pct(v)}" for _, title, v in note)
    ax.text(0.98, 0.04, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GRID))
    _style_pct_axis(ax, "y")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel(f"{terms['fa']} ({terms['fa_long']})")
    ax.set_ylabel(terms["tpr"])
    ax.set_title("D · Qué se gana y se pierde al mover el umbral\n"
                 "(todas las ventanas de test de los 30 pliegues juntas; punto = umbral actual, con las ventanas "
                 "juntas,\npor eso no es exactamente la media de A y B)",
                 fontsize=10, loc="left")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.3, 0.04), fontsize=8.5)


def _by_scenario(ax, runs, names, scenario_cols):
    """Acierto por situación: media ± desviación de los pliegues. Eje recortado: son puntos, no barras."""
    known = [c for c in (f"escenario {s}" for s in SCENARIO_LABELS) if c in scenario_cols]
    columns = known + [c for c in scenario_cols if c not in known]
    offsets = np.linspace(-0.22, 0.22, len(names)) if len(names) > 1 else [0]
    lows = []
    for (name, part), dy in zip(names, offsets):
        for i, column in enumerate(columns):
            values = part[column].dropna().to_numpy(float)
            if not len(values):
                continue
            mean, sd = values.mean(), values.std(ddof=1)
            lo, hi = max(mean - sd, 0), min(mean + sd, 1)
            lows.append(lo)
            ax.plot([lo, hi], [i + dy, i + dy], color=model_color(name), linewidth=2, solid_capstyle="round")
            ax.scatter([mean], [i + dy], s=46, color=model_color(name), edgecolors="white", linewidths=1.5, zorder=3)
            ax.text(min(hi, 1) + 0.004, i + dy, _pct(mean), va="center", fontsize=7.5, color=TEXT_2)
    left = max(0, min(lows) - 0.03) if lows else 0
    for i, column in enumerate(columns):
        name = SCENARIO_LABELS.get(column.removeprefix("escenario "), column.removeprefix("escenario "))
        ax.text(left, i - 0.33, name.replace("\n", " "), fontsize=8.5, color=TEXT, va="bottom", ha="left")
    ax.set_yticks([])
    ax.set_ylim(len(columns) - 0.6, -0.75)
    ax.set_xlim(left, 1.045)
    _style_pct_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_title("E · Acierto por situación\n(punto = media, línea = ± desviación)",
                 fontsize=10, loc="left")


def cv_comparison(runs, preds, scenario_cols, out, subtitle):
    """Comparación de los modelos con la validación cruzada. Todo sale solo de los pliegues de test.

    runs: una fila por modelo y pliegue con sus métricas. preds: una fila por ventana de test,
    modelo y pliegue (label, pred, p_inside).
    """
    order = [n for n in MODEL_ORDER if n in set(runs["model"])]
    names = [(n, runs[runs["model"] == n]) for n in order]
    terms = TERMS
    fig = plt.figure(figsize=(13, 9.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.5, wspace=0.28)

    _strip(fig.add_subplot(grid[0, 0]), runs, names, "false_alarm_rate",
           f"A · {terms['fa']} en cada pliegue\n{terms['fa_long']}", lower_is_better=True)
    _strip(fig.add_subplot(grid[0, 1]), runs, names, "miss_rate",
           f"B · {terms['miss']} en cada pliegue\n{terms['miss_long']}", lower_is_better=True)
    _strip(fig.add_subplot(grid[0, 2]), runs, names, "balanced_accuracy",
           "C · Exactitud equilibrada en cada pliegue\nmedia del acierto de las dos clases", lower_is_better=False)
    _tradeoff(fig.add_subplot(grid[1, 0:2]), preds, names, terms)
    _by_scenario(fig.add_subplot(grid[1, 2]), runs, names, scenario_cols)

    handles = [matplotlib.lines.Line2D([], [], marker="o", linestyle="", markersize=8, color=model_color(n),
                                       label=p["title"].iloc[0]) for n, p in names]
    handles.append(matplotlib.lines.Line2D([], [], marker="o", linestyle="-", markersize=6, color=TEXT,
                                           label="media ± desviación de los 30 pliegues"))
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.952, subtitle, ha="center", fontsize=8.5, color=TEXT_2)
    fig.subplots_adjust(top=0.87, bottom=0.07, left=0.06, right=0.98)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def cv_sessions(preds, out, subtitle):
    """Error de cada modelo en cada sesión, juntando todas las veces que esa sesión cayó en test."""
    order = [n for n in MODEL_ORDER if n in set(preds["model"])]
    titles = preds.drop_duplicates("model").set_index("model")["title"]
    preds = preds.assign(error=preds["label"] != preds["pred"])
    error = preds.pivot_table(index="session", columns="model", values="error", aggfunc="mean")[order]
    times = preds.groupby("session")["split"].nunique()
    label = preds.groupby("session")["scenario"].agg(lambda s: s.mode().iloc[0])
    mixed = preds.groupby("session")["scenario"].nunique() > 1
    error = error.loc[error.max(axis=1).sort_values(ascending=False).index]

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
    fig, ax = plt.subplots(figsize=(7.6, 0.27 * len(error) + 2.1))
    vmax = 0.5
    ax.imshow(np.clip(error.to_numpy(float), 0, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(error)):
        for j in range(len(order)):
            v = error.iat[i, j]
            ax.text(j, i, _pct(v), ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.22 else TEXT)
    ax.set_xticks(range(len(order)), [_short(titles[n]) for n in order])
    ax.xaxis.tick_top()
    rows = [f"{s.removeprefix('dataset_')}  ·  {label[s]}{' (mixta)' if mixed[s] else ''}  ·  {times[s]}×"
            for s in error.index]
    ax.set_yticks(range(len(error)), rows, fontsize=7.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(error)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_title("Error por sesión, solo cuando estaba en test\n"
                 "filas: sesión · etiqueta · veces en test; de peor a mejor", fontsize=9.5, loc="left")
    import textwrap
    fig.text(0.01, 0.005, textwrap.fill(subtitle, 110), fontsize=7.5, color=TEXT_2, va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def test_summary(summary, by_scenario, out, subtitle):
    """Resumen del test final: cada modelo en el test (punto lleno) frente a su validación cruzada
    (punto hueco y media ± desviación), y el acierto por situación en el test.

    summary: una fila por modelo, con las columnas de resumen.csv de test_final.py y 'clave' (rf, gb, svm).
    by_scenario: situaciones en filas, una columna por modelo en el mismo orden que summary.
    """
    rows = summary.reset_index(drop=True)
    n = len(rows)
    variants = list(dict.fromkeys(rows["variante"]))
    # Hueco entre las dos variantes (sin detector / con detector)
    ypos = np.array([i + 0.7 * variants.index(v) for i, v in enumerate(rows["variante"])])
    labels = [_short(t).replace("\n", " ") for t in rows["modelo"]]

    panels = [
        ("exactitud_equilibrada", "cv_exactitud_equilibrada", "Exactitud equilibrada",
         "media del acierto de las dos clases\nmás es mejor"),
        ("falsos_inside", "cv_falsos_inside", "Falsos INSIDE",
         "dice INSIDE y era OUTSIDE\nmenos es mejor"),
        ("inside_no_detectados", "cv_inside_no_detectados", "INSIDE no detectados",
         "era INSIDE y dice OUTSIDE\nmenos es mejor"),
        ("inside_detectados_1pct", "cv_inside_detectados_1pct", "INSIDE detectados",
         "si se ajusta el umbral a un 1 % de falsos INSIDE\nmás es mejor"),
    ]

    fig = plt.figure(figsize=(16, 9.6))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 0.72], hspace=0.55, wspace=0.42)
    for k, (col, cv_col, title, sub) in enumerate(panels):
        ax = fig.add_subplot(grid[0, k])
        for i, row in rows.iterrows():
            color, y = model_color(row["clave"]), ypos[i]
            cv, sd = row.get(cv_col, np.nan), row.get(cv_col + "_desv", np.nan)
            if pd.notna(cv) and pd.notna(sd):
                ax.plot([max(cv - sd, 0), min(cv + sd, 1)], [y + 0.17] * 2, color=color, linewidth=2,
                        alpha=0.45, solid_capstyle="round")
            if pd.notna(cv):
                ax.scatter([cv], [y + 0.17], s=44, facecolors="white", edgecolors=color, linewidths=2, zorder=3)
            ax.scatter([row[col]], [y - 0.17], s=60, color=color, edgecolors="white", linewidths=1.5, zorder=4)
            ax.text(1.03, y - 0.17, f"{row[col]:.1%}", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=8.5, color=TEXT, fontweight="bold")
        ax.set_ylim(ypos.max() + 0.6, -0.6)
        ax.set_yticks(ypos, labels if k == 0 else [""] * n)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        _style_pct_axis(ax, "x")
        lo, hi = ax.get_xlim()
        if col in ("falsos_inside", "inside_no_detectados"):
            ax.set_xlim(0, hi)
        else:
            ax.set_xlim(lo, min(hi, 1.0))
        ax.set_title(title, fontsize=10.5, loc="left", pad=30, fontweight="bold")
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8.5, color=TEXT_2, va="bottom")
        if k == 0:
            for v in variants:
                first = ypos[list(rows["variante"]).index(v)]
                ax.text(-0.03, first - 0.5, v.upper(), transform=ax.get_yaxis_transform(), fontsize=8,
                        color=TEXT_2, fontweight="bold", va="center", ha="right")

    # Acierto por situación en el test: color = error (más oscuro, más error), número = acierto
    ax = fig.add_subplot(grid[1, :3])
    acc = by_scenario.reindex([s for s in SCENARIO_LABELS if s in by_scenario.index])
    error = 1 - acc.to_numpy(float)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
    vmax = 0.2
    ax.imshow(np.clip(error, 0, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(error.shape[0]):
        for j in range(error.shape[1]):
            ax.text(j, i, f"{acc.iat[i, j]:.1%}", ha="center", va="center", fontsize=9,
                    color="white" if error[i, j] > 0.1 else TEXT)
    ax.set_xticks(range(n), [f"{l}\n{v}" for l, v in zip(labels, rows["variante"])], fontsize=8.5)
    ax.xaxis.tick_top()
    short = {"fuera_zona": "Fuera, a menos de 1,5 m\n(INSIDE)",
             "fuera_no_zona_o_nadie": "Fuera, a más de 1,5 m\no nadie (OUTSIDE)",
             "dentro": "Dentro de la habitación\n(OUTSIDE)"}
    ax.set_yticks(range(len(acc)), [short.get(s, SCENARIO_LABELS.get(s, s)) for s in acc.index], fontsize=8.5)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, len(acc)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_title("Acierto por situación en el test (más oscuro = más error)", fontsize=9.5, loc="left", pad=34)

    handles = [matplotlib.lines.Line2D([], [], marker="o", linestyle="", markersize=8, color=model_color(c),
                                       label=_short(t).replace("\n", " "))
               for c, t in dict(zip(rows["clave"], rows["modelo"])).items()]
    handles += [
        matplotlib.lines.Line2D([], [], marker="o", linestyle="", markersize=8, color=TEXT_2,
                                label="test final (valor a la derecha)"),
        matplotlib.lines.Line2D([], [], marker="o", linestyle="-", markersize=7, color=TEXT_2,
                                markerfacecolor="white", markeredgewidth=2, alpha=0.8,
                                label="validación cruzada: media ± desviación"),
    ]
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.95, subtitle, ha="center", fontsize=8.5, color=TEXT_2)
    fig.subplots_adjust(top=0.85, bottom=0.03, left=0.1, right=0.955)
    fig.savefig(out, dpi=130)
    plt.close(fig)
