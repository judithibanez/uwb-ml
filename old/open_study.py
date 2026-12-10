"""¿Abrir la puerta? Estudio de reglas, modelos y variables (no toca el modelo INSIDE/OUTSIDE).

    .venv/bin/python open_study.py

Abrir = hay alguien en la zona (INSIDE) Y se acerca a la puerta para entrar. Quien pasa de largo
también se acerca dentro de la zona durante la primera mitad, así que es el caso difícil.

Etiqueta por la INTENCIÓN del escenario (escenarios_ML), no por lo que diga el detector:
  SI  B11, B12, B18 (acercarse y parar en la puerta) y D02 (entrar)
  NO  todas las demás sesiones del dataset; las difíciles son B14, B15 (pasar de largo) y B17 (dudar y volverse)
En las sesiones SI, las ventanas SI van desde que entra en la zona hasta 1 s después de llegar. Esos
dos límites sí salen de la distancia del detector. Después de llegar no se usan (la puerta ya estaría abierta).
D01 y D03 no se usan: falta anotar sus tramos.

Qué se mide, por sesiones enteras:
  - detectadas: sesiones SI en las que se abre entre que entra en la zona y 3 s después de llegar
  - falsas:     sesiones NO en las que se abre alguna vez
La zona la predice el SVM (variables del CIR sin la fase) entrenado sin esa sesión.

Aviso: solo hay 4 sesiones SI y 3 NO difíciles. Sirve para descartar ideas, no para dar un acierto fiable.

Guarda en --out (por defecto results/abrir_16_11/): informe.txt, reglas.csv, modelos.csv,
seleccion.csv, velocidad.csv y trayectorias.png.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut

from uwb import config, plots
from uwb.board_table import build_board_table, read_board_table
from uwb.models import MODULES

BOARD = Path("placa/UWB_proyecto_v4")
sys.path.insert(0, str(BOARD / "ml"))
from construir_dataset import cargar_sesion, rasgos_ventana   # noqa: E402

YES = ["dataset_B11", "dataset_B12", "dataset_B18", "dataset_D02"]
HARD = ["dataset_B14", "dataset_B15", "dataset_B17"]
ZONE, ARRIVED = config.UNLOCK_ZONE_M, 0.7
ZONE_VARS = ["energia_cerca_db", "energia_lejos_db", "pico_residuo_db", "tap_pico_residuo_m", "tap_fuerte_m",
             "coherencia_RX", "ratio_potencia_RX_db"]
BOARD_VARS = ZONE_VARS + ["dif_fase_RX_grados", "score_medio", "score_max", "detector_presente", "dist_detector_m",
                          "dist_std_m", "pendiente_m_s"]

# Variables de la trayectoria (distancia del detector, solo con datos pasados)
TRACK = ["dist_m", "vel_2s", "vel_4s", "bajada_4s", "bajada_8s", "frac_acercandose_4s", "cambio_vel", "tiempo_en_zona"]
SPEED = {"vel_2s", "vel_4s", "bajada_4s", "bajada_8s", "cambio_vel", "tiempo_en_zona", "pendiente_m_s"}   # cambian con la velocidad
CIR_TREND = ["d_energia_cerca_4s", "d_energia_lejos_4s", "d_tap_pico_4s", "giro_fase_4s"]
GROUPS = {
    "instantáneas del CIR": ZONE_VARS,
    "detector de la placa (2 s)": ["dist_detector_m", "dist_std_m", "pendiente_m_s"],
    "trayectoria": TRACK,
    "tendencias del CIR (4 s)": CIR_TREND,
    "trayectoria + tendencias": TRACK + CIR_TREND,
    "sin velocidad": ["dist_m", "frac_acercandose_4s", "giro_fase_4s"],
}
CANDIDATES = TRACK + CIR_TREND + ["energia_cerca_db", "pico_residuo_db", "coherencia_RX", "pendiente_m_s", "dist_std_m"]


# ---------------------------------------------------------------- variables

def slope(t, d):
    return float(np.polyfit(t - t[-1], d, 1)[0]) if len(t) >= 5 and t[-1] > t[0] else 0.0


def track_features(t, d, now):
    """Variables de trayectoria en el instante now. t, d: pista del detector (con NaN si no ve a nadie)."""
    def window(a, b=0.0):
        m = (t > now - a) & (t <= now - b) & ~np.isnan(d)
        return t[m], d[m]
    t1, d1 = window(1.0)
    if not len(d1):
        return dict.fromkeys(TRACK, 0.0) | {"dist_m": -1.0}
    dist = float(np.median(d1[-5:]))
    t2, d2 = window(2.0)
    t4, d4 = window(4.0)
    tp, dp = window(4.0, 2.0)
    _, d8 = window(8.0)
    v2 = slope(t2, d2)
    steps = np.diff(d4[:: max(1, len(d4) // 8)])
    since = (t <= now) & ~np.isnan(d) & (d >= ZONE)
    first = t[~np.isnan(d)][0]
    in_zone = now - (t[since][-1] if since.any() else first) if dist < ZONE else 0.0
    return {"dist_m": dist, "vel_2s": v2, "vel_4s": slope(t4, d4),
            "bajada_4s": float(np.percentile(d4, 95)) - dist, "bajada_8s": float(np.percentile(d8, 95)) - dist,
            "frac_acercandose_4s": float(np.mean(steps < -0.01)) if len(steps) else 0.0,
            "cambio_vel": v2 - slope(tp, dp), "tiempo_en_zona": float(min(in_zone, 20.0))}


def cir_trends(rows):
    """Cambio en los últimos 4 s de las variables del CIR (filas cada 0,5 s de una sesión)."""
    t = rows["t_s"].to_numpy()
    phase = np.radians(rows["dif_fase_RX_grados"].to_numpy())
    out = {c: np.zeros(len(rows)) for c in CIR_TREND}
    for i in range(len(rows)):
        m = np.flatnonzero((t > t[i] - 4.01) & (t <= t[i]))
        if len(m) < 4:
            continue
        for name, col in zip(CIR_TREND[:3], ["energia_cerca_db", "energia_lejos_db", "tap_pico_residuo_m"]):
            out[name][i] = slope(t[m], rows[col].to_numpy()[m])
        # cambio absoluto de ángulo: no importa por qué lado llega
        out["giro_fase_4s"][i] = np.degrees(abs(np.angle(np.exp(1j * phase[m[-2:]]).mean() * np.conj(np.exp(1j * phase[m[:2]]).mean()))))
    return pd.DataFrame(out, index=rows.index)


def build(data):
    raw = read_board_table(data)
    raw["sesion"] = raw["sesion"].astype(str)
    tracks, extra = {}, []
    for s in sorted(set(raw["sesion"]) | set(YES)):
        cir, tf, det = cargar_sesion(str(BOARD / "grabaciones" / s))
        tracks[s] = (det["t"], det["dist"])
        if s not in set(raw["sesion"]):        # D02: sin etiquetar, sus variables se calculan con el código de la placa
            for now in np.arange(2.0, det["t"][-1], 0.5):
                r = rasgos_ventana(cir, tf, det, now)
                if r:
                    extra.append({"sesion": s, "t_s": now, "etiqueta": "", **{k: round(float(v), 3) for k, v in r.items()}})
    table = pd.concat([raw, pd.DataFrame(extra)], ignore_index=True)
    parts = []
    for s, rows in table.groupby("sesion"):
        t, d = tracks[s]
        feats = pd.DataFrame([track_features(t, d, now) for now in rows["t_s"]], index=rows.index)
        parts.append(pd.concat([rows, feats, cir_trends(rows)], axis=1))
    table = pd.concat(parts).reset_index(drop=True)

    # etiqueta abrir: 1 = SI, 0 = NO, -1 = no se usa
    table["abrir"] = 0
    limits = {}
    for s in YES:
        m = table["sesion"] == s
        limits[s] = arrival(*tracks[s])
        start, end = limits[s]
        table.loc[m & table["t_s"].between(start, end + 1), "abrir"] = 1
        table.loc[m & (table["t_s"] > end + 1), "abrir"] = -1
    return table, tracks, limits


def arrival(t, d):
    """(segundo en que entra en la zona, segundo en que llega a la puerta) del primer acercamiento."""
    ok = ~np.isnan(d)
    t, d = t[ok], pd.Series(d[ok]).rolling(5, min_periods=1).median().to_numpy()
    start = t[np.flatnonzero(d < ZONE)[0]]
    return float(start), float(t[(t >= start) & (d < ARRIVED)][0])


def zone_predictions(table, data):
    """INSIDE según el SVM entrenado con las demás sesiones (como si la sesión fuera nueva)."""
    labelled = build_board_table(data)
    out = np.zeros(len(table), bool)

    def one(s):
        train = labelled[labelled["session"] != s]
        model = MODULES["svm"].build().set_params(svc__probability=False)
        model.fit(train[ZONE_VARS], train["label"])
        idx = np.flatnonzero(table["sesion"] == s)
        return idx, model.predict(table.loc[idx, ZONE_VARS]) == config.POSITIVE

    for idx, pred in Parallel(n_jobs=-1)(delayed(one)(s) for s in table["sesion"].unique()):
        out[idx] = pred
    return out


# ---------------------------------------------------------------- decisión y métricas por sesión

def consecutive(flags, sessions, n=2):
    """True solo si la condición se cumple en n ventanas seguidas de la misma sesión."""
    s = pd.Series(flags.astype(int))
    return (s.groupby(np.asarray(sessions)).transform(lambda x: x.rolling(n).sum()) >= n).to_numpy()


def arrived_and_stopped(x):
    """Llegar y pararse: a <0,8 m, tras bajar 1 m o más en 8 s, y quieto (|vel. 2 s| < 0,1 m/s)."""
    return (x["dist_m"] < 0.8) & (x["bajada_8s"] >= 1.0) & (x["vel_2s"].abs() < 0.1)


RULES = {
    "R0 solo en la zona": lambda x: x["dist_m"] > -9,
    "R1 zona + pendiente 2 s < -0,05": lambda x: x["pendiente_m_s"] < -0.05,
    "R2 zona + velocidad 4 s < -0,05": lambda x: x["vel_4s"] < -0.05,
    "R3 zona + velocidad 4 s < -0,15": lambda x: x["vel_4s"] < -0.15,
    "R4 zona + baja ≥0,5 m en 4 s": lambda x: x["bajada_4s"] >= 0.5,
    "R5 zona + baja ≥1 m en 8 s": lambda x: x["bajada_8s"] >= 1.0,
    "R6 R5 + llega a <0,8 m": lambda x: (x["bajada_8s"] >= 1.0) & (x["dist_m"].between(0, 0.8)),
    "R7 R5 + llega a <0,8 m y se para": lambda x: arrived_and_stopped(x) & (x["dist_m"] >= 0),
}


def events(table, opened, limits):
    """Por sesión: ¿abre? En las SI, solo cuenta entre que entra en la zona y 3 s después de llegar."""
    rows = []
    for s, idx in table.groupby("sesion").indices.items():
        times = table["t_s"].to_numpy()[idx][opened[idx]]
        if s in YES:
            start, end = limits[s]
            good = times[(times >= start) & (times <= end + 3)]
            rows.append({"sesion": s, "tipo": "SI", "abre": len(good) > 0,
                         "retraso_s": float(good[0] - start) if len(good) else np.nan,
                         "antes_de_zona": bool((times < start).any())})
        else:
            rows.append({"sesion": s, "tipo": "NO difícil" if s in HARD else "NO", "abre": len(times) > 0,
                         "retraso_s": np.nan, "antes_de_zona": False})
    return pd.DataFrame(rows)


def event_summary(ev):
    yes, hard, easy = (ev[ev["tipo"] == k] for k in ("SI", "NO difícil", "NO"))
    return {"detectadas": int(yes["abre"].sum()), "de_SI": len(yes),
            "falsas_dificiles": int(hard["abre"].sum()), "de_dificiles": len(hard),
            "falsas_resto": int(easy["abre"].sum()), "de_resto": len(easy),
            "antes_de_zona": int(yes["antes_de_zona"].sum()), "retraso_medio_s": round(float(yes["retraso_s"].mean()), 1),
            "falsas_en": ", ".join(x.removeprefix("dataset_") for x in ev[(ev["tipo"] != "SI") & ev["abre"]]["sesion"])}


# ---------------------------------------------------------------- modelos

def model_for(name):
    model = MODULES[name].build()
    if name == "svm":
        model.set_params(svc__probability=False)
    if name == "rf":
        model.set_params(n_jobs=1)
    return model


def scores_of(model, X):
    """Puntuación continua: > 0 equivale a decir SI."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, list(model.classes_).index(1)] - 0.5


def make_folds(sessions, repeats, seed=0):
    """4 pliegues: cada uno con 1 sesión SI, y las NO difíciles y el resto de NO repartidas al azar."""
    sessions = sorted(sessions)
    rest = [s for s in sessions if s not in YES + HARD]
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        yes, hard, others = rng.permutation(YES), rng.permutation(HARD), rng.permutation(rest)
        for k in range(len(YES)):
            yield r, {yes[k]} | set(hard[k::len(YES)]) | set(others[k::len(YES)])


class Models:
    def __init__(self, table, zone, limits, repeats):
        self.table, self.zone, self.limits = table, zone, limits
        self.y, self.s = table["abrir"].to_numpy(), table["sesion"].to_numpy()
        self.folds = list(make_folds(set(self.s), repeats))
        self.repeats, self.cache = repeats, {}

    def _fit(self, name, X, test_sessions):
        test = np.isin(self.s, list(test_sessions))
        train = ~test & (self.y >= 0)
        return test, scores_of(model_for(name).fit(X[train], self.y[train]), X[test])

    def run(self, name, variables):
        """Precisión media (AP) de las ventanas en cada repetición y sesiones que abren (media de repeticiones)."""
        key = (name, tuple(sorted(variables)))
        if key not in self.cache:
            X = self.table[sorted(variables)].to_numpy(float)
            fits = Parallel(n_jobs=-1)(delayed(self._fit)(name, X, test) for _, test in self.folds)
            aps, summaries = [], []
            for r in range(self.repeats):
                score = np.full(len(self.y), np.nan)
                for (rep, _), (test, pred) in zip(self.folds, fits):
                    if rep == r:
                        score[test] = pred
                use = self.y >= 0
                aps.append(average_precision_score(self.y[use], score[use]))
                opened = consecutive(self.zone & (score > 0), self.s)
                summaries.append(event_summary(events(self.table, opened, self.limits)))
            mean = pd.DataFrame(summaries)[["detectadas", "falsas_dificiles", "falsas_resto"]].mean()
            self.cache[key] = {"AP": float(np.mean(aps)), "AP_std": float(np.std(aps)), **mean.round(2).to_dict()}
        return self.cache[key]

    def forward(self, name, candidates, steps):
        chosen, rows = [], []
        for _ in range(steps):
            best = max((v for v in candidates if v not in chosen), key=lambda v: self.run(name, chosen + [v])["AP"])
            chosen.append(best)
            rows.append({"modelo": name, "n": len(chosen), "añade": best, **self.run(name, chosen)})
        return rows


# ---------------------------------------------------------------- ¿y a velocidad normal?

def warp(table, tracks, limits, zone_by_distance=True):
    """Acelera las sesiones de movimiento y repite reglas y modelos solo con la trayectoria.

    Es una simulación: se comprime el tiempo de la pista del detector, suponiendo que seguiría igual
    de bien a alguien más rápido. El CIR no se puede acelerar, así que aquí la zona es distancia < 1,5 m.
    """
    out = []
    logo = LeaveOneGroupOut()
    y, s = table["abrir"].to_numpy(), table["sesion"].to_numpy()
    X = table[TRACK].to_numpy(float)
    use = y >= 0
    fitted = {}
    wanted = YES + HARD
    for train, test in logo.split(X, y, s):
        session = s[test][0]
        if session in wanted:
            train = train[use[train]]
            for name in plots.MODEL_ORDER:
                fitted[(name, session)] = model_for(name).fit(X[train], y[train])
    for session in wanted:
        t, d = tracks[session]
        ok = ~np.isnan(d)
        smooth = pd.Series(d[ok]).rolling(5, min_periods=1).median().to_numpy()
        t_start, t_end = (t[ok][np.flatnonzero(smooth <= x)[0]] for x in (2.4, ZONE))
        base = (2.4 - ZONE) / (t_end - t_start)
        for target in (None, 0.3, 0.6, 1.0, 1.3):
            factor = 1.0 if target is None else target / base
            tw = t / factor
            grid = np.arange(tw[0], tw[-1], 0.1)                # misma cadencia que la pista real: 10 Hz
            near = np.clip(np.searchsorted(tw, grid), 0, len(tw) - 1)
            dw = d[near]
            now = np.arange(grid[0] + 1.0, grid[-1], 0.5)
            x = pd.DataFrame([track_features(grid, dw, n) for n in now])
            x["pendiente_m_s"] = x["vel_2s"]
            in_zone = x["dist_m"].between(0, ZONE).to_numpy()
            single = np.zeros(len(x))
            decisions = {name: np.asarray(rule(x), bool) for name, rule in RULES.items()}
            for name in plots.MODEL_ORDER:
                decisions[f"{MODULES[name].TITLE} (trayectoria)"] = scores_of(fitted[(name, session)], x[TRACK].to_numpy(float)) > 0
            for name, flag in decisions.items():
                out.append({"sesion": session, "tipo": "SI" if session in YES else "NO difícil",
                            "velocidad": "real" if target is None else f"{target}", "factor": round(factor, 1),
                            "decision": name, "abre": bool(consecutive(in_zone & flag, single).any())})
    return pd.DataFrame(out)


def trajectories_plot(tracks, limits, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, names, title in ((axes[0], YES, "Quieren entrar (SI)"), (axes[1], HARD, "Pasan de largo o se vuelven (NO)")):
        for i, s in enumerate(names):
            t, d = tracks[s]
            ok = ~np.isnan(d)
            tz = limits[s][0] if s in limits else t[ok][np.flatnonzero(d[ok] < ZONE)[0]]
            m = ok & (t > tz - 15) & (t < tz + 30)
            ax.plot(t[m] - tz, d[m], linewidth=2, color=plots.SERIES[i + (4 if names is HARD else 0)],
                    label=s.removeprefix("dataset_"))
        ax.axhline(ZONE, color=plots.TEXT_2, linewidth=1, linestyle="--")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("segundos desde que entra en la zona (1,5 m)")
        ax.grid(color=plots.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
    axes[0].set_ylabel("distancia del detector (m)")
    axes[0].set_ylim(0, 3.6)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/real/old/dataset_total_16_11.csv")
    parser.add_argument("--out", default="results/abrir_16_11")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--steps", type=int, default=5, help="variables como máximo en la selección hacia delante")
    args = parser.parse_args()
    out, t0 = Path(args.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90)

    table, tracks, limits = build(args.data)
    zone = zone_predictions(table, args.data)
    trajectories_plot(tracks, limits, out / "trayectorias.png")
    lines = [f"{table['sesion'].nunique()} sesiones: {len(YES)} SI, {len(HARD)} NO difíciles, "
             f"{table['sesion'].nunique() - len(YES) - len(HARD)} NO. Ventanas SI: {(table['abrir'] == 1).sum()}",
             "Entra en la zona / llega (s): " + ", ".join(f"{s[8:]} {a:.1f}/{b:.1f}" for s, (a, b) in limits.items()), ""]

    rules = []
    for name, rule in RULES.items():
        opened = consecutive(zone & np.asarray(rule(table), bool), table["sesion"])
        rules.append({"regla": name, **event_summary(events(table, opened, limits))})
    rules = pd.DataFrame(rules)
    rules.to_csv(out / "reglas.csv", index=False)
    lines += ["REGLAS (la zona la decide el SVM, 2 ventanas seguidas):", rules.to_string(index=False), ""]
    print("\n".join(lines), flush=True)

    models = Models(table, zone, limits, args.repeats)
    rows = [{"grupo": g, "modelo": n, **models.run(n, v)} for g, v in GROUPS.items() for n in plots.MODEL_ORDER]
    rows += [{"grupo": f"solo {v}", "modelo": n, **models.run(n, [v])} for v in CANDIDATES for n in plots.MODEL_ORDER]
    groups = pd.DataFrame(rows).round(3)
    groups.to_csv(out / "modelos.csv", index=False)
    chance = (table["abrir"] == 1).sum() / (table["abrir"] >= 0).sum()
    block = [f"MODELOS por grupos de variables y con una sola (AP al azar = {chance:.3f}; sesiones: media de "
             f"{args.repeats} repeticiones; detectadas de {len(YES)}, difíciles de {len(HARD)}):", groups.to_string(index=False), ""]
    print("\n".join(block), flush=True)
    lines += block

    selection = []
    for n in plots.MODEL_ORDER:
        selection += models.forward(n, CANDIDATES, args.steps)
    selection = pd.DataFrame(selection).round(3)
    selection.to_csv(out / "seleccion.csv", index=False)
    block = ["SELECCIÓN HACIA DELANTE por AP (optimista: elige y puntúa con los mismos tests):", selection.to_string(index=False), ""]

    speed = warp(table, tracks, limits)
    speed.to_csv(out / "velocidad.csv", index=False)
    pivot = speed.pivot_table(index="decision", columns=["tipo", "velocidad"], values="abre", aggfunc="sum", sort=False).astype(int)
    block += [f"SIMULACIÓN DE VELOCIDAD (m/s entre 2,4 y 1,5 m; zona = distancia < 1,5 m). Cuántas sesiones abren "
              f"(SI: de {len(YES)}, cuantas más mejor; NO difícil: de {len(HARD)}, cuantas menos mejor):", pivot.to_string(), "",
              f"{(time.time() - t0) / 60:.1f} min"]
    print("\n".join(block))
    lines += block
    (out / "informe.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
