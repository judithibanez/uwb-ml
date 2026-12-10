"""Validación cruzada de los tres modelos con un dataset de la placa. Es el comando principal.

    .venv/bin/python cross_validate.py --data data/real/dataset_1/dataset_total_desarrollo.csv
    .venv/bin/python cross_validate.py --data data/real/dataset_2/dataset_total.csv --note "dataset_2"

Cómo se valida:
  - 5 pliegues por SESIONES ENTERAS: en cada pliegue se entrena con el 80 % de las sesiones y se
    prueba con el 20 % restante, que el modelo no ha visto. Las filas de una sesión se solapan
    (ventanas de 2 s cada 0,5 s), así que nunca se reparten filas sueltas.
  - Los pliegues están estratificados por la etiqueta original (FUERA_ZONA, FUERA_NO_ZONA_O_NADIE,
    DENTRO), para que cada test tenga sesiones de las tres situaciones.
  - Se repite 6 veces con otro orden de sesiones: 30 tests, y cada sesión está en test
    exactamente 6 veces. Los tres modelos usan exactamente los mismos pliegues.
  - Todas las métricas y gráficas salen SOLO de los tests.
  - Al final, cada modelo se entrena con TODAS las sesiones (model.joblib) para usarlo después.

Guarda en --out (por defecto results/<DD_MM del nombre del dataset>/):
  comparacion.png        errores por pliegue, curva de umbral y acierto por situación
  sesiones.png           error de cada modelo en cada sesión
  pliegues.csv           una fila por modelo y pliegue, con todas las métricas
  predicciones.csv       cada ventana de test de cada pliegue, con su predicción
  resumen.json           qué datos, qué sesiones, protocolo y métricas medias
  <modelo>/              confusion.png e importance.csv/png (de los tests) y model.joblib (todas las sesiones)
Y añade (o actualiza) sus líneas en results/historial.csv, para comparar datasets.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from uwb import config, plots
from uwb.board_table import build_board_table, is_board_table
from uwb.dataset import feature_columns
from uwb.models import MODULES
from uwb.training import _fit, compute_metrics, evaluate

METRICS = ["accuracy", "balanced_accuracy", "precision_inside", "recall_inside", "f1_inside",
           "roc_auc", "false_alarm_rate", "miss_rate"]
RESULTS = Path("results")
HISTORY = RESULTS / "historial.csv"


def default_out(data):
    match = re.search(r"(\d{1,2}_\d{1,2})", Path(data).stem)
    return RESULTS / (match.group(1) if match else Path(data).stem)


def folds(table, n_folds, repeats, seed):
    """(id, repetición, entrenamiento, test) por sesiones enteras, estratificado por la etiqueta original."""
    groups, strata = table["session"].to_numpy(), table["scenario"].to_numpy()
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + r)
        for k, (train, test) in enumerate(cv.split(table, strata, groups)):
            yield f"r{r}f{k}", r, train, test


def inside_at(preds, fa=0.01):
    """INSIDE detectados si solo se admite un fa de falsos INSIDE (todas las ventanas de test juntas)."""
    positive = (preds["label"] == config.POSITIVE).to_numpy()
    if preds["p_inside"].isna().any() or positive.all() or not positive.any():
        return float("nan")
    fpr, tpr, _ = roc_curve(positive, preds["p_inside"].to_numpy(float))
    return float(np.interp(fa, fpr, tpr))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def update_history(rows, out):
    """Una línea por modelo y carpeta de resultados; si se repite la carpeta, sustituye sus líneas."""
    new = pd.DataFrame(rows)
    if HISTORY.exists():
        old = pd.read_csv(HISTORY, dtype={"resultados": str})
        new = pd.concat([old[old["resultados"] != str(out)], new], ignore_index=True)
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(HISTORY, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="tabla de la placa (dataset_total_DD_MM.csv o .xlsx)")
    parser.add_argument("--out", help="carpeta de resultados (por defecto results/DD_MM)")
    parser.add_argument("--folds", type=int, default=5, help="pliegues (5 = 80 %% entrenamiento / 20 %% test)")
    parser.add_argument("--repeats", type=int, default=6, help="repeticiones con otro orden de sesiones")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--with-detector", action="store_true",
                        help="usa también las columnas del detector en directo (solo para comparar)")
    parser.add_argument("--no-importance", action="store_true", help="no calcula la importancia (más rápido)")
    parser.add_argument("--note", default="", help="qué ha cambiado en este dataset (va al historial)")
    args = parser.parse_args()

    if not is_board_table(args.data):
        raise SystemExit("--data tiene que ser la tabla de la placa (.csv o .xlsx). Para carpetas de CIR usa synthetic/train_all.py")
    out = Path(args.out) if args.out else default_out(args.data)
    t0 = time.time()
    table = build_board_table(args.data, args.with_detector)
    columns = feature_columns(table)
    X, y, groups = table[columns], table["label"].to_numpy(), table["session"].to_numpy()
    sessions = sorted(table["session"].unique())
    if len(sessions) < args.folds * 2:
        raise SystemExit(f"Solo hay {len(sessions)} sesiones: pocas para {args.folds} pliegues")
    print(f"{args.data}: {len(table)} ventanas, {len(sessions)} sesiones, {len(columns)} características"
          f"{' (con columnas del detector)' if args.with_detector else ''}")
    print("ventanas por clase:", table["label"].value_counts().to_dict())
    print(f"validación cruzada: {args.folds} pliegues por sesiones x {args.repeats} repeticiones = "
          f"{args.folds * args.repeats} tests (entrena con el {100 - 100 // args.folds} %, prueba con el "
          f"{100 // args.folds} %)\n")

    rows, preds, rankings = [], [], {name: [] for name in plots.MODEL_ORDER}
    for split, repeat, train, test in folds(table, args.folds, args.repeats, args.seed):
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            raise SystemExit(f"El pliegue {split} tiene una sola clase en entrenamiento o test; prueba otra --seed")
        test_sessions = ", ".join(sorted(np.unique(groups[test])))
        line = []
        for name in plots.MODEL_ORDER:
            module = MODULES[name]
            model, _ = _fit(module, X.iloc[train], y[train], groups[train], tune=False)
            # n_jobs=1: con varios procesos, Gradient Boosting se queda casi parado
            pred, proba, ranking = evaluate(model, X.iloc[test], y[test], not args.no_importance, n_jobs=1)
            metrics = compute_metrics(table.iloc[test], y[test], pred, proba)
            row = {"model": name, "title": module.TITLE, "split": split, "repeat": repeat,
                   "n_test_sessions": len(np.unique(groups[test])), "n_test_windows": len(test), "test": test_sessions}
            row.update({m: metrics[m] for m in METRICS})
            row.update({f"escenario {s}": v for s, v in metrics["by_scenario"].items()})
            rows.append(row)
            preds.append(table.iloc[test][["session", "scenario", "t_start_s", "label"]].assign(
                model=name, title=module.TITLE, split=split, repeat=repeat, pred=pred, p_inside=proba))
            if ranking is not None:
                rankings[name].append(ranking)
            line.append(f"{module.TITLE} {metrics['balanced_accuracy']:.3f}")
        print(f"  {split}: " + "  ".join(line))

    runs = pd.DataFrame(rows)
    preds = pd.concat(preds, ignore_index=True)
    scenario_cols = [c for c in runs.columns if c.startswith("escenario ")]
    out.mkdir(parents=True, exist_ok=True)

    print(f"\nmedia (desviación) en los {runs['split'].nunique()} tests; INSIDE detectados con 1 % de falsos INSIDE:")
    summary, history = {}, []
    for name in plots.MODEL_ORDER:
        module = MODULES[name]
        part, pooled = runs[runs["model"] == name], preds[preds["model"] == name]
        means = {m: round(float(part[m].mean()), 4) for m in METRICS}
        stds = {m: round(float(part[m].std()), 4) for m in METRICS}
        at_1 = round(inside_at(pooled), 4)
        summary[name] = {"title": module.TITLE, "mean": means, "std": stds, "inside_detected_at_1pct_false_inside": at_1,
                         "by_scenario": {c.removeprefix("escenario "): round(float(part[c].mean()), 4) for c in scenario_cols}}
        print(f"  {module.TITLE:<18} exact. equilibrada {means['balanced_accuracy']:.3f} ({stds['balanced_accuracy']:.3f}) | "
              f"falsos INSIDE {means['false_alarm_rate']:.3f} ({stds['false_alarm_rate']:.3f}) | "
              f"INSIDE no detectados {means['miss_rate']:.3f} ({stds['miss_rate']:.3f}) | con 1 %: {at_1:.3f}")
        history.append({"resultados": str(out), "fecha": time.strftime("%Y-%m-%d %H:%M"), "dataset": args.data,
                        "hash": file_hash(args.data), "sesiones": len(sessions), "ventanas": len(table),
                        "detector": args.with_detector, "modelo": module.TITLE,
                        "exactitud_equilibrada": means["balanced_accuracy"],
                        "falsos_inside": means["false_alarm_rate"], "inside_no_detectados": means["miss_rate"],
                        "inside_detectados_1pct": at_1, "nota": args.note})

        # Por modelo: matriz de confusión e importancia de los tests, y el modelo final con todas las sesiones
        model_dir = out / name
        model_dir.mkdir(exist_ok=True)
        matrix = confusion_matrix(pooled["label"], pooled["pred"], labels=config.CLASSES)
        def ms(m):
            return f"{means[m]:.1%} ± {stds[m] * 100:.1f}"
        confusion_note = (f"Recuentos: las ventanas de los {runs['split'].nunique()} tests sumadas.\n"
                          f"Media por test (la de la tabla): exactitud equilibrada {ms('balanced_accuracy')},\n"
                          f"falsos INSIDE {ms('false_alarm_rate')}, INSIDE no detectados {ms('miss_rate')}")
        plots.confusion(matrix, config.CLASSES,
                        f"{module.TITLE} — {runs['split'].nunique()} tests juntos", model_dir / "confusion.png", confusion_note)
        if rankings[name]:
            ranking = pd.concat(rankings[name], axis=1).mean(axis=1).sort_values(ascending=False)
            ranking.round(4).rename("importance").to_csv(model_dir / "importance.csv")
            plots.importance(ranking, f"{module.TITLE} — importancia por permutación (tests)",
                             model_dir / "importance.png")
        final, _ = _fit(module, X, y, groups, tune=False)
        joblib.dump({"model": final, "features": columns, "name": name, "title": module.TITLE,
                     "source": "board_table", "use_depth": False, "with_detector": args.with_detector,
                     "label_map": config.BOARD_LABEL_MAP, "data": args.data, "sessions": sessions},
                    model_dir / "model.joblib")

    wide = runs.pivot(index="split", columns="title", values="balanced_accuracy")
    wins = wide.eq(wide.max(axis=1), axis=0).sum()
    print("\ntests en los que cada modelo tiene la mejor exactitud equilibrada (los empates cuentan para todos):")
    for title, count in wins.items():
        print(f"  {title:<18} {count}/{len(wide)}")

    runs.to_csv(out / "pliegues.csv", index=False)
    preds.to_csv(out / "predicciones.csv", index=False)
    subtitle = (f"{args.data} · {len(sessions)} sesiones · {args.folds} pliegues x {args.repeats} repeticiones: "
                f"se entrena con el {100 - 100 // args.folds} % de las sesiones y todo lo que se ve sale del "
                f"{100 // args.folds} % de test")
    plots.cv_comparison(runs, preds, scenario_cols, out / "comparacion.png", subtitle)
    plots.cv_sessions(preds, out / "sesiones.png", subtitle)
    (out / "resumen.json").write_text(json.dumps({
        "data": args.data, "hash": file_hash(args.data), "note": args.note,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": {"folds": args.folds, "repeats": args.repeats, "seed": args.seed, "group": "session",
                     "stratified_by": "etiqueta original"},
        "n_windows": len(table), "sessions": sessions, "features": columns, "with_detector": args.with_detector,
        "windows_per_class": {k: int(v) for k, v in table["label"].value_counts().items()},
        "models": summary,
    }, indent=2, ensure_ascii=False))
    update_history(history, out)
    print(f"\nresultados en {out}/ ({time.time() - t0:.0f} s) · historial en {HISTORY}")


if __name__ == "__main__":
    main()
