"""Prueba final: los modelos ya entrenados por cross_validate.py, con el test apartado. No entrena ni elige nada.

    .venv/bin/python test_final.py
    .venv/bin/python test_final.py --models results/total_desarrollo results/total_desarrollo_detector \\
                                   --test data/real/dataset_1/dataset_total_test.csv --out results/test_final

Para cada carpeta de --models carga <rf|gb|svm>/model.joblib (entrenados con TODAS las sesiones de
desarrollo), prepara el test igual que en el entrenamiento (con o sin columnas del detector, según
el modelo) y mide las mismas métricas que la validación cruzada.

  - Se para si alguna grabación del test está entre las sesiones con las que se entrenó el modelo.
  - Usa el umbral por defecto de cada modelo: el test no sirve para elegir umbral, modelo ni columnas.
    Si después de mirarlo se cambia algo, este número deja de ser una prueba final.

Guarda en --out (por defecto results/test_final/):
  resumen.csv            una fila por modelo: métricas del test y, al lado, la media y la desviación de la
                         validación cruzada
  resumen.png            gráfica resumen: test frente a validación cruzada, y acierto por situación
  por_grabacion.csv      acierto de cada modelo en cada grabación del test
  por_situacion.csv      acierto por situación (fuera_zona, fuera_no_zona_o_nadie, dentro)
  predicciones.csv       cada ventana del test con la predicción y la probabilidad de cada modelo
  resumen.json           qué test (y su hash), qué modelos, versión de scikit-learn y métricas
  <carpeta>_<modelo>_confusion.png
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix

from cross_validate import METRICS, file_hash, inside_at
from uwb import config, plots
from uwb.board_table import build_board_table
from uwb.models import MODULES
from uwb.training import compute_metrics, evaluate


def load_bundle(path):
    """Carga un model.joblib y devuelve también los avisos de versión de scikit-learn, si los hay."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(path)
    version = [str(w.message).split(".")[0] for w in caught if "version" in str(w.message).lower()]
    return bundle, sorted(set(version))


def cv_note(folders):
    """«66 grabaciones de desarrollo, 5 pliegues × 6 repeticiones», leído del resumen.json de cross_validate.py."""
    for folder in map(Path, folders):
        path = folder / "resumen.json"
        if path.exists():
            cv = json.loads(path.read_text())
            protocol = cv.get("protocol", {})
            return (f"{len(cv.get('sessions', []))} grabaciones de desarrollo, "
                    f"{protocol.get('folds', '?')} pliegues × {protocol.get('repeats', '?')} repeticiones")
    return "no encontrada"


def print_summary(summary):
    """Tabla en la consola: cada métrica del test con la de la validación cruzada al lado."""
    def pct(v):
        return "   —  " if pd.isna(v) else f"{v:6.1%}"

    columns = [("exactitud_equilibrada", "Exactitud equilibrada"), ("falsos_inside", "Falsos INSIDE"),
               ("inside_no_detectados", "INSIDE no detectados"), ("inside_detectados_1pct", "INSIDE con 1 % falsos")]
    print("\nResumen (test | validación cruzada, media ± desviación):")
    print(f"{'':<14}{'':<19}" + "".join(f"{label:<27}" for _, label in columns))
    for _, row in summary.iterrows():
        cells = []
        for col, _ in columns:
            cv, sd = row.get(f"cv_{col}", float("nan")), row.get(f"cv_{col}_desv", float("nan"))
            cv_text = pct(cv) + ("" if pd.isna(sd) else f" ± {sd:4.1%}")
            cells.append(f"{pct(row[col])} | {cv_text:<17}")
        print(f"{row['variante']:<14}{row['modelo']:<19}" + "".join(f"{c:<27}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["results/total_desarrollo", "results/total_desarrollo_detector"],
                        help="carpetas de cross_validate.py con <rf|gb|svm>/model.joblib")
    parser.add_argument("--test", default="data/real/dataset_1/dataset_total_test.csv", help="tabla de la placa del test apartado")
    parser.add_argument("--out", default="results/test_final", help="carpeta de resultados")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables, rows, by_session, by_scenario, preds, info = {}, [], {}, {}, [], []

    for folder in map(Path, args.models):
        cv = json.loads((folder / "resumen.json").read_text()) if (folder / "resumen.json").exists() else None
        for name in plots.MODEL_ORDER:
            path = folder / name / "model.joblib"
            if not path.exists():
                print(f"(no hay {path}, se salta)")
                continue
            bundle, version_warnings = load_bundle(path)
            if bundle.get("source") != "board_table":
                raise SystemExit(f"{path}: no es un modelo de la tabla de la placa")
            detector = bool(bundle.get("with_detector", False))
            if detector not in tables:
                tables[detector] = build_board_table(args.test, detector)
            table = tables[detector]

            leaked = sorted(set(table["session"]) & set(bundle.get("sessions", [])))
            if leaked:
                raise SystemExit(f"{path}: se entrenó con grabaciones del test ({', '.join(leaked)}). No es un test.")
            missing = [c for c in bundle["features"] if c not in table]
            if missing:
                raise SystemExit(f"{path}: al test le faltan columnas {missing}")

            X, y = table[bundle["features"]], table["label"].to_numpy()
            pred, proba, _ = evaluate(bundle["model"], X, y, importance=False)
            metrics = compute_metrics(table, y, pred, proba)
            window = table[["session", "scenario", "t_start_s", "label"]].assign(pred=pred, p_inside=proba)
            at_1 = round(inside_at(window), 4)

            key = f"{folder.name}/{name}"
            title = MODULES[name].TITLE
            variant = "con detector" if detector else "sin detector"
            row = {"carpeta": str(folder), "variante": variant, "clave": name, "modelo": title,
                   "exactitud_equilibrada": metrics["balanced_accuracy"],
                   "falsos_inside": metrics["false_alarm_rate"], "inside_no_detectados": metrics["miss_rate"],
                   "auc": metrics["roc_auc"], "inside_detectados_1pct": at_1}
            if cv and name in cv.get("models", {}):
                mean, std = cv["models"][name]["mean"], cv["models"][name]["std"]
                for short, key_ in [("exactitud_equilibrada", "balanced_accuracy"),
                                    ("falsos_inside", "false_alarm_rate"), ("inside_no_detectados", "miss_rate")]:
                    row[f"cv_{short}"] = mean[key_]
                    row[f"cv_{short}_desv"] = std[key_]
                row["cv_inside_detectados_1pct"] = cv["models"][name].get("inside_detected_at_1pct_false_inside")
            rows.append(row)
            by_session[key] = metrics["by_session"]
            by_scenario[key] = metrics["by_scenario"]
            preds.append(window.assign(carpeta=str(folder), variante=variant, model=name, title=title))
            info.append({"carpeta": str(folder), "modelo": name, "with_detector": detector,
                         "entrenado_con": bundle.get("data"), "sesiones_entrenamiento": len(bundle.get("sessions", [])),
                         "avisos_version": version_warnings, "metricas": {m: metrics[m] for m in METRICS},
                         "inside_detectados_1pct": at_1})

            matrix = confusion_matrix(y, pred, labels=config.CLASSES)
            plots.confusion(matrix, config.CLASSES, f"{title} ({variant}) — test final",
                            out / f"{folder.name}_{name}_confusion.png",
                            f"exactitud equilibrada {metrics['balanced_accuracy']:.1%}\n"
                            f"falsos INSIDE {metrics['false_alarm_rate']:.1%}, "
                            f"INSIDE no detectados {metrics['miss_rate']:.1%}")
            aviso = "  ¡aviso de versión de scikit-learn!" if version_warnings else ""
            print(f"{variant:<13} {title:<18} exact. equilibrada {metrics['balanced_accuracy']:.3f} | "
                  f"falsos INSIDE {metrics['false_alarm_rate']:.3f} | INSIDE no detectados {metrics['miss_rate']:.3f}"
                  f"{aviso}")

    if not rows:
        raise SystemExit("No se ha encontrado ningún model.joblib en --models")

    any_table = next(iter(tables.values()))
    summary = pd.DataFrame(rows)
    scenarios = pd.DataFrame(by_scenario).rename_axis("situacion")
    summary.to_csv(out / "resumen.csv", index=False)
    pd.DataFrame(by_session).rename_axis("sesion").to_csv(out / "por_grabacion.csv")
    scenarios.to_csv(out / "por_situacion.csv")
    plots.test_summary(summary, scenarios, out / "resumen.png",
                       f"Test final: {any_table['session'].nunique()} grabaciones apartadas, {len(any_table)} ventanas · "
                       f"validación cruzada: {cv_note(args.models)} · umbral por defecto")
    print_summary(summary)
    pd.concat(preds, ignore_index=True).to_csv(out / "predicciones.csv", index=False)
    (out / "resumen.json").write_text(json.dumps({
        "test": args.test, "hash": file_hash(args.test), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sklearn": sklearn.__version__, "n_windows": len(any_table),
        "sessions": sorted(any_table["session"].unique()),
        "windows_per_class": {k: int(v) for k, v in any_table["label"].value_counts().items()},
        "models": info,
    }, indent=2, ensure_ascii=False))
    print(f"\n{len(any_table)} ventanas de {any_table['session'].nunique()} grabaciones · resultados en {out}/")


if __name__ == "__main__":
    main()
