"""Compara los modelos ya entrenados leyendo results/*/metrics.json.

    .venv/bin/python compare.py
    .venv/bin/python compare.py --results results

Las métricas son las del 20 % de test, que ningún modelo vio al entrenar. Avisa si
los resultados no son comparables (otros datos u otras grabaciones de test).
Guarda results/comparison.csv y results/comparison.png.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from uwb import plots

COLUMNS = {
    "accuracy": "exactitud",
    "balanced_accuracy": "exact. equilibrada",
    "f1_inside": "F1 inside",
    "roc_auc": "AUC",
    "false_alarm_rate": "falsas alarmas",
    "miss_rate": "inside no detectado",
    "ms_per_window": "ms/ventana",
}
CHART = ["balanced_accuracy", "f1_inside", "recall_inside", "precision_inside"]
CHART_LABELS = ["Exactitud\nequilibrada", "F1 inside", "Detecta a quien\nestá dentro", "Acierta cuando\ndice inside"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()

    files = sorted(Path(args.results).glob("*/metrics.json"))
    if not files:
        raise SystemExit(f"No hay resultados en {args.results}/. Ejecuta antes train_rf.py, "
                         "train_gb.py y train_svm.py")
    runs = [json.loads(f.read_text()) for f in files]
    order = {name: i for i, name in enumerate(plots.MODEL_ORDER)}
    runs.sort(key=lambda r: order.get(r["name"], len(order)))
    if any("test_size" not in r for r in runs):
        raise SystemExit("Hay resultados antiguos (validación cruzada, sin separación entrenamiento/test). "
                         "Vuelve a lanzar train_all.py")
    summary = pd.DataFrame(runs).set_index("name")
    summary["test"] = [", ".join(r["test_" + r["group"]]) for r in runs]

    setups = summary[["data", "group", "test", "n_test_windows"]].drop_duplicates()
    if len(setups) > 1:
        print("AVISO: los modelos no se evaluaron con los mismos datos o las mismas grabaciones de test,")
        print("así que la comparación no es justa. Vuelve a lanzarlos con las mismas opciones (y --seed):")
        print(summary[["data", "group", "seed", "n_test_windows", "tuned", "created"]].to_string(), "\n")
    else:
        row = runs[0]
        print(f"datos: {row['data']} | {row['n_windows']} ventanas, {row['n_sessions']} sesiones, "
              f"{row['n_rooms']} salas")
        if row.get("cv") == "loso":
            print(f"validación: una sesión fuera cada vez ({row['n_sessions']} sesiones, "
                  f"{row['n_windows']} ventanas, todas predichas sin haberlas visto)\n")
        else:
            print(f"entrenamiento: {len(row['train_' + row['group']])} {row['group']} "
                  f"({row['n_train_windows']} ventanas) | test: {len(row['test_' + row['group']])} "
                  f"{row['group']} ({row['n_test_windows']} ventanas, {row['test_size']:.0%})")
            print(f"{row['group']} de test: {summary['test'].iloc[0]}\n")

    table = summary[["title", "tuned"] + list(COLUMNS)].rename(columns=COLUMNS)
    with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
        print(table.to_string())

    scenarios = pd.DataFrame({r["title"]: r["by_scenario"] for r in runs})
    print("\nacierto por escenario (test):")
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(scenarios.to_string())

    best = summary["balanced_accuracy"].idxmax()
    print(f"\nmejor modelo por exactitud equilibrada en test: {summary.loc[best, 'title']} "
          f"({summary.loc[best, 'balanced_accuracy']:.3f})")
    print("Mira también las falsas alarmas, el acierto por escenario y si las diferencias "
          "son mayores que la variación entre salas antes de decidir.")

    out = Path(args.results)
    table.join(scenarios.T.add_prefix("escenario "), on="title").to_csv(out / "comparison.csv")
    plots.comparison(summary, CHART, CHART_LABELS, out / "comparison.png")
    print(f"\ntabla en {out / 'comparison.csv'} y gráfica en {out / 'comparison.png'}")
