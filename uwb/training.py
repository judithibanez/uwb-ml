"""Entrenamiento y evaluación de un modelo, común a train_rf.py, train_gb.py, etc.

Las grabaciones se separan en entrenamiento (80 %) y test (20 %) antes de nada. La
separación es por grabaciones (o salas) enteras: nunca hay ventanas de la misma
grabación en entrenamiento y en test, porque si no el acierto sale inflado. Con la
misma --seed, los tres modelos usan exactamente las mismas grabaciones de test.

Con --loso se deja fuera una sesión entera cada vez (leave-one-session-out): se entrena con
el resto, se predice esa sesión y se repite con todas. Las métricas salen de todas las
sesiones, cada una predicha por un modelo que no la vio. Es lo mejor con pocas sesiones.

--data puede ser una carpeta de grabaciones (se extraen las características del CIR) o la
tabla de características de la placa (dataset_total.csv / .xlsx, ver board_table.py).

Cada ejecución guarda en results/<modelo>/:
  metrics.json        métricas en test, acierto por escenario y por sala, qué grabaciones son de test
  predictions.csv     la predicción de cada ventana de test
  confusion.png       matriz de confusión en test
  importance.csv/png  importancia por permutación de cada característica, medida en test
  model.joblib        el modelo entrenado solo con el 80 % de entrenamiento, para tiempo real
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from . import config, plots
from .board_table import build_board_table, is_board_table
from .dataset import build_feature_table, feature_columns
from .models import MODULES

RESULTS_DIR = Path("results")


def parse_args(name, argv=None):
    module = MODULES[name]
    parser = argparse.ArgumentParser(description=f"Entrena y evalúa {module.TITLE}")
    parser.add_argument("--data", default="data/synthetic",
                        help="carpeta con las grabaciones (y, si hace falta, sesiones.csv), o la tabla "
                             "de características de la placa (dataset_total.csv o .xlsx)")
    parser.add_argument("--loso", action="store_true",
                        help="deja fuera una sesión entera cada vez en vez de separar 80/20")
    parser.add_argument("--with-detector", action="store_true",
                        help="solo con la tabla de la placa: usa también las columnas del detector en "
                             "directo (score, distancia...). Ojo: en B11-B18 la etiqueta sale de ellas")
    parser.add_argument("--group", choices=["room", "session"],
                        help="qué se reparte entero entre entrenamiento y test (por defecto room si "
                             "hay al menos 2 salas, si no session)")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="fracción de grabaciones (o salas) para test (por defecto 0.2)")
    parser.add_argument("--seed", type=int, default=0, help="semilla de la separación entrenamiento/test")
    parser.add_argument("--tune", action="store_true",
                        help="búsqueda de hiperparámetros dentro del conjunto de entrenamiento")
    parser.add_argument("--no-importance", action="store_true", help="no calcula la importancia")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="carpeta de resultados")
    return parser.parse_args(argv)


def _fit(module, X, y, groups, tune):
    """Entrena el modelo; con tune, elige hiperparámetros dejando fuera grupos enteros."""
    if not tune:
        return clone(module.build()).fit(X, y), None
    inner = GroupKFold(min(3, len(np.unique(groups))))
    search = GridSearchCV(module.build(), module.GRID, cv=inner, scoring="balanced_accuracy", n_jobs=-1)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def split_train_test(table, group, test_size, seed):
    """Reparte los valores de group entre entrenamiento y test.

    Por grupos enteros y, dentro de cada escenario, la misma fracción a test, para que
    en test haya grabaciones de todos los escenarios. Devuelve dos máscaras de ventanas.
    """
    if not 0 < test_size < 1:
        raise SystemExit("--test-size tiene que estar entre 0 y 1")
    rng = np.random.default_rng(seed)
    # Escenario más frecuente de cada grupo (una grabación solo tiene uno)
    strata = table.groupby(group)["scenario"].agg(lambda s: s.mode().iloc[0])
    test_groups = []
    for _, units in strata.groupby(strata):
        units = list(units.index)
        rng.shuffle(units)
        if len(units) >= 2:   # al menos uno a test y uno a entrenamiento
            test_groups += units[:min(max(int(round(test_size * len(units))), 1), len(units) - 1)]
    if not test_groups and len(strata) >= 2:
        # Cada escenario tiene un solo grupo (p. ej. pocas salas): se reparte sin estratificar
        units = list(strata.index)
        rng.shuffle(units)
        test_groups = units[:max(int(round(test_size * len(units))), 1)]
    test = table[group].isin(test_groups).to_numpy()
    return ~test, test


def evaluate(model, X, y, importance, n_jobs=-1):
    """Predicción y probabilidad de inside en el conjunto de test, e importancia por permutación."""
    pred = model.predict(X)
    proba = np.full(len(y), np.nan)
    if hasattr(model, "predict_proba"):
        column = list(model.classes_).index(config.POSITIVE)
        proba = model.predict_proba(X)[:, column]
    ranking = None
    if importance:
        result = permutation_importance(model, X, y, scoring="accuracy", n_repeats=3,
                                        random_state=0, n_jobs=n_jobs)
        ranking = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
    return pred, proba, ranking


def compute_metrics(table, y, pred, proba):
    inside, pred_inside = y == config.POSITIVE, pred == config.POSITIVE
    correct = pd.Series(pred == y, index=table.index)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_inside": precision_score(y, pred, pos_label=config.POSITIVE, zero_division=0),
        "recall_inside": recall_score(y, pred, pos_label=config.POSITIVE, zero_division=0),
        "f1_inside": f1_score(y, pred, pos_label=config.POSITIVE, zero_division=0),
        # Falsa alarma: decir "inside" sin nadie dentro. No detectado: no ver a quien está dentro
        "false_alarm_rate": float(np.mean(pred_inside[~inside])) if (~inside).any() else float("nan"),
        "miss_rate": float(np.mean(~pred_inside[inside])) if inside.any() else float("nan"),
        "roc_auc": float("nan"),
    }
    if np.isfinite(proba).all() and len(np.unique(y)) == 2:
        metrics["roc_auc"] = roc_auc_score(inside, proba)
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    metrics["by_scenario"] = correct.groupby(table["scenario"]).mean().round(4).to_dict()
    metrics["by_room"] = correct.groupby(table["room"]).mean().round(4).to_dict()
    metrics["by_session"] = correct.groupby(table["session"]).mean().round(4).to_dict()
    return metrics


def cross_validate_loso(module, X, y, groups, tune, importance):
    """Predicción de cada sesión con un modelo entrenado sin ella. Importancia: media de los pliegues."""
    pred = np.empty(len(y), dtype=object)
    proba = np.full(len(y), np.nan)
    rankings, params = [], []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model, best = _fit(module, X.iloc[train], y[train], groups[train], tune)
        pred[test], proba[test], ranking = evaluate(model, X.iloc[test], y[test], importance)
        if ranking is not None:
            rankings.append(ranking)
        params.append(best)
    ranking = pd.concat(rankings, axis=1).mean(axis=1).sort_values(ascending=False) if rankings else None
    return pred.astype(str), proba, ranking, params


def load_table(args):
    if is_board_table(args.data):
        return build_board_table(args.data, args.with_detector)
    if args.with_detector:
        raise SystemExit("--with-detector solo vale con la tabla de la placa (dataset_total.csv)")
    return build_feature_table(args.data)


def print_report(title, metrics, matrix):
    print(f"\n=== {title} ===")
    print(f"exactitud {metrics['accuracy']:.3f} | exactitud equilibrada {metrics['balanced_accuracy']:.3f}"
          f" | F1 inside {metrics['f1_inside']:.3f} | AUC {metrics['roc_auc']:.3f}")
    print(f"falsos INSIDE (dice INSIDE y era OUTSIDE) {metrics['false_alarm_rate']:.3f}"
          f" | INSIDE no detectados (era INSIDE y dice OUTSIDE) {metrics['miss_rate']:.3f}")
    print(pd.DataFrame(matrix, index=[f"real {c}" for c in config.CLASSES],
                       columns=[f"pred {c}" for c in config.CLASSES]))
    print("acierto por escenario:")
    for scenario, value in metrics["by_scenario"].items():
        print(f"  {scenario:<22} {value:.3f}")
    print("acierto por sala:", metrics["by_room"])
    worst = sorted(metrics["by_session"].items(), key=lambda kv: kv[1])[:5]
    print("sesiones con menos acierto:", ", ".join(f"{s} {v:.3f}" for s, v in worst))


def run(name, argv=None):
    args = parse_args(name, argv)
    module = MODULES[name]
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        table = load_table(args)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error en los datos: {error}")
    columns = feature_columns(table)
    X, y = table[columns], table["label"].to_numpy()
    use_depth = table.attrs["use_depth"]
    source = table.attrs.get("source", "cir")

    classes = sorted(set(y))
    if len(classes) < 2:
        raise SystemExit(f"Todas las ventanas de {args.data} son '{classes[0]}'. Para entrenar hacen "
                         "falta grabaciones de las dos clases: con alguien dentro, y con la sala vacía "
                         "o la persona fuera.")
    if args.loso:
        return _run_loso(args, module, out_dir, table, columns, X, y, source, time.time() - t0)
    group = args.group or ("room" if table["room"].nunique() >= 2 else "session")
    if table[group].nunique() < 2:
        raise SystemExit(f"Hacen falta al menos 2 valores distintos de '{group}' para separar entrenamiento y test")
    groups = table[group].to_numpy()
    train, test = split_train_test(table, group, args.test_size, args.seed)
    for part, mask in [("entrenamiento", train), ("test", test)]:
        if len(np.unique(y[mask])) < 2:
            raise SystemExit(f"El conjunto de {part} solo tiene la clase {np.unique(y[mask]).tolist()}; "
                             "hacen falta más grabaciones de cada clase (o prueba otra --seed)")
    test_groups = sorted(table.loc[test, group].unique())

    print(f"{module.TITLE}: {len(table)} ventanas, {table['session'].nunique()} sesiones, "
          f"{table['room'].nunique()} salas, {len(columns)} características "
          f"{'respecto a la pared' if use_depth else 'absolutas (sin distancia a la pared)'} "
          f"({time.time() - t0:.1f} s en leer y extraer)")
    print(f"separación por '{group}' (seed {args.seed}): "
          f"entrenamiento {table.loc[train, group].nunique()} ({train.sum()} ventanas), "
          f"test {len(test_groups)} ({test.sum()} ventanas)" + (" | con --tune" if args.tune else ""))
    print("ventanas de test por clase:", table.loc[test, "label"].value_counts().to_dict())
    print(f"{group} de test:", ", ".join(map(str, test_groups)))

    # El modelo solo ve el entrenamiento; el test se usa una única vez, para medir
    t0 = time.time()
    model, best_params = _fit(module, X[train], y[train], groups[train], args.tune)
    fit_seconds = time.time() - t0

    pred, proba, ranking = evaluate(model, X[test], y[test], not args.no_importance)
    t0 = time.time()
    model.predict(X[test])
    ms_per_window = 1000 * (time.time() - t0) / test.sum()

    test_table = table[test]
    metrics = compute_metrics(test_table, y[test], pred, proba)
    matrix = confusion_matrix(y[test], pred, labels=config.CLASSES)
    print_report(f"{module.TITLE} — test ({int(args.test_size * 100)} % de las grabaciones)", metrics, matrix)

    joblib.dump({"model": model, "features": columns, "name": name, "title": module.TITLE,
                 "window_s": config.WINDOW_S, "hop_s": config.HOP_S, "cir_rx": config.CIR_RX,
                 "use_depth": use_depth, "source": source, "test_" + group: test_groups},
                out_dir / "model.joblib")

    summary = {
        "name": name,
        "title": module.TITLE,
        "data": args.data,
        "source": source,
        "cv": "holdout",
        "group": group,
        "test_size": args.test_size,
        "seed": args.seed,
        "tuned": args.tune,
        "n_windows": int(len(table)),
        "n_train_windows": int(train.sum()),
        "n_test_windows": int(test.sum()),
        "train_" + group: sorted(map(str, table.loc[train, group].unique())),
        "test_" + group: list(map(str, test_groups)),
        "n_sessions": int(table["session"].nunique()),
        "n_rooms": int(table["room"].nunique()),
        "use_depth": use_depth,
        "windows_per_class": {k: int(v) for k, v in table["label"].value_counts().items()},
        "test_windows_per_class": {k: int(v) for k, v in test_table["label"].value_counts().items()},
        **metrics,
        "confusion_matrix": {"labels": config.CLASSES, "values": matrix.tolist()},
        "best_params": best_params,
        "fit_seconds": round(fit_seconds, 1),
        "ms_per_window": round(ms_per_window, 3),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    predictions = test_table[["session", "room", "scenario", "t_start_s", "label"]].copy()
    predictions["pred"], predictions["p_inside"] = pred, proba
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    plots.confusion(matrix, config.CLASSES, f"{module.TITLE} — test ({test.sum()} ventanas)",
                    out_dir / "confusion.png")
    if ranking is not None:
        ranking.round(4).rename("importance").to_csv(out_dir / "importance.csv")
        plots.importance(ranking, f"{module.TITLE} — importancia por permutación (test)", out_dir / "importance.png")
        print("\ncaracterísticas más importantes (caída de exactitud al desordenarlas):")
        print(ranking.head(8).round(4).to_string())

    if best_params:
        print("\nhiperparámetros elegidos:", best_params)
    print(f"\nentrenamiento en {fit_seconds:.1f} s | {ms_per_window:.3f} ms por ventana en predicción")
    print(f"resultados en {out_dir}/")
    return summary


def _run_loso(args, module, out_dir, table, columns, X, y, source, load_seconds):
    """Una sesión fuera cada vez. El modelo que se guarda se entrena con todas las sesiones."""
    groups = table["session"].to_numpy()
    sessions = sorted(np.unique(groups))
    if len(sessions) < 3:
        raise SystemExit("Con --loso hacen falta al menos 3 sesiones")
    print(f"{module.TITLE}: {len(table)} ventanas, {len(sessions)} sesiones, {len(columns)} características "
          f"({source}{', con columnas del detector' if table.attrs.get('with_detector') else ''}; "
          f"{load_seconds:.1f} s en leer)")
    print("ventanas por clase:", table["label"].value_counts().to_dict())
    print(f"validación: una sesión fuera cada vez ({len(sessions)} pliegues)" + (" | con --tune" if args.tune else ""))

    t0 = time.time()
    pred, proba, ranking, fold_params = cross_validate_loso(module, X, y, groups, args.tune, not args.no_importance)
    cv_seconds = time.time() - t0
    metrics = compute_metrics(table, y, pred, proba)
    matrix = confusion_matrix(y, pred, labels=config.CLASSES)
    print_report(f"{module.TITLE} — una sesión fuera cada vez", metrics, matrix)

    model, best_params = _fit(module, X, y, groups, args.tune)
    t0 = time.time()
    model.predict(X)
    ms_per_window = 1000 * (time.time() - t0) / len(X)
    joblib.dump({"model": model, "features": columns, "name": module.NAME, "title": module.TITLE,
                 "source": source, "use_depth": table.attrs["use_depth"],
                 "with_detector": table.attrs.get("with_detector", False),
                 "label_map": config.BOARD_LABEL_MAP if source == "board_table" else config.LABEL_MAP},
                out_dir / "model.joblib")

    summary = {
        "name": module.NAME,
        "title": module.TITLE,
        "data": args.data,
        "source": source,
        "with_detector": table.attrs.get("with_detector", False),
        "cv": "loso",
        "group": "session",
        "test_size": None,
        "seed": None,
        "tuned": args.tune,
        "n_windows": int(len(table)),
        "n_train_windows": int(len(table)),
        "n_test_windows": int(len(table)),
        "train_session": sessions,
        "test_session": sessions,
        "n_sessions": len(sessions),
        "n_rooms": int(table["room"].nunique()),
        "use_depth": table.attrs["use_depth"],
        "windows_per_class": {k: int(v) for k, v in table["label"].value_counts().items()},
        "test_windows_per_class": {k: int(v) for k, v in table["label"].value_counts().items()},
        **metrics,
        "confusion_matrix": {"labels": config.CLASSES, "values": matrix.tolist()},
        "best_params": best_params,
        "fold_params": fold_params if args.tune else None,
        "fit_seconds": round(cv_seconds, 1),
        "ms_per_window": round(ms_per_window, 3),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    predictions = table[["session", "scenario", "t_start_s", "label"]].copy()
    predictions["pred"], predictions["p_inside"] = pred, proba
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    plots.confusion(matrix, config.CLASSES, f"{module.TITLE} — una sesión fuera ({len(table)} ventanas)",
                    out_dir / "confusion.png")
    if ranking is not None:
        ranking.round(4).rename("importance").to_csv(out_dir / "importance.csv")
        plots.importance(ranking, f"{module.TITLE} — importancia por permutación (sesión fuera)",
                         out_dir / "importance.png")
        print("\ncaracterísticas más importantes (caída de exactitud al desordenarlas):")
        print(ranking.head(8).round(4).to_string())
    if best_params:
        print("\nhiperparámetros elegidos (modelo final, todas las sesiones):", best_params)
    print(f"\nvalidación en {cv_seconds:.1f} s | {ms_per_window:.3f} ms por ventana en predicción")
    print(f"resultados en {out_dir}/")
    return summary
