"""Lectura de la tabla de características que entrega el grupo de la placa.

Es dataset_total.csv (o .xlsx, hoja "Dataset"), la que crea su ml/construir_todo.py: una fila
cada 0,5 s con rasgos de los últimos 2 s, calculados por ellos sobre el CIR de las dos antenas.
Columnas: sesion, t_s, etiqueta y los rasgos.

Aquí no se extrae nada del CIR: se usan sus rasgos tal cual, con las etiquetas pasadas a
inside/outside según BOARD_LABEL_MAP (config.py). La columna scenario guarda la etiqueta
original, para ver el acierto de DENTRO y de FUERA_NO_ZONA_O_NADIE por separado.

Las filas se solapan (ventanas de 2 s cada 0,5 s): nunca se pueden repartir filas sueltas
entre entrenamiento y test, solo sesiones enteras.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BOARD_IGNORE, BOARD_LABEL_MAP

# Salen del detector de presencia en directo, no del CIR. En las sesiones B11-B18 la etiqueta se
# sacó de la distancia del detector (umbral de 1,5 m): con estas columnas el modelo copiaría la
# regla de etiquetado. Por defecto no se usan.
DETECTOR_COLUMNS = ["score_medio", "score_max", "detector_presente", "dist_detector_m", "dist_std_m", "pendiente_m_s"]
REQUIRED = ["sesion", "t_s", "etiqueta"]


def is_board_table(path):
    return Path(path).suffix.lower() in (".csv", ".xlsx")


def read_board_table(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        sheets = pd.ExcelFile(path).sheet_names
        raw = pd.read_excel(path, sheet_name="Dataset" if "Dataset" in sheets else 0)
    else:
        raw = pd.read_csv(path, encoding="utf-8-sig")   # el CSV de Excel lleva BOM
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}: no es la tabla de la placa; faltan las columnas {missing}")
    return raw


def prepare_features(features, with_detector=False, source="rasgos"):
    """Rasgos de la placa tal como los ve el modelo. La usan el entrenamiento y el tiempo real (uwb/tiempo_real.py),
    para que los dos preparen las columnas exactamente igual."""
    features = features.copy()
    if "dif_fase_RX_grados" in features:   # -179 y +179 grados son el mismo ángulo
        phase = np.radians(features.pop("dif_fase_RX_grados"))
        features["fase_sin"], features["fase_cos"] = np.sin(phase), np.cos(phase)
    if not with_detector:
        features = features.drop(columns=[c for c in DETECTOR_COLUMNS if c in features])
    features = features.apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        bad = features.columns[features.isna().any()].tolist()
        raise ValueError(f"{source}: hay celdas vacías o no numéricas en {bad}")
    return features


def build_board_table(path, with_detector=False):
    """Tabla con el mismo esquema que build_feature_table: rasgos + session, room, scenario, label…"""
    raw = read_board_table(path)
    labels = raw["etiqueta"].astype(str).str.strip().str.upper()
    unknown = set(labels) - set(BOARD_LABEL_MAP) - BOARD_IGNORE
    if unknown:
        raise ValueError(f"{path}: etiquetas desconocidas {sorted(unknown)}; añádelas a BOARD_LABEL_MAP en config.py")
    keep = ~labels.isin(BOARD_IGNORE)
    raw, labels = raw[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)

    features = prepare_features(raw.drop(columns=REQUIRED), with_detector, source=path)

    table = features.assign(
        session=raw["sesion"].astype(str),
        room="sala",
        person="",
        activity="",
        raw_label=labels,
        label=labels.map(BOARD_LABEL_MAP),
        scenario=labels.str.lower(),
        t_start_s=raw["t_s"].astype(float),
    )
    table.attrs["use_depth"] = False
    table.attrs["source"] = "board_table"
    table.attrs["with_detector"] = with_detector
    return table
