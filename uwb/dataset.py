"""Lectura de las grabaciones de la placa y construcción de la tabla de características.

Una carpeta de datos contiene:
- una subcarpeta por grabación (cir_AAMMDD_HHMMSS/), tal como la deja el programa de
  captura, con su ml_dataset.csv (formato en load_ml_csv);
- opcionalmente sesiones.csv, con una fila por grabación y lo que el CSV no dice
  (columnas en REQUIRED_META y OPTIONAL_META). Si no está, se usan todas las
  grabaciones de la carpeta, todas de la misma sala y sin distancia a la pared.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CIR_RX, FRAME_RATE_HZ, HOP_S, LABEL_MAP, MAX_GAP_S, WINDOW_S, label_activity, label_class
from .features import extract_features
from .preprocess import sliding_windows

META_FILE = "sesiones.csv"
ML_FILE = "ml_dataset.csv"
REQUIRED_META = ["file"]
OPTIONAL_META = ["session", "room", "person", "activity", "room_depth_m", "scenario"]
DEFAULT_ROOM = "sala"
META_COLUMNS = ["session", "room", "person", "activity", "raw_label", "label", "scenario", "t_start_s"]

ML_HEADER = ["session", "scenario", "idx", "time_epoch", "presence", "valid", "dist_cm", "aoa_deg", "gap_ms"]


def _rx_columns(rx, n_taps):
    return [f"rx{rx}_i_{t}" for t in range(n_taps)], [f"rx{rx}_q_{t}" for t in range(n_taps)]


def load_ml_csv(path, rx=CIR_RX):
    """Lee un ml_dataset.csv del programa de captura.

    Formato (una fila por notificación): session, scenario, idx, time_epoch, presence,
    valid, dist_cm, aoa_deg, gap_ms; luego rx<k>_i_<t> y rx<k>_q_<t> de cada antena,
    y pdoa_<t> si hay dos. El CIR ya viene sin fondo y el tap 0 es la distancia 0 m.
    presence, dist_cm y aoa_deg son lo que dice el detector de la propia placa.

    Devuelve un dict con:
      cir         complejo [filas, taps] de la antena rx
      raw_labels  etiqueta de cada fila tal como viene en scenario ("dentro", …)
      frame_rate  filas por segundo, medidas con time_epoch
      segments    tramos (inicio, fin) sin huecos de más de MAX_GAP_S
      n_rx        antenas que trae el CSV
      has_pdoa    si trae la fase entre antenas
      skipped     notificaciones que no están según idx (calentamiento, captura de fondo…);
                  idx cuenta todas las notificaciones desde el principio de la grabación
      chip        DataFrame con presence, dist_cm y aoa_deg del detector de la placa
    """
    table = pd.read_csv(path, dtype={"session": str, "scenario": str}, keep_default_na=False,
                        na_values={c: [""] for c in ["dist_cm", "aoa_deg", "gap_ms"]})
    missing = [c for c in ML_HEADER + ["rx1_i_0", "rx1_q_0"] if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: no tiene el formato de ml_dataset.csv; faltan las columnas {missing[:5]}")
    if table.empty:
        raise ValueError(f"{path}: no tiene filas")
    n_rx = 1
    while f"rx{n_rx + 1}_i_0" in table.columns:
        n_rx += 1
    if not 1 <= rx <= n_rx:
        raise ValueError(f"{path}: se pide la antena RX{rx} y solo hay {n_rx}")
    n_taps = sum(c.startswith("rx1_i_") for c in table.columns)
    i_cols, q_cols = _rx_columns(rx, n_taps)
    cir = table[i_cols].to_numpy(np.float32) + 1j * table[q_cols].to_numpy(np.float32)

    times = table["time_epoch"].to_numpy(float)
    steps = np.diff(times)
    regular = steps[(steps > 0) & (steps <= MAX_GAP_S)]
    frame_rate = 1.0 / float(np.median(regular)) if len(regular) else FRAME_RATE_HZ
    cuts = np.flatnonzero((steps > MAX_GAP_S) | (steps <= 0)) + 1
    bounds = np.concatenate([[0], cuts, [len(table)]])
    idx = table["idx"].to_numpy()
    return {
        "cir": cir.astype(np.complex64),
        "raw_labels": table["scenario"].str.strip().str.lower().to_numpy(),
        "frame_rate": float(frame_rate),
        "segments": [(int(s), int(e)) for s, e in zip(bounds[:-1], bounds[1:])],
        "n_rx": n_rx,
        "has_pdoa": "pdoa_0" in table.columns,
        "skipped": int(idx[-1] + 1 - len(idx)),
        "chip": table[["presence", "dist_cm", "aoa_deg"]].reset_index(drop=True),
    }


def save_ml_csv(path, session, scenario, cir_rx, times, idx, chip):
    """Escribe un ml_dataset.csv con el mismo formato que el programa de captura. Lo usa el simulador.

    cir_rx: lista de CIR complejos [filas, taps], uno por antena. chip: dict con arrays
    presence, dist_cm y aoa_deg (NaN si la placa no detecta a nadie).
    """
    n, n_taps = cir_rx[0].shape
    valid = ~np.isnan(chip["dist_cm"]) & ~np.isnan(chip["aoa_deg"])
    header = pd.DataFrame({
        "session": session,
        "scenario": scenario,
        "idx": idx,
        "time_epoch": np.round(times, 3),
        "presence": chip["presence"].astype(int),
        "valid": valid.astype(int),
        "dist_cm": np.where(valid, np.round(chip["dist_cm"]), np.nan),
        "aoa_deg": np.where(valid, np.round(chip["aoa_deg"]), np.nan),
        "gap_ms": np.round(chip.get("gap_ms", np.zeros(n)), 1),
    })
    parts = [header]
    for rx, cir in enumerate(cir_rx, start=1):
        i_cols, q_cols = _rx_columns(rx, n_taps)
        parts.append(pd.DataFrame(np.round(cir.real, 2), columns=i_cols))
        parts.append(pd.DataFrame(np.round(cir.imag, 2), columns=q_cols))
    if len(cir_rx) >= 2:
        pdoa = np.angle(cir_rx[0] * np.conj(cir_rx[1]))
        parts.append(pd.DataFrame(np.round(pdoa, 5), columns=[f"pdoa_{t}" for t in range(n_taps)]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, axis=1).to_csv(path, index=False)


def write_metadata(data_dir, rows):
    pd.DataFrame(rows).to_csv(Path(data_dir) / META_FILE, index=False)


def _default_session(file):
    """Nombre de la grabación: la carpeta si el CSV es ml_dataset.csv, si no el nombre del archivo."""
    path = Path(file)
    return path.parent.name if path.name == ML_FILE and path.parent.name else path.stem


def read_metadata(data_dir):
    """Una fila por grabación: sesiones.csv si existe; si no, todos los ml_dataset.csv de la carpeta.

    Sin sala, todas son DEFAULT_ROOM; sin room_depth_m, queda NaN y se usan las
    características absolutas.
    """
    data_dir = Path(data_dir)
    path = data_dir / META_FILE
    if path.exists():
        # keep_default_na=False para que "none" o una celda vacía no se lean como NaN
        meta = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = [c for c in REQUIRED_META if c not in meta.columns]
        if missing:
            raise ValueError(f"Faltan columnas en {path}: {missing}")
    else:
        files = sorted(p.relative_to(data_dir).as_posix() for p in data_dir.rglob(ML_FILE))
        if not files:
            raise FileNotFoundError(f"No hay ningún {ML_FILE} dentro de {data_dir} ni un {META_FILE}")
        meta = pd.DataFrame({"file": files})
    for column in OPTIONAL_META:
        if column not in meta.columns:
            meta[column] = ""
    meta["session"] = [s or _default_session(f) for s, f in zip(meta["session"], meta["file"])]
    meta["room"] = [r or DEFAULT_ROOM for r in meta["room"]]
    meta["room_depth_m"] = pd.to_numeric(meta["room_depth_m"], errors="coerce")
    return meta


def resolve_csv(path):
    """Acepta la carpeta de una grabación o el CSV directamente."""
    path = Path(path)
    return path / ML_FILE if path.is_dir() else path


def load_session(path, rx=CIR_RX):
    """Grabación de la placa y su fila del sesiones.csv de la carpeta de datos (vacía si no aparece).

    sesiones.csv se busca junto al CSV y una carpeta más arriba, porque cada grabación
    vive en su propia carpeta cir_AAMMDD_HHMMSS/.
    """
    path = resolve_csv(path)
    data = load_ml_csv(path, rx)
    row = {"file": str(path), "session": _default_session(path), "room": "", "room_depth_m": float("nan"),
           "person": "", "activity": ""}
    for data_dir in [path.parent, path.parent.parent]:
        if not (data_dir / META_FILE).exists():
            continue
        meta = read_metadata(data_dir)
        files = [(data_dir / f).resolve() for f in meta["file"]]
        match = [i for i, f in enumerate(files) if f == path.resolve()]
        if match:
            row = meta.iloc[match[0]].to_dict()
            break
    return data, row


def window_label(raw_labels):
    """Etiqueta de una ventana, o None si mezcla etiquetas."""
    unique = set(raw_labels)
    unknown = {raw for raw in unique if label_class(raw) is None}
    if unknown:
        raise ValueError(f"Etiquetas desconocidas en scenario: {sorted(unknown)}. Hay que grabar con "
                         f"scenario=dentro, fuera o vacia, o añadirlas a LABEL_MAP en config.py "
                         f"(ahora admite {sorted(LABEL_MAP)})")
    if len(unique) != 1:
        return None
    raw = unique.pop()
    return raw, label_class(raw)


def build_feature_table(data_dir, window_s=WINDOW_S, hop_s=HOP_S, rx=CIR_RX):
    """Una fila por ventana, con las características y los metadatos de su sesión.

    Las ventanas no cruzan los huecos de la grabación (filas descartadas por el programa de captura).
    La distancia a la pared solo se usa si todas las grabaciones la tienen; table.attrs["use_depth"]
    dice cuál de los dos juegos de características se ha usado.
    """
    data_dir = Path(data_dir)
    sessions = read_metadata(data_dir)
    depths = sessions["room_depth_m"].to_numpy(float)
    use_depth = bool(np.isfinite(depths).all())
    if not use_depth and np.isfinite(depths).any():
        print(f"aviso: room_depth_m solo está en algunas grabaciones de {data_dir / META_FILE}; "
              "no se usa en ninguna")
    rows = []
    for meta in sessions.to_dict("records"):
        data = load_ml_csv(resolve_csv(data_dir / meta["file"]), rx)
        if meta["scenario"]:   # sesiones.csv manda sobre el scenario del CSV
            data["raw_labels"] = np.full(len(data["raw_labels"]), meta["scenario"].strip().lower())
        rate = data["frame_rate"]
        for seg_start, seg_end in data["segments"]:
            for start, end in sliding_windows(seg_end - seg_start, rate, window_s, hop_s):
                start, end = start + seg_start, end + seg_start
                label = window_label(data["raw_labels"][start:end])
                if label is None:   # ventana a caballo entre dos etiquetas
                    continue
                row = extract_features(data["cir"][start:end], rate, meta["room_depth_m"] if use_depth else None)
                row.update({k: meta[k] for k in ["session", "room", "person", "activity"]})
                row["activity"] = meta["activity"] or label_activity(label[0])
                row["raw_label"], row["label"] = label
                row["scenario"] = "/".join(p for p in [label[0].split("_")[0], row["activity"]] if p)
                row["t_start_s"] = start / rate
                rows.append(row)
    if not rows:
        raise ValueError(f"No hay ventanas: no hay grabaciones en {data_dir} "
                         f"o duran menos de {window_s} s seguidos")
    table = pd.DataFrame(rows)
    table.attrs["use_depth"] = use_depth
    return table


def feature_columns(table):
    return [c for c in table.columns if c not in META_COLUMNS]
