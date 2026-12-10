"""Fuente en directo con el modelo de la tabla de la placa: sigue el tiempo_real.csv que escribe
`python tiempo_real.py en-vivo <puerto>` mientras captura, y emite cada decisión con el contrato de la UI.

El modelo y los rasgos los calcula tiempo_real.py (con las dos antenas); aquí solo se traduce:
  estado INSIDE / OUTSIDE  -> label "inside" / "outside" ("sin_datos" mientras no hay decisión)
  p_inside                 -> p_positive
  placa_dist_cm / _aoa_deg -> dist_cm / aoa_deg (última notificación de la placa, vale hasta «Presence Lost»)
  unlock                   -> label positivo y distancia <= unlock_radius_m (ui/config.json)

`path` puede ser el tiempo_real.csv, una carpeta cir_*, o la carpeta donde main.py crea las capturas (se usa
la cir_* más reciente, aunque la captura empiece después que la UI).
"""
import asyncio
import math
from pathlib import Path

POLL_S = 0.05
LABELS = {"INSIDE": "inside", "OUTSIDE": "outside"}


def _find(path):
    p = Path(path)
    if p.is_file():
        return p
    if (p / "tiempo_real.csv").is_file():
        return p / "tiempo_real.csv"
    found = sorted(p.glob("cir_*/tiempo_real.csv"), key=lambda f: f.stat().st_mtime)
    return found[-1] if found else None


def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def to_event(row, cfg):
    """Una fila de tiempo_real.csv -> evento del contrato (ui/contract.md)."""
    label = LABELS.get(row.get("estado"), "sin_datos")
    present = _num(row.get("placa_presencia"))
    d, a = _num(row.get("placa_dist_cm")), _num(row.get("placa_aoa_deg"))
    if d is None:
        a = None
    unlock = bool(label == cfg["positive_label"] and d is not None and d <= cfg["unlock_radius_m"] * 100)
    return {"t": _num(row.get("t_epoch")), "label": label, "p_positive": _num(row.get("p_inside")),
            "dist_cm": d, "aoa_deg": a, "board_present": None if present is None else present == 1,
            "unlock": unlock, "source": "tiempo_real"}


async def events(cfg, path):
    current, fh, cols = None, None, None
    first = _find(path) is not None             # solo se salta al "ahora" si la captura ya estaba en marcha
    while True:
        latest = _find(path)
        if latest != current:
            if fh:
                fh.close()
            current, cols = latest, None
            fh = open(current, "rb") if current else None
            if fh and first:                    # captura ya en curso al arrancar: se salta al "ahora"
                cols = fh.readline().decode("utf-8").rstrip("\r\n").split(",")
                fh.seek(0, 2)
            first = False                       # una captura nueva posterior se lee desde su principio
        line = fh.readline() if fh else b""
        if not line.endswith(b"\n"):            # fila a medio escribir o sin datos nuevos: se espera
            if line:
                fh.seek(-len(line), 1)
            elif fh and fh.tell() > current.stat().st_size:   # se ha vuelto a escribir desde cero (--csv): se reempieza
                fh.seek(0)
                cols = None
            await asyncio.sleep(POLL_S)
            continue
        parts = line.decode("utf-8").rstrip("\r\n").split(",")
        if cols is None:
            cols = parts
            continue
        yield to_event(dict(zip(cols, parts)), cfg)
