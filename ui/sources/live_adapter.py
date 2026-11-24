"""Fuente en directo: sigue el live.csv que escribe la captura de la placa (main.py) mientras graba.

Cada fila nueva (CIR limpio de la antena 1 + distancia/AoA) pasa por PresenceDetector y se emite
con el contrato de la UI. `path` puede ser el live.csv, una carpeta cir_*, o la carpeta donde
main.py crea las sesiones (se usa la cir_* mas reciente, incluso si se lanza despues que la UI).
"""
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uwb.realtime import PresenceDetector       # noqa: E402

POLL_S = 0.02


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def _find_live(path):
    p = Path(path)
    if p.is_file():
        return p
    if (p / "live.csv").is_file():
        return p / "live.csv"
    found = sorted(p.glob("cir_*/live.csv"), key=lambda f: f.stat().st_mtime)
    return found[-1] if found else None


def _float(s):
    return float(s) if s else float("nan")


async def events(cfg, path, model_path, rate_hz=20.0):
    detector = PresenceDetector(model_path, frame_rate=rate_hz)
    current, fh, cols = None, None, None
    first = True
    label, p = "warming_up", None
    while True:
        latest = _find_live(path)
        if latest != current:
            if fh:
                fh.close()
            current = latest
            fh = open(current, "r", encoding="utf-8") if current else None
            cols = None
            detector.reset()
            label, p = "warming_up", None
            if fh and first:                    # sesion ya en curso al arrancar: salta al "ahora"
                cols = fh.readline().rstrip("\n").split(",")
                fh.seek(0, 2)
            first = False                       # una sesion nueva posterior se lee desde su principio
        await asyncio.sleep(0)                  # cede el control al servidor en cada vuelta
        line = fh.readline() if fh else ""
        if not line.endswith("\n"):             # fila incompleta o sin datos nuevos: espera
            if line and fh:
                fh.seek(fh.tell() - len(line.encode("utf-8")))
            await asyncio.sleep(POLL_S)
            continue
        parts = line.rstrip("\n").split(",")
        if cols is None:
            cols = parts
            continue
        row = dict(zip(cols, parts))
        taps = sorted(int(c.split("_")[2]) for c in cols if c.startswith("rx1_i_"))
        frame = (np.array([float(row[f"rx1_i_{k}"]) for k in taps])
                 + 1j * np.array([float(row[f"rx1_q_{k}"]) for k in taps]))
        dist, aoa = _float(row["dist_cm"]), _float(row["aoa_deg"])
        res = detector.push(frame)
        if res is not None:
            label, p = res[0], _num(res[1])
        d, a = _num(dist), _num(aoa)
        unlock = bool(label == cfg["positive_label"] and d is not None and d <= cfg["unlock_radius_m"] * 100)
        yield {"t": time.time(), "label": label, "p_positive": p, "dist_cm": d, "aoa_deg": a,
               "board_present": row["presence"] == "1", "unlock": unlock, "source": "live"}
