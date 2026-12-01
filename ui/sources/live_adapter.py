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

from uwb.position import load_calibration, phase_to_aoa      # noqa: E402
from uwb.realtime import PresenceDetector       # noqa: E402

POLL_S = 0.02
ALPHA = 0.1             # suavizado exponencial por trama (20 Hz): ~0,5 s de constante de tiempo
BLIND_MARGIN_CM = 10    # el detector se queda en ~46-50 cm cuando sigue el residuo del radar
MAX_GAP_S = 1.0         # sin medida durante este tiempo: se olvida la posicion y se reengancha sin arrastre


class Smoother:
    """Suaviza (distancia, angulo) entre tramas; None si no hay medida."""

    def __init__(self):
        self.d = self.a = self.t = None

    def update(self, d, a, now):
        if d is None or a is None:
            if self.t is not None and now - self.t > MAX_GAP_S:
                self.d = self.a = self.t = None
            return (None if d is None else d), (None if a is None else a)
        if self.d is None or now - self.t > MAX_GAP_S:
            self.d, self.a = d, a
        else:
            self.d += ALPHA * (d - self.d)
            self.a += ALPHA * (a - self.a)
        self.t = now
        return self.d, self.a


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
    calib, smooth = load_calibration(), Smoother()
    blind_cm = cfg["blind_zone_m"] * 100 + BLIND_MARGIN_CM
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
            smooth = Smoother()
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
        pc_dist = _float(row.get("dist_pc_cm", ""))
        pc_phase = _float(row.get("pdoa_raw_deg", ""))
        pc_aoa = phase_to_aoa(pc_phase, calib) if np.isfinite(pc_phase) else None
        if np.isfinite(pc_dist):                # posicion calculada en el PC con cada trama; si no, la ultima notificacion de la placa
            dist = pc_dist
            if pc_dist < blind_cm:              # pegado a la zona ciega: es el residuo del radar, no una persona; su fase siempre da ~0 grados
                dist, pc_aoa = None, None
        if pc_aoa is not None:
            aoa = pc_aoa
        elif dist is None or not np.isfinite(dist):
            aoa = None
        d, a = smooth.update(_num(dist), _num(aoa), time.time())
        unlock = bool(label == cfg["positive_label"] and d is not None and d <= cfg["unlock_radius_m"] * 100)
        yield {"t": time.time(), "label": label, "p_positive": p, "dist_cm": d, "aoa_deg": a,
               "board_present": row["presence"] == "1", "unlock": unlock, "source": "live"}
