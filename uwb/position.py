"""Posicion de la persona calculada en el PC: fase entre antenas (PDOA) -> angulo.

La captura (cir_capture.py) escribe en live.csv la fase cruda `pdoa_raw_deg` = angle(rx1 * conj(rx2)) en el tap de la
persona. Aqui se convierte a grados con una calibracion (offset, signo y separacion entre antenas) que se ajusta con
`python -m uwb.calibrate_pdoa <live.csv>` contra el AoA que da la placa.
"""
import json
import math
from pathlib import Path

CALIB_FILE = Path(__file__).resolve().parent / "pdoa_calibration.json"
DEFAULT_CALIB = {"offset_deg": 0.0, "sign": 1.0, "spacing_over_lambda": 0.5}   # lambda/2: sin ambiguedad en +-90 grados


def load_calibration(path=CALIB_FILE):
    calib = dict(DEFAULT_CALIB)
    if Path(path).is_file():
        calib.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return calib


def wrap_deg(x):
    return (x + 180.0) % 360.0 - 180.0


def phase_to_aoa(phase_deg, calib=None):
    """Fase cruda (grados) -> angulo de llegada (grados, positivo = derecha). None si la fase no corresponde a un angulo real."""
    c = calib or DEFAULT_CALIB
    ph = math.radians(wrap_deg(c["sign"] * phase_deg - c["offset_deg"]))
    s = ph / (2.0 * math.pi * c["spacing_over_lambda"])        # sin(theta) = fase * lambda / (2 pi d)
    if abs(s) > 1.0:
        return None
    return math.degrees(math.asin(s))
