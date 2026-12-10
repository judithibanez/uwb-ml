"""Grabaciones de la placa en bruto (dataset nuevo, noviembre de 2026): lectura, fases y variables.

Cada carpeta dataset_<ID>_<rep> trae ml_dataset.csv (una fila por fotograma, con time_epoch) y
cir_clean_all.npy (N, 2 antenas, 120 muestras, con las 6 de offset al principio). No traen la tabla
de variables (dataset_total.csv), así que aquí se calcula con las mismas fórmulas que la placa
(placa/UWB_proyecto_v4/ml/construir_dataset.py, rasgos_ventana), sin las columnas del detector.

Cada grabación tiene estas fases (se ven en results/inspeccion_nuevo/grabaciones.png):
  inicio (~1-7 s) -> calibración (~6 s, cir_clean_all a cero) -> zona vacía (8-15 s)
  -> llega la persona desde lejos -> escenario (~10-12 s, la persona en su sitio)
phases() estima esos instantes desde la señal. Es solo un borrador para etiquetar: se revisa a mano.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_S, HOP_S, FIRST_S = 2.0, 0.5, 2.0   # como construir_dataset.py: ventana de 2 s cada 0,5 s
TAPS = slice(9, 31)                        # ~0,45-3,6 m; el CIR guarda 6 muestras de offset
N_NEAR = 8                                 # primeros 8 taps de TAPS = hasta ~1,5 m
M_PER_TAP = 0.15
MIN_FRAMES = 20                            # ventanas con menos fotogramas útiles no se usan
FEATURES = ["energia_cerca_db", "energia_lejos_db", "pico_residuo_db", "tap_pico_residuo_m", "tap_fuerte_m",
            "coherencia_RX", "dif_fase_RX_grados", "ratio_potencia_RX_db"]

# Para detectar fases: energía del CIR limpio de 0,45 a 4,5 m (muestras 6+3 .. 6+30)
_RANGE = slice(6 + 3, 6 + 30)
_RISE_DB = 6.0        # la llegada es cuando la energía sube 6 dB sobre la zona vacía...
_RISE_HOLD_S = 1.0    # ...y se mantiene 1 s
_STOP_TOL_M = 0.45    # parado = la distancia del pico ya no se aleja más de esto de la final
_FINAL_S = 3.0        # la distancia final es la mediana de los últimos 3 s


def session_name(folder):
    """dataset_A01_1 (1) -> dataset_A01_1 (las descargas repetidas añaden ' (1)')."""
    return re.sub(r"\s*\(\d+\)$", "", Path(folder).name)


def scenario_id(session):
    """dataset_B10_1.30_2 -> B10."""
    match = re.match(r"dataset_([A-F]\d\d)", session)
    return match.group(1) if match else ""


def _file(folder, name):
    """name o, si se descargó dos veces, 'name (1)'."""
    folder, stem, suffix = Path(folder), Path(name).stem, Path(name).suffix
    for path in [folder / name, *sorted(folder.glob(f"{stem} (*){suffix}"))]:
        if path.exists():
            return path
    return None


def is_recording(folder):
    """Tiene ml_dataset.csv y cir_clean_all.npy (las copias del 16/11 solo traen el npy de 64 muestras)."""
    return _file(folder, "ml_dataset.csv") is not None and _file(folder, "cir_clean_all.npy") is not None


def find_recordings(root):
    """Carpetas dataset_* de primer nivel con datos (no entra en subcarpetas copiadas dentro de otras)."""
    return sorted((p for p in Path(root).iterdir() if p.is_dir() and p.name.startswith("dataset") and is_recording(p)),
                  key=lambda p: session_name(p))


def load(folder):
    """CIR limpio (N, 2, 120), segundos desde el primer fotograma y fecha y hora de inicio."""
    clean = np.load(_file(folder, "cir_clean_all.npy"))
    epoch = pd.read_csv(_file(folder, "ml_dataset.csv"), usecols=["time_epoch"])["time_epoch"].to_numpy(float)
    n = min(len(clean), len(epoch))   # a veces el npy y el CSV difieren en un fotograma
    start = pd.to_datetime(epoch[0], unit="s", utc=True).tz_convert("Europe/Madrid")
    return clean[:n], epoch[:n] - epoch[0], start


def window_features(frames):
    """Variables de una ventana (fotogramas, 2, muestras): las de rasgos_ventana sin las del detector."""
    w = frames[:, :, TAPS].astype(complex)
    w = w[np.abs(w).sum(axis=(1, 2)) > 0]                     # fuera fotogramas a cero (calibración)
    if len(w) < MIN_FRAMES:
        return None
    pot = (np.abs(w) ** 2).mean(axis=0).sum(axis=0)           # potencia del CIR limpio por tap
    kp = int(np.argmax(pot))
    w = w - w.mean(axis=0)                                    # se quita lo que no se mueve
    v = (np.abs(w) ** 2).sum(axis=0) / len(w)                 # potencia por antena y tap
    vt = v.sum(axis=0)
    k = int(np.argmax(vt))
    x1, x2 = w[:, 0, k], w[:, 1, k]
    cross = np.sum(x1 * np.conj(x2))
    return dict(
        energia_cerca_db=10 * np.log10(1 + vt[:N_NEAR].sum()),
        energia_lejos_db=10 * np.log10(1 + vt[N_NEAR:].sum()),
        pico_residuo_db=10 * np.log10(1 + pot.max()),
        tap_pico_residuo_m=(kp + 3) * M_PER_TAP,
        tap_fuerte_m=(k + 3) * M_PER_TAP,
        coherencia_RX=abs(cross) / np.sqrt(np.sum(abs(x1) ** 2) * np.sum(abs(x2) ** 2) + 1e-30),
        dif_fase_RX_grados=np.degrees(np.angle(cross)),
        ratio_potencia_RX_db=10 * np.log10((v[0, k] + 1e-9) / (v[1, k] + 1e-9)),
    )


def windows(clean, t):
    """(fin de la ventana, variables) cada 0,5 s desde t = 2 s; las ventanas sin bastantes fotogramas no salen."""
    out, end = [], FIRST_S
    while end <= t[-1] + 1e-9:
        mask = (t > end - WINDOW_S) & (t <= end)
        feats = window_features(clean[mask])
        if feats is not None:
            out.append((round(end, 2), feats))
        end += HOP_S
    return out


def _smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same") if n > 1 else x


def phases(clean, t):
    """Estimación de las fases desde la señal (segundos desde el inicio; nan si no se encuentra).

    calib_fin: último fotograma a cero (fin de la calibración del fondo)
    llegada:   la energía de 0,45-4,5 m sube 6 dB sobre la zona vacía y se mantiene 1 s
    parada:    desde aquí la distancia del pico ya no se aleja más de 0,45 m de la final
    dist_final_m: distancia del pico del CIR limpio en los últimos 3 s (no es la distancia real del torso)
    """
    dt = float(np.median(np.diff(t)))
    zero = np.flatnonzero(np.abs(clean).sum(axis=(1, 2)) == 0)
    zero = zero[zero > 0]                                     # el fotograma 0 siempre está a cero
    calib_end = float(t[zero[-1]]) if len(zero) else np.nan
    after = t > (calib_end if np.isfinite(calib_end) else 0) + 0.5

    power = (np.abs(clean[:, :, _RANGE]) ** 2).sum(axis=1)   # (N, taps)
    total = 10 * np.log10(1 + power.sum(axis=1))
    base_mask = after & (t <= (calib_end if np.isfinite(calib_end) else 0) + 3.5)
    base = np.median(total[base_mask]) if base_mask.any() else np.nan
    hold = max(int(round(_RISE_HOLD_S / dt)), 1)
    high = _smooth((total > base + _RISE_DB).astype(float), hold) > 0.9
    idx = np.flatnonzero(high & after)
    arrival = float(t[idx[0]]) if len(idx) else np.nan

    dist = (np.argmax(power, axis=1) + 3) * M_PER_TAP
    dist = pd.Series(dist).rolling(max(int(round(1 / dt)), 1), center=True, min_periods=1).median().to_numpy()
    last = t > t[-1] - _FINAL_S
    final = float(np.median(dist[last]))
    stop = np.nan
    if np.isfinite(arrival):
        away = np.flatnonzero((np.abs(dist - final) > _STOP_TOL_M) & (t >= arrival))
        stop = float(t[away[-1]]) if len(away) else arrival
    return dict(calib_fin_s=calib_end, llegada_s=arrival, parada_s=stop, dist_final_m=round(final, 2),
                subida_db=round(float(np.median(total[last]) - base), 1) if np.isfinite(base) else np.nan)
