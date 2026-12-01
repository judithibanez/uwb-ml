"""Calibra la fase entre antenas contra el AoA que da la placa.

  python -m uwb.calibrate_pdoa placa\\UWB_proyecto_v4\\codigo_radar\\cir_AAMMDD_HHMMSS\\live.csv [mas live.csv ...]

Graba unos minutos con alguien moviendose por el campo de vision (de -60 a 60 grados) y pasa el live.csv. Busca signo, offset y
separacion entre antenas (en longitudes de onda) que minimizan el error con el `aoa_deg` de la placa y guarda
uwb/pdoa_calibration.json, que usa la interfaz.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from .position import CALIB_FILE


def load(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p, usecols=lambda c: c in ("presence", "aoa_deg", "pdoa_raw_deg"))
        if "pdoa_raw_deg" not in df:
            raise SystemExit(f"{p} no tiene pdoa_raw_deg: grabalo con la captura actualizada")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["presence"] == 1)].dropna(subset=["aoa_deg", "pdoa_raw_deg"])
    return df["pdoa_raw_deg"].to_numpy(float), df["aoa_deg"].to_numpy(float)


def predict(phase, sign, offset, spacing):
    ph = np.radians((sign * phase - offset + 180.0) % 360.0 - 180.0)
    s = ph / (2.0 * np.pi * spacing)
    return np.where(np.abs(s) <= 1.0, np.degrees(np.arcsin(np.clip(s, -1, 1))), np.nan)


def fit(phase, aoa):
    best = None
    for sign in (1.0, -1.0):
        for spacing in np.arange(0.30, 0.501, 0.01):
            for offset in np.arange(-180.0, 180.0, 2.0):
                err = np.abs(predict(phase, sign, offset, spacing) - aoa)
                err = np.where(np.isnan(err), 90.0, err)            # una fase imposible cuenta como fallo grande
                score = float(np.median(err))
                if best is None or score < best[0]:
                    best = (score, sign, float(offset), float(spacing))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("live_csv", nargs="+")
    ap.add_argument("--out", default=str(CALIB_FILE))
    a = ap.parse_args()
    phase, aoa = load(a.live_csv)
    if len(phase) < 200:
        sys.exit(f"Solo {len(phase)} filas con presencia y fase: graba mas datos con alguien moviendose")
    if np.ptp(aoa) < 30:
        print(f"AVISO: el AoA de la placa solo varia {np.ptp(aoa):.0f} grados; la calibracion sera poco fiable")
    score, sign, offset, spacing = fit(phase, aoa)
    calib = {"offset_deg": offset, "sign": sign, "spacing_over_lambda": round(spacing, 3)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=1)
    print(f"{len(phase)} filas. Error mediano contra la placa: {score:.1f} grados. Guardado en {a.out}: {calib}")


if __name__ == "__main__":
    main()
