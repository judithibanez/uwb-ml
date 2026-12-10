"""Mapa distancia-tiempo de una grabación tras restar el fondo.

    .venv/bin/python plot_session.py data/real/cir_261027_120000
    .venv/bin/python plot_session.py data/synthetic/room0_dentro_walking_0

Acepta la carpeta de la grabación o su ml_dataset.csv. Si la grabación aparece en el
sesiones.csv de la carpeta de datos con room_depth_m, se marca la pared del fondo; si
no, se puede pasar con --depth. Los huecos de la grabación se dejan en blanco.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uwb.config import MIN_RANGE_M, N_TAPS, m_to_tap, tap_to_m
from uwb.dataset import load_session, resolve_csv
from uwb.preprocess import remove_clutter, sliding_windows

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--out", help="PNG de salida (por defecto, junto a la grabación)")
    parser.add_argument("--window", type=float, default=2.0, help="segundos por fila del mapa")
    parser.add_argument("--depth", type=float, help="distancia a la pared del fondo en metros")
    parser.add_argument("--max-range", type=float, default=10.0, help="distancia máxima a pintar (m)")
    args = parser.parse_args()

    data, meta = load_session(args.session)
    cir, rate = data["cir"], data["frame_rate"]
    # Una fila por cada medio segundo; las que caen en un hueco quedan en blanco (NaN)
    rows = []
    for seg_s, seg_e in data["segments"]:
        if rows:
            rows.append(np.full(cir.shape[1], np.nan))
        rows += [np.mean(np.abs(remove_clutter(cir[seg_s + s:seg_s + e])) ** 2, axis=0)
                 for s, e in sliding_windows(seg_e - seg_s, rate, args.window, 0.5)]
    if not rows:
        raise SystemExit(f"La grabación no tiene ningún tramo de {args.window} s seguidos")
    power = np.array(rows)
    first = m_to_tap(MIN_RANGE_M)
    floor = np.nanmedian(power[:, first:])
    image = 10 * np.log10(power / floor + 1e-12)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    extent = [tap_to_m(-0.5), tap_to_m(N_TAPS - 0.5), 0, len(cir) / rate]
    mesh = ax.imshow(image, aspect="auto", origin="lower", extent=extent, vmin=0, vmax=30, cmap="viridis")
    depth = args.depth if args.depth is not None else meta.get("room_depth_m", float("nan"))
    if np.isfinite(depth):
        ax.axvline(depth, color="white", linestyle="--", linewidth=1)
        ax.text(depth, extent[3], " pared", color="white", va="top", fontsize=9)
    ax.set_xlim(extent[0], min(args.max_range, extent[1]))
    ax.set_xlabel("Distancia a la placa (m)")
    ax.set_ylabel("Tiempo (s)")
    labels = "/".join(sorted(set(data["raw_labels"])))
    ax.set_title(f"{meta['session']} — {labels}" + (f" / {meta['activity']}" if meta.get("activity") else ""))
    fig.colorbar(mesh, label="Variación sobre el ruido (dB)")
    fig.tight_layout()

    out = args.out or str(resolve_csv(args.session).with_suffix(".png"))
    fig.savefig(out, dpi=130)
    print(out)
