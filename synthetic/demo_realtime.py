"""Reproduce una grabación de la placa trama a trama con PresenceDetector, como haría la interfaz.

    .venv/bin/python demo_realtime.py results/rf/model.joblib data/synthetic/room0_dentro_walking_0
    .venv/bin/python demo_realtime.py results/rf/model.joblib data/real/cir_261027_120000

Imprime una decisión por segundo, tras los primeros 6 s de ventana. Si la grabación
tiene huecos, la ventana se vacía y vuelve a esperar 6 s.
"""
import argparse
from collections import Counter

import numpy as np

from uwb.dataset import load_session
from uwb.realtime import PresenceDetector

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("session", help="carpeta de la grabación o su ml_dataset.csv")
    parser.add_argument("--depth", type=float, help="fondo de la sala en metros (si no, sesiones.csv); "
                                                    "solo si el modelo se entrenó con él")
    args = parser.parse_args()

    data, meta = load_session(args.session)
    depth = args.depth if args.depth is not None else meta.get("room_depth_m", float("nan"))
    try:
        detector = PresenceDetector(args.model, room_depth_m=depth if np.isfinite(depth) else None,
                                    frame_rate=data["frame_rate"])
    except ValueError as error:
        raise SystemExit(f"{error}: pásala con --depth o ponla en sesiones.csv")
    decisions = Counter()
    starts = {s for s, _ in data["segments"]}
    for i, frame in enumerate(data["cir"]):
        if i in starts:
            detector.reset()
        result = detector.push(frame)
        if result is not None:
            label, p_inside = result
            decisions[label] += 1
            print(f"t={(i + 1) / data['frame_rate']:6.1f} s  {label:<8} p(inside)={p_inside:.2f}")
    print(f"\nresumen: {dict(decisions)} | scenario del CSV: {sorted(set(data['raw_labels']))}")
