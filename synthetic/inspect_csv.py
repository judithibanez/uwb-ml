"""Resume una o varias grabaciones de la placa: duración, cadencia, huecos, etiquetas, antenas,
lo que dice el detector de la placa y dónde está lo que se mueve.

    .venv/bin/python inspect_csv.py data/real/cir_*
    .venv/bin/python inspect_csv.py data/real/cir_261027_120000/ml_dataset.csv

Acepta la carpeta de cada grabación o su ml_dataset.csv. Sirve para comprobar cada
grabación nueva antes de usarla.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from uwb.config import CIR_RX, MIN_RANGE_M, label_class, m_to_tap, tap_to_m
from uwb.dataset import META_FILE, load_ml_csv, resolve_csv
from uwb.preprocess import remove_clutter

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="carpetas cir_* o archivos ml_dataset.csv")
    args = parser.parse_args()

    for path in args.files:
        path = resolve_csv(path)
        if path.name == META_FILE or not path.exists():
            continue
        data = load_ml_csv(path)
        cir, rate = data["cir"], data["frame_rate"]
        lengths = [(e - s) / rate for s, e in data["segments"]]

        # Dónde está lo que se mueve, tras restar el fondo en ventanas de 6 s dentro de cada tramo
        size = int(6 * rate)
        chunks = [remove_clutter(cir[s:s + size]) for seg_s, seg_e in data["segments"]
                  for s in range(seg_s, seg_e - size + 1, size)]
        labels = Counter(data["raw_labels"])
        unknown = [raw for raw in labels if label_class(raw) is None]
        chip = data["chip"]

        print(f"\n{path}")
        print(f"  {len(cir)} filas, {len(cir) / rate:.1f} s, {rate:.2f} filas/s, "
              f"{data['skipped']} notificaciones descartadas por el programa de captura (calentamiento, fondo…)")
        print(f"  {len(data['segments'])} tramo(s) sin huecos: " + ", ".join(f"{s:.1f} s" for s in lengths))
        print(f"  scenario: {dict(labels)}" + (f"  <-- DESCONOCIDA, añadir a LABEL_MAP: {unknown}" if unknown else
                                                f" -> {sorted({label_class(r) for r in labels})}"))
        print(f"  antenas RX: {data['n_rx']} (se usa RX{CIR_RX}) | fase entre antenas (pdoa): "
              f"{'sí' if data['has_pdoa'] else 'no'}")
        detected = chip["presence"].astype(bool)
        print(f"  detector de la placa: presencia en el {100 * detected.mean():.0f} % de las filas"
              + (f", distancia mediana {np.nanmedian(chip['dist_cm']) / 100:.2f} m, "
                 f"ángulo mediano {np.nanmedian(chip['aoa_deg']):.0f}°" if chip["dist_cm"].notna().any() else ""))
        if not chunks:
            print("  ningún tramo dura 6 s: no se puede calcular dónde está lo que se mueve")
            continue
        power = np.mean([np.mean(np.abs(c) ** 2, axis=0) for c in chunks], axis=0)
        first = m_to_tap(MIN_RANGE_M)
        moving = first + int(np.argmax(power[first:]))
        floor = np.median(power[first:])
        print(f"  máxima variación a partir de {MIN_RANGE_M} m: tap {moving} = {tap_to_m(moving):.2f} m, "
              f"{10 * np.log10(power[moving] / floor):.1f} dB sobre el ruido")
