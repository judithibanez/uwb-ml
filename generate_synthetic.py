"""Genera un dataset sintético, con el mismo formato que el programa de captura
(una carpeta por grabación con su ml_dataset.csv), para probar el pipeline.

Por defecto simula el caso real: una sola sala, sin sesiones.csv.

    .venv/bin/python generate_synthetic.py
    .venv/bin/python generate_synthetic.py --out data/synthetic_salas --rooms 6 --reps 2 --con-sesiones
"""
import argparse

from uwb.simulator import generate_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--rooms", type=int, default=1)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--duration", type=float, default=30.0, help="segundos por sesión")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--con-sesiones", action="store_true",
                        help="escribe sesiones.csv con la sala y la distancia a la pared de cada grabación")
    args = parser.parse_args()

    n = generate_dataset(args.out, args.rooms, args.reps, args.duration, args.seed, args.con_sesiones)
    print(f"{n} sesiones guardadas en {args.out}")
