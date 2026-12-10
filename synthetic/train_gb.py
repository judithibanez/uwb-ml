"""Entrena y evalúa Gradient Boosting. Resultados en synthetic/results/gb/.

    .venv/bin/python train_gb.py
    .venv/bin/python train_gb.py --data data/real --tune
"""
import sys
from pathlib import Path

from uwb.training import run

RESULTADOS = Path(__file__).resolve().parent / "results"   # synthetic/results: no se mezcla con results/ del modelo actual

if __name__ == "__main__":
    run("gb", sys.argv[1:] if "--out" in sys.argv else sys.argv[1:] + ["--out", str(RESULTADOS)])
