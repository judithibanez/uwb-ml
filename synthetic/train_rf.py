"""Entrena y evalúa Random Forest. Resultados en synthetic/results/rf/.

    .venv/bin/python train_rf.py
    .venv/bin/python train_rf.py --data data/real --tune
"""
import sys
from pathlib import Path

from uwb.training import run

RESULTADOS = Path(__file__).resolve().parent / "results"   # synthetic/results: no se mezcla con results/ del modelo actual

if __name__ == "__main__":
    run("rf", sys.argv[1:] if "--out" in sys.argv else sys.argv[1:] + ["--out", str(RESULTADOS)])
