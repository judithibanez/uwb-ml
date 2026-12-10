"""Entrena y evalúa SVM. Resultados en synthetic/results/svm/.

    .venv/bin/python train_svm.py
    .venv/bin/python train_svm.py --data data/real --tune
"""
import sys
from pathlib import Path

from uwb.training import run

RESULTADOS = Path(__file__).resolve().parent / "results"   # synthetic/results: no se mezcla con results/ del modelo actual

if __name__ == "__main__":
    run("svm", sys.argv[1:] if "--out" in sys.argv else sys.argv[1:] + ["--out", str(RESULTADOS)])
