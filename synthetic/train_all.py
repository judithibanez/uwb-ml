"""Lanza los tres modelos uno tras otro con las mismas opciones y luego compare.py.

    .venv/bin/python train_all.py
    .venv/bin/python train_all.py --data data/real --tune

Acepta las mismas opciones que train_rf.py. Con la misma --seed (por defecto 0), los tres
se entrenan con el mismo 80 % de grabaciones y se prueban con el mismo 20 %.
"""
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent         # los scripts están en synthetic/, junto a este
SCRIPTS = [AQUI / "train_rf.py", AQUI / "train_gb.py", AQUI / "train_svm.py"]

if __name__ == "__main__":
    options = sys.argv[1:]
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(script), *options], check=True)
    results = options[options.index("--out") + 1] if "--out" in options else str(AQUI / "results")
    subprocess.run([sys.executable, str(AQUI / "compare.py"), "--results", results], check=True)
