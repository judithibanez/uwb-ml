"""Lanza los tres modelos uno tras otro con las mismas opciones y luego compare.py.

    .venv/bin/python train_all.py
    .venv/bin/python train_all.py --data data/real --tune

Acepta las mismas opciones que train_rf.py. Con la misma --seed (por defecto 0), los tres
se entrenan con el mismo 80 % de grabaciones y se prueban con el mismo 20 %.
"""
import subprocess
import sys

SCRIPTS = ["train_rf.py", "train_gb.py", "train_svm.py"]

if __name__ == "__main__":
    options = sys.argv[1:]
    for script in SCRIPTS:
        subprocess.run([sys.executable, script, *options], check=True)
    results = options[options.index("--out") + 1] if "--out" in options else "results"
    subprocess.run([sys.executable, "compare.py", "--results", results], check=True)
