"""Parte dataset_total.csv en desarrollo y test final, siempre con las mismas 28 grabaciones de test.

    .venv/bin/python split_dataset.py
    .venv/bin/python split_dataset.py --data data/real/dataset_1/dataset_total.csv --out data/real/dataset_1

Lee la tabla de la placa (dataset_total.csv, 94 grabaciones) y guarda:
  dataset_total_desarrollo.csv   66 grabaciones: con esto se valida y se entrena (cross_validate.py)
  dataset_total_test.csv         28 grabaciones apartadas: el test final (test_final.py)

La partición NO se sortea al lanzar el script: la lista del test está escrita abajo (TEST_SESSIONS) y es la
del 3/12/2026, con la que se hicieron todos los resultados del README. Se eligió una repetición de cada
escenario al azar (en B10, una por distancia); A04, B07_d, B08_i y B16_di no tienen ninguna en el test.
Las filas no se tocan: cada tabla tiene las filas de sus grabaciones, en el mismo orden que dataset_total.csv.
No cambiéis la lista: el test ya se ha mirado, y otro test haría que los números del README dejaran de valer.

Comprobaciones:
  - Se para si falta en dataset_total.csv alguna grabación del test, o si no hay columna «sesion».
  - Compara la huella (SHA-256) de la entrada y de las salidas con las de la entrega del 3/12. Si coinciden,
    las tablas salen idénticas, byte a byte, a las que se usaron. Si no, avisa.
  - No sobrescribe una tabla que ya exista y sea distinta, salvo con --force.
"""
import argparse
import hashlib
import io
import sys
from pathlib import Path

import pandas as pd

# Las 28 grabaciones del test final (partición del 3/12/2026). No cambiar.
TEST_SESSIONS = [
    "A01_3", "A02_1", "A03_1",
    "B01_2", "B02_2", "B03_2", "B04_2", "B05_2", "B07_i1", "B08_d3", "B09_3",
    "B10_1.30_3", "B10_1.70_3", "B16_id1",
    "C01_3", "C02_3", "C03_1", "C05_2", "C06_2", "C07_3", "C08_1", "C10_2", "C11_2", "C12_3", "C13_2", "C16_2",
    "D06_1", "D07_1",
]

# Huellas SHA-256 de la entrega del 3/12/2026, para saber si sale exactamente lo mismo.
EXPECTED = {
    "dataset_total.csv": "64a25cb9d3dc8f9bcf055935f2ba0bb9a211375d607e10c1375fcb2f28929d58",
    "dataset_total_desarrollo.csv": "c77a1e856fa85acd7e330a6e26f1156c4ee1e2fc46f9fdae6ff077edc9edaa1f",
    "dataset_total_test.csv": "34bd4a5e0a8002e310ae3b8189729baddd65add7f135d0c0bf6b3a86d44ff75f",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check(name, digest):
    """Dice si una huella coincide con la de la entrega."""
    if digest == EXPECTED[name]:
        return "idéntico al de la entrega del 3/12"
    return "DISTINTO al de la entrega del 3/12"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/real/dataset_1/dataset_total.csv", help="la tabla completa de la placa")
    parser.add_argument("--out", default="data/real/dataset_1", help="carpeta donde se guardan las dos tablas")
    parser.add_argument("--force", action="store_true", help="sobrescribir las tablas aunque sean distintas")
    args = parser.parse_args()

    data = Path(args.data)
    raw = data.read_bytes()
    digest = sha256(raw)
    print(f"entrada: {data} ({check('dataset_total.csv', digest)})")
    if digest != EXPECTED["dataset_total.csv"]:
        print("  [aviso] dataset_total.csv ha cambiado: las tablas no saldrán iguales a las de la entrega")

    table = pd.read_csv(io.BytesIO(raw))
    if "sesion" not in table.columns:
        raise SystemExit("dataset_total.csv no tiene la columna «sesion»")
    missing = sorted(set(TEST_SESSIONS) - set(table["sesion"]))
    if missing:
        raise SystemExit(f"faltan en dataset_total.csv estas grabaciones del test: {missing}")

    is_test = table["sesion"].isin(TEST_SESSIONS)
    parts = {"dataset_total_desarrollo.csv": table[~is_test], "dataset_total_test.csv": table[is_test]}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {name: part.to_csv(index=False).encode() for name, part in parts.items()}
    blocked = [name for name, content in outputs.items()
               if (out / name).exists() and (out / name).read_bytes() != content]
    if blocked and not args.force:
        raise SystemExit(f"ya existen y son distintas: {blocked}. No se sobrescriben; usad --force si es a propósito")

    for name, content in outputs.items():
        (out / name).write_bytes(content)
        part = parts[name]
        print(f"{out / name}: {part['sesion'].nunique()} grabaciones, {len(part)} filas "
              f"({check(name, sha256(content))})")

    if any(sha256(c) != EXPECTED[n] for n, c in outputs.items()):
        print("[aviso] alguna tabla no es idéntica a la de la entrega (¿otra tabla de entrada u otra versión de pandas?)")
        sys.exit(1)


if __name__ == "__main__":
    main()
