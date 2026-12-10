"""Convierte los Excel (.xlsx) de medidas reales a CSV.

Sirve tanto para la matriz de escenarios (escenarios_ML.xlsx) como para los
datasets que entrega el equipo de la placa (dataset_*.xlsx, hoja "Dataset").

Uso:
    python xlsx_to_csv.py                      # convierte todos los .xlsx de data/real
    python xlsx_to_csv.py data/real/old/dataset_total_16_11.xlsx
    python xlsx_to_csv.py otra_carpeta/        # todos los .xlsx de esa carpeta
    python xlsx_to_csv.py --all-sheets         # además, un CSV por cada hoja

Por defecto cada fichero.xlsx genera fichero.csv al lado, con la hoja principal:
la hoja "Dataset" si existe (ficheros de la placa) o, si no, la primera hoja.
Con --all-sheets se escribe además fichero__<Hoja>.csv para cada hoja.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "real"
MAIN_SHEET = "Dataset"


def find_xlsx(paths):
    """Expande carpetas a sus .xlsx e ignora los ficheros de bloqueo de Excel (~$...)."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(p.glob("*.xlsx")))
        elif p.suffix.lower() == ".xlsx":
            files.append(p)
        else:
            print(f"[aviso] se ignora {p}: no es un .xlsx ni una carpeta")
    return [f for f in files if not f.name.startswith("~$")]


def safe_name(sheet):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in sheet)


def write_csv(df, out):
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  -> {out.name}  ({len(df)} filas x {df.shape[1]} columnas)")


def convert(xlsx, all_sheets=False):
    print(f"{xlsx}")
    book = pd.ExcelFile(xlsx)
    main = MAIN_SHEET if MAIN_SHEET in book.sheet_names else book.sheet_names[0]
    write_csv(book.parse(main), xlsx.with_suffix(".csv"))
    if all_sheets:
        for sheet in book.sheet_names:
            out = xlsx.with_name(f"{xlsx.stem}__{safe_name(sheet)}.csv")
            write_csv(book.parse(sheet), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[DEFAULT_DIR],
                    help=f"ficheros .xlsx o carpetas (por defecto {DEFAULT_DIR})")
    ap.add_argument("--all-sheets", action="store_true",
                    help="escribir también un CSV por cada hoja")
    args = ap.parse_args()

    files = find_xlsx(args.paths)
    if not files:
        sys.exit("No se ha encontrado ningún .xlsx")
    for f in files:
        try:
            convert(f, args.all_sheets)
        except Exception as e:  # p. ej. el Excel está abierto o corrupto
            print(f"  [error] {f.name}: {e}")


if __name__ == "__main__":
    main()
