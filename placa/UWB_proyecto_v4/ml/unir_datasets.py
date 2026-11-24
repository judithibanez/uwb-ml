"""
Junta en UN solo archivo todos los dataset_ml.csv de las carpetas de sesion.

Uso:   python unir_datasets.py CARPETA_CON_SESIONES [--excel]
Busca CARPETA_CON_SESIONES/*/dataset_ml.csv y crea CARPETA_CON_SESIONES/dataset_total.csv (y .xlsx con --excel).
La columna 'sesion' es el nombre de cada carpeta, asi que ponles nombres claros (p. ej. B03_rep1, C02_rep2).
"""
import csv, glob, os, sys

def main():
    raiz = next((a for a in sys.argv[1:] if not a.startswith("--")), ".")
    archivos = sorted(glob.glob(os.path.join(raiz, "*", "dataset_ml.csv")))
    if not archivos:
        sys.exit("No hay ningun dataset_ml.csv dentro de las carpetas de %s. Crea primero el de cada sesion con construir_dataset.py." % raiz)
    cab, filas = None, []
    for a in archivos:
        with open(a, newline="") as f:
            r = list(csv.reader(f))
        cab = cab or r[0]
        if r[0] != cab:
            sys.exit("Las columnas de %s no coinciden con las de las demas sesiones (se genero con una version distinta de construir_dataset.py).\n"
                     "Vuelve a ejecutar construir_dataset.py sobre esa carpeta y repite." % a)
        filas += r[1:]
    salida = os.path.join(raiz, "dataset_total.csv")
    with open(salida, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cab); w.writerows(filas)
    etq = {}
    for fila in filas:
        etq[fila[2]] = etq.get(fila[2], 0) + 1
    print("%d sesiones, %d filas -> %s" % (len(archivos), len(filas), salida))
    print("Filas por etiqueta:", etq)
    if "--excel" in sys.argv:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from dataset_a_excel import convertir
        convertir(salida, salida.replace(".csv", ".xlsx"))

if __name__ == "__main__":
    main()
