"""
Construye el dataset de TODAS las sesiones de una vez, a partir de una plantilla donde apuntas cada sesion.

Uso:   python construir_todo.py PLANTILLA.xlsx CARPETA_GRABACIONES [--excel]
La plantilla (documentos/plantilla_sesiones.xlsx) tiene una fila por sesion: carpeta, que habia (DENTRO / FUERA_ZONA / FUERA_NO_ZONA / NADIE),
segundo en que entras y segundo en que sales (desde que termina la recalibracion).
Crea CARPETA_GRABACIONES/dataset_total.csv (y .xlsx con --excel).
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from construir_dataset import generar, label_de_main

NADIE = "FUERA_NO_ZONA_O_NADIE"
VALIDAS = {"DENTRO", "FUERA_ZONA", "FUERA_NO_ZONA", "NADIE"}
ESPECIALES = {"TRAMOS", "PENDIENTE"}   # TRAMOS: la sesion cambia de clase y sus tramos estan en grabaciones/tramos_extra.csv. PENDIENTE: aun faltan los segundos; se salta.   # FUERA_NO_ZONA = hay alguien fuera pero mas lejos que la zona

def _num(x):
    try:
        return float(str(x).replace(",", ".")) if str(x).strip() != "" else None
    except ValueError:
        return None

def leer_plantilla(ruta):
    if ruta.lower().endswith(".csv"):
        filas = [r for r in csv.reader(open(ruta, encoding="utf-8-sig"))]
    else:
        from openpyxl import load_workbook
        filas = [[c for c in r] for r in load_workbook(ruta, data_only=True).worksheets[0].iter_rows(values_only=True)]
    ini = next((i for i, r in enumerate(filas) if r and str(r[0]).strip().lower() == "carpeta"), None)
    if ini is None:
        sys.exit("No encuentro la fila de titulos (la primera columna debe llamarse 'Carpeta').")
    out = []
    for r in filas[ini + 1:]:
        r = list(r) + [None] * 6
        carpeta = (str(r[0]).strip() if r[0] is not None else "")
        if not carpeta or carpeta.upper().startswith("EJEMPLO"):
            continue
        out.append((carpeta, (str(r[2]).strip().upper() if r[2] else ""), _num(r[3]), _num(r[4])))
    return out

def tramos(que, d, h):
    if que in ("NADIE", "FUERA_NO_ZONA"):                       # toda la sesion pertenece a la clase FUERA_NO_ZONA_O_NADIE
        return [(-999.0, 999.0, NADIE)]
    t = []
    if d is None:
        persona_ini = -999.0
    else:
        t += [(-999.0, d - 3, NADIE), (d - 3, d + 3, "DUDOSO")]; persona_ini = d + 3
    if h is None:
        t.append((persona_ini, 999.0, que))
    else:
        t += [(persona_ini, h - 3, que), (h - 3, h + 3, "DUDOSO"), (h + 3, 999.0, NADIE)]
    return t

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        sys.exit(__doc__)
    plantilla, raiz = args[0], args[1]
    etq, avisos = {}, []
    extra = os.path.join(raiz, "tramos_extra.csv")
    en_extra = set(r["sesion"] for r in csv.DictReader(open(extra))) if os.path.isfile(extra) else set()
    for carpeta, que, d, h in leer_plantilla(plantilla):
        if not os.path.isdir(os.path.join(raiz, carpeta)):
            avisos.append("falta la carpeta %s (esta en la plantilla pero no en %s)" % (carpeta, raiz)); continue
        if not que:
            que = label_de_main(os.path.join(raiz, carpeta)).upper()
            if que in VALIDAS: avisos.append("%s: sin etiqueta en la plantilla, uso el label= de main.py (%s)" % (carpeta, que))
        if que == "TRAMOS" and carpeta in en_extra:
            continue                                              # sus tramos se anaden mas abajo desde tramos_extra.csv
        if que == "PENDIENTE":
            avisos.append("%s: PENDIENTE (faltan los segundos de cruce); no entra en el dataset" % carpeta); continue
        if que not in VALIDAS:
            avisos.append("%s: la etiqueta '%s' no es DENTRO, FUERA_ZONA, FUERA_NO_ZONA ni NADIE; la salto" % (carpeta, que or "(vacia)")); continue
        etq[carpeta] = tramos(que, d, h)
    # sesiones en movimiento: varias etiquetas por sesion (sesion,t_ini_s,t_fin_s,etiqueta)
    if os.path.isfile(extra):
        propios = {}
        for r in csv.DictReader(open(extra)):
            propios.setdefault(r["sesion"], []).append((float(r["t_ini_s"]), float(r["t_fin_s"]), r["etiqueta"]))
        for ses, tr in propios.items():
            if os.path.isdir(os.path.join(raiz, ses)):
                etq[ses] = tr
            else:
                avisos.append("falta la carpeta %s (esta en tramos_extra.csv pero no en %s)" % (ses, raiz))
        print("tramos_extra.csv: %d sesiones con etiqueta por tramos" % len(propios))
    for a in avisos:
        print("AVISO:", a)
    if not etq:
        sys.exit("No hay ninguna sesion valida en la plantilla.")
    salida = os.path.join(raiz, "dataset_total.csv")
    n = generar(raiz, etq, salida)
    filas = list(csv.reader(open(salida)))[1:]
    cuenta = {}
    for f in filas:
        cuenta[f[2]] = cuenta.get(f[2], 0) + 1
    print("%d sesiones, %d filas. Por etiqueta: %s" % (len(etq), n, cuenta))
    if "--excel" in sys.argv:
        from dataset_a_excel import convertir
        convertir(salida, salida.replace(".csv", ".xlsx"))

if __name__ == "__main__":
    main()
