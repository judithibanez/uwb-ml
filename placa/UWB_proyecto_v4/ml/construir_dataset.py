"""
Construye dataset_ml.csv: UNA FILA CADA 0,5 s con los rasgos de los ULTIMOS 2 s y la etiqueta.

DOS FORMAS DE USARLO (y despues unir_datasets.py junta todas las sesiones en un CSV)

1) UNA SOLA SESION (la carpeta cir_AAMMDD_HHMMSS que crea main.py):
     python construir_dataset.py cir_261110_101500 --persona-desde 20 --persona-hasta 85 --excel
   Antes de --persona-desde y despues de --persona-hasta se pone NADIE; 3 s alrededor de cada cambio van como DUDOSO.
   Si hubo alguien todo el rato, usa una etiqueta unica:  --etiqueta PERSONA
   Se crean dataset_ml.csv (y dataset_ml.xlsx con --excel) DENTRO de esa misma carpeta.
   Los segundos se cuentan desde que arranca el detector (el programa te sugiere un intervalo mirando lo que marco el detector).

2) VARIAS SESIONES: una carpeta con una subcarpeta por sesion y un etiquetas.csv (sesion, t_ini_s, t_fin_s, etiqueta).
     python construir_dataset.py CARPETA_GRABACIONES [--excel]
   Para las etiquetas finales del proyecto (DENTRO, FUERA_ZONA, FUERA_NO_ZONA_O_NADIE) solo hay que cambiar etiquetas.csv.
"""
import argparse, csv, os, sys
import numpy as np

CLASES = {"DENTRO", "FUERA_ZONA", "FUERA_NO_ZONA_O_NADIE"}
VENTANA_S, PASO_S, T_INICIO_S = 2.0, 0.5, 2.0
TAPS = slice(9, 31)                 # ~0,45-3,6 m (el CIR limpio guarda 6 muestras de offset)
N_CERCA = 8                         # primeros 8 taps de TAPS = hasta ~1,5 m
M_POR_TAP = 0.15

def _num(x):
    """Numero de una celda de CSV; vacia o 'nan' (por ejemplo si el archivo se guardo con Excel) -> nan."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")

def cargar_sesion(carpeta):
    filas = list(csv.DictReader(open(os.path.join(carpeta, "presence_track.csv"))))
    t = np.array([float(r["t_epoch"]) for r in filas]); idx = np.array([int(r["cir_idx"]) for r in filas])
    ok = idx >= 0
    cir = np.load(os.path.join(carpeta, "cir_clean_all.npy"))
    dt = np.median(np.diff(t[ok])) / np.median(np.diff(idx[ok]))
    tf = t[ok][0] + (np.arange(len(cir)) - idx[ok][0]) * dt
    dentro = (np.arange(len(cir)) >= idx[ok][0]) & (np.arange(len(cir)) <= idx[ok][-1])
    tf[dentro] = np.interp(np.arange(len(cir))[dentro], idx[ok], t[ok])
    t0 = t[0]
    det = dict(t=t - t0, score=np.array([_num(r["score"]) for r in filas]),
               dist=np.array([_num(r["dist_m"]) for r in filas]), pres=np.array([int(_num(r["present"])) for r in filas]))
    return cir, tf - t0, det

def rasgos_ventana(cir, tf, det, t_fin):
    a, b = np.searchsorted(tf, t_fin - VENTANA_S), np.searchsorted(tf, t_fin)
    w = cir[a:b][:, :, TAPS].astype(complex)
    w = w[np.abs(w).sum(axis=(1, 2)) > 0]                       # fuera fotogramas de calentamiento (todo ceros)
    if len(w) < 20:
        return None
    pot = (np.abs(w) ** 2).mean(axis=0).sum(axis=0)             # potencia del residuo por tap (como la CIR de la grafica en vivo)
    kp = int(np.argmax(pot))
    w = w - w.mean(axis=0)                                      # se quita lo que no se mueve
    v = (np.abs(w) ** 2).sum(axis=0) / len(w)                   # potencia por RX y tap
    vt = v.sum(axis=0); k = int(np.argmax(vt))
    x1, x2 = w[:, 0, k], w[:, 1, k]
    cruz = np.sum(x1 * np.conj(x2))
    r = dict(
        energia_cerca_db=10 * np.log10(1 + vt[:N_CERCA].sum()),
        energia_lejos_db=10 * np.log10(1 + vt[N_CERCA:].sum()),
        pico_residuo_db=10 * np.log10(1 + pot.max()),            # ALTURA del pico de la CIR: baja si la persona esta detras del radar
        tap_pico_residuo_m=(kp + 3) * M_POR_TAP,
        tap_fuerte_m=(k + 3) * M_POR_TAP,
        coherencia_RX=abs(cruz) / np.sqrt(np.sum(abs(x1) ** 2) * np.sum(abs(x2) ** 2) + 1e-30),
        dif_fase_RX_grados=np.degrees(np.angle(cruz)),
        ratio_potencia_RX_db=10 * np.log10((v[0, k] + 1e-9) / (v[1, k] + 1e-9)))
    m = (det["t"] > t_fin - VENTANA_S) & (det["t"] <= t_fin)
    if m.sum() == 0:
        return None
    d = det["dist"][m]; td = det["t"][m]; ok = ~np.isnan(d)
    r.update(score_medio=det["score"][m].mean(), score_max=det["score"][m].max(),
             detector_presente=det["pres"][m].mean(),
             dist_detector_m=d[ok].mean() if ok.any() else -1.0,                       # -1 = el detector no ve a nadie
             dist_std_m=d[ok].std() if ok.sum() >= 3 else 0.0,
             pendiente_m_s=np.polyfit(td[ok], d[ok], 1)[0] if ok.sum() >= 5 else 0.0)  # + se aleja, - se acerca
    return r

def tramos_una_sesion(args, nombre):
    """Tramos de etiqueta para una sola sesion, segun los argumentos o un etiquetas.csv que haya en la carpeta."""
    ruta = os.path.join(args.carpeta, "etiquetas.csv")
    if os.path.exists(ruta):
        t = [(float(r["t_ini_s"]), float(r["t_fin_s"]), r["etiqueta"]) for r in csv.DictReader(open(ruta)) if r["sesion"] in (nombre, "")]
        if t:
            return t
    if args.etiqueta:
        return [(0.0, 999.0, args.etiqueta)]
    d, h = args.persona_desde, args.persona_hasta
    if d is not None and h is not None:
        return [(-999.0, d - 3, args.etiqueta_nadie), (d - 3, d + 3, "DUDOSO"), (d + 3, h - 3, args.etiqueta_persona),
                (h - 3, h + 3, "DUDOSO"), (h + 3, 999.0, args.etiqueta_nadie)]
    return None

def label_de_main(carpeta):
    """Lo que se escribio en label=... al ejecutar main.py (esta en la columna label de presence_track.csv)."""
    try:
        fila = next(csv.DictReader(open(os.path.join(carpeta, "presence_track.csv"))))
        return (fila.get("label") or "").strip()
    except (StopIteration, OSError):
        return ""

def sugerir(carpeta):
    """Pista (no es una etiqueta): cuando marco presencia el detector."""
    filas = list(csv.DictReader(open(os.path.join(carpeta, "presence_track.csv"))))
    t = np.array([float(r["t_epoch"]) for r in filas]); t -= t[0]
    p = np.array([int(r["present"]) for r in filas])
    print(f"La sesion dura {t[-1]:.0f} s.")
    if p.any():
        print(f"El detector marco presencia entre t={t[np.flatnonzero(p)[0]]:.0f} s y t={t[np.flatnonzero(p)[-1]]:.0f} s (solo una pista).")
        print("OJO: el detector tarda unos 7 s en marcar que te has ido, asi que tu salida real fue unos 7 s ANTES de ese final. Usa lo que recuerdes.")

def generar(raiz, etq, salida_csv):
    cols = ["sesion", "t_s", "etiqueta", "energia_cerca_db", "energia_lejos_db", "pico_residuo_db", "tap_pico_residuo_m", "tap_fuerte_m", "coherencia_RX",
            "dif_fase_RX_grados", "ratio_potencia_RX_db", "score_medio", "score_max", "detector_presente",
            "dist_detector_m", "dist_std_m", "pendiente_m_s"]
    salida = []
    for ses in sorted(etq):
        carpeta = ses if os.path.isabs(ses) or os.path.isdir(ses) and raiz is None else os.path.join(raiz, ses)
        if not os.path.isdir(carpeta):
            print("falta la carpeta", ses); continue
        cir, tf, det = cargar_sesion(carpeta)
        t = T_INICIO_S
        while t <= det["t"][-1]:
            et = next((e for a, b, e in etq[ses] if a <= t < b), None)
            r = rasgos_ventana(cir, tf, det, t) if et else None
            if r:
                salida.append([os.path.basename(os.path.normpath(ses)), round(t, 1), et] + [round(float(r[c]), 3) for c in cols[3:]])
            t += PASO_S
    with open(salida_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(salida)
    print(len(salida), "filas ->", salida_csv)
    return len(salida)

def main():
    ap = argparse.ArgumentParser(description="Construye dataset_ml.csv (ver la cabecera del archivo).")
    ap.add_argument("carpeta", nargs="?", default=".")
    ap.add_argument("--etiqueta", help="etiqueta unica para toda la sesion (por ejemplo PERSONA)")
    ap.add_argument("--persona-desde", type=float, help="segundo en que empieza a haber alguien")
    ap.add_argument("--persona-hasta", type=float, help="segundo en que se va")
    ap.add_argument("--etiqueta-persona", default=None, help="nombre de la etiqueta del tramo con gente (p. ej. DENTRO o FUERA_ZONA). "
                    "Si no se pone, se usa el label= con que se ejecuto main.py; si tampoco hay, PERSONA")
    ap.add_argument("--etiqueta-nadie", default="NADIE", help="nombre de la etiqueta de los tramos sin nadie (p. ej. FUERA_NO_ZONA_O_NADIE)")
    ap.add_argument("--excel", action="store_true", help="ademas crea dataset_ml.xlsx, listo para leer")
    args = ap.parse_args()

    if os.path.exists(os.path.join(args.carpeta, "presence_track.csv")):        # una sola sesion
        nombre = os.path.basename(os.path.normpath(args.carpeta))
        lbl = label_de_main(args.carpeta)
        if args.etiqueta_persona is None:
            if lbl.upper() in CLASES:
                args.etiqueta_persona = lbl.upper()
                print("Etiqueta de la sesion tomada del label= de main.py:", args.etiqueta_persona)
            else:
                args.etiqueta_persona = "PERSONA"
                if lbl:
                    print("AVISO: el label= de main.py ('%s') no es una clase (%s), asi que lo ignoro; uso PERSONA. "
                          "Pon la clase con --etiqueta-persona." % (lbl, ", ".join(sorted(CLASES))))
        tramos = tramos_una_sesion(args, nombre)
        if tramos is None:
            sugerir(args.carpeta)
            sys.exit("\nFalta decir cuando hubo alguien. Ejemplo:\n  python construir_dataset.py %s --persona-desde 20 --persona-hasta 85\n"
                     "o, si hubo alguien todo el rato:\n  python construir_dataset.py %s --etiqueta PERSONA" % (args.carpeta, args.carpeta))
        salida_csv = os.path.join(args.carpeta, "dataset_ml.csv")
        n = generar(None, {args.carpeta: tramos}, salida_csv)
    else:                                                                         # varias sesiones
        etq = {}
        for r in csv.DictReader(open(os.path.join(args.carpeta, "etiquetas.csv"))):
            etq.setdefault(r["sesion"], []).append((float(r["t_ini_s"]), float(r["t_fin_s"]), r["etiqueta"]))
        salida_csv = os.path.join(args.carpeta, "dataset_ml.csv")
        n = generar(args.carpeta, etq, salida_csv)
    if args.excel and n:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from dataset_a_excel import convertir
        convertir(salida_csv, salida_csv.replace(".csv", ".xlsx"))

if __name__ == "__main__":
    main()
