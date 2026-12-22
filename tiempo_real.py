"""Tiempo real: el modelo INSIDE / OUTSIDE funcionando con la placa, o con una grabación ya hecha.

EN DIRECTO (en el PC con la placa conectada; Windows usa "py" en vez de ".venv/bin/python"):

    py tiempo_real.py en-vivo COM10
    py tiempo_real.py en-vivo COM10 --modelo results/total_desarrollo/rf/model.joblib --umbral 0.6

    Arranca el main.py de la placa (placa/UWB_proyecto_v4/codigo_radar) tal cual, con sus ventanas y sus teclas
    ('b' captura el fondo con la sala vacía). Lo que va detrás de COMxx se le pasa a main.py (label=..., noplot...).
    Además, todo va en UNA sola ventana (panel_vivo.py): INSIDE / OUTSIDE en grande con la probabilidad de los últimos 30 s, el radar, el CIR y la distancia, escribe una
    línea por decisión en la consola y guarda todo en tiempo_real.csv, dentro de la carpeta cir_... de la captura.
    El panel está en panel_vivo.py (carpeta de la placa); con --ventanas-separadas vuelven las tres ventanas de antes.

CON UNA GRABACIÓN (sin placa; sirve para comprobar que todo coincide con el entrenamiento):

    .venv/bin/python tiempo_real.py grabacion data/real/dataset_1/dataset_B01_1
    .venv/bin/python tiempo_real.py grabacion todas

    Pasa el cir_clean_all.npy de la grabación imagen a imagen por el mismo código que en directo, y guarda en
    results/tiempo_real/ una fila por decisión (<grabacion>.csv) y un resumen (resumen.csv). Si la grabación está
    en dataset_total.csv, comprueba además que los rasgos salen iguales que en la tabla.

Rasgos, modelo y regla de decisión: ver uwb/tiempo_real.py.
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from uwb.tiempo_real import (INSIDE, N_ENTRAR, N_SALIR, OUTSIDE, PASO, RASGOS_CIR, SIN_DATOS, UMBRAL, VENTANA,
                             ClasificadorPuerta, HiloEnVivo, RegistroCSV, rasgos_ventana)

RAIZ = Path(__file__).resolve().parent
CODIGO_RADAR = RAIZ / "placa" / "UWB_proyecto_v4" / "codigo_radar"
MODELO = RAIZ / "results" / "total_desarrollo" / "rf" / "model.joblib"
COLOR = {INSIDE: "#e34948", OUTSIDE: "#1baf7a", SIN_DATOS: "#52514e"}


def linea(r, umbral):
    p = "  --  " if np.isnan(r["p_inside"]) else f"{r['p_inside']:.2f}"
    marca = "#" * int(round(20 * r["p_inside"])) if not np.isnan(r["p_inside"]) else ""
    aviso = f"  |  vel={r.get('pendiente_m_s', 0):+.2f} m/s  |  {'>>> ENCENDER OTRA PLACA <<<' if r.get('encender_otra_placa') else 'APAGADA'}"
    return f"{time.strftime('%H:%M:%S')}  p_inside {p} |{marca:<20}| umbral {umbral:.2f}  ->  {r['estado']}{aviso}"


# ------------------------------------------------------------------------------------------------------------------
# Con una grabación
# ------------------------------------------------------------------------------------------------------------------
def cargar_grabacion(carpeta):
    rutas = sorted(glob.glob(os.path.join(carpeta, "cir_clean_all*.npy")))
    if not rutas:
        raise SystemExit(f"{carpeta}: no hay cir_clean_all.npy")
    return np.load(rutas[0])


def nombre_sesion(carpeta):
    nombre = Path(carpeta).name
    return nombre.removeprefix("dataset_").removesuffix(" (1)")


def comparar_con_tabla(cir, filas):
    """¿Salen los rasgos de la tabla? Para cada fila, busca la ventana de VENTANA imágenes que más se le parece."""
    if filas.empty:
        return None
    calc = []
    for j in range(VENTANA - 1, len(cir)):
        r = rasgos_ventana(cir[j - VENTANA + 1:j + 1])
        calc.append([round(float(r[c]), 3) for c in RASGOS_CIR] if r else [np.nan] * len(RASGOS_CIR))
    calc = np.array(calc)
    tabla = filas[RASGOS_CIR].to_numpy(float)
    calc = calc[~np.isnan(calc).any(axis=1)]            # fuera las ventanas sin datos (captura del fondo)
    dif = np.array([np.abs(calc - fila).max(axis=1).min() for fila in tabla])
    return {"filas_tabla": len(filas), "filas_exactas": int((dif <= 0.0011).sum()), "dif_max": float(dif.max())}


def modo_grabacion(args):
    tabla = pd.read_csv(args.tabla) if args.tabla and Path(args.tabla).exists() else pd.DataFrame(columns=["sesion"])
    if args.carpetas == ["todas"]:
        carpetas = []
        for s in sorted(tabla["sesion"].unique()):
            encontradas = glob.glob(str(RAIZ / "data" / "real" / "dataset_1" / f"dataset_{s}")) + \
                          glob.glob(str(RAIZ / "data" / "real" / "dataset_1" / f"dataset_{s} (1)"))
            carpetas += encontradas[:1]
    else:
        carpetas = args.carpetas
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    resumen = []
    for carpeta in carpetas:
        sesion = nombre_sesion(carpeta)
        cir = cargar_grabacion(carpeta)
        clf = ClasificadorPuerta(args.modelo, args.umbral, args.entrar, args.salir)
        registro = RegistroCSV(str(out / f"{sesion}.csv"))
        decisiones = []
        for i, imagen in enumerate(cir):
            r = clf.push(imagen, t_s=i / 20.0)
            if r is not None:
                r["t_grabacion_s"] = round(r["imagen"] / 20.0, 2)
                registro.escribir(r)
                decisiones.append(r)
                if args.todas or r.get("encender_otra_placa"):
                    print(linea(r, args.umbral))
        d = pd.DataFrame(decisiones)
        filas = tabla[tabla["sesion"] == sesion]
        etiqueta = ", ".join(sorted(filas["etiqueta"].unique())) if len(filas) else "(no está en la tabla)"
        fila = {"sesion": sesion, "etiqueta_tabla": etiqueta, "imagenes": len(cir), "decisiones": len(d),
                "pct_inside": round(100 * (d["estado"] == INSIDE).mean(), 1) if len(d) else np.nan,
                "primer_inside_s": d.loc[d["estado"] == INSIDE, "t_grabacion_s"].min() if len(d) else np.nan}
        if not args.sin_comparar:
            comp = comparar_con_tabla(cir, filas)
            if comp:
                fila.update(comp)
        resumen.append(fila)
        extra = f" | tabla: {fila['filas_exactas']}/{fila['filas_tabla']} filas exactas" if "filas_exactas" in fila else ""
        print(f"{sesion:<12} {etiqueta:<24} {fila['decisiones']:>3} decisiones, {fila['pct_inside']:5.1f} % en INSIDE{extra}")
    r = pd.DataFrame(resumen)
    r.to_csv(out / "resumen.csv", index=False)
    if "filas_exactas" in r and r["filas_tabla"].notna().any():
        print(f"\nRasgos iguales que en la tabla: {int(r['filas_exactas'].sum())} de {int(r['filas_tabla'].sum())} filas "
              f"(diferencia máxima {r['dif_max'].max():.3f})")
    print(f"Resultados en {out}/")


# ------------------------------------------------------------------------------------------------------------------
# En directo
# ------------------------------------------------------------------------------------------------------------------
def ventana_estado(clf, st, umbral, span_s=30.0):
    """Ventana con INSIDE / OUTSIDE en grande y la probabilidad de los últimos span_s segundos. Se crea antes de que
    main.py llame a plt.show(), así que se dibuja desde el mismo hilo que sus gráficas."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure("Puerta: INSIDE / OUTSIDE", figsize=(7, 4.2))
    texto = fig.text(0.5, 0.86, "esperando datos…", ha="center", va="center", fontsize=30, fontweight="bold",
                     color=COLOR[SIN_DATOS])
    sub = fig.text(0.5, 0.74, "", ha="center", va="center", fontsize=10, color="#52514e")
    aviso_placa = fig.text(0.5, 0.66, "", ha="center", va="center", fontsize=13, fontweight="bold", color="#d97706")
    ax = fig.add_axes([0.1, 0.12, 0.85, 0.5])
    (curva,) = ax.plot([], [], color="#2a78d6", linewidth=2)
    ax.axhline(umbral, color="#52514e", linewidth=1)
    ax.text(-span_s, umbral + 0.02, f"umbral {umbral:.2f}", fontsize=8, color="#52514e", va="bottom")
    ax.set_xlim(-span_s, 0)
    ax.set_ylim(0, 1)
    ax.set_xlabel("tiempo (s)   [0 = ahora]")
    ax.set_ylabel("p_inside")
    ax.grid(color="#e4e3df", linewidth=0.8)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    historia = []
    vista = {"otras": False}

    def actualizar(_):
        otras = [n for n in plt.get_fignums() if n != fig.number]
        vista["otras"] = vista["otras"] or bool(otras)
        if st.session_status.allow_end.is_set() or (vista["otras"] and not otras):
            plt.close(fig)                                  # se cierra con main.py, para que pueda guardar
            return
        r = clf.ultimo
        if r is None:
            return
        if not historia or historia[-1][0] != r["imagen"]:
            historia.append((r["imagen"], r["t_epoch"], r["p_inside"]))
        ahora = time.time()
        while historia and historia[0][1] < ahora - span_s:
            historia.pop(0)
        curva.set_data([h[1] - ahora for h in historia], [h[2] for h in historia])
        estado = "CAPTURANDO FONDO" if st.bg_capture["active"] else r["estado"]
        texto.set_text(estado)
        texto.set_color(COLOR.get(r["estado"], COLOR[SIN_DATOS]))
        sub.set_text("" if np.isnan(r["p_inside"]) else
                     f"p_inside {r['p_inside']:.2f} · INSIDE tras {clf.decision.n_entrar} ventanas seguidas por encima "
                     f"del umbral, OUTSIDE tras {clf.decision.n_salir} por debajo")
        aviso_placa.set_text("ENCENDER OTRA PLACA" if r.get("encender_otra_placa") else "")

    fig._animacion = FuncAnimation(fig, actualizar, interval=200, cache_frame_data=False)
    return fig


def modo_en_vivo(args, resto):
    if not CODIGO_RADAR.exists():
        raise SystemExit(f"No encuentro el programa de la placa en {CODIGO_RADAR}")
    clf = ClasificadorPuerta(args.modelo, args.umbral, args.entrar, args.salir)
    print(f"Modelo: {args.modelo}  ({clf.bundle.get('title')}, {len(clf.bundle.get('sessions', []))} grabaciones)")
    print(f"Decisión: INSIDE si p_inside >= {args.umbral} en {args.entrar} ventanas seguidas; "
          f"OUTSIDE tras {args.salir} por debajo. Ventana de {VENTANA} imágenes, una decisión cada {PASO}.")

    sys.path.insert(0, str(CODIGO_RADAR))
    import cir_capture                                      # noqa: E402  (módulos de la placa)
    import main as main_placa                               # noqa: E402
    import state as st                                      # noqa: E402

    if not args.ver_cir and hasattr(cir_capture, "output"):  # main.py escribe una línea por imagen: se calla esa
        salida = cir_capture.output                          # (solo en esta ejecución; el archivo no se toca)
        cir_capture.output = lambda s: None if str(s).startswith("[CIR]") else salida(s)

    anterior = {"estado": None, "encender": None}

    def al_decidir(r):
        encender = r.get("encender_otra_placa", False)
        if args.todas or r["estado"] != anterior["estado"] or encender != anterior["encender"]:
            print(linea(r, args.umbral), flush=True)
        anterior["estado"] = r["estado"]
        anterior["encender"] = encender

    hilo = HiloEnVivo(st, clf, al_decidir=al_decidir, ruta_csv=os.path.abspath(args.csv) if args.csv else None)
    if "noplot" not in resto and not args.sin_ventana:
        if args.ventanas_separadas:                          # como antes: una ventana por gráfica (más lento)
            ventana_estado(clf, st, args.umbral)
        else:                                                # por defecto: UNA ventana con estado, radar, CIR y distancia
            from panel_vivo import run_panel
            main_placa.run_live_plot = lambda handler: run_panel(handler, clf, args.umbral)
    hilo.start()
    os.chdir(CODIGO_RADAR)                                  # como al lanzar main.py a mano: la carpeta cir_... va ahí
    print(f"Las capturas de la placa se guardan en {CODIGO_RADAR}{os.sep}cir_...")
    sys.argv = ["main.py"] + resto
    try:
        main_placa.main()
    finally:
        hilo.parar.set()
        hilo.join(timeout=2)
        if hilo.registro:
            print(f"Decisiones guardadas en {hilo.registro.ruta}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modo", choices=["en-vivo", "grabacion"])
    parser.add_argument("carpetas", nargs="*", help="grabacion: carpetas con cir_clean_all.npy, o 'todas'. "
                        "en-vivo: el puerto (COM10…) y lo que se le quiera pasar a main.py")
    parser.add_argument("--modelo", default=str(MODELO), help="model.joblib de cross_validate.py, sin detector")
    parser.add_argument("--umbral", type=float, default=UMBRAL)
    parser.add_argument("--entrar", type=int, default=N_ENTRAR, help="ventanas seguidas por encima para pasar a INSIDE")
    parser.add_argument("--salir", type=int, default=N_SALIR, help="ventanas seguidas por debajo para volver a OUTSIDE")
    parser.add_argument("--tabla", default=str(RAIZ / "data" / "real" / "dataset_1" / "dataset_total.csv"),
                        help="grabacion: tabla de la placa con la que comparar los rasgos")
    parser.add_argument("--salida", default=str(RAIZ / "results" / "tiempo_real"), help="grabacion: carpeta de resultados")
    parser.add_argument("--sin-comparar", action="store_true", help="grabacion: no comparar con la tabla (más rápido)")
    parser.add_argument("--csv", help="en-vivo: dónde guardar las decisiones (por defecto, en la carpeta cir_... de la captura)")
    parser.add_argument("--todas", action="store_true", help="en-vivo: escribir todas las decisiones, no solo los cambios")
    parser.add_argument("--ventanas-separadas", action="store_true",
                        help="en-vivo: las tres ventanas de antes (estado, gráfica y radar) en vez del panel único")
    parser.add_argument("--sin-ventana", action="store_true", help="en-vivo: no abrir la ventana INSIDE / OUTSIDE")
    parser.add_argument("--ver-cir", action="store_true", help="en-vivo: dejar que main.py escriba una línea por imagen")
    args, resto = parser.parse_known_args()
    if args.modo == "grabacion":
        if resto:
            parser.error(f"opciones desconocidas: {resto}")
        if not args.carpetas:
            parser.error("falta la carpeta de la grabación (o 'todas')")
        modo_grabacion(args)
    else:
        modo_en_vivo(args, args.carpetas + resto)


if __name__ == "__main__":
    main()
