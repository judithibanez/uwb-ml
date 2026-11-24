"""
Reproduce el detector de presencia sobre grabaciones YA hechas (sin placa) y muestra cuando pasa a SI y a NO.
Sirve para comparar ajustes de config.py o presence_detect.py con datos reales.

Uso:   python reproducir_sesiones.py CARPETA_GRABACIONES [sesion1 sesion2 ...]
Cada sesion es una carpeta con cir_clean_all.npy y presence_track.csv (las crea main.py).
Si existe presence_detect_original.py junto a este script, tambien se muestra la version original para comparar.
Los tiempos son segundos desde la primera evaluacion registrada (la misma base que presence_track.csv).
"""
import contextlib, csv, importlib.util, io, os, sys, types
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "codigo_radar"))
try:
    import serial  # noqa: F401
except ImportError:                                  # para reproducir sin pyserial instalado
    sys.modules["serial"] = types.SimpleNamespace(Serial=lambda *a, **k: None, to_bytes=bytes)

def cargar_modulo(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def cargar_sesion(carpeta):
    filas = list(csv.DictReader(open(os.path.join(carpeta, "presence_track.csv"))))
    t = np.array([float(r["t_epoch"]) for r in filas]); idx = np.array([int(r["cir_idx"]) for r in filas])
    ok = idx >= 0
    cir = np.load(os.path.join(carpeta, "cir_clean_all.npy"))
    dt = np.median(np.diff(t[ok])) / np.median(np.diff(idx[ok]))
    tf = t[ok][0] + (np.arange(len(cir)) - idx[ok][0]) * dt
    dentro = (np.arange(len(cir)) >= idx[ok][0]) & (np.arange(len(cir)) <= idx[ok][-1])
    tf[dentro] = np.interp(np.arange(len(cir))[dentro], idx[ok], t[ok])
    return cir, tf, t[0]

def reproducir(modulo, carpeta):
    cir, tf, t0 = cargar_sesion(carpeta)
    det = modulo.PresenceDetector(); out = []
    with contextlib.redirect_stdout(io.StringIO()):
        for k in range(len(cir)):
            if not np.abs(cir[k]).any():
                continue                              # fotogramas de calentamiento / captura de fondo: el detector real no los recibe
            r = det.update(cir[k], tf[k], k)
            if r is not None:
                out.append((tf[k] - t0, int(r[2])))
    t = np.array([a for a, _ in out]); p = np.array([b for _, b in out])
    cambios = np.flatnonzero(np.diff(p) != 0) + 1
    return [(round(float(t[i]), 1), "SI" if p[i] else "NO") for i in cambios], (round(float(t[0]), 1), int(p[0]))

if __name__ == "__main__":
    raiz = sys.argv[1] if len(sys.argv) > 1 else "."
    sesiones = sys.argv[2:] or sorted(d for d in os.listdir(raiz) if os.path.exists(os.path.join(raiz, d, "presence_track.csv")))
    nuevo = cargar_modulo(os.path.join(AQUI, "..", "codigo_radar", "presence_detect.py"), "pd_actual")
    ruta_orig = os.path.join(AQUI, "presence_detect_original.py")
    orig = cargar_modulo(ruta_orig, "pd_original") if os.path.exists(ruta_orig) else None
    for s in sesiones:
        print(f"\n== {s}")
        if orig:
            print("  original:", reproducir(orig, os.path.join(raiz, s))[0])
        print("  actual  :", reproducir(nuevo, os.path.join(raiz, s))[0])
