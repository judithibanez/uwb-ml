"""Tiempo real con los modelos de la tabla de la placa (results/total_desarrollo*/<modelo>/model.joblib).

Recibe el CIR limpio de la placa imagen a imagen (lo mismo que main.py guarda en cir_clean_all.npy: dos antenas
x 120 muestras complejas) y, cada PASO imágenes, calcula los rasgos de las últimas VENTANA imágenes, los pasa al
modelo y decide INSIDE / OUTSIDE.

Cómo se calculan los rasgos, igual que en dataset_total.csv
  - El grupo de la placa construyó la tabla con ml/construir_dataset.py::rasgos_ventana(), pero contando la
    ventana por número de imágenes: las últimas 40, una fila cada 10, como si la placa fuera siempre a 20 imágenes
    por segundo. En las grabaciones que van a 13 por segundo la ventana dura unos 3 s, no 2. Aquí se hace igual.
  - rasgos_ventana() de este módulo es la parte del CIR de su función, línea a línea. Con ella salen exactos
    1.807 de las 1.871 filas de dataset_total.csv (comprobado el 3/12/2026; tiempo_real.py grabacion ... lo vuelve
    a comprobar con cualquier grabación).
  - Después, prepare_features() de board_table.py (la misma que en el entrenamiento): fase en seno y coseno, sin las
    columnas del detector.

Solo sirven los modelos SIN columnas del detector: las del dataset se reconstruyeron después de grabar, y en
directo saldrían de otra forma.

Uso:
    clf = ClasificadorPuerta("results/total_desarrollo/rf/model.joblib")
    for imagen in imagenes:                 # (2, 120) complejo, el CIR ya sin fondo
        r = clf.push(imagen)                # None, o un dict cada PASO imágenes
        if r: print(r["estado"], r["p_inside"])
"""
from __future__ import annotations

import csv
import os
import threading
import time
import warnings
from collections import deque

import joblib
import numpy as np
import pandas as pd

from .board_table import prepare_features
from .config import POSITIVE

# Igual que ml/construir_dataset.py de la placa
TAPS = slice(9, 31)          # ~0,45-3,6 m (el CIR limpio guarda 6 muestras de offset)
N_CERCA = 8                  # primeros 8 taps de TAPS = hasta ~1,5 m
M_POR_TAP = 0.15
MIN_IMAGENES = 20            # con menos imágenes con datos no se calcula nada
# Igual que dataset_total.csv: ventana y paso en imágenes (2 s y 0,5 s a 20 imágenes por segundo)
VENTANA = 40
PASO = 5

RASGOS_CIR = ["energia_cerca_db", "energia_lejos_db", "pico_residuo_db", "tap_pico_residuo_m", "tap_fuerte_m",
              "coherencia_RX", "dif_fase_RX_grados", "ratio_potencia_RX_db"]

# Regla de decisión por defecto. Elegida con las predicciones de la validación cruzada del Random Forest sin
# detector (results/total_desarrollo/predicciones.csv), no con el test: 1,1 % de ventanas en INSIDE falso y
# 0,5 s de retraso típico. Es provisional: la tabla no tiene grabaciones de alguien entrando en la zona.
UMBRAL = 0.6
N_ENTRAR = 2                 # ventanas seguidas con p_inside >= UMBRAL para pasar a INSIDE
N_SALIR = 2                  # ventanas seguidas con p_inside < UMBRAL para volver a OUTSIDE

INSIDE, OUTSIDE, SIN_DATOS = "INSIDE", "OUTSIDE", "SIN DATOS"


def rasgos_ventana(ventana):
    """Rasgos del CIR de una ventana (imágenes x antenas x muestras, complejo). None si hay menos de MIN_IMAGENES
    imágenes con datos (por ejemplo, mientras se captura el fondo, que deja las imágenes a cero)."""
    w = np.asarray(ventana)[:, :, TAPS].astype(complex)
    w = w[np.abs(w).sum(axis=(1, 2)) > 0]                       # fuera las imágenes de calentamiento (todo ceros)
    if len(w) < MIN_IMAGENES:
        return None
    pot = (np.abs(w) ** 2).mean(axis=0).sum(axis=0)             # potencia del residuo por tap
    kp = int(np.argmax(pot))
    w = w - w.mean(axis=0)                                      # se quita lo que no se mueve
    v = (np.abs(w) ** 2).sum(axis=0) / len(w)                   # potencia por antena y tap
    vt = v.sum(axis=0)
    k = int(np.argmax(vt))
    x1, x2 = w[:, 0, k], w[:, 1, k]
    cruz = np.sum(x1 * np.conj(x2))
    return {
        "energia_cerca_db": 10 * np.log10(1 + vt[:N_CERCA].sum()),
        "energia_lejos_db": 10 * np.log10(1 + vt[N_CERCA:].sum()),
        "pico_residuo_db": 10 * np.log10(1 + pot.max()),
        "tap_pico_residuo_m": (kp + 3) * M_POR_TAP,
        "tap_fuerte_m": (k + 3) * M_POR_TAP,
        "coherencia_RX": abs(cruz) / np.sqrt(np.sum(abs(x1) ** 2) * np.sum(abs(x2) ** 2) + 1e-30),
        "dif_fase_RX_grados": float(np.degrees(np.angle(cruz))),
        "ratio_potencia_RX_db": 10 * np.log10((v[0, k] + 1e-9) / (v[1, k] + 1e-9)),
    }


def cargar_modelo(ruta):
    """Carga un model.joblib de cross_validate.py y comprueba que sirve en directo. Se para si scikit-learn avisa
    de que la versión no es la del entrenamiento: el modelo podría dar probabilidades sin sentido sin avisar."""
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        bundle = joblib.load(ruta)
    version = [str(a.message) for a in avisos if "version" in str(a.message).lower()]
    if version:
        raise SystemExit(f"{ruta}: se entrenó con otra versión de scikit-learn. Instala la del proyecto "
                         f"(requirements.txt) o vuelve a entrenar en este ordenador.\n  {version[0][:300]}")
    if bundle.get("source") != "board_table":
        raise SystemExit(f"{ruta}: no es un modelo de la tabla de la placa (lo crea cross_validate.py)")
    if bundle.get("with_detector"):
        raise SystemExit(f"{ruta}: usa las columnas del detector y en directo no se pueden reproducir igual. "
                         "Usa un modelo sin detector (results/total_desarrollo/...).")
    modelo = bundle["model"]
    if hasattr(modelo, "n_jobs"):
        modelo.n_jobs = 1               # una fila cada vez: repartirla entre núcleos solo añade retraso
    return bundle


class Decision:
    """Pasa a INSIDE tras n_entrar ventanas seguidas con p >= umbral y vuelve a OUTSIDE tras n_salir por debajo."""

    def __init__(self, umbral=UMBRAL, n_entrar=N_ENTRAR, n_salir=N_SALIR):
        self.umbral, self.n_entrar, self.n_salir = umbral, n_entrar, n_salir
        self.reiniciar()

    def reiniciar(self):
        self.estado, self.seguidas_si, self.seguidas_no = OUTSIDE, 0, 0

    def actualizar(self, p):
        si = p >= self.umbral
        self.seguidas_si = self.seguidas_si + 1 if si else 0
        self.seguidas_no = 0 if si else self.seguidas_no + 1
        if self.estado == OUTSIDE and self.seguidas_si >= self.n_entrar:
            self.estado = INSIDE
        elif self.estado == INSIDE and self.seguidas_no >= self.n_salir:
            self.estado = OUTSIDE
        return self.estado

class DetectorOtraPlaca:
    """Detecta si alguien está en rango (INSIDE) y acercándose a la puerta para activar la otra placa."""

    def __init__(self, rango_m=1.5, ventana_s=2.0, umbral_vel=-0.15, max_delta_fase=45.0, retencion_s=4.0):
        self.rango_m = rango_m
        self.ventana_s = ventana_s
        self.umbral_vel = umbral_vel
        self.max_delta_fase = max_delta_fase
        self.retencion_s = retencion_s
        self.reiniciar()

    def reiniciar(self):
        self.hist = deque()
        self.ultimo_disparo_t = -1e9

    def actualizar(self, t_s, estado, dist_m, fase_deg):
        if estado == SIN_DATOS:
            self.reiniciar()
            return {"pendiente_m_s": np.nan, "encender_otra_placa": False, "accion_otra_placa": ""}

        if np.isfinite(dist_m) and np.isfinite(fase_deg):
            self.hist.append((t_s, float(dist_m), float(fase_deg)))
        while self.hist and (t_s - self.hist[0][0]) > self.ventana_s:
            self.hist.popleft()

        pendiente = 0.0
        frontal = True
        if len(self.hist) >= 3:
            ts = np.array([h[0] for h in self.hist])
            ds = np.array([h[1] for h in self.hist])
            if (ts[-1] - ts[0]) >= 0.4:
                pendiente = float(np.polyfit(ts - ts[0], ds, 1)[0])
            delta_fase = abs(((self.hist[-1][2] - self.hist[0][2] + 180.0) % 360.0) - 180.0)
            frontal = delta_fase < self.max_delta_fase

        en_rango = (estado == INSIDE) and (not np.isfinite(dist_m) or dist_m <= self.rango_m)
        se_acerca = pendiente < self.umbral_vel

        if en_rango and se_acerca and frontal:
            self.ultimo_disparo_t = t_s

        encender = (t_s - self.ultimo_disparo_t) <= self.retencion_s
        return {
            "pendiente_m_s": round(pendiente, 3),
            "encender_otra_placa": encender,
            "accion_otra_placa": "encender otra placa" if encender else "",
        }

class ClasificadorPuerta:
    """El CIR limpio entra imagen a imagen; cada `paso` imágenes sale una decisión."""

    def __init__(self, ruta_modelo, umbral=UMBRAL, n_entrar=N_ENTRAR, n_salir=N_SALIR, paso=PASO):
        self.bundle = cargar_modelo(ruta_modelo)
        self.ruta_modelo = str(ruta_modelo)
        self.modelo, self.columnas = self.bundle["model"], self.bundle["features"]
        self.i_inside = list(self.modelo.classes_).index(POSITIVE)
        self.decision = Decision(umbral, n_entrar, n_salir)
        self.detector_placa = DetectorOtraPlaca()
        self.paso = paso
        self.ventana = deque(maxlen=VENTANA)
        self.n_imagenes = 0             # imágenes recibidas desde el principio
        self.desde_ultima = 0
        self.ultimo = None              # último resultado (lo lee la ventana de tiempo_real.py)

    def reiniciar(self):
        """Vacía la ventana y la decisión (por ejemplo, tras volver a capturar el fondo)."""
        self.ventana.clear()
        self.desde_ultima = 0
        self.detector_placa.reiniciar()
        self.decision.reiniciar()

    def probabilidad(self, rasgos):
        X = prepare_features(pd.DataFrame([rasgos]), with_detector=False)[self.columnas]
        return float(self.modelo.predict_proba(X)[0, self.i_inside])

    def push(self, imagen, dist_m=np.nan, t_s=None):
        imagen = np.asarray(imagen)
        if imagen.ndim != 2 or imagen.shape[0] < 2 or imagen.shape[1] < TAPS.stop:
            raise ValueError(f"cada imagen tiene que ser (antenas >= 2, muestras >= {TAPS.stop}); llega {imagen.shape}")
        self.ventana.append(imagen[:2])
        self.n_imagenes += 1
        self.desde_ultima += 1
        if len(self.ventana) < VENTANA or self.desde_ultima < self.paso:
            return None
        self.desde_ultima = 0
        t_actual = time.time() if t_s is None else float(t_s)
        resultado = {"imagen": self.n_imagenes - 1, "t_epoch": t_actual}
        rasgos = rasgos_ventana(np.array(self.ventana))
        if rasgos is None:
            self.decision.reiniciar()
            resultado.update({c: np.nan for c in RASGOS_CIR}, p_inside=np.nan, estado=SIN_DATOS)
            resultado.update(self.detector_placa.actualizar(resultado["t_epoch"], SIN_DATOS, np.nan, np.nan))
        else:
            p = self.probabilidad(rasgos)
            estado = self.decision.actualizar(p)
            resultado.update(rasgos, p_inside=p, estado=estado)
            d_uso = dist_m if np.isfinite(dist_m) else rasgos["tap_fuerte_m"]
            resultado.update(self.detector_placa.actualizar(
                resultado["t_epoch"], estado, d_uso, rasgos["dif_fase_RX_grados"]
            ))
        self.ultimo = resultado
        return resultado


class RegistroCSV:
    """Guarda una fila por decisión: imagen, hora, rasgos, p_inside y estado."""

    def __init__(self, ruta):
        self.ruta, self.campos = ruta, None

    def escribir(self, fila):
        nuevo = self.campos is None
        if nuevo:
            self.campos = list(fila)
            os.makedirs(os.path.dirname(os.path.abspath(self.ruta)), exist_ok=True)
        with open(self.ruta, "w" if nuevo else "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.campos, extrasaction="ignore")
            if nuevo:
                w.writeheader()
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})


class HiloEnVivo(threading.Thread):
    """Lee las imágenes nuevas de state.cir_clean_all (las que main.py de la placa va guardando) en orden, sin
    saltarse ninguna, y se las pasa al clasificador. No cambia nada de lo que hace main.py."""

    def __init__(self, st, clasificador, al_decidir=None, ruta_csv=None, intervalo_s=0.05):
        super().__init__(daemon=True)
        self.st, self.clf, self.al_decidir, self.intervalo_s = st, clasificador, al_decidir, intervalo_s
        self.ruta_csv, self.registro = ruta_csv, None
        self.siguiente = 0
        self.parar = threading.Event()
        self.forma = None

    def medida_placa(self):
        """Detector propio de la placa: presencia, distancia (cm) y ángulo (grados) de su última notificación.
        La placa solo avisa cuando cambia («Presence Detected» / «Presence Lost»), así que la última medida vale
        hasta que avisa de que ya no hay nadie, igual que en el live.csv que leía la interfaz."""
        ultima = getattr(self.st, "presence_last", None)
        if ultima is None:
            return {}
        with self.st.presence_lock:
            ultima = dict(ultima)
        hay = ultima.get("t") is not None and bool(ultima.get("present"))
        return {"placa_presencia": int(hay),
                "placa_dist_cm": ultima["dist_cm"] if hay else np.nan,
                "placa_aoa_deg": ultima["aoa_deg"] if hay else np.nan}
    def run(self):
        try:
            import presence_detect
            det_radar = presence_detect.det
        except Exception:
            det_radar = None

        while not self.parar.wait(self.intervalo_s):
            with self.st.live_lock:
                nuevas = self.st.cir_clean_all[self.siguiente:]
                self.siguiente += len(nuevas)
                dist_trk = (
                    det_radar.trk_h[-1]
                    if (det_radar is not None and det_radar.present and det_radar.trk_h)
                    else np.nan
                )
            for imagen in nuevas:
                medida = self.medida_placa()
                dist_m = float(dist_trk) if np.isfinite(dist_trk) else np.nan
                resultado = self.clf.push(imagen, dist_m=dist_m)
                if resultado is None:
                    continue
                resultado.update(medida)
                if self.registro is None:
                    import os
                    ruta = self.ruta_csv or (
                        os.path.join(self.st.cir_dir, "tiempo_real.csv")
                        if getattr(self.st, "cir_dir", None) else None
                    )
                    if ruta:
                        self.registro = RegistroCSV(ruta)
                if self.registro is not None:
                    self.registro.escribir(resultado)
                if self.al_decidir is not None:
                    self.al_decidir(resultado)
        if self.registro is not None and hasattr(self.registro, "cerrar"):
            self.registro.cerrar()