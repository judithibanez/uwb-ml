"""
Features y prediccion en TIEMPO REAL, con las MISMAS funciones que usa el dataset de entrenamiento.

Donde va: junto a main.py (carpeta codigo_radar). Necesita la carpeta ml (construir_dataset.py, entrenar_random_forest.py)
en ../ml, o pasa su ruta en ruta_ml.

Como funciona
  - Cada paso_s segundos (0,5 s, como en el dataset) toma de la memoria los ultimos CIR limpios y las ultimas salidas del
    detector (las que luego se guardan en presence_track.csv) y llama a construir_dataset.rasgos_ventana(), la misma
    funcion que crea dataset_total.csv. Asi las features en vivo coinciden con las del entrenamiento.
  - Los CIR y el detector llevan la misma hora (push_frame recibe st.cir_times[-1]), no hace falta alinear nada.
  - Guarda cada fila de features en un CSV (opcional), la deja en una cola para el codigo de ML y, si le das un modelo
    (modelo_rf.joblib), predice y deja ultimo["abrir"] = True/False.

Uso en main.py (despues de arrancar la captura, con st y presence_detect.det ya creados):
    from tiempo_real_ml import MLEnVivo
    import presence_detect
    ml = MLEnVivo(st, presence_detect.det, ruta_modelo="modelo_rf.joblib", csv_salida=os.path.join(st.cir_dir, "rasgos_vivo.csv"))
    ml.iniciar()
    ...
    ml.parar()                       # al cerrar

Para el equipo de ML, sin modelo (solo features):
    ml = MLEnVivo(st, presence_detect.det)       # sin ruta_modelo
    fila = ml.cola.get()                         # dict con las 17 columnas de dataset_total.csv (sin sesion ni etiqueta)
"""
import csv
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np


class MLEnVivo:
    def __init__(self, st, det, ruta_modelo=None, ruta_ml=None, paso_s=0.5, csv_salida=None,
                 clase_abrir="FUERA_ZONA", n_cir=100, n_det=50):
        ml = ruta_ml or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml")
        if ml not in sys.path:
            sys.path.insert(0, ml)
        import construir_dataset as cd
        self.cd, self.st, self.det = cd, st, det
        self.paso_s, self.csv_salida, self.clase_abrir = paso_s, csv_salida, clase_abrir
        self.n_cir, self.n_det = n_cir, n_det       # ultimos CIR (~5 s a 20/s) y evaluaciones del detector (~5 s a 10/s)
        self.cola = queue.Queue(maxsize=200)        # filas de features para el codigo de ML (si no se consumen, se descartan las viejas)
        self.ultimo = None                          # ultima fila: features + prediccion
        self.modelo = None
        if ruta_modelo:
            import joblib
            from entrenar_random_forest import preparar_rasgos
            d = joblib.load(ruta_modelo)
            self.modelo, self.columnas, self.sin_detector = d["modelo"], d["rasgos"], d["sin_detector"]
            self.preparar = preparar_rasgos
        self._parar = threading.Event()
        self._hilo = None
        self._cabecera = False

    # ------------------------------------------------------------------------------------------------------------
    def rasgos(self):
        """Features de los ultimos 2 s, o None si aun no hay datos suficientes (arranque, captura de fondo...)."""
        st, det = self.st, self.det
        with st.live_lock:                                         # solo se copian los ultimos datos: el bloqueo dura poco
            n = min(len(st.cir_clean_all), len(st.cir_times))
            if n < 50 or len(det.t) < 10:
                return None
            k = min(self.n_cir, n)
            cir = np.array(st.cir_clean_all[n - k:n])
            tf = np.array(st.cir_times[n - k:n], dtype=float)
            m = self.n_det
            d = dict(t=np.array(det.t[-m:], dtype=float), score=np.array(det.score_h[-m:], dtype=float),
                     dist=np.array(det.trk_h[-m:], dtype=float), pres=np.array(det.present_h[-m:], dtype=int))
        t_fin = float(d["t"][-1])
        r = self.cd.rasgos_ventana(cir, tf, d, t_fin)
        if r is None:
            return None
        r = {c: float(v) for c, v in r.items()}
        r["t_epoch"] = t_fin
        return r

    def predecir(self, r):
        import pandas as pd
        fila = {k: v for k, v in r.items() if k != "t_epoch"}
        X = self.preparar(pd.DataFrame([fila]), self.sin_detector)[self.columnas]
        prob = self.modelo.predict_proba(X)[0]
        clases = list(self.modelo.classes_)
        clase = clases[int(np.argmax(prob))]
        return clase, dict(zip(clases, [float(p) for p in prob]))

    def paso(self):
        r = self.rasgos()
        if r is None:
            return None
        if self.modelo is not None:
            clase, prob = self.predecir(r)
            r["prediccion"], r["abrir"] = clase, (clase == self.clase_abrir)
            for c, p in prob.items():
                r["prob_" + c] = round(p, 3)
        self.ultimo = r
        if self.cola.full():
            try:
                self.cola.get_nowait()
            except queue.Empty:
                pass
        self.cola.put(r)
        if self.csv_salida:
            nuevo = not self._cabecera and not os.path.exists(self.csv_salida)
            with open(self.csv_salida, "a", newline="") as f:
                w = csv.writer(f)
                if nuevo:
                    w.writerow(list(r.keys()))
                w.writerow([("%.4f" % v if isinstance(v, float) else v) for v in r.values()])
            self._cabecera = True
        return r

    # ------------------------------------------------------------------------------------------------------------
    def _bucle(self):
        while not self._parar.wait(self.paso_s):
            try:
                self.paso()
            except Exception:
                traceback.print_exc()

    def iniciar(self):
        self._parar.clear()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()

    def parar(self):
        self._parar.set()
        if self._hilo:
            self._hilo.join(timeout=2)
