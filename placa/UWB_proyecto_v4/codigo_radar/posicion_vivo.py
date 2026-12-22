"""
Posicion (distancia y angulo) de la persona en TIEMPO REAL, sin ventanas de matplotlib. Para la interfaz web.

Es la misma cuenta que RadarVivo (radar_vivo.py), la del radar de matplotlib:
  distancia = la de nuestro detector (presence_detect.det, la misma del dataset)
  angulo    = fase entre las dos antenas en el tap de la persona (radar_polar.PosicionRadar, calibracion incluida)
Se calcula 10 veces por segundo y se escribe en posicion.csv, dentro de la carpeta cir_... de la captura.

POR QUE NO SE USA LA MEDIDA DE LA PLACA: el firmware solo manda una notificacion de presencia cuando cambia
(«Presence Detected» / «Presence Lost»), asi que en una grabacion de 30 s llegan 1-3 y el punto se queda parado. Ademas
su distancia/angulo salen mal con alguien quieto (6,65 m cuando el detector propio da 0,93 m; angulo siempre ~60).

Uso (lo hace tiempo_real.py en-vivo):
    pv = PosicionVivo(st, presence_detect.det)
    pv.start()
    ...
    pv.parar.set()
"""
import csv
import os
import threading
import time

import numpy as np

import radar_polar as rp

CAMPOS = ["t_epoch", "presente", "dist_cm", "aoa_deg", "coherencia", "motivo"]


class PosicionVivo(threading.Thread):
    def __init__(self, st, det, ruta_csv=None, intervalo_s=0.1, n_cir=60, tau_s=0.25, max_edad_s=1.5, cal=None):
        super().__init__(daemon=True)
        self.st, self.det = st, det
        self.pr = rp.PosicionRadar(cal or rp.Calibracion())
        self.ruta_csv, self.intervalo_s, self.n_cir = ruta_csv, intervalo_s, n_cir
        self.tau_s, self.max_edad_s = tau_s, max_edad_s       # tau_s: suavizado en el tiempo (no por muestra)
        self.parar = threading.Event()
        self.ultimo = None
        self.suave = None                                       # (angulo_deg, dist_m, t)
        self._f = self._w = None

    # ------------------------------------------------------------------------------------------------------------
    def calcular(self):
        """(motivo, punto): punto = dict con dist_m, angulo_deg, coherencia, o None; motivo = por que no hay punto."""
        st, det = self.st, self.det
        if st.bg_capture["active"]:
            return "capturando_fondo", None
        with st.live_lock:                                      # solo se copian los ultimos datos: el bloqueo dura poco
            n = min(len(st.cir_clean_all), len(st.cir_times))
            if n < 50 or len(det.t) == 0:
                return "esperando_datos", None
            k = min(self.n_cir, n)
            cir = np.array(st.cir_clean_all[n - k:n])
            tf = np.array(st.cir_times[n - k:n], dtype=float)
            t_det, pres, dist = float(det.t[-1]), int(det.present_h[-1]), float(det.trk_h[-1])
        if time.time() - tf[-1] > self.max_edad_s:
            return "sin_datos_radar", None
        if not pres or not np.isfinite(dist):
            return "sin_presencia", None
        p = self.pr.posicion(cir, tf, t_det, dist)
        if p is None:
            return "ventana_incompleta", None
        if p["coherencia"] < rp.COH_MIN:
            return "coherencia_baja", None
        return "", p

    def paso(self, ahora=None):
        motivo, p = self.calcular()
        ahora = time.time() if ahora is None else ahora
        if p is None:
            self.suave = None
            fila = {"t_epoch": ahora, "presente": 0, "dist_cm": "", "aoa_deg": "", "coherencia": "", "motivo": motivo}
        else:
            a, d = p["angulo_deg"], p["dist_m"]
            if self.suave is None:
                self.suave = (a, d, ahora)
            else:
                k = 1.0 - np.exp(-(ahora - self.suave[2]) / self.tau_s)
                self.suave = (self.suave[0] + k * (a - self.suave[0]), self.suave[1] + k * (d - self.suave[1]), ahora)
            fila = {"t_epoch": ahora, "presente": 1, "dist_cm": self.suave[1] * 100.0, "aoa_deg": self.suave[0],
                    "coherencia": p["coherencia"], "motivo": ""}
        self.ultimo = fila
        self._escribir(fila)
        return fila

    def _escribir(self, fila):
        if self._f is None:
            ruta = self.ruta_csv or (os.path.join(self.st.cir_dir, "posicion.csv") if self.st.cir_dir else None)
            if not ruta:
                return                                          # la carpeta cir_... aun no existe: se reintenta
            os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
            self._f = open(ruta, "w", newline="")
            self._w = csv.DictWriter(self._f, fieldnames=CAMPOS)
            self._w.writeheader()
        self._w.writerow({k: ("%.4f" % v if isinstance(v, float) else v) for k, v in fila.items()})
        self._f.flush()

    def run(self):
        try:
            while not self.parar.wait(self.intervalo_s):
                try:
                    self.paso()
                except Exception as e:                          # un fallo no debe parar la captura
                    print("[posicion_vivo] %s" % e, flush=True)
        finally:
            if self._f:
                self._f.close()
