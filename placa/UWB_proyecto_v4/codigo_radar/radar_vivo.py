"""
Radar en TIEMPO REAL: dibuja a la persona (distancia y angulo) mientras main.py recibe el CIR de la placa.

Va en la carpeta codigo_radar, junto a radar_polar.py y main.py. Abre UNA VENTANA MAS al lado de la grafica en vivo.

Como engancharlo (3 lineas en plot_live.py, dentro de run_live_plot, justo ANTES de la linea  plt.show() ):

    from radar_vivo import RadarVivo
    radar = RadarVivo(st, det, handler)
    radar.iniciar()

(st = state, det = presence_detect.det, handler = el mismo que ya recibe run_live_plot. Ya estan importados en ese fichero salvo
RadarVivo.) Es la misma ventana de Matplotlib, asi que no hay hilos nuevos: se actualiza cada 100 ms desde el hilo principal.

Que dibuja: distancia = la del detector (dist_m); angulo = fase entre antenas con la calibracion de radar_polar.py (OFFSET_DEG, K).
No dibuja el punto si no hay presencia, si la coherencia entre antenas es < 0,6 o si llevan mas de 1,5 s sin llegar datos.
Teclas en la ventana del radar: ninguna (las teclas b y n siguen siendo las de la grafica principal).
"""
import time

import numpy as np

import radar_polar as rp


class RadarVivo:
    def __init__(self, st, det, handler=None, cal=None, n_cir=60, estela_s=5.0, suavizado=0.5, reloj=time.time):
        self.st, self.det, self.handler = st, det, handler
        self.pr = rp.PosicionRadar(cal or rp.Calibracion())
        self.n_cir, self.estela_s, self.alfa, self.reloj = n_cir, estela_s, suavizado, reloj
        self.hist = []                 # (t, angulo_rad, dist_m)
        self.suave = None              # (angulo_deg, dist_m) suavizado
        self.fig = self.ani = None

    # ------------------------------------------------------------------------------------------------------------
    def calcular(self):
        """(estado, punto): punto = dict con dist_m, angulo_deg, coherencia, o None; estado = texto para la pantalla."""
        st, det = self.st, self.det
        if st.bg_capture["active"]:
            return "CAPTURING BACKGROUND (empty room): do not move", None
        with st.live_lock:
            n = min(len(st.cir_clean_all), len(st.cir_times))
            if n < 50 or len(det.t) == 0:
                return "waiting for data...", None
            k = min(self.n_cir, n)
            cir = np.array(st.cir_clean_all[n - k:n])
            tf = np.array(st.cir_times[n - k:n], dtype=float)
            t_det, pres, dist = float(det.t[-1]), int(det.present_h[-1]), float(det.trk_h[-1])
        if self.reloj() - tf[-1] > 1.5:
            return "no radar data", None
        if not pres or not np.isfinite(dist):
            return "no presence", None
        p = self.pr.posicion(cir, tf, t_det, dist)
        if p is None:
            return "incomplete window", None
        if p["coherencia"] < rp.COH_MIN:
            return "low coherence (%.2f)" % p["coherencia"], None
        return "", p

    def paso(self):
        estado, p = self.calcular()
        ahora = self.reloj()
        if p is None:
            self.suave = None
            self.punto.set_data([], [])
            self.txt.set_text(estado)
        else:
            a, d = p["angulo_deg"], p["dist_m"]
            if self.suave is None:
                self.suave = (a, d)
            else:
                self.suave = (self.alfa * a + (1 - self.alfa) * self.suave[0], self.alfa * d + (1 - self.alfa) * self.suave[1])
            a, d = self.suave
            self.hist.append((ahora, np.radians(a), d))
            self.punto.set_data([np.radians(a)], [d])
            zona = "IN ZONE" if d <= rp.R_UNLOCK else "outside zone"
            self.txt.set_text("dist %.2f m   ang %+4.0f°   coh %.2f   %s" % (d, a, p["coherencia"], zona))
        h = [x for x in self.hist if ahora - x[0] <= self.estela_s]
        self.hist = h
        self.estela.set_data([x[1] for x in h], [x[2] for x in h])

    # ------------------------------------------------------------------------------------------------------------
    def crear_figura(self):
        self.fig, ax = rp.dibujar_base()
        self.estela, = ax.plot([], [], "-", color="#5eead4", linewidth=1.6, alpha=0.55, zorder=3)
        self.punto, = ax.plot([], [], "o", color="#fbbf24", markersize=14, markeredgecolor="white", markeredgewidth=1.6, zorder=6)
        self.txt = self.fig.text(0.03, 0.96, "", color="#cfe3ff", fontsize=10, va="top", family="monospace", fontweight="bold")
        self.fig.text(0.03, 0.045, "LIVE RADAR", color="#5f7fa8", fontsize=9, va="bottom")
        return self.fig

    def _actualizar(self, _):
        if self.handler is not None and (self.handler.sigint or self.st.session_status.allow_end.is_set()):
            import matplotlib.pyplot as plt
            plt.close(self.fig)
            return
        try:
            self.paso()
        except Exception as e:                      # un fallo de dibujo no debe parar la captura
            self.txt.set_text("error: %s" % e)

    def iniciar(self, intervalo_ms=100):
        from matplotlib.animation import FuncAnimation
        self.crear_figura()
        self.ani = FuncAnimation(self.fig, self._actualizar, interval=intervalo_ms, cache_frame_data=False)
        return self.ani
