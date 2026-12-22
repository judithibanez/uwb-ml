"""
PANEL UNICO en vivo: una sola ventana con todo lo que antes salia en tres.

    arriba izquierda   INSIDE / OUTSIDE del modelo en grande + p_inside de los ultimos 30 s   (antes: "Puerta: INSIDE / OUTSIDE")
    arriba derecha     radar con la persona (distancia del detector + angulo por fase)       (antes: radar_vivo.py)
    abajo izquierda    CIR sin clutter, un trazo por RX                                      (antes: plot_live.py, arriba)
    abajo derecha      distancia estimada en funcion del tiempo                              (antes: plot_live.py, abajo)

Teclas, como en plot_live.py:  'b' = capturar el fondo con la sala vacia   'n' = nuevo escenario.

POR QUE VA MAS FLUIDO que las tres ventanas anteriores
  1. Un unico temporizador (10 por segundo, que es lo que evalua el detector) en vez de tres (50, 100 y 200 ms).
  2. Solo se redibujan los trazos que cambian (blitting): el fondo, los ejes y las cuadriculas se pintan una vez.
  3. No se convierte el historial entero del detector (det.history(): cientos de CIR a numpy) cada 50 ms. Ademas eso se
     hacia con st.live_lock cogido, asi que frenaba la recepcion de la placa. Aqui solo se copian las ultimas distancias
     y el ultimo CIR, y el bloqueo dura microsegundos.
  4. La zona roja de "PRESENTE" ya no se crea de nuevo en cada cuadro (fill_between): es una linea gruesa que solo cambia de datos.
  5. Los limites de los ejes solo se tocan cuando hace falta, no en cada cuadro (cambiarlos obliga a repintar todo).
"""
import time

import numpy as np

import config as cfg
import radar_polar as rp
import state as st
from clutter import compute_average, detect_all, reset_window, start_background_capture
from radar_vivo import RadarVivo
from snapshots import save_snapshot
from util import output

COLOR = {"INSIDE": "#e34948", "OUTSIDE": "#1baf7a", "SIN DATOS": "#52514e"}
INTERVALO_MS = 100


TRAD = {"SIN DATOS": "NO DATA"}


class PanelVivo:
    def __init__(self, st_, det, handler, ml, umbral, span_p_s=30.0, intervalo_ms=INTERVALO_MS):
        """ml: objeto con .ultimo (dict con estado, p_inside, imagen, t_epoch, encender_otra_placa) y .decision.n_entrar / n_salir."""
        self.st, self.det, self.handler, self.ml, self.umbral = st_, det, handler, ml, umbral
        self.span_p, self.span = span_p_s, cfg.PLOT_SPAN_S
        self.intervalo_ms = intervalo_ms
        self.nlast = int(self.span / (cfg.RANGING_INTERVAL_MS / 1000.0 * max(1, cfg.PRESENCE_UPDATE_FRAMES)) * 1.6) + 20
        self.off, self.mps = cfg.SAMPLE_OFFSET, cfg.METERS_PER_SAMPLE
        self.xmax = min(cfg.N_TAPS_EFF * self.mps, 1.25 * cfg.PRESENCE_MAX_M)
        self.historia = []                       # (t_epoch, p_inside)
        self.count = -1                          # ultimo CIR dibujado
        self.ymax = 1.0
        self.ylim_cir = 1.15
        self._bg = None
        self._limites_cambiados = False
        self.radar = RadarVivo(st_, det, handler)
        self.fig = None

    # ------------------------------------------------------------------------------------------------------------
    def crear_figura(self):
        import matplotlib.pyplot as plt
        fig = plt.figure("UWB door: panel", figsize=(14, 8.2), facecolor="white")
        self.fig = fig
        # ---- arriba izquierda: estado del modelo
        self.t_estado = fig.text(0.27, 0.935, "waiting for data…", ha="center", va="center", fontsize=34, fontweight="bold",
                                 color=COLOR["SIN DATOS"])
        self.t_sub = fig.text(0.27, 0.875, "", ha="center", va="center", fontsize=9, color="#52514e")
        self.t_otra = fig.text(0.27, 0.845, "", ha="center", va="center", fontsize=13, fontweight="bold", color="#d97706")
        ax = fig.add_axes([0.07, 0.56, 0.40, 0.255])
        (self.l_p,) = ax.plot([], [], color="#2a78d6", linewidth=2)
        ax.axhline(self.umbral, color="#52514e", linewidth=1)
        ax.text(-0.3, self.umbral + 0.02, "threshold %.2f" % self.umbral, fontsize=8, color="#52514e", va="bottom", ha="right")
        ax.set_xlim(-self.span_p, 0)
        ax.set_ylim(0, 1)
        ax.set_xlabel("time (s)   [0 = now]", fontsize=8)
        ax.set_ylabel("p_inside", fontsize=9)
        ax.grid(color="#e4e3df", linewidth=0.8)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        self.ax_p = ax
        # ---- arriba derecha: radar (la persona)
        from matplotlib.patches import FancyBboxPatch
        fig.add_artist(FancyBboxPatch((0.505, 0.445), 0.485, 0.535, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      facecolor="#060d18", edgecolor="#1e3a5f", linewidth=1.2, zorder=0))
        # el eje polar reserva un cuadrado entero y centra el semicirculo dentro (base = centro - R/2); la parte vacia no dibuja nada
        axr = fig.add_axes([0.5545, 0.3554, 0.386, 0.6585], projection="polar")
        rp.dibujar_base(ax=axr)
        self.radar.estela, = axr.plot([], [], "-", color="#5eead4", linewidth=1.6, alpha=0.55, zorder=3)
        self.radar.punto, = axr.plot([], [], "o", color="#fbbf24", markersize=14, markeredgecolor="white", markeredgewidth=1.6, zorder=6)
        self.radar.txt = fig.text(0.52, 0.965, "", color="#cfe3ff", fontsize=10, va="top", family="monospace", fontweight="bold")
        self.ax_r = axr
        # ---- abajo izquierda: CIR sin clutter
        a1 = fig.add_axes([0.07, 0.085, 0.40, 0.31])
        self.l_cir = [a1.plot([], [], lw=1.2, label="RX%d" % (r + 1))[0] for r in range(2)]
        self.l_est = a1.axvline(np.nan, color="tab:red", ls="--", lw=1.5, label="estimated distance")
        a1.set_xlim(0, self.xmax)
        a1.set_ylim(0, 1.15)
        a1.set_xlabel("distance (m)", fontsize=8)
        a1.set_ylabel("|CIR| clutter-free", fontsize=9)
        a1.grid(alpha=.3)
        a1.legend(loc="upper right", fontsize=8, ncol=3)
        self.t_cir = fig.text(0.27, 0.42, "CIR clutter-free", ha="center", va="center", fontsize=10)
        self.ax_c = a1
        # ---- abajo derecha: distancia en el tiempo
        a2 = fig.add_axes([0.54, 0.085, 0.44, 0.31])
        (self.l_raw,) = a2.plot([], [], ".", color="tab:blue", ms=4, alpha=.5, label="measurement (score peak)")
        (self.l_trk,) = a2.plot([], [], "-", color="tab:red", lw=2, label="estimated distance")
        (self.l_pres,) = a2.plot([], [], "-", color="tab:red", lw=7, alpha=.25, solid_capstyle="butt", label="present")
        a2.axhline(rp.R_UNLOCK, color="#1f7a3a", ls="--", lw=1, alpha=.8)
        a2.set_xlim(-self.span, 0)
        a2.set_ylim(0, cfg.PRESENCE_MAX_M)
        a2.set_ylabel("distance (m)", fontsize=9)
        a2.set_xlabel("time (s)   [0 = now]", fontsize=8)
        a2.grid(alpha=.3)
        a2.legend(loc="upper right", fontsize=8, ncol=3)
        self.t_dist = fig.text(0.76, 0.42, "", ha="center", va="center", fontsize=10)
        self.t_pres = fig.text(0.5, 0.012, "PRESENCE: --", ha="center", va="bottom", fontsize=13, fontweight="bold")
        self.ax_d = a2
        # artistas que cambian en cada cuadro (se redibujan solos, el resto se pinta una vez)
        self.animados = [self.t_estado, self.t_sub, self.t_otra, self.l_p, self.radar.estela, self.radar.punto, self.radar.txt,
                         *self.l_cir, self.l_est, self.t_cir, self.l_raw, self.l_trk, self.l_pres, self.t_dist, self.t_pres]
        for a in self.animados:
            a.set_animated(True)
        fig.canvas.mpl_connect("draw_event", self._al_pintar)
        fig.canvas.mpl_connect("key_press_event", self._tecla)
        return fig

    # ------------------------------------------------------------------------------------------------------------
    def _al_pintar(self, _evento):
        """Despues de cada repintado completo: guarda el fondo y pone encima los trazos animados."""
        cv = self.fig.canvas
        self._bg = cv.copy_from_bbox(self.fig.bbox)
        for a in self.animados:
            self.fig.draw_artist(a)

    def _blit(self):
        cv = self.fig.canvas
        cv.restore_region(self._bg)
        for a in self.animados:
            self.fig.draw_artist(a)
        cv.blit(self.fig.bbox)

    def _tecla(self, ev):
        if ev.key == "n" and not st.bg_capture["active"]:       # nuevo escenario: reinicia filtros, ventana de la media y detector
            reset_window()
            self.count = -1
            output("[AVG] Nuevo escenario: se vuelven a promediar las primeras %d notificaciones" % cfg.AVG_WINDOW)
        elif ev.key == "b":                                     # capturar fondo con la escena vacia
            start_background_capture()
            self.count = -1
            output("[BG] Capturando fondo con escena vacia (%d notificaciones)..." % cfg.BG_FRAMES)

    # ------------------------------------------------------------------------------------------------------------
    def _estado_modelo(self):
        r = self.ml.ultimo
        if r is None:
            return
        if not self.historia or self.historia[-1][0] != r["t_epoch"]:
            self.historia.append((r["t_epoch"], r["p_inside"]))
        ahora = time.time()
        while self.historia and self.historia[0][0] < ahora - self.span_p:
            self.historia.pop(0)
        self.l_p.set_data([h[0] - ahora for h in self.historia], [h[1] for h in self.historia])
        estado = "CAPTURING BACKGROUND" if st.bg_capture["active"] else TRAD.get(r["estado"], r["estado"])
        self.t_estado.set_text(estado)
        self.t_estado.set_color(COLOR.get(r["estado"], COLOR["SIN DATOS"]))
        p = r["p_inside"]
        self.t_sub.set_text("" if p != p else "p_inside %.2f · INSIDE after %d consecutive windows above the threshold, "
                            "OUTSIDE after %d below" % (p, self.ml.decision.n_entrar, self.ml.decision.n_salir))
        self.t_otra.set_text("OPEN DOOR" if r.get("encender_otra_placa") else "")

    def _copiar_datos(self):
        """Lo minimo del estado compartido, copiado con el bloqueo cogido el menor tiempo posible."""
        det = self.det
        with st.live_lock:
            hay_cir = st.live_last is not None and st.live_count != self.count
            cur = np.abs(st.live_last_clean)[:, self.off:] if hay_cir and st.live_last_clean is not None else None
            cuenta = st.live_count
            win = list(st.win_clean) if (hay_cir and not st.avg_state["frozen"]) else None
            n = min(self.nlast, len(det.t))
            t, trk, raw, pres = det.t[-n:], det.trk_h[-n:], det.raw_h[-n:], det.present_h[-n:]
            present, peak, warm = det.present, det.score_peak, det.warmup_frac
            t_now = st.cir_times[-1] if st.cir_times else None
        return cur, cuenta, win, (t, trk, raw, pres), present, peak, warm, t_now

    def _guardar_media(self, win):
        """Como plot_live.py: la media fija de las primeras N notificaciones no se dibuja, solo se guarda en scenarios/."""
        if win is not None and len(win) >= cfg.AVG_WINDOW:
            st.avg_state["frozen"] = True
            avg = compute_average(win)
            echoes, _ = detect_all(avg)
            label = save_snapshot(avg, len(win), echoes)
            for r, es in enumerate(echoes):
                for e in es:
                    output("[ECHO] RX%d tap=%.2f (muestra %.2f) dist=%.2f m amp=%.0f SNR=%.1f dB" %
                           (r + 1, e["tap"], e["sample"], e["dist_m"], e["amp"], e["snr_db"]))
            output("[AVG] Media fija de las primeras %d notificaciones guardada: %s" % (cfg.AVG_WINDOW, label))

    def actualizar(self):
        """Pone al dia los datos de todos los trazos. Devuelve True si hay que repintar la figura entera (cambio de ejes)."""
        self._estado_modelo()
        try:
            self.radar.paso()
        except Exception as e:                                  # un fallo de dibujo no debe parar la captura
            self.radar.txt.set_text("radar error: %s" % e)
        if st.bg_capture["active"]:
            self.t_cir.set_text("CAPTURING BACKGROUND (empty room) %d/%d - do not move" % (st.bg_capture["n"], cfg.BG_FRAMES))
            self.t_cir.set_color("tab:red")
            return False
        cur, cuenta, win, serie, present, peak, warm, t_now = self._copiar_datos()
        cambio = False
        if cur is not None:
            self.count = cuenta
            self._guardar_media(win)
            for r, ln in enumerate(self.l_cir):
                if r < cur.shape[0]:
                    ln.set_data(np.arange(cur.shape[1]) * self.mps, cur[r])
            m = float(cur[:, :int(self.xmax / self.mps)].max())
            self.ymax = max(0.97 * self.ymax, m, 1.0)
            lim = self.ax_c.get_ylim()[1]
            if self.ymax * 1.15 > lim or self.ymax * 1.15 < 0.6 * lim:      # solo se tocan los ejes si hace falta
                self.ax_c.set_ylim(0, 1.15 * self.ymax)
                cambio = True
            self.t_cir.set_text("CIR clutter-free   |   background: %s" % ("CAPTURED" if st.bg_data is not None else
                                "NOT captured -> with the room empty press 'b'"))
            self.t_cir.set_color("black" if st.bg_data is not None else "tab:red")
        t, trk, raw, pres = (np.asarray(v, dtype=float) for v in serie)
        if len(t) == 0 or t_now is None:
            self.t_pres.set_text("PRESENCE: detector warming up %d %%   (best with an empty room, or press 'b')" % int(100 * warm))
            self.t_pres.set_color("gray")
            self.l_est.set_xdata([np.nan, np.nan])
            return cambio
        ultimo = trk[-1]
        self.l_est.set_xdata([ultimo, ultimo] if np.isfinite(ultimo) else [np.nan, np.nan])
        x = t - t_now
        pres = pres.astype(bool)
        ok = pres & np.isfinite(raw)
        self.l_raw.set_data(x[ok], raw[ok])
        self.l_trk.set_data(x, trk)
        self.l_pres.set_data(x, np.where(pres, 0.04 * cfg.PRESENCE_MAX_M, np.nan))
        if warm < 1.0:                                          # tras 'b'/'n' el detector se recalibra
            self.t_pres.set_text("PRESENCE: detector recalibrating %d %%   (empty room)" % int(100 * warm))
            self.t_pres.set_color("gray")
        else:
            self.t_pres.set_text("PRESENCE: %s%s     score %.1f (ON threshold %.1f / OFF %.1f)" % (
                "YES" if present else "NO", ("   at %.2f m" % ultimo) if (present and np.isfinite(ultimo)) else "",
                peak, cfg.PRESENCE_THR_ON, cfg.PRESENCE_THR_OFF))
            self.t_pres.set_color("tab:red" if present else "tab:green")
        self.t_dist.set_text("")
        return cambio

    def _tick(self):
        import matplotlib.pyplot as plt
        if not plt.fignum_exists(self.fig.number):              # ventana cerrada a mano: se para el temporizador
            self.timer.stop()
            return
        if self.handler.sigint or st.session_status.allow_end.is_set():
            plt.close(self.fig)                                 # se cierra con main.py, para que pueda guardar
            return
        try:
            repintar = self.actualizar()
        except Exception as e:
            self.t_pres.set_text("panel error: %s" % e)
            repintar = False
        if self._bg is None or repintar:
            self.fig.canvas.draw_idle()                         # el evento draw_event guarda el fondo y pinta los animados
        else:
            self._blit()

    def iniciar(self):
        self.crear_figura()
        self.timer = self.fig.canvas.new_timer(interval=self.intervalo_ms)
        self.timer.add_callback(self._tick)
        self.timer.start()
        return self.fig


def run_panel(handler, ml, umbral):
    """Sustituye a plot_live.run_live_plot: una sola ventana. Bloquea hasta que se cierra (plt.show)."""
    import matplotlib.pyplot as plt
    from presence_detect import det
    panel = PanelVivo(st, det, handler, ml, umbral)
    panel.iniciar()
    plt.show()
    return panel
