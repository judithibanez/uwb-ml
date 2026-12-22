"""
Interfaz tipo RADAR: dibuja a la persona en un semicirculo (distancia y angulo).

  Distancia -> la de nuestro detector (presence_track.csv, columna dist_m), la misma que usa el dataset.
  Angulo    -> la diferencia de fase entre las dos antenas (RX1 y RX2) en el tap de la persona, convertida a grados con la
               calibracion YA INCLUIDA en este fichero (OFFSET_DEG y K, ver abajo). No hace falta calibrar para usarlo.

Uso (sobre una sesion ya grabada, con cir_clean_all.npy y presence_track.csv):
  python radar_polar.py CARPETA_SESION                         # ventana animada, en tiempo real de la grabacion
  python radar_polar.py CARPETA_SESION --gif salida.gif        # guarda la animacion
  python radar_polar.py CARPETA_SESION --cal otra.json         # (opcional) usa otra calibracion en vez de la incluida

Recalibrar solo si cambias el montaje (graba sesiones con la persona en angulos CONOCIDOS, a una distancia fija, y dile a cada una su angulo):
  python radar_polar.py --calibrar sesA:0 sesB:-30 sesC:30 sesD:-60 sesE:60 --carpeta GRABACIONES --guardar-cal calibracion.json
  (angulo 0 = justo delante del radar, positivo a la derecha vista desde el radar)

El modulo tambien tiene PosicionRadar: calcula la posicion con arrays (para usarlo en directo desde main.py).
"""
import argparse
import json
import os
import sys

import numpy as np

M_POR_TAP = 0.15
TAP_OFFSET = 6            # el CIR limpio guarda 6 muestras de offset: distancia = (tap - 6) * 0.15 m
VENTANA_S = 2.0
COH_MIN = 0.6             # por debajo de esta coherencia entre antenas el angulo no es fiable y no se dibuja
R_MAX = 3.6               # alcance util (m)
R_UNLOCK = 1.5            # radio de desbloqueo asumido (m)
R_CIEGA = 0.5             # zona ciega (m)


def _wrap(deg):
    return (np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0


# CALIBRACION YA HECHA con las grabaciones (B01-B05 a 0 grados, B07 a +-30, B08 a +-60; 11 sesiones, error de fase 5 grados):
#   fase_RX1-RX2 = OFFSET_DEG + K * sin(angulo)       (izquierda = angulo negativo, derecha = positivo, visto desde el radar)
OFFSET_DEG = -121.0       # fase cuando la persona esta justo delante (0 grados): desfase fijo de las dos cadenas de recepcion
K = -140.0                # = signo * 360 * d/lambda  (d/lambda = 0.39). Si el angulo sale invertido en tu montaje, cambia el signo.


class Calibracion:
    """fase = offset + k * sin(angulo)  con  k = signo * 360 * (d/lambda). Con d = lambda/2, k = 180. Por defecto: la calibracion de arriba."""

    def __init__(self, offset_deg=OFFSET_DEG, k=K, calibrada=True):
        self.offset_deg, self.k, self.calibrada = float(offset_deg), float(k), bool(calibrada)

    def angulo(self, fase_deg):
        s = _wrap(fase_deg - self.offset_deg) / self.k
        return float(np.degrees(np.arcsin(np.clip(s, -1.0, 1.0))))

    def guardar(self, ruta):
        json.dump({"offset_deg": self.offset_deg, "k": self.k}, open(ruta, "w"))

    @staticmethod
    def cargar(ruta):
        d = json.load(open(ruta))
        return Calibracion(d["offset_deg"], d["k"], True)

    @staticmethod
    def ajustar(pares):
        """pares = [(angulo_real_deg, fase_medida_deg), ...]. Busca offset y k que minimizan el error circular."""
        ang = np.radians([p[0] for p in pares])
        fas = np.array([p[1] for p in pares], dtype=float)
        mejor = (1e18, 0.0, 180.0)
        for k in np.arange(-360, 361, 2.0):
            if k == 0:
                continue
            pred = k * np.sin(ang)
            off = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(fas - pred)))))   # mejor offset circular
            err = np.sum(_wrap(fas - pred - off) ** 2)
            if err < mejor[0]:
                mejor = (err, off, k)
        rms = np.sqrt(mejor[0] / len(pares))
        return Calibracion(mejor[1], mejor[2], True), rms


class PosicionRadar:
    """Posicion (distancia, angulo) a partir del CIR limpio y de las salidas del detector."""

    def __init__(self, cal=None, ventana_s=VENTANA_S):
        self.cal = cal or Calibracion()
        self.ventana_s = ventana_s

    def fase_y_coherencia(self, cir, tf, t_fin, dist_m):
        """Fase RX1-RX2 (grados) y coherencia en el tap de la persona, en los ultimos 2 s. None si no se puede."""
        if not np.isfinite(dist_m):
            return None
        i = int(np.searchsorted(tf, t_fin - self.ventana_s, side="right"))
        j = int(np.searchsorted(tf, t_fin, side="right"))
        w = cir[i:j]
        w = w[np.abs(w).sum(axis=(1, 2)) > 0]
        if len(w) < 20:
            return None
        tap = int(round(dist_m / M_POR_TAP)) + TAP_OFFSET
        lo, hi = max(tap - 1, 0), min(tap + 2, w.shape[2])
        if hi <= lo:
            return None
        w = w - w.mean(axis=0, keepdims=True)                         # lo que se mueve
        x1, x2 = w[:, 0, lo:hi], w[:, 1, lo:hi]
        cruz = np.sum(x1 * np.conj(x2))
        den = np.sqrt(np.sum(np.abs(x1) ** 2) * np.sum(np.abs(x2) ** 2)) + 1e-12
        return float(np.degrees(np.angle(cruz))), float(np.abs(cruz) / den)

    def posicion(self, cir, tf, t_fin, dist_m):
        r = self.fase_y_coherencia(cir, tf, t_fin, dist_m)
        if r is None:
            return None
        fase, coh = r
        return {"dist_m": float(dist_m), "angulo_deg": self.cal.angulo(fase), "fase_deg": fase, "coherencia": coh}


# ------------------------------------------------------------------------------------------------------------------
def cargar(carpeta, ml_dir=None):
    ml_dir = ml_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml")
    if ml_dir not in sys.path:
        sys.path.insert(0, ml_dir)
    import construir_dataset as cd
    return cd.cargar_sesion(carpeta)


def trayectoria(carpeta, cal, ml_dir=None, paso=1):
    """Lista de puntos, uno por evaluacion del detector (10 por s): {t, dist_m, angulo_deg, coherencia, ok}."""
    cir, tf, det = cargar(carpeta, ml_dir)
    pr = PosicionRadar(cal)
    pts = []
    for n in range(0, len(det["t"]), paso):
        t = float(det["t"][n])
        d = float(det["dist"][n])
        p = pr.posicion(cir, tf, t, d) if (det["pres"][n] and np.isfinite(d)) else None
        pts.append({"t": t, "dist_m": d, "p": p})
    return pts


def fases_de_sesion(carpeta, ml_dir=None):
    """Fase media circular (grados) de una sesion con la persona delante, usando solo los puntos con coherencia alta."""
    pts = trayectoria(carpeta, Calibracion(), ml_dir, paso=5)
    f = [q["p"]["fase_deg"] for q in pts if q["p"] and q["p"]["coherencia"] > 0.8]
    if len(f) < 10:
        return None
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(f)))))), len(f)


# ------------------------------------------------------------------------------------------------------------------
def dibujar_base(fig=None, ax=None):
    """Radar de fondo (semicirculo, zona ciega y zona de desbloqueo). Con `ax` (ejes polares ya creados) lo dibuja ahi,
    por ejemplo dentro del panel unico de panel_vivo.py; sin `ax`, en una figura propia."""
    import matplotlib.pyplot as plt
    FONDO, ANILLO, TXT, TXT2, ACENTO = "#0a1424", "#24406a", "#9ab8e0", "#5f7fa8", "#2dd4bf"
    if ax is not None:
        fig = ax.figure
        ax.set_facecolor(FONDO)
    else:
        fig = fig or plt.figure(figsize=(9, 5.6), facecolor="#060d18", dpi=100)
        # el eje polar reserva un cuadrado entero y centra el semicirculo dentro: la linea base queda en la mitad del cuadrado menos R/2
        ax = fig.add_axes([0.1333, -0.1247, 0.7333, 1.1786], projection="polar", facecolor=FONDO)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)                     # positivo a la derecha
    ax.set_thetamin(-90); ax.set_thetamax(90)
    ax.set_rlim(0, R_MAX)
    th = np.linspace(-np.pi / 2, np.pi / 2, 240)
    # bandas alternas entre anillos (da profundidad) y anillos de distancia
    for i, r0 in enumerate(np.arange(0.0, R_MAX, 0.5)):
        if i % 2 == 0:
            ax.fill_between(th, r0, min(r0 + 0.5, R_MAX), color="#10223f", alpha=0.55, zorder=0, linewidth=0)
    ax.set_rticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_yticklabels([])
    for r in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):                  # distancias bajo la linea base, a los dos lados
        for lado in (-np.pi / 2, np.pi / 2):
            ax.annotate("%.1f%s" % (r, " m" if r == 3.5 else ""), xy=(lado, r), xytext=(0, -5), textcoords="offset points",
                        ha="center", va="top", fontsize=7.5, color=TXT2, family="monospace", annotation_clip=False)
    ang = [-90, -60, -30, 0, 30, 60, 90]
    ax.set_thetagrids(ang, labels=["L 90°", "L 60°", "L 30°", "0°", "R 30°", "R 60°", "R 90°"], fontsize=8.5, family="monospace")
    ax.tick_params(axis="x", labelcolor=TXT, pad=7)
    ax.grid(color=ANILLO, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["polar"].set_visible(False)
    # marcas de grado en el borde exterior (cada 10 grados; mas largas cada 30)
    for g in range(-90, 91, 10):
        t = np.radians(g); largo = 0.16 if g % 30 == 0 else 0.08
        ax.plot([t, t], [R_MAX - largo, R_MAX], color=TXT2, linewidth=0.9 if g % 30 == 0 else 0.6, zorder=2)
    ax.plot(th, np.full_like(th, R_MAX), color="#3b5f96", linewidth=1.6, zorder=2)
    # zona ciega y zona de desbloqueo
    ax.fill_between(th, 0, R_CIEGA, facecolor="#7f1d1d", alpha=0.45, hatch="////", edgecolor="#b91c1c", linewidth=0, zorder=1)
    ax.fill_between(th, R_CIEGA, R_UNLOCK, color=ACENTO, alpha=0.20, zorder=1, linewidth=0)
    ax.plot(th, np.full_like(th, R_UNLOCK), color=ACENTO, linewidth=1.6, linestyle=(0, (5, 3)), zorder=2)
    ax.text(np.radians(-58), R_UNLOCK + 0.10, "UNLOCK ZONE  1.5 m", color=ACENTO, fontsize=8.5, fontweight="bold", ha="center", family="monospace")
    ax.text(np.radians(0), R_CIEGA * 0.55, "BLIND", color="#fca5a5", fontsize=7, ha="center", va="center", family="monospace")
    # eje central (0 grados) y sensor en el origen
    ax.plot([0, 0], [0, R_MAX], color=TXT2, linewidth=0.7, linestyle=":", zorder=2)
    ax.plot([0], [0], marker="o", color="#e2ecff", markersize=9, markeredgecolor="#3b82f6", markeredgewidth=2.2, zorder=7, clip_on=False)
    ax.annotate("RADAR", xy=(0, 0), xytext=(0, -17), textcoords="offset points", color=TXT, fontsize=8, fontweight="bold", ha="center", va="top", family="monospace", annotation_clip=False)
    return fig, ax


def animar(carpeta, cal, gif=None, ml_dir=None, estela_s=5.0, velocidad=1.0):
    import matplotlib
    if gif:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    pts = trayectoria(carpeta, cal, ml_dir, paso=1)
    fig, ax = dibujar_base()
    estela, = ax.plot([], [], "-", color="#9af5b4", linewidth=1.2, alpha=0.6, zorder=3)
    punto, = ax.plot([], [], "o", color="#ffd24d", markersize=13, markeredgecolor="white", zorder=6)
    txt = fig.text(0.03, 0.96, "", color="#b8f5c8", fontsize=10, va="top", family="monospace")
    fig.text(0.03, 0.045, os.path.basename(os.path.normpath(carpeta)), color="#7fdc9a", fontsize=9, va="bottom")
    fig.text(0.97, 0.045, "" if cal.calibrada else "ANGULO SIN CALIBRAR", color="#ff8c42", fontsize=10, ha="right", va="bottom")
    t0 = pts[0]["t"]
    hist = []

    def actualizar(n):
        q = pts[n]
        p = q["p"]
        if p is not None and p["coherencia"] >= COH_MIN:
            hist.append((q["t"], np.radians(p["angulo_deg"]), p["dist_m"]))
            punto.set_data([np.radians(p["angulo_deg"])], [p["dist_m"]])
            estado = "EN ZONA" if p["dist_m"] <= R_UNLOCK else "fuera de zona"
            txt.set_text("t=%5.1f s   dist %.2f m   ang %+4.0f°   coh %.2f   %s" % (q["t"] - t0, p["dist_m"], p["angulo_deg"], p["coherencia"], estado))
        else:
            punto.set_data([], [])
            motivo = "sin presencia" if p is None else "coherencia baja (%.2f)" % p["coherencia"]
            txt.set_text("t=%5.1f s   %s" % (q["t"] - t0, motivo))
        h = [x for x in hist if q["t"] - x[0] <= estela_s]
        estela.set_data([x[1] for x in h], [x[2] for x in h])
        return punto, estela, txt

    paso = max(int(round(velocidad)), 1)
    cuadros = range(0, len(pts), paso)
    anim = FuncAnimation(fig, lambda i: actualizar(i), frames=cuadros, interval=100 / velocidad, blit=False, repeat=False)
    if gif:
        anim.save(gif, writer=PillowWriter(fps=10))
        print("guardado", gif)
    else:
        plt.show()


def calibrar(args):
    pares = []
    for s in args.calibrar:
        nombre, ang = s.rsplit(":", 1)
        ruta = os.path.join(args.carpeta, nombre)
        r = fases_de_sesion(ruta, args.ml)
        if r is None:
            print("  %-22s sin datos validos (coherencia > 0.8)" % nombre); continue
        print("  %-22s angulo real %+5.0f°   fase medida %+7.1f°   (%d puntos)" % (nombre, float(ang), r[0], r[1]))
        pares.append((float(ang), r[0]))
    if len(pares) < 3:
        sys.exit("Hacen falta al menos 3 angulos distintos con datos validos.")
    cal, rms = Calibracion.ajustar(pares)
    print("\nOffset %.1f°, k %.1f (d/lambda = %.2f), error RMS de la fase %.1f°" % (cal.offset_deg, cal.k, abs(cal.k) / 360.0, rms))
    print("Si k sale muy distinto de +-180 (d = media longitud de onda) o el error RMS es grande (> 20°), la fase no es un buen angulo.")
    if args.guardar_cal:
        cal.guardar(args.guardar_cal); print("Calibracion guardada en", args.guardar_cal)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sesion", nargs="?")
    ap.add_argument("--cal"); ap.add_argument("--gif"); ap.add_argument("--ml")
    ap.add_argument("--velocidad", type=float, default=1.0)
    ap.add_argument("--calibrar", nargs="+", metavar="SESION:ANGULO")
    ap.add_argument("--carpeta", default="."); ap.add_argument("--guardar-cal")
    a = ap.parse_args()
    if a.calibrar:
        return calibrar(a)
    if not a.sesion:
        ap.error("indica la carpeta de la sesion")
    cal = Calibracion.cargar(a.cal) if a.cal else Calibracion()          # sin --cal: calibracion incluida
    animar(a.sesion, cal, a.gif, a.ml, velocidad=a.velocidad)


if __name__ == "__main__":
    main()
