"""Constantes compartidas por el lector, el simulador, las características y los modelos.

Salen del programa de captura del grupo de la placa (placa/v3, octubre de 2026).
Ese programa guarda por grabación una carpeta cir_AAMMDD_HHMMSS/ con ml_dataset.csv,
que es lo que lee este proyecto.
"""

# Formato de ml_dataset.csv. Cada notificación trae un bloque de 120 muestras por antena
# de recepción. El programa de captura quita el fondo (clutter removal) y descarta las
# SAMPLE_OFFSET primeras muestras, así que el tap 0 del CSV es la distancia 0 m.
BLOCK_SAMPLES = 120   # muestras por antena en cada notificación
SAMPLE_OFFSET = 6     # muestras descartadas al principio (SAMPLE_OFFSET en su config.py)
N_TAPS = BLOCK_SAMPLES - SAMPLE_OFFSET   # taps por antena en el CSV (114)
CIR_RX = 1            # antena que se usa: 1 = columnas rx1_*, 2 = rx2_*

# Geometría del CIR
ZERO_TAP = 0          # el CSV ya empieza en la distancia cero
TAP_M = 0.15          # 1 tap = 15 cm de distancia radar (METERS_PER_SAMPLE en su config.py)

# Radio
C = 299_792_458.0
FC_HZ = 7.9872e9      # portadora, canal 9 (CHANNEL_NUMBER = 0x09 en el programa de captura)
WAVELENGTH_M = C / FC_HZ

# Captura
FRAME_RATE_HZ = 20.0  # una notificación cada 50 ms. El lector la recalcula con time_epoch
MAX_GAP_S = 0.5       # un hueco mayor entre filas parte la grabación en tramos

# Ventanas de análisis
WINDOW_S = 6.0        # duración de cada ventana
HOP_S = 1.0           # salto entre ventanas consecutivas

# Los primeros centímetros quedan tapados por el acoplamiento entre antenas.
# El detector de la placa empieza a 50 cm (distance_min). Revisar con datos de sala vacía
MIN_RANGE_M = 0.45

# Franjas de distancia (m) para las características cuando no se da la distancia a la pared.
# Con la placa siempre en el mismo sitio, el modelo aprende en qué franjas está la sala
DISTANCE_BANDS_M = [0.45, 1.0, 2.0, 3.0, 4.0, 6.0, 9.0]

# Banda de respiración en reposo
BREATH_BAND_HZ = (0.1, 0.6)

# "outside" = no hay nadie dentro: sala vacía o persona fuera
CLASSES = ["inside", "outside"]
POSITIVE = "inside"

# Etiquetas que pueden venir en la columna scenario del CSV y su clase.
# Se graba con: python main.py scenario=dentro. Si scenario lleva más palabras separadas
# por "_" (dentro_quieto), se usa la primera para la clase
LABEL_MAP = {
    "dentro": "inside",
    "inside": "inside",
    "fuera": "outside",
    "outside": "outside",
    "vacia": "outside",
    "vacía": "outside",
    "empty": "outside",
}


# Tabla de características que entrega el grupo de la placa (dataset_total.csv, construida con
# su ml/construir_dataset.py). Radar en la puerta mirando hacia fuera, detectando de 0,5 a 3,6 m.
#   inside  = FUERA_ZONA: fuera de la puerta, en el rango (a menos de UNLOCK_ZONE_M)
#   outside = FUERA_NO_ZONA_O_NADIE (más lejos o nadie) y DENTRO (dentro de la habitación)
# DUDOSO (3 s alrededor de cada cambio de etiqueta) no se usa.
UNLOCK_ZONE_M = 1.5
BOARD_LABEL_MAP = {
    "FUERA_ZONA": "inside",
    "FUERA_NO_ZONA_O_NADIE": "outside",
    "DENTRO": "outside",
}
BOARD_IGNORE = {"DUDOSO"}


def label_class(raw_label):
    """Clase de una etiqueta de scenario, o None si no se reconoce."""
    raw = raw_label.strip().lower()
    return LABEL_MAP.get(raw) or LABEL_MAP.get(raw.split("_")[0])


# Actividad a partir de lo que va detrás de "_" en scenario (dentro_quieto -> still)
ACTIVITY_MAP = {
    "andando": "walking",
    "walking": "walking",
    "quieto": "still",
    "quieta": "still",
    "still": "still",
}


def label_activity(raw_label):
    """Actividad de una etiqueta de scenario: walking, still, none (sala vacía) o "" si no se sabe."""
    parts = raw_label.strip().lower().split("_")
    if parts[0] in ("vacia", "vacía", "empty"):
        return "none"
    return next((ACTIVITY_MAP[p] for p in parts[1:] if p in ACTIVITY_MAP), "")


def tap_to_m(tap):
    return (tap - ZERO_TAP) * TAP_M


def m_to_tap(dist_m):
    tap = int(round(ZERO_TAP + dist_m / TAP_M))
    return min(max(tap, 0), N_TAPS - 1)
