"""Simulador de CIR de radar UWB con la forma de los datos de la placa.

Escribe una carpeta por grabación con un ml_dataset.csv igual al del programa de
captura (placa/v3), así el resto del código no distingue entre datos simulados
y reales. Sirve para probar el código, no para estimar la precisión real: la atenuación
de la pared y el eco de la persona son inventados. El acoplamiento y el ruido se
aproximaron con las primeras grabaciones de la placa (8 de octubre de 2026).

Como el programa de captura, simula las dos antenas, quita el fondo con una versión
resumida de su filtro (clutter_filter), descarta las notificaciones de calentamiento
y las SAMPLE_OFFSET primeras muestras.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from uwb.config import BLOCK_SAMPLES, FRAME_RATE_HZ, SAMPLE_OFFSET, TAP_M, WAVELENGTH_M
from uwb.dataset import ML_FILE, save_ml_csv, write_metadata

PULSE_SIGMA_TAPS = 1.0     # pulso de 2 ns muestreado a 1 ns
COUPLING_AMP = 27000.0     # pico de acoplamiento medido en las primeras grabaciones
NOISE_SIGMA = 4.0          # por componente I/Q y por trama, medido en los taps lejanos
PERSON_AMP_1M = 400.0      # eco de una persona en movimiento a 1 m
BREATH_RCS_DB = -16.4      # pecho respirando frente a cuerpo en movimiento (nota de NXP)
DRIFT_STEP = 2e-4          # deriva del acoplamiento por trama (amplitud y fase)
ANTENNA_SPACING_M = 0.0187 # separación entre antenas RX (~media longitud de onda), para la fase entre ellas

# Filtro de fondo del programa de captura (su config.py)
WARMUP_FRAMES = 32
CLUTTER_ALPHA = 0.999
CLUTTER_LEAK = 0.0002
GATE_K = 3.0
SMOOTH_BETA = 0.03
GATE_KS = 4.0
SIGMA_MIN = 0.5
SIGMA_RATE = 0.02

# Detector de presencia de la placa (su config.py)
CHIP_RANGE_M = (0.5, 8.0)


@dataclass
class Room:
    room_id: str
    depth_m: float          # distancia de la placa a la pared del fondo
    wall_loss_db: float     # pérdida de ida y vuelta al atravesar la pared
    static: np.ndarray      # ecos fijos de paredes y muebles, complejo [BLOCK_SAMPLES]
    coupling: np.ndarray    # acoplamiento TX-RX, complejo [BLOCK_SAMPLES]
    rx2_gain: complex       # la segunda antena ve casi lo mismo que la primera


def _pulse(dist_m):
    """Pulso gaussiano a dist_m metros de la placa, sobre las muestras en bruto. Acepta escalar o vector."""
    samples = np.arange(BLOCK_SAMPLES)
    center = SAMPLE_OFFSET + np.atleast_1d(dist_m)[:, None] / TAP_M
    return np.exp(-0.5 * ((samples[None, :] - center) / PULSE_SIGMA_TAPS) ** 2)


def _phase(rng, size=None):
    return np.exp(1j * rng.uniform(0, 2 * np.pi, size))


def make_room(rng, room_id):
    depth = rng.uniform(3.0, 6.0)
    samples = np.arange(BLOCK_SAMPLES)

    # Pico principal en la distancia cero y los rebotes cercanos que se veían en las primeras grabaciones
    tail = np.where(samples >= SAMPLE_OFFSET, np.exp(-(samples - SAMPLE_OFFSET) / 8.0), 0.0)
    coupling = (
        COUPLING_AMP * _pulse(0.0)[0] * _phase(rng)
        + 0.6 * COUPLING_AMP * _pulse(3 * TAP_M)[0] * _phase(rng)
        + 0.3 * COUPLING_AMP * _pulse(7 * TAP_M)[0] * _phase(rng)
        + 0.05 * COUPLING_AMP * tail * _phase(rng, BLOCK_SAMPLES)
    )

    static = 3000.0 / depth**2 * _pulse(depth)[0] * _phase(rng)
    for dist in rng.uniform(0.5, 12.0, size=6):
        amp = rng.uniform(100, 1500) / max(dist, 1.0)
        static = static + amp * _pulse(dist)[0] * _phase(rng)

    gain = rng.uniform(0.95, 1.0) * np.exp(1j * rng.uniform(-0.1, 0.1))
    return Room(room_id, depth, rng.uniform(6.0, 16.0), static, coupling, gain)


def _walk(rng, n, frame_rate, lo, hi):
    """Trayectoria radial de alguien andando entre lo y hi metros."""
    dist = np.empty(n)
    pos = rng.uniform(lo, hi)
    speed = 0.0
    for i in range(n):
        if i % int(2 * frame_rate) == 0:
            speed = rng.choice([-1, 1]) * rng.uniform(0.3, 1.2)
        pos += speed / frame_rate
        if pos < lo or pos > hi:
            speed = -speed
            pos = min(max(pos, lo), hi)
        dist[i] = pos
    return dist


def _smooth_gain(rng, n, frame_rate):
    """Fluctuación lenta de la sección radar del cuerpo al moverse."""
    kernel = np.ones(int(frame_rate)) / int(frame_rate)
    return np.exp(0.5 * np.convolve(rng.normal(size=n), kernel, mode="same") * np.sqrt(frame_rate))


def _noise(rng, n):
    return NOISE_SIGMA * (rng.normal(size=(n, BLOCK_SAMPLES)) + 1j * rng.normal(size=(n, BLOCK_SAMPLES)))


def clutter_filter(raw, warmup=WARMUP_FRAMES):
    """Versión resumida del ClutterFilter de placa/v3/clutter.py, para una antena.

    raw: CIR complejo [tramas, muestras]. La referencia inicial es la media de las primeras
    `warmup` tramas; después cada trama se alinea en ganancia y fase con la referencia, se le
    resta, y la referencia se adapta despacio solo en los taps sin eco, para no absorber a
    una persona quieta. Devuelve el residuo de las tramas después del calentamiento.
    """
    ref = raw[:warmup].mean(axis=0)
    sigma = np.maximum(np.sqrt(np.mean(np.abs(raw[:warmup] - ref) ** 2, axis=0)), SIGMA_MIN)
    smooth = np.zeros_like(ref)
    sm_gain = np.sqrt(SMOOTH_BETA / (2.0 - SMOOTH_BETA))
    mask = np.ones(len(ref), dtype=bool)
    out = np.empty((len(raw) - warmup, len(ref)), dtype=complex)
    for k in range(warmup, len(raw)):
        cur = raw[k]
        r = ref[mask] if mask.sum() >= 4 else ref
        c = cur[mask] if mask.sum() >= 4 else cur
        gain = np.vdot(r, c) / (np.vdot(r, r).real + 1e-9)
        if 0.5 < abs(gain) < 2.0:
            cur = cur / gain
        resid = cur - ref
        smooth = smooth + SMOOTH_BETA * (resid - smooth)
        echo = (np.abs(resid) > GATE_K * sigma) | (np.abs(smooth) > GATE_KS * sm_gain * sigma)
        ref = ref + np.where(echo, CLUTTER_LEAK, 1.0 - CLUTTER_ALPHA) * (cur - ref)
        s2 = np.where(echo, sigma**2, (1 - SIGMA_RATE) * sigma**2 + SIGMA_RATE * np.abs(resid) ** 2)
        sigma = np.maximum(np.sqrt(s2), SIGMA_MIN)
        mask = ~echo
        out[k - warmup] = resid
    return out


def _chip_detector(rng, position, activity, dist, angle_deg):
    """Lo que diría el detector de presencia de la placa: presencia, distancia (cm) y ángulo (grados)."""
    n = len(dist)
    if position == "none":
        present = rng.random(n) < 0.02                        # alguna falsa alarma suelta
    else:
        p_detect = 0.95 if activity == "walking" else 0.5
        in_range = (dist >= CHIP_RANGE_M[0]) & (dist <= CHIP_RANGE_M[1])
        present = in_range & (rng.random(n) < p_detect)
    dist_cm = np.where(present, 100 * dist + rng.normal(0, 10, n), np.nan)
    aoa = np.where(present, angle_deg + rng.normal(0, 5, n), np.nan)
    return {"presence": present, "dist_cm": dist_cm, "aoa_deg": aoa}


def simulate_session(room, position, activity, duration_s, rng, frame_rate=FRAME_RATE_HZ):
    """Devuelve el CIR sin fondo de las dos antenas [tramas, N_TAPS] y lo que diría el detector de la placa.

    position: "none" (sala vacía), "inside" u "outside". activity: "walking" o "still"
    (se ignora si none). Se simulan WARMUP_FRAMES tramas más, que el filtro de fondo descarta.
    """
    n = int(duration_s * frame_rate) + WARMUP_FRAMES
    t = np.arange(n) / frame_rate

    drift = (1 + np.cumsum(rng.normal(0, DRIFT_STEP, n))) * np.exp(
        1j * np.cumsum(rng.normal(0, DRIFT_STEP, n))
    )
    clean = room.coupling[None, :] * drift[:, None] + room.static[None, :]
    clean2 = room.rx2_gain * clean
    dist = np.full(n, np.nan)
    angle = rng.uniform(-60, 60)

    if position != "none":
        if position == "inside":
            lo, hi, wall = 0.6, room.depth_m - 0.3, 1.0
        else:
            lo, hi, wall = room.depth_m + 0.3, room.depth_m + 3.0, 10 ** (-room.wall_loss_db / 20)

        if activity == "walking":
            dist = _walk(rng, n, frame_rate, lo, hi)
            amp = PERSON_AMP_1M * _smooth_gain(rng, n, frame_rate)
        else:
            breath = rng.uniform(2e-3, 6e-3) * np.sin(2 * np.pi * rng.uniform(0.2, 0.35) * t)
            sway = np.cumsum(rng.normal(0, 1e-4, n))
            dist = rng.uniform(lo, hi) + breath + sway
            amp = PERSON_AMP_1M * 10 ** (BREATH_RCS_DB / 20) * np.ones(n)

        # Eco directo más un rebote más débil y más largo (multicamino)
        rx2_shift = np.exp(-1j * 2 * np.pi * ANTENNA_SPACING_M * np.sin(np.radians(angle)) / WAVELENGTH_M)
        for extra_m, gain in [(0.0, 1.0), (rng.uniform(0.5, 2.0), 0.3)]:
            path = dist + extra_m
            echo = (wall * gain * amp / path**2 * np.exp(-1j * 4 * np.pi * path / WAVELENGTH_M))[:, None] * _pulse(path)
            clean = clean + echo
            clean2 = clean2 + rx2_shift * echo

    rx = [clutter_filter(c + _noise(rng, n))[:, SAMPLE_OFFSET:].astype(np.complex64) for c in (clean, clean2)]
    chip = _chip_detector(rng, position, activity, dist[WARMUP_FRAMES:], angle)
    return rx, chip


# (dónde está la persona, qué hace, etiqueta de scenario que se pasaría al programa de captura)
SCENARIOS = [
    ("none", "none", "vacia"),
    ("inside", "walking", "dentro_andando"),
    ("inside", "still", "dentro_quieto"),
    ("outside", "walking", "fuera_andando"),
    ("outside", "still", "fuera_quieto"),
]


def generate_dataset(out_dir, n_rooms=1, reps=6, duration_s=30.0, seed=0, metadata=False):
    """Genera una carpeta con ml_dataset.csv por sala, escenario y repetición.

    Con metadata=True escribe además sesiones.csv con la sala y la distancia a la pared.
    Sin él, es como grabar siempre en la misma sala sin medir la distancia (n_rooms=1).
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 10, 1, 10, 0, 0)
    rows = []
    for r in range(n_rooms):
        room = make_room(rng, f"room{r}")
        for position, activity, raw_label in SCENARIOS:
            for rep in range(reps):
                session = f"{room.room_id}_{raw_label}_{rep}"
                rx, chip = simulate_session(room, position, activity, duration_s, rng)
                n = len(rx[0])
                times = start.timestamp() + (WARMUP_FRAMES + np.arange(n)) / FRAME_RATE_HZ \
                    + rng.normal(0, 0.003, n)
                idx = WARMUP_FRAMES + np.arange(n)
                save_ml_csv(out_dir / session / ML_FILE, session, raw_label, rx, times, idx, chip)
                start += timedelta(minutes=5)
                rows.append({
                    "file": f"{session}/{ML_FILE}",
                    "room": room.room_id,
                    "person": "none" if position == "none" else "sim",
                    "activity": activity,
                    "room_depth_m": round(room.depth_m, 2),
                })
    if metadata:
        write_metadata(out_dir, rows)
    return len(rows)
