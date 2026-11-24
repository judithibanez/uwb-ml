"""Características por ventana a partir del CIR complejo.

Hay dos juegos de características, según se conozca o no la distancia a la pared del fondo:

- Con room_depth_m: todo respecto a la pared, para que el modelo sirva en salas de
  distinto tamaño. Zona "in": de MIN_RANGE_M a la pared. Zona "out": más allá.
- Sin room_depth_m: distancias absolutas a la placa y variación por franjas de
  distancia (DISTANCE_BANDS_M). Sirve si se graba siempre en la misma sala con la placa
  en el mismo sitio: el modelo aprende solo dónde termina la sala.

Todas las potencias se expresan respecto al suelo de ruido.
"""
from __future__ import annotations

import numpy as np

from .config import BREATH_BAND_HZ, DISTANCE_BANDS_M, MIN_RANGE_M, N_TAPS, m_to_tap, tap_to_m
from .preprocess import remove_clutter

EPS = 1e-12


def _db(x):
    return 10 * np.log10(x + EPS)


def _zone(maps, lo, hi, prefix):
    """Características de los taps [lo, hi). Devuelve también el tap de máxima variación."""
    power, diff, slow, fast = maps["power"], maps["diff"], maps["slow"], maps["fast"]
    peak = lo + int(np.argmax(power[lo:hi]))
    return {
        f"{prefix}_peak_db": float(_db(power[peak] / maps["floor"])),
        f"{prefix}_mean_db": float(_db(power[lo:hi].mean() / maps["floor"])),
        # Movimiento lento (respiración) y rápido (andar), cada uno sobre su propio ruido
        f"{prefix}_slow_peak_db": float(_db(slow[lo:hi].max() / maps["slow_floor"])),
        f"{prefix}_fast_peak_db": float(_db(fast[lo:hi].max() / maps["fast_floor"])),
        # ~2 si es ruido, mucho menor si el cambio es lento
        f"{prefix}_diff_ratio": float(diff[peak] / (power[peak] + EPS)),
        f"{prefix}_breath_frac": float(slow[peak] / (slow[peak] + fast[peak] + EPS)),
    }, peak


def _variation_maps(window, frame_rate, first):
    """Variación temporal por tap tras restar el fondo, total, lenta y rápida, y sus suelos de ruido."""
    x = remove_clutter(window)

    # Espectro a lo largo del tiempo de cada tap, separado en banda lenta y rápida
    spectrum = np.abs(np.fft.fft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    freqs = np.abs(np.fft.fftfreq(len(x), 1 / frame_rate))
    slow_band = (freqs >= BREATH_BAND_HZ[0]) & (freqs <= BREATH_BAND_HZ[1])
    maps = {
        "power": np.mean(np.abs(x) ** 2, axis=0),                 # variación temporal por tap
        "diff": np.mean(np.abs(np.diff(x, axis=0)) ** 2, axis=0),  # cambio entre tramas seguidas
        "slow": spectrum[slow_band].sum(axis=0),
        "fast": spectrum[freqs > BREATH_BAND_HZ[1]].sum(axis=0),
    }
    maps["floor"] = float(np.median(maps["power"][first:])) + EPS
    maps["slow_floor"] = float(np.median(maps["slow"][first:])) + EPS
    maps["fast_floor"] = float(np.median(maps["fast"][first:])) + EPS
    return maps


def _spread(power, floor, first):
    """Centroide y anchura (m) de la variación que sobresale del ruido a partir de first."""
    excess = np.clip(power[first:] - floor, 0, None)
    dist = tap_to_m(np.arange(first, N_TAPS))
    weight = excess.sum() + EPS
    centroid = float((excess * dist).sum() / weight)
    return centroid, float(np.sqrt((excess * (dist - centroid) ** 2).sum() / weight))


def extract_features(window, frame_rate, room_depth_m=None):
    """window: CIR complejo [tramas, N_TAPS] tal como viene en ml_dataset.csv. Devuelve un dict de floats.

    room_depth_m None o NaN: características absolutas (ver el docstring del módulo).
    """
    first = m_to_tap(MIN_RANGE_M)
    maps = _variation_maps(window, frame_rate, first)
    if room_depth_m is None or not np.isfinite(room_depth_m):
        return _absolute_features(maps, first)
    return _wall_features(maps, first, room_depth_m)


def _absolute_features(maps, first):
    power, slow, floor = maps["power"], maps["slow"], maps["floor"]
    feats, peak = _zone(maps, first, N_TAPS, "all")
    edges = [m_to_tap(m) for m in DISTANCE_BANDS_M] + [N_TAPS]
    for (lo_m, hi_m), lo, hi in zip(zip(DISTANCE_BANDS_M, DISTANCE_BANDS_M[1:] + [None]), edges, edges[1:]):
        name = f"band_{lo_m:g}_{hi_m:g}m" if hi_m else f"band_{lo_m:g}m_plus"
        hi = max(hi, lo + 1)
        feats[f"{name}_db"] = float(_db(power[lo:hi].mean() / floor))
        feats[f"{name}_slow_db"] = float(_db(slow[lo:hi].max() / maps["slow_floor"]))
    feats["peak_m"] = float(tap_to_m(peak))
    feats["centroid_m"], feats["spread_m"] = _spread(power, floor, first)
    return feats


def _wall_features(maps, first, room_depth_m):
    power, floor = maps["power"], maps["floor"]
    edge = min(max(m_to_tap(room_depth_m), first + 1), N_TAPS - 1)

    feats, peak_in = _zone(maps, first, edge, "in")
    out, peak_out = _zone(maps, edge, N_TAPS, "out")
    feats.update(out)

    mid = max((first + edge) // 2, first + 1)
    feats["in_near_db"] = float(_db(power[first:mid].mean() / floor))
    feats["in_far_db"] = float(_db(power[min(mid, edge - 1):edge].mean() / floor))
    feats["out_near_db"] = float(_db(power[edge:min(edge + 10, N_TAPS)].mean() / floor))
    feats["in_minus_out_db"] = feats["in_peak_db"] - feats["out_peak_db"]
    feats["in_minus_out_slow_db"] = feats["in_slow_peak_db"] - feats["out_slow_peak_db"]

    # Dónde está la variación respecto a la pared (negativo = dentro)
    peak = peak_in if power[peak_in] >= power[peak_out] else peak_out
    feats["peak_rel_wall_m"] = float(tap_to_m(peak) - room_depth_m)
    centroid, feats["spread_m"] = _spread(power, floor, first)
    feats["centroid_rel_wall_m"] = centroid - room_depth_m
    return feats
