"""Resta de fondo y troceado en ventanas."""
from __future__ import annotations


def remove_clutter(window):
    """Quita lo que no cambia dentro de la ventana.

    El programa de captura ya resta el fondo con su filtro adaptativo (clutter.py), que
    deja a propósito el eco de una persona quieta. Aquí se resta además la media de la
    ventana, para que las características midan solo lo que varía en esos segundos
    (andar, respirar) y no el resto que haya dejado el filtro.
    """
    return window - window.mean(axis=0)


def sliding_windows(n_frames, frame_rate, window_s, hop_s):
    """Genera los slices (inicio, fin) de cada ventana sobre n_frames tramas."""
    size = int(round(window_s * frame_rate))
    hop = max(1, int(round(hop_s * frame_rate)))
    for start in range(0, n_frames - size + 1, hop):
        yield start, start + size
