"""Inferencia en tiempo real: recibe tramas de una en una y devuelve la clase."""
from __future__ import annotations

from collections import deque

import joblib
import numpy as np
import pandas as pd

from .config import BLOCK_SAMPLES, CIR_RX, FRAME_RATE_HZ, HOP_S, N_TAPS, POSITIVE, SAMPLE_OFFSET, WINDOW_S
from .features import extract_features


class PresenceDetector:
    """Uso: detector.push(trama) con cada CIR nuevo; devuelve None o (clase, p_inside).

    La trama tiene que ser el CIR ya sin fondo, como el que escribe el programa de
    captura en ml_dataset.csv (en directo, st.live_last_clean). Puede ser:
      - N_TAPS taps complejos de una antena (ya sin las SAMPLE_OFFSET primeras muestras);
      - BLOCK_SAMPLES muestras de una antena: se descartan las SAMPLE_OFFSET primeras;
      - una matriz [antenas, N_TAPS o BLOCK_SAMPLES]: se usa la antena con la que se entrenó.
    La clase es "inside" (hay alguien dentro) u "outside" (no hay nadie dentro).

    room_depth_m solo hace falta si el modelo se entrenó con la distancia a la pared.
    """

    def __init__(self, model_path, room_depth_m=None, frame_rate=FRAME_RATE_HZ):
        bundle = joblib.load(model_path)
        if bundle.get("source") == "board_table":
            raise ValueError("Este modelo se entrenó con la tabla de rasgos de la placa (dataset_total.csv), no con "
                             "el CIR: en directo hay que calcular los rasgos con su ml/construir_dataset.py")
        if bundle.get("use_depth", True) and room_depth_m is None:
            raise ValueError("Este modelo se entrenó con la distancia a la pared: hay que pasar room_depth_m")
        self.model = bundle["model"]
        self.columns = bundle["features"]
        self.rx = bundle.get("cir_rx", CIR_RX)
        window_s, hop_s = bundle.get("window_s", WINDOW_S), bundle.get("hop_s", HOP_S)
        self.room_depth_m = room_depth_m if bundle.get("use_depth", True) else None
        self.frame_rate = frame_rate
        self.buffer = deque(maxlen=int(round(window_s * frame_rate)))
        self.hop = max(1, int(round(hop_s * frame_rate)))
        self.since_last = 0

    def push(self, frame):
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = frame[self.rx - 1]
        if frame.shape == (BLOCK_SAMPLES,):
            frame = frame[SAMPLE_OFFSET:]
        if frame.shape != (N_TAPS,):
            raise ValueError(f"Cada trama debe tener {N_TAPS} o {BLOCK_SAMPLES} taps complejos, no {frame.shape}")
        self.buffer.append(frame)
        self.since_last += 1
        if len(self.buffer) < self.buffer.maxlen or self.since_last < self.hop:
            return None
        self.since_last = 0

        feats = extract_features(np.array(self.buffer), self.frame_rate, self.room_depth_m)
        X = pd.DataFrame([feats])[self.columns]
        label = self.model.predict(X)[0]
        p_inside = float("nan")
        if hasattr(self.model, "predict_proba"):
            p_inside = float(self.model.predict_proba(X)[0, list(self.model.classes_).index(POSITIVE)])
        return str(label), p_inside

    def reset(self):
        """Vacía la ventana, por ejemplo si se pierden tramas o se reinicia el filtro de fondo."""
        self.buffer.clear()
        self.since_last = 0
