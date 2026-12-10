# Contrato de datos de la interfaz

La interfaz solo conoce este formato. No importa nada de `uwb\` ni de `placa\`.
Cada fuente (simulación, CSV + modelo, placa en vivo) debe emitir eventos JSON así:

```json
{"t": 1731999999.5, "label": "inside", "p_positive": 0.93,
 "dist_cm": 120, "aoa_deg": -15, "board_present": true,
 "unlock": true, "source": "sim"}
```

| Campo | Tipo | Notas |
|---|---|---|
| `t` | número | segundos epoch |
| `label` | texto | clase libre; la UI no asume cuáles hay |
| `p_positive` | número o null | probabilidad de la clase positiva |
| `dist_cm` | número o null | distancia; en `live` la calcula el PC con cada trama (si no, la de la placa) |
| `aoa_deg` | número o null | ángulo (positivo = derecha); en `live` sale de la fase entre antenas, suavizado; null si no hay medida |
| `board_present` | bool o null | detector propio de la placa |
| `unlock` | bool | decidido por quien emite, no por la UI |
| `source` | texto | `sim`, `csv`, `live`... |

Los rangos y la clase positiva están en `ui\config.json`.

## Fuente `tiempo_real` (modelo actual)

`ui/sources/tiempo_real_adapter.py` traduce cada fila de `cir_*/tiempo_real.csv`, que escribe `tiempo_real.py en-vivo`:

| Campo | De dónde sale |
|---|---|
| `t` | `t_epoch`: hora de la decisión (una cada 0,5 s) |
| `label` | `estado`: INSIDE → `inside`, OUTSIDE → `outside`, SIN DATOS → `sin_datos` |
| `p_positive` | `p_inside` |
| `dist_cm`, `aoa_deg` | `placa_dist_cm`, `placa_aoa_deg`: la última notificación de presencia de la placa, que vale hasta «Presence Lost»; null si no hay |
| `board_present` | `placa_presencia` |
| `unlock` | `label == positive_label` y `dist_cm <= unlock_radius_m` × 100 |
| `source` | `tiempo_real` |

Con el modelo actual, `inside` = persona fuera, en la zona de la puerta (FUERA_ZONA); `outside` = fuera de la zona, nadie, o dentro de la habitación.
