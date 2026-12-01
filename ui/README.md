# Guía de ejecución en vivo: UWB + clasificador inside/outside

Esta guía explica cómo poner en marcha el sistema completo: la captura de datos desde la placa UWB, el servidor de la interfaz con el modelo de clasificación y la visualización en el navegador.

Se necesitan **dos terminales** abiertas a la vez y un navegador.

## Resumen

| Paso | Dónde | Qué hace |
|------|-------|----------|
| 1 | Terminal 1 | Captura los datos CIR de la placa por el puerto serie |
| 2 | Terminal 2 | Arranca el servidor de la UI con el modelo Random Forest |
| 3 | Navegador | Muestra la clase, la probabilidad, la distancia y el ángulo |

---

## 1. Terminal 1: captura

```bash
cd C:\Users\AriannaCornejoDíaz\Desktop\UWB_judith\uwb-ml\placa\UWB_proyecto_v4\codigo_radar
python main.py COM3 noplot
```

> El argumento `noplot` evita abrir la ventana de gráficas de la captura. Quítalo si quieres verla.

### Salida esperada

```text
Port:COM3   Timestamp:True   IPC:False   CIR save:True ...
CIR directory: ...\codigo_radar\cir_AAMMDD_HHMMSS
Serial port configured
[CIR] ntf_gid09_oid0A_00001.bin (1034 bytes) [seq=1 rx=1 ...]
```

### Estados de presencia

- **Hay presencia:** aparece `Presence Detected! presence_distance : 720cm` y las líneas `[CIR]` terminan con `[radar dist=720 cm AoA=26 deg]`.
- **No hay nadie:** aparece `Presence Lost...`.

> Si ves `Fail to open COM3`, la placa no está conectada o hay otro programa usando el puerto.

---

## 2. Terminal 2: servidor de la UI

Abre una terminal **nueva** (deja la primera funcionando):

```bash
cd C:\Users\AriannaCornejoDíaz\Desktop\UWB_judith\uwb-ml
python ui\server.py --source live --model results_synthetic\rf\model.joblib --live placa\UWB_proyecto_v4\codigo_radar
```

### Salida esperada

Los avisos de `sklearn` (`InconsistentVersionWarning`) son normales.

```text
INFO:     Started server process [...]
InconsistentVersionWarning ...
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Al abrir el navegador se añaden estas líneas:

```text
INFO:     127.0.0.1:xxxxx - "GET /config HTTP/1.1" 200 OK
INFO:     127.0.0.1:xxxxx - "WebSocket /ws" [accepted]
INFO:     connection open
```

---

## 3. Navegador

Abre <http://127.0.0.1:8000>.

- Durante los primeros ~6 s se muestra `warming_up`.
- Después aparece la clase (`inside` u `outside`) junto con su probabilidad.
- La distancia y el ángulo solo se muestran con `Presence Detected`; sin presencia aparece "Sin medida".
- El punto del radar se calcula en el PC con cada trama (distancia del detector de presencia y ángulo por la fase entre antenas, `uwb\position.py`) y se mueve de forma continua. Si `live.csv` no trae esas columnas (captura antigua), usa la última notificación de la placa y se queda quieto entre notificaciones.
- El ángulo del PC necesita calibración. Graba unos minutos con alguien moviéndose y ejecuta `python -m uwb.calibrate_pdoa placa\UWB_proyecto_v4\codigo_radar\cir_AAMMDD_HHMMSS\live.csv`. Guarda `uwb\pdoa_calibration.json`; reinicia el servidor.

---

## Errores típicos

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `Fail to open COM3` (Terminal 1) | La placa no está conectada o el puerto está ocupado | Conecta la placa y cierra cualquier programa que use `COM3` |
| `error 10048` (Terminal 2) | El puerto 8000 sigue ocupado | Cierra el servidor anterior o añade `--port 8001` |
| Página en blanco o sin datos | La captura no está generando datos | Comprueba que la Terminal 1 sigue mostrando líneas `[CIR]` |