# Guía de ejecución en vivo: UWB + clasificador inside/outside

Esta guía explica cómo poner en marcha el sistema completo: la captura de datos desde la placa UWB con el modelo, el servidor de la interfaz y la visualización en el navegador.

Se necesitan **dos terminales** abiertas a la vez y un navegador. Todos los comandos se escriben desde la carpeta del proyecto (`uwb-ml`).

## Con el modelo actual (`--source tiempo_real`)

El modelo es el Random Forest entrenado con la tabla de la placa (`results/total_desarrollo/rf/model.joblib`). Lo ejecuta `tiempo_real.py` con las dos antenas mientras captura. La interfaz no calcula nada: lee las decisiones que va escribiendo en `cir_*/tiempo_real.csv`.

| Paso | Dónde | Qué hace |
|------|-------|----------|
| 1 | Terminal 1 | Captura de la placa + modelo (`tiempo_real.py`) |
| 2 | Terminal 2 | Servidor de la UI, que lee las decisiones |
| 3 | Navegador | Muestra la clase, la probabilidad, la distancia, el ángulo y la puerta |

### Instalación (una vez)

```bash
py -m pip install -r requirements.txt          # Windows
.venv/bin/python -m pip install -r requirements.txt   # Mac
```

Instala también `fastapi` y `uvicorn`, que son los que hacen falta para el servidor.

### 1. Terminal 1: captura con el modelo

Windows (cambiad `COM10` por vuestro puerto):

```bat
py tiempo_real.py en-vivo COM10 noplot
```

Mac (el puerto sale con `.venv/bin/python -m serial.tools.list_ports`):

```bash
.venv/bin/python tiempo_real.py en-vivo /dev/cu.usbmodem1101 noplot
```

- `noplot` no abre las ventanas de `main.py`. **En el Mac es obligatorio**: con ventanas, Python se cae a los ~9 s. En Windows se puede quitar para ver también sus gráficas.
- Con `noplot` no hay ventana donde pulsar `b` para capturar el fondo. El filtro de fondo de la placa lo aprende solo en los primeros segundos, así que **arrancad con la zona vacía** y no os pongáis delante hasta que salgan las primeras decisiones. También se puede cargar el fondo de una captura anterior en la que se pulsó `b`: `bg=cir_AAMMDD_HHMMSS/background.npz` detrás del puerto (la ruta es desde `placa/UWB_proyecto_v4/codigo_radar`).
- La consola escribe una línea cada vez que cambia INSIDE / OUTSIDE (con `--todas`, todas las decisiones).
- Para terminar, **Ctrl+C** en esta terminal: así se guarda la captura.

### 2. Terminal 2: servidor de la UI

```bash
py ui\server.py --source tiempo_real --live placa\UWB_proyecto_v4\codigo_radar            # Windows
.venv/bin/python ui/server.py --source tiempo_real --live placa/UWB_proyecto_v4/codigo_radar   # Mac
```

- No lleva `--model`: el modelo lo carga `tiempo_real.py`.
- `--live` puede ser la carpeta donde `main.py` crea las capturas (se usa la `cir_*` más reciente, aunque empiece después que la UI), una carpeta `cir_*` o un `tiempo_real.csv`.
- Se puede arrancar antes o después de la captura.

### 3. Navegador

Abre <http://127.0.0.1:8000>.

- **Clase**: `inside` / `outside`, o `sin_datos` mientras aún no hay decisión. Llega una decisión cada 0,5 s.
- **`inside` significa persona fuera, en la zona de la puerta** (FUERA_ZONA en los datos). No significa «alguien dentro de la habitación», como en el modelo antiguo.
- **P(positiva)**: probabilidad de `inside` en la última ventana de 2 s. El estado cambia tras 2 ventanas seguidas por encima de 0,6 (para entrar) o por debajo (para salir).
- **PUERTA ABIERTA**: clase `inside` y distancia de la placa de **1,5 m o menos** (`unlock_radius_m` en `config.json`). Sin medida de distancia, la puerta no se abre.
- **Distancia y ángulo**: los del detector de la placa. La placa solo avisa al cambiar («Presence Detected» / «Presence Lost»), así que se muestra la última medida hasta que dice que ya no hay nadie. Sin presencia, «Sin medida».
- Si la captura se para, a los 2 s sale «Sin datos» y la puerta se cierra.

### Errores típicos

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `Fail to open COM10` / `/dev/cu...` (Terminal 1) | La placa no está conectada o el puerto está ocupado | Comprueba el puerto y cierra cualquier programa que lo use |
| `Please RESET the Board` (Terminal 1) | La placa se quedó colgada tras un cierre brusco | Desenchúfala y vuelve a enchufarla |
| `No module named 'fastapi'` (Terminal 2) | Falta instalar | Repite la instalación |
| `error 10048` / `address already in use` (Terminal 2) | El puerto 8000 sigue ocupado | Cierra el servidor anterior o añade `--port 8001` |
| La página no cambia de clase | No llegan decisiones | Mira que la Terminal 1 sigue funcionando y que se crea `cir_*/tiempo_real.csv` |

---

## Modo antiguo (`--source live`): modelo del CIR

Es la forma anterior. Usa `uwb/realtime.PresenceDetector` con un modelo entrenado con el CIR de una antena (`results_synthetic/...`, datos simulados), y lee `live.csv`. **No sirve con el modelo actual**: el detector rechaza los modelos de la tabla de la placa. Además, el `codigo_radar` de este proyecto no escribe `live.csv`; solo lo hace una versión modificada del programa de captura. Se deja como estaba.

### Resumen

| Paso | Dónde | Qué hace |
|------|-------|----------|
| 1 | Terminal 1 | Captura los datos CIR de la placa por el puerto serie |
| 2 | Terminal 2 | Arranca el servidor de la UI con el modelo Random Forest |
| 3 | Navegador | Muestra la clase, la probabilidad, la distancia y el ángulo |

---

### 1. Terminal 1: captura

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

### 2. Terminal 2: servidor de la UI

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

### 3. Navegador

Abre <http://127.0.0.1:8000>.

- Durante los primeros ~6 s se muestra `warming_up`.
- Después aparece la clase (`inside` u `outside`) junto con su probabilidad.
- La distancia y el ángulo solo se muestran con `Presence Detected`; sin presencia aparece "Sin medida".
- El punto del radar se calcula en el PC con cada trama (distancia del detector de presencia y ángulo por la fase entre antenas, `uwb\position.py`) y se mueve de forma continua. Si `live.csv` no trae esas columnas (captura antigua), usa la última notificación de la placa y se queda quieto entre notificaciones.
- El ángulo del PC necesita calibración. Graba unos minutos con alguien moviéndose y ejecuta `python -m uwb.calibrate_pdoa placa\UWB_proyecto_v4\codigo_radar\cir_AAMMDD_HHMMSS\live.csv`. Guarda `uwb\pdoa_calibration.json`; reinicia el servidor.

---

### Errores típicos

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `Fail to open COM3` (Terminal 1) | La placa no está conectada o el puerto está ocupado | Conecta la placa y cierra cualquier programa que use `COM3` |
| `error 10048` (Terminal 2) | El puerto 8000 sigue ocupado | Cierra el servidor anterior o añade `--port 8001` |
| Página en blanco o sin datos | La captura no está generando datos | Comprueba que la Terminal 1 sigue mostrando líneas `[CIR]` |