# Conversación con Claude — proyecto de ML en `uwb ML` (2)

Exportada el 27 de octubre de 2026. Continúa `conversacion.md`. Recoge las preguntas y las respuestas en orden, resumidas. Los archivos adjuntos no se reproducen, solo se nombran.

---

## 1. Las nuevas medidas del grupo de la placa

**Pregunta:** en la carpeta claude tienes el contexto del proyecto. En la carpeta data hay una carpeta que se llama files. Son las nuevas medidas hechas por el grupo de la placa; las otras no eran correctas.

**Respuesta:**

**En `data/files` no había medidas, solo código**: el nuevo programa de captura del grupo de la placa, sin ningún CSV. Además, `data/real/` estaba vacía.

- `uwb/` y `uwb 2/` eran el programa de captura, y las dos carpetas eran idénticas. `uwb_cir_realtime.zip` era el mismo código comprimido.
- `leer_ml_csv.py` es un lector del CSV que genera ese programa (`ml_dataset.csv`).

El formato nuevo era muy distinto del que leía el proyecto:

| | CSV antiguo | `ml_dataset.csv` nuevo |
|---|---|---|
| Antenas | Las dos mezcladas en 248 taps | RX1 y RX2 separadas, más la fase entre ellas (`pdoa`) |
| Señal | CIR en bruto | **Con el fondo ya quitado** |
| Distancia cero | Tap 5 | Tap 0 = 0 m (`SAMPLE_OFFSET = 6`), 114 taps |
| Etiqueta | `label` | `scenario` |
| Extra | — | `presence`, `dist_cm`, `aoa_deg` del detector de la placa |

Además, confirmaba los **0,15 m por tap**.

---

## 2. Qué contiene la carpeta files

**Pregunta:** ¿qué contiene la nueva carpeta files y en qué consiste?

**Respuesta:**

Es el programa con el que se graba, repartido en módulos:

| Módulo | Qué hace |
|---|---|
| `main.py` | Lee las opciones, configura la placa, graba y guarda los archivos al final |
| `config.py` | Ajustes: canal 9, 128 muestras, `SAMPLE_OFFSET = 6`, 0,15 m por muestra… |
| `uci_commands.py` | Comandos para poner la placa en modo radar (20 medidas por segundo) |
| `serial_io.py` | Comunicación por USB |
| `cir_capture.py` | Recibe cada CIR, separa las antenas y quita el fondo |
| `clutter.py` | El filtro que quita el fondo y un detector de ecos |
| `presence.py` | El detector de presencia de la propia placa (distancia y ángulo) |
| `plot_live.py` | Gráfica en directo |
| `csv_export.py` | Al terminar, escribe `ml_dataset.csv` |

Se graba con `python main.py COM10 scenario=vacia`, y cada grabación queda en una carpeta `cir_AAMMDD_HHMMSS/`. El filtro de fondo se adapta despacio y no borra a una persona quieta. Con la tecla `b` y la sala vacía se captura un fondo mejor.

---

## 3. El script antiguo de `equipo placa`

**Pregunta:** el documento de la carpeta equipo placa entonces ya no hace falta, ¿no?

**Respuesta:** no hacía falta: ningún código lo usaba, solo lo nombraban un comentario de `uwb/config.py` y el README. El programa nuevo lo sustituye. La usuaria lo borró.

---

## 4. Qué había que adaptar

**Pregunta:** con la nueva información, ¿hace falta adaptar algo del código?

**Respuesta:** sí, porque el proyecto no podía leer ningún CSV nuevo. Había que cambiar el lector, los nombres de archivo en `sesiones.csv`, la geometría (`ZERO_TAP = 0`, 114 taps), la resta de fondo (ya no existe el pico de acoplamiento con el que se corregía la deriva), `LABEL_MAP`, el simulador, `inspect_csv.py`, `plot_session.py`, `demo_realtime.py` y el tiempo real.

---

## 5. Adaptar todo el código

**Pregunta:** vale, pues adapta todo el código.

**Respuesta:**

| Archivo | Cambio |
|---|---|
| `uwb/config.py` | 114 taps, tap 0 = 0 m, 0,15 m confirmado, antena RX1, etiquetas tipo `dentro_quieto` |
| `uwb/dataset.py` | Lector de `ml_dataset.csv`: etiqueta en `scenario`, cadencia con `time_epoch`, huecos detectados (las ventanas no los cruzan) |
| `uwb/preprocess.py` | Solo resta la media de cada ventana |
| `uwb/realtime.py` | Acepta 114 taps, 120 muestras o las dos antenas; tiene `reset()` |
| `uwb/simulator.py` | Escribe una carpeta por grabación con `ml_dataset.csv`, dos antenas y una versión resumida del filtro de la placa |
| `inspect_csv.py`, `plot_session.py`, `demo_realtime.py` | Formato nuevo |

Se probó con datos simulados en el formato nuevo y con el lector del grupo de la placa (`leer_ml_csv.py`).

---

## 6. El primer CSV nuevo

**Pregunta:** dentro de la carpeta data está el .csv nuevo.

**Respuesta:**

`data/ml_dataset.csv` (sesión `cir_261027_125142`) se leía sin cambiar nada: 122 s seguidos, 20 filas/s, dos antenas y un ruido de unas 6 unidades. Había movimiento durante toda la grabación, entre 0,5 y 2 m, y desde los ~60 s una franja fija a 1,35 m.

Tenía tres problemas:

1. **Sin etiqueta**: `scenario` = `escenario` en todas las filas.
2. **Detector de la placa vacío**: `presence` = 0 y `gap_ms` vacío en todas las filas.
3. **Una sola grabación** de una sola situación.

---

## 7. Soluciones a los tres problemas

**Pregunta:** dime la solución para los tres problemas. Nos dijeron que la profundidad no hacía falta.

**Respuesta:**

- **Distancia a la pared:** el radar atraviesa paredes, así que sin saber dónde está la pared no se distingue «dentro» de «fuera» por la distancia. Pero si siempre se graba en la misma sala con la placa en el mismo sitio, el modelo puede aprenderlo solo, aunque entonces solo vale para esa sala.
- **Problema 1:** grabar siempre con `scenario=vacia`, `dentro` o `fuera` (y opcionalmente `_andando` o `_quieto`).
- **Problema 2:** o el detector no enviaba nada, o solo avisa cuando cambia el estado y su código exige un aviso a menos de 0,5 s de cada CIR.
- **Problema 3:** un protocolo de 15 grabaciones (vacía, dentro andando o quieto, fuera andando o quieto), empezando con la sala vacía.

---

## 8. Cambios recomendados en el código de la placa

**Pregunta:** este dataset no es para entrenar, es para ajustar el código. ¿Habría que cambiar algo en el código de files? ¿Por qué?

**Respuesta:** no era imprescindible, pero se recomendaron cuatro cambios:

1. Que no deje grabar sin `scenario=`.
2. Guardar `seq`, el contador del chip, para detectar notificaciones perdidas.
3. Revisar por qué no llegan los datos del detector de presencia.
4. Guardar la sala y la distancia en el CSV.

Y uno opcional: usar el modelo dentro de su programa. No deberían cambiar el filtro de fondo ni `SAMPLE_OFFSET` sin avisar.

---

## 9. Cómo se marca el escenario

**Pregunta:** ahora arreglan el punto 3. Para el punto 1, ¿ellos cómo marcan qué escenario es?

**Respuesta:** con el argumento `scenario=` al lanzar el programa (`main.py:90-91`). Si no se pone, queda `"escenario"` (`config.py:69`), y `csv_export.py:78` lo escribe en todas las filas. Hay una etiqueta por grabación y no puede llevar espacios. Se propusieron tres líneas para que el programa no arranque sin ella.

---

## 10. La carpeta `cir_261027_135126`

**Pregunta:** dentro de data hay una nueva carpeta cir_26…; mira si con lo que han hecho se solucionan algunos problemas.

**Respuesta:**

Es una grabación de 28 s **sin `ml_dataset.csv`**, con dos archivos que el código de `files` no genera: `detections.csv` y `scenarios/escenario_01.*`.

- **Etiqueta:** sin resolver (`escenario_01`).
- **Detector de la placa:** explicado. Hay un único aviso en 28 s (presencia, 105 cm, 2°), así que **la placa solo avisa cuando cambia el estado**.
- **Una sola grabación:** sin resolver.
- El contador `seq` va del 2 al 566 sin saltos: no se pierde nada. Hay un hueco de 0,56 s en la hora del ordenador que no es una pérdida.

---

## 11. De dónde sale cada CSV de la carpeta cir

**Pregunta:** no cambies nada de nuestro proyecto. Los .csv de la carpeta cir, ¿de dónde salen?

**Respuesta:**

- `index.csv`, `cir_summary.csv`, `cir_headers.csv` y `presence_raw.csv` salen del código de `files` (`main.py`, `cir_capture.py`, `presence.py`).
- `detections.csv` y `scenarios/escenario_01.csv` no: son de otra versión.
- Faltan `presence.csv`, `ml_dataset.csv` y `cir_dist_aoa.csv`, que el código de `files` sí genera.

---

## 12. Dos personas, dos versiones

**Pregunta:** los códigos de files son de una persona y la carpeta cir de otra. Los de cir en teoría solucionan lo de las columnas vacías.

**Respuesta:** en parte. La persona B calcula la distancia y el ángulo a partir del propio CIR (eco CFAR y fase entre antenas), sin depender del aviso de la placa. Pero:

- `escenario_01` es la media de las notificaciones 32 a 159, y `detections.csv` tiene **una sola fila**: hay un dato por foto, no uno por fila.
- La distancia cuadra (1,02 m frente a 1,05 m de la placa). **El ángulo no**: 37,9° frente a 2°.

---

## 13. La versión v3

**Pregunta:** crea una carpeta v3 en la carpeta de placa. Junta los códigos de cir y files para que haga todo bien, pero no edites el código de ellos.

**Respuesta:**

El código de B no estaba, solo sus resultados. Se reconstruyó a partir de ellos (el ángulo es `asin(pdoa/180)`). `placa/v3/` parte de una copia del código de A y añade:

1. `scenario=` obligatorio.
2. Las columnas del chip se rellenan con el último aviso recibido.
3. Distancia y ángulo en cada fila a partir del CIR (`echo_dist_cm`, `echo_aoa_deg`, `echo_snr_db`), con el módulo nuevo `echo.py`.
4. Las fotos de escenario de B (`scenarios.py`): una automática y otra con la tecla `s`.
5. La columna `seq`.

Se probó pasando los `.bin` de la grabación de B por la v3: el CIR limpio y la foto salen idénticos, y la detección coincide (37,93° frente a 37,89°). Se corrigieron dos fallos: guardar la foto bloqueaba la lectura del puerto ~0,5 s (ahora va en otro hilo) y a veces el eco principal salía a 0 m (ahora se ignora lo que esté por debajo de 50 cm). Los originales no se tocaron. Queda pendiente el ángulo (37,9° frente a 2°) y la v3 no se ha probado con la placa conectada.

---

## 14. Sin sala ni distancia

**Pregunta:** borra lo de depth y room, que nos han dicho que no lo tengamos en cuenta. Solo hace falta entrenar en una sala, así que siempre será en el mismo sitio.

**Respuesta:** se quitaron `room=` y `depth=` de la v3 (argumentos, columnas y `LEEME.md`), y se añadió que la placa no debe moverse entre grabaciones.

---

## 15. El proyecto sin sala ni distancia

**Pregunta:** adapta nuestro proyecto para que no haga falta.

**Respuesta:**

- `sesiones.csv` es opcional: si no está, se usan todos los `ml_dataset.csv` de la carpeta, y la actividad sale de `scenario`.
- Sin distancia a la pared, hay 23 características absolutas: variación por franjas de distancia (0,45–1 m, 1–2 m, …), `peak_m`, `centroid_m` y `spread_m`. El modelo aprende solo dónde termina la sala.
- El modelo guarda si se entrenó con distancia o sin ella, y el tiempo real ya no la pide.
- Con una sola sala, la validación deja fuera grabaciones enteras.

Con datos simulados de una sala: 98 % de exactitud equilibrada. El modo con distancia sigue dando lo mismo que antes. **El modelo solo vale para esa sala y esa posición de la placa.**

---

## 16. Ordenar el proyecto

**Pregunta:** ordena todos los ficheros y elimina los que no sean necesarios, pero lo de placa no lo toques.

**Respuesta:**

- `data/real/ml_dataset.csv` → `data/pruebas/cir_261027_125142/ml_dataset.csv`: es una grabación sin etiqueta y no sirve para entrenar.
- Se borraron los datos simulados de 6 salas. Los de una sala pasan a `data/synthetic/` y son los de por defecto.
- Se borraron los `.DS_Store`.
- Las rutas antiguas `data/files/uwb` ahora apuntan a `placa/v3`.
- El README tiene un apartado con la estructura de carpetas.

---

## 17. Cómo ejecutarlo

**Pregunta:** dime paso a paso cómo ejecutar el proyecto con los datos simulados y con los datos de prueba.

**Respuesta:**

```bash
cd "/Users/judithibanez/Desktop/uwb ML"
```

**Datos simulados:**

```bash
ls data/synthetic
.venv/bin/python inspect_csv.py data/synthetic/room0_dentro_andando_0
.venv/bin/python plot_session.py data/synthetic/room0_vacia_0
.venv/bin/python plot_session.py data/synthetic/room0_dentro_quieto_0
.venv/bin/python train_all.py
.venv/bin/python demo_realtime.py results/rf/model.joblib data/synthetic/room0_dentro_quieto_5
```

**Datos de prueba** (no se puede entrenar con ellos, porque no tienen etiqueta):

```bash
.venv/bin/python inspect_csv.py data/pruebas/cir_261027_125142
.venv/bin/python plot_session.py data/pruebas/cir_261027_125142
.venv/bin/python demo_realtime.py results/rf/model.joblib data/pruebas/cir_261027_125142
```

La demo dice `inside` en todas las decisiones, pero no significa nada todavía: el modelo aprendió con datos simulados.

---

## 18. Borrar los resultados

**Pregunta:** borra los resultados hechos con los datos simulados; quiero ejecutarlo yo para probarlo.

**Respuesta:** se borraron `results/` y la imagen generada en `data/synthetic/room0_dentro_andando_0`.

---

## 19. Entender los resultados

**Pregunta:** explícame un poco los resultados para entenderlos.

**Respuesta:**

Hay 750 ventanas de 6 s (300 `inside` y 450 `outside`), validadas dejando fuera grabaciones enteras.

| | RF | GB | SVM |
|---|---|---|---|
| Exactitud equilibrada | 97,8 % | 97,8 % | 98,3 % |
| Falsas alarmas | 0,4 % | 0,4 % | 0,4 % |
| Inside no detectado | 4,0 % | 4,0 % | 3,0 % |
| Dentro quieto | 92 % | 92,7 % | 94 % |

- **Exactitud equilibrada:** la media del acierto en cada clase.
- **Falsas alarmas:** dice `inside` sin nadie dentro.
- **Inside no detectado:** no ve a quien está dentro. Es el error más importante.
- **AUC:** si el modelo ordena bien los casos (1 es perfecto).

Casi todos los fallos son de una sola grabación (`room0_dentro_quieto_3`). Las características más importantes son el movimiento lento (`all_slow_peak_db`, la respiración) y el movimiento lento entre 4 y 6 m (`band_4_6m_slow_db`), que es donde está la pared simulada: el modelo ha aprendido solo dónde termina la sala.

Estos números no sirven para elegir modelo, porque el simulador es «fácil» y las diferencias son de 3 ventanas. Con datos reales, hay que fijarse en «inside no detectado» y en la persona quieta dentro.

---

## 20. Guardar la conversación

**Pregunta:** guarda esta conversación dentro de la carpeta claude como conversacion_2.md.

**Respuesta:** guardada en `claude/conversacion_2.md`.
