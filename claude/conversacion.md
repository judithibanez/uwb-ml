# Conversación con Claude — proyecto de ML en `uwb ML`

Exportada el 20 de octubre de 2026 y actualizada el 22 de octubre de 2026. Continúa las de `conversacion.md` y `conversacion_2.md`. Recoge las preguntas y las respuestas en orden. Los archivos adjuntos no se reproducen, solo se nombran.

---

## 1. Crear el proyecto con los tres modelos

**Pregunta** (con `conversacion.md` y `conversacion_2.md` adjuntos): dentro de los ficheros conversacion.md y conversacion_2.md tienes el contexto del proyecto. Queremos hacer un modelo de machine learning, pero estamos entre los modelos: Random Forest, Gradient Boosting y SVM. Para poder detectar si es inside/outside crea el proyecto con todos los ficheros necesarios. El proyecto debe usar los tres modelos de manera separada, para nosotros poder ver los resultados y escoger cuál nos funciona mejor. Crea los ficheros en este proyecto uwb ML. Dentro de data hay dos ficheros de la CIR extraídos de la placa para saber cómo trabajar con ellos a futuro.

**Respuesta:**

He creado el proyecto en `uwb ML`. Cada modelo se entrena y se evalúa con su propio script, y al final un script de comparación pone los resultados uno al lado del otro. Lo he ejecutado entero con datos simulados y funciona. **Con vuestras grabaciones todavía no se puede entrenar**, porque las dos son «dentro» y hace falta también la otra clase (sala vacía o persona fuera).

### Cómo se usa

```bash
.venv/bin/python train_rf.py       # Random Forest      -> results/rf/
.venv/bin/python train_gb.py       # Gradient Boosting  -> results/gb/
.venv/bin/python train_svm.py      # SVM                -> results/svm/
.venv/bin/python train_umbral.py   # umbral, la referencia DSP -> results/umbral/
.venv/bin/python compare.py        # tabla y gráfica con los cuatro
.venv/bin/python train_all.py      # todo lo anterior de una vez
```

En cada carpeta de `results/` quedan las métricas (`metrics.json`), la matriz de confusión, la importancia de cada característica, la predicción de cada ventana y el modelo entrenado (`model.joblib`), listo para el grupo de la interfaz. Para cambiar los hiperparámetros de un modelo solo hay que tocar su archivo en `uwb/models/`.

La validación deja fuera salas enteras, así que cada modelo se evalúa siempre en una sala que no ha visto. Con datos reales se lanza con `--data data/real`, y con `--tune` para ajustar hiperparámetros.

### Lo que dicen los CSV de la placa

Varias cosas no coinciden con lo que suponía el proyecto anterior, y ya está adaptado:

- **248 taps no son un solo CIR.** Del 0 al 119 hay un CIR, del 120 al 127 hay contadores de cabecera y del 128 al 247 hay un segundo CIR casi idéntico. Se usa el primero.
- **El pico de acoplamiento está en el tap 5**, no en el 7.
- **Llegan 20 tramas por segundo**, no 12,5, y no se pierde ninguna. Solo aparece la antena RX1.
- **La columna `label` se usa como clase**: `dentro` es `inside`; `fuera` y `vacia` son `outside`.

El código lee los CSV tal cual salen de la placa, y el simulador escribe CSV en ese mismo formato.

### Resultados con datos simulados

| Detector | Exactitud equilibrada | Persona quieta dentro |
|---|---|---|
| Random Forest | 98,2 % | 94 % |
| Gradient Boosting | 98,1 % | 94 % |
| SVM | 95,1 % | 81 % |
| Umbral | 91,8 % | 70 % |

Estos números no sirven para elegir modelo: el eco de la persona y la atenuación de la pared son inventados.

### Lo que necesitáis del grupo de la placa

- Grabaciones de sala vacía y de persona fuera.
- La distancia de la placa a la pared del fondo de las dos grabaciones (`room_depth_m` en `data/real/sesiones.csv`).
- Que se empiece a grabar con todo quieto: en el primer CSV, los primeros ~13 s tienen variación a todas las distancias.

En las grabaciones reales, lo que más se mueve está entre 0,3 y 1,2 m; sin una grabación de sala vacía no se puede saber si es la persona o un resto del acoplamiento. Los dos CSV se movieron a `data/real/`.

---

## 2. Explicación paso a paso, y qué es el umbral

**Pregunta:** explícame todo lo que has hecho paso a paso para que lo pueda entender. ¿Por qué hay gradient boosting, rf, svm y umbral? ¿Qué es umbral?

**Respuesta:**

### Qué es el umbral

**El umbral no es machine learning, es la regla más sencilla posible.** Mira un solo número de cada ventana de 6 segundos, `in_peak_db` (cuánto cambia la señal dentro de la sala respecto al ruido), y lo compara con un límite: si lo supera, dice `inside`; si no, `outside`.

| Ventana | `in_peak_db` | ¿Supera 10 dB? | Decisión |
|---|---|---|---|
| Sala vacía | 3 dB | no | `outside` |
| Persona andando dentro | 28 dB | sí | `inside` |
| Persona quieta dentro | 9 dB | no | `outside`, y aquí se equivoca |

El límite lo elige el programa con los datos de entrenamiento. Estaba por dos motivos: el enunciado pide un algoritmo DSP, y sirve de vara de medir (si un modelo de ML no lo supera con claridad, no merece la pena).

### Los pasos

1. **Mirar los CSV de la placa.** Cada fila es una trama con `re`/`im` de 248 taps. Se encontró que son 2 bloques de 120 con 8 valores de cabecera, que el tap cero es el 5, que hay 20 tramas/s y una sola antena. Quedó en `uwb/config.py`.
2. **Leer los CSV** (`uwb/dataset.py`): tabla de tramas × 120 taps complejos, etiqueta por trama y tramas por segundo. Además lee `sesiones.csv` con la sala y la distancia a la pared.
3. **Quitar el fondo** (`uwb/preprocess.py`): ventanas de 6 s que avanzan de 1 en 1 s; en cada una se resta lo que no cambia y se corrige la deriva térmica.
4. **Resumir cada ventana en 20 números** (`uwb/features.py`): `in_peak_db`, `out_peak_db`, `in_slow_peak_db`, `in_minus_out_db`, `peak_rel_wall_m`, etc., todas relativas al ruido y a la pared.
5. **Los detectores** (`uwb/models/`): umbral, Random Forest (300 árboles que votan), Gradient Boosting (árboles en fila que corrigen errores) y SVM (la frontera con mayor margen).
6. **Entrenar y evaluar cada uno** (`train_*.py`, código común en `uwb/training.py`), dejando fuera salas enteras, y guardar todo en `results/<modelo>/`.
7. **Comparar** (`compare.py`): tabla y `results/comparison.png`.
8. **Datos de prueba** (`uwb/simulator.py`): 60 grabaciones falsas con el mismo formato que la placa.
9. **Herramientas**: `inspect_csv.py`, `plot_session.py` y `demo_realtime.py`.
10. **Tiempo real** (`uwb/realtime.py`): `PresenceDetector` recibe tramas y devuelve cada segundo la clase y una probabilidad.

```
CSV de la placa → quitar el fondo → 20 números por ventana → detectores → comparar → elegir → tiempo real
```

---

## 3. Quitar el umbral

**Pregunta:** saca todo lo que tenga que ver con el umbral, de momento solo queremos los modelos ML: rf, gb y SVM.

**Respuesta:**

He quitado el umbral del proyecto; ahora solo quedan Random Forest, Gradient Boosting y SVM. Lo he vuelto a ejecutar todo y funciona.

**Lo que he borrado:** `uwb/models/threshold.py`, `train_umbral.py` y `results/umbral/`.

**Lo que he cambiado:**

- `train_all.py` lanza solo los tres modelos y después `compare.py`.
- `compare.py` ya no calcula la mejora sobre el umbral; solo dice cuál de los tres acierta más.
- La lista de modelos en `uwb/models/__init__.py` y el README ya no mencionan el umbral, y algunos nombres internos pasaron de «detector» a «modelo».

| Modelo | Exactitud equilibrada | Persona quieta dentro |
|---|---|---|
| Random Forest | 98,2 % | 94 % |
| Gradient Boosting | 98,1 % | 94 % |
| SVM | 95,1 % | 81 % |

Sin el umbral ya no hay forma de comprobar si el ML acierta más que una regla simple. El enunciado pedía un algoritmo DSP; si hace falta para la memoria, se puede recuperar.

---

## 4. Explicación simple de todo el proyecto

**Pregunta:** vale, ahora hazme una explicación de todo el proyecto de una manera simple para que lo pueda entender todo paso a paso.

**Respuesta:**

### La idea de fondo

La placa funciona como un murciélago: **lanza una señal y escucha el eco**. Esa medida es el **CIR**: cuánto eco llega desde cada distancia, 20 veces por segundo. Paredes y muebles dan siempre el mismo eco; una persona lo cambia al andar o al respirar. El proyecto **busca qué parte del eco cambia y a qué distancia está**: si queda antes de la pared del fondo, hay alguien dentro.

### Los pasos

1. **Leer las grabaciones** (`uwb/dataset.py`): el CSV de la placa y `sesiones.csv`, que dice la sala y a cuántos metros está la pared.
2. **Borrar lo que no se mueve** (`uwb/preprocess.py`): trozos de 6 s; en cada uno se resta lo que es igual todo el rato. Como comparar dos fotos de la misma habitación.
3. **Resumir cada trozo en 20 números** (`uwb/features.py`): ¿cuánto se mueve algo dentro?, ¿y más allá de la pared?, ¿es lento (respirar) o rápido (andar)?, ¿está antes o después de la pared?
4. **Los tres modelos** (`uwb/models/`):

   | Modelo | Cómo decide |
   |---|---|
   | Random Forest | 300 árboles de preguntas; cada uno vota y gana la mayoría |
   | Gradient Boosting | Árboles pequeños en fila; cada uno corrige los errores del anterior |
   | SVM | Traza la mejor línea de separación entre «dentro» y «no dentro» |

5. **Entrenar y poner nota** (`train_rf.py`, `train_gb.py`, `train_svm.py`): aprende con 5 salas y se examina con la sexta, que no ha visto nunca. Como un estudiante: hay que examinarle con preguntas nuevas.
6. **Comparar** (`compare.py`): exactitud equilibrada, falsas alarmas, no detectados y acierto por escenario. `train_all.py` hace los pasos 5 y 6 de golpe.
7. **Usarlo en directo** (`uwb/realtime.py`): tras 6 s, responde cada segundo `inside` u `outside`. `demo_realtime.py` lo prueba con una grabación guardada.

### Herramientas de ayuda

| Archivo | Para qué sirve |
|---|---|
| `generate_synthetic.py` | Inventa 60 grabaciones falsas |
| `inspect_csv.py` | Resume una grabación |
| `plot_session.py` | Dibuja la grabación: distancia en horizontal, tiempo en vertical |
| `uwb/config.py` | Los números fijos del proyecto |

Los datos falsos existen porque las dos grabaciones reales son «dentro» y el modelo necesita también sala vacía y persona fuera. Las notas de ahora no valen para elegir modelo.

```
Grabación → borrar lo que no se mueve → 20 números por trozo → RF, GB y SVM aprenden → se comparan → el mejor se usa en directo
```

---

## 5. Qué hacer cada vez que lleguen datos reales

**Pregunta:** entonces, cada vez que tengamos datos nuevos reales medidos, ¿qué hacemos?

**Respuesta:**

Son siempre los mismos cinco pasos.

1. **Copiar los CSV a `data/real/`**, sin cambiarles el formato. La columna `label` debe traer `dentro`, `fuera` o `vacia`; si viene otra palabra, hay que añadirla a `LABEL_MAP` en `uwb/config.py`.
2. **Añadir una línea por grabación en `data/real/sesiones.csv`**:

   ```
   file,room,person,activity,room_depth_m
   cir_dentro_20261008_134626.csv,sala1,p1,walking,4.2
   cir_vacia_20261020_101500.csv,sala1,none,none,4.2
   ```

   `file`, `room` y `room_depth_m` son obligatorias. **La distancia a la pared es la que más importa**; las dos grabaciones actuales todavía no la tienen.
3. **Comprobar las grabaciones antes de entrenar**:

   ```bash
   .venv/bin/python inspect_csv.py data/real/*.csv
   .venv/bin/python plot_session.py data/real/NOMBRE_DEL_ARCHIVO.csv
   ```

   Unas 20 tramas/s, 0 tramas perdidas, la etiqueta esperada y el pico en el tap 5. En el dibujo: sala vacía casi oscura; persona andando dentro, una mancha que se mueve antes de la pared; persona quieta, una línea fina; persona fuera, la mancha más allá de la pared o muy débil. **Si el dibujo no tiene sentido, no entrenéis.**
4. **Entrenar los tres modelos**:

   ```bash
   .venv/bin/python train_all.py --data data/real --out results/2026-10-20
   ```

   Sin `--out`, se sobrescribe `results/`. Con `--tune` busca los mejores ajustes.
5. **Mirar los resultados**: `comparison.png`, las matrices de confusión y el acierto por escenario. Con pocas grabaciones las notas cambian mucho de una tanda a otra.

| Mensaje | Qué hacer |
|---|---|
| «falta room_depth_m» | Rellenarla en `sesiones.csv` |
| «Todas las ventanas son 'inside'» | Grabar también sala vacía o persona fuera |
| «Etiquetas desconocidas» | Añadirla a `LABEL_MAP` |
| «al menos 2 valores distintos» | Hacen falta más grabaciones |

Al grupo de la placa: una sola situación por grabación; todas las situaciones (vacía, dentro andando y quieta, fuera andando y quieta, con la puerta abierta y cerrada); varias de cada; y empezar a grabar con todo quieto.

---

## 6. Ejecutar con los datos reales sin estropear nada

**Pregunta:** ¿cómo puedo ejecutar el programa con los datos reales para ver cómo se vería? ¿Afecta al proyecto a futuro que lo haga? Si no, lo hago con los datos falsos.

**Respuesta:**

Con los datos reales ya se pueden **ver** las grabaciones, pero no entrenar: las dos son «dentro» y falta la distancia a la pared. Ninguna de estas pruebas estropea nada.

**Con datos reales:**

```bash
.venv/bin/python inspect_csv.py data/real/*.csv
.venv/bin/python plot_session.py data/real/cir_dentro_20261008_134626.csv
.venv/bin/python demo_realtime.py results/rf/model.joblib data/real/cir_dentro_20261008_134814.csv --depth 4
```

El `--depth 4` es inventado, solo para la prueba, y lo que diga la demo no significa nada porque el modelo aprendió con datos falsos.

| Comando | ¿Cambia algo? |
|---|---|
| `inspect_csv.py` | No |
| `plot_session.py` | Crea un PNG al lado del CSV |
| `demo_realtime.py` | No |
| `train_all.py --data data/real` | Se para antes de guardar resultados |

Los CSV reales nunca se modifican.

**Con datos falsos**, el proceso completo: `.venv/bin/python train_all.py`, y mirar `results/comparison.png` y las matrices de confusión. Lanzarlo otra vez sobrescribe `results/`, que siempre se puede regenerar.

---

## 7. Poner en marcha el proyecto para familiarizarse

**Pregunta:** ¿cómo puedo poner en marcha este proyecto, aunque sea con los datos falsos, para familiarizarme?

**Respuesta:**

Ya está todo instalado y los datos falsos existen. Recorrido de unos 15 minutos:

0. **Abrir el terminal** en VSCode (`Terminal → New Terminal`) y comprobar con `pwd` que estás en `/Users/judithibanez/Desktop/uwb ML`. Todos los comandos empiezan por `.venv/bin/python`, el Python del proyecto.
1. **Ver los datos falsos**: `ls data/synthetic`. Nombres como `room0_dentro_walking_0.csv` = sala 0, dentro, andando, repetición 0.
2. **Dibujar grabaciones**:

   ```bash
   .venv/bin/python plot_session.py data/synthetic/room0_vacia_none_0.csv
   .venv/bin/python plot_session.py data/synthetic/room0_dentro_walking_0.csv
   .venv/bin/python plot_session.py data/synthetic/room0_fuera_walking_0.csv
   .venv/bin/python plot_session.py data/synthetic/room0_dentro_still_0.csv
   ```

   Vacía: todo oscuro. Dentro andando: traza amarilla antes de la pared. Fuera: traza más débil detrás. Quieta: una línea casi invisible.
3. **Entrenar uno**: `.venv/bin/python train_rf.py`, y leer la exactitud, la tabla de aciertos y fallos y el acierto por escenario. Después abrir `results/rf/confusion.png` e `importance.png`.
4. **Los otros dos**: `train_gb.py` y `train_svm.py`.
5. **Comparar**: `.venv/bin/python compare.py` y `results/comparison.png`. `train_all.py` hace los pasos 3 a 5 de golpe.
6. **En directo**: `.venv/bin/python demo_realtime.py results/rf/model.joblib data/synthetic/room0_dentro_walking_0.csv`, y lo mismo con `room0_vacia_none_0.csv`.
7. **Experimentar**:
   - `train_all.py --tune` para ajustar los modelos automáticamente;
   - cambiar `n_estimators=300` por `10` en `uwb/models/random_forest.py` y ver si acierta menos (y dejarlo como estaba);
   - `train_all.py --group session` para examinar dejando fuera grabaciones en vez de salas;
   - `generate_synthetic.py --seed 1` para inventar otras salas (`--seed 0` vuelve a los originales).

| Problema | Solución |
|---|---|
| `No such file or directory: .venv/bin/python` | `cd "/Users/judithibanez/Desktop/uwb ML"` |
| No existe `.venv` | `python3 -m venv .venv` y `.venv/bin/pip install -r requirements.txt` |
| No existe `data/synthetic/` | `.venv/bin/python generate_synthetic.py` |
| `compare.py` dice que no hay resultados | Primero `train_all.py` |

---

## 8. El script de captura del grupo de la placa

**Pregunta** (con `MTD-SCP-149_Radar_CIR_SR250_Rev3.1_Live (1).py` adjunto): el equipo de la placa nos ha enviado este código, es el que usan para extraer la CIR.

**Respuesta:**

Es el script que habla con la placa por USB, la pone en modo radar y guarda el CIR. Comprobado con vuestros CSV, **cuadra con lo que ya hace el proyecto**, pero **no escribe directamente los CSV que tenéis**.

### Lo que confirma

| Dato | Lo que suponía el proyecto | Lo que dice el script |
|---|---|---|
| Medidas por segundo | 20 | ✅ 20 (`RANGING_INTERVAL` = 50 ms) |
| Canal de radio | Canal 9 | ✅ Canal 9 (`CHANNEL_NUMBER = 0x09`) |
| CIR con parte real e imaginaria | Sí | ✅ Sí, enteros de 16 bits |
| Segundo bloque de 120 taps | No lo sabíamos | **La segunda antena de recepción** |

Cada medida trae **dos bloques, uno por antena**, cada uno con 32 bytes de cabecera y 120 muestras. En vuestros CSV, los taps 120–127 son la cabecera del segundo bloque: su número de secuencia coincide con `counter` en todas las filas y su etiqueta de antena vale 2. En cada fila vienen las dos antenas, aunque `rx_ant` diga siempre 1.

Se actualizaron los comentarios de `uwb/config.py` y el README. El código no cambia. Solo queda por confirmar que cada tap equivale a 15 cm.

### Lo que no cuadra

El script guarda por grabación una carpeta `cir_AAMMDD_HHMMSS/` con un `.bin` por medida, `index.csv`, `cir_summary.csv`, `cir_headers.csv`, `presence_raw.csv` y `cir_all.npy`. No escribe la columna `label`, así que **tiene que haber otro script que convierte esto a CSV**. Si un día os pasan la carpeta, el programa no la sabrá leer: o que os pasen siempre el CSV, o escribir un lector de la carpeta (con la etiqueta en `sesiones.csv`).

### Dos cosas nuevas

1. **La placa trae su propio detector de presencia**, que da distancia y ángulo y se guarda en `presence_raw.csv`. Sirve para comparar con vuestros modelos o como dato extra.
2. **Con dos antenas se puede saber la dirección.** Ayudaría con alguien fuera pero más cerca que la pared del fondo. Ahora el proyecto solo usa la primera antena.

### Qué preguntar al grupo de la placa

1. ¿Con qué script hacen los CSV con la columna `label`?
2. ¿Pueden seguir pasando los CSV así?
3. ¿Pueden guardar también `presence_raw.csv` de cada grabación?
4. ¿Cuántos centímetros hay entre tap y tap?

---

## 9. Guardar la conversación

**Pregunta:** crea una carpeta que se llame claude y guarda esta conversación como conversacion.md.

**Respuesta:** guardada en `claude/conversacion.md`.

---

## 10. ¿Se puede saber a qué distancia está la persona?

**Pregunta:** con los datos de la CIR que proporciona la placa, cuando la placa detecte a una persona, ¿podemos saber a qué distancia está?

**Respuesta:**

Sí. **Cada tap del CIR corresponde a una distancia a la placa**, así que, cuando algo se mueve, se puede saber a cuántos metros está. Pero con vuestras grabaciones el resultado todavía no es fiable.

### Cómo se calcula

1. Se quita lo que no se mueve: paredes, muebles y el eco de la propia placa.
2. Se busca el tap que más cambia: es donde está la persona.
3. Se convierte el tap a metros:

```
distancia = (tap − 5) × 0,15 m
```

El 5 es el tap de distancia cero, medido en vuestros CSV. Los 0,15 m por tap todavía no están confirmados. Por ejemplo, el tap 25 son (25 − 5) × 0,15 = 3 m.

### Qué sale con la grabación real

Con `cir_dentro_20261008_134814.csv`, calculando cada 2 segundos, la distancia sale **siempre entre 0,45 y 0,75 m** durante los 145 segundos. Puede ser que la persona estuviera realmente a medio metro, o que sea un resto del eco de la propia placa (0,45 m es justo donde el código empieza a mirar). Para saberlo hacen falta la distancia real de la persona en esa grabación y una grabación de sala vacía.

### Limitaciones

- Precisión de unos 15 cm, lo que mide un tap.
- Los ecos rebotados salen más lejos; por eso se toma el tap que más cambia.
- No se ve nada a menos de 0,45 m.
- Solo da distancia, no dirección: para eso hacen falta las dos antenas, y ahora se usa una.

### En el proyecto

El código ya calcula esta distancia, pero no la devuelve como resultado: `inspect_csv.py` la imprime, `plot_session.py` la dibuja y el modelo la usa por dentro (`peak_rel_wall_m`). Se puede hacer que `PresenceDetector` la devuelva junto a «inside / outside».

La placa también trae su propio detector de presencia, que imprime distancia y ángulo.

---

## 11. De dónde salen los 15 cm por tap y lo de `presence_raw.csv`

**Pregunta:** ¿cómo sabes que cada tap son 15 cm? ¿Y cómo sabes esto del fichero presence_raw.csv?

**Respuesta:**

Son dos fuentes distintas, y en ninguno de los dos casos está comprobado con datos.

### Los 15 cm por tap

No se ha medido. Sale del resumen de la nota de NXP AN13989 que hizo la sesión anterior (`conversacion.md`); la nota no se volvió a leer en esta sesión. Tiene sentido físico: una muestra cada ~1 ns, en 1 ns la luz recorre 30 cm, y como la señal va y vuelve, la distancia es la mitad, 15 cm. Pero el script de la placa no dice cada cuánto muestrea el chip, así que en `uwb/config.py` sigue marcado con CONFIRMAR.

Para comprobarlo: grabar a una persona quieta a una distancia medida, por ejemplo 3 m, y mirar en qué tap aparece. En el tap 25, son 15 cm por tap; en el tap 30, serían 12 cm, y habría que cambiar `TAP_M` en `config.py`.

### `presence_raw.csv`

Sale de leer el código del script de captura; nunca se ha visto un archivo real. `main()` lo crea con la cabecera `time,n,hdr,payload_hex`; `save_presence_raw()` añade una fila con cada notificación del detector de la placa (bytes `69 0A`); y `read_from_serial_port()` lee de ella la distancia y el ángulo y los imprime.

Correcciones a la respuesta anterior:

1. `presence_raw.csv` no guarda la distancia calculada, sino los bytes en bruto. La distancia y el ángulo en claro solo se imprimen en la consola; en el archivo están en los bytes 10–11 (distancia) y 12 (ángulo).
2. El ejemplo `230cm` / `-15deg` era inventado.
3. El propio script dice que guarda los bytes para identificar campos más tarde, así que no está claro qué significa cada uno.

Preguntas para el grupo de la placa: cuántos centímetros equivale cada tap (o una grabación a distancia medida), y un `presence_raw.csv` con la salida de consola de la misma grabación.

---

## 12. Comandos para ejecutar el programa

**Pregunta:** dime los comandos para ejecutar el programa.

**Respuesta:**

Desde el terminal de VSCode:

```bash
cd "/Users/judithibanez/Desktop/uwb ML"
```

**Entrenar y comparar los tres modelos (datos falsos):**

```bash
.venv/bin/python train_all.py
```

O uno a uno:

```bash
.venv/bin/python train_rf.py      # Random Forest     -> results/rf/
.venv/bin/python train_gb.py      # Gradient Boosting -> results/gb/
.venv/bin/python train_svm.py     # SVM               -> results/svm/
.venv/bin/python compare.py       # compara los tres
```

**Ver grabaciones como imagen:**

```bash
.venv/bin/python plot_session.py data/synthetic/room0_vacia_none_0.csv
.venv/bin/python plot_session.py data/synthetic/room0_dentro_walking_0.csv
.venv/bin/python plot_session.py data/synthetic/room0_fuera_walking_0.csv
.venv/bin/python plot_session.py data/real/cir_dentro_20261008_134626.csv
.venv/bin/python plot_session.py data/real/cir_dentro_20261008_134814.csv
```

**Resumen de las grabaciones reales:**

```bash
.venv/bin/python inspect_csv.py data/real/*.csv
```

**Probarlo en directo** (después de `train_all.py`):

```bash
.venv/bin/python demo_realtime.py results/rf/model.joblib data/synthetic/room0_dentro_walking_0.csv
.venv/bin/python demo_realtime.py results/rf/model.joblib data/synthetic/room0_vacia_none_0.csv
```

**Opciones extra:**

```bash
.venv/bin/python train_all.py --tune                # busca los mejores ajustes (más lento)
.venv/bin/python train_all.py --group session       # examina dejando fuera grabaciones, no salas
.venv/bin/python train_all.py --out results/prueba1 # guarda en otra carpeta
.venv/bin/python generate_synthetic.py --seed 1     # otros datos falsos (sobrescribe los actuales)
```

**Con datos reales**, después de rellenar `room_depth_m` en `data/real/sesiones.csv`:

```bash
.venv/bin/python train_all.py --data data/real --out results/2026-10-22
```

| Error | Solución |
|---|---|
| `No such file or directory: .venv/bin/python` | Hacer el `cd` |
| No existe `.venv` | `python3 -m venv .venv` y `.venv/bin/pip install -r requirements.txt` |
| No existe `data/synthetic/` | `.venv/bin/python generate_synthetic.py` |
| `compare.py` dice que no hay resultados | Primero `train_all.py` |

---

## 13. Guardar la conversación otra vez

**Pregunta:** guarda esta conversación en la carpeta que se llama claude.

**Respuesta:** añadidas las preguntas 10 a 13 a `claude/conversacion.md`.
