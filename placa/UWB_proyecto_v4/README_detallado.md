# Proyecto UWB: presencia y dentro/fuera con el radar SR250 (Murata Type2HQ EVK)

Todo el código y los documentos del proyecto en un solo sitio.

## Estructura

| Carpeta | Contenido |
|---|---|
| `codigo_radar/` | Programa que lee el radar por USB, quita el clutter, detecta presencia y mide distancia (versión v8). Se ejecuta con `main.py`. |
| `ml/` | `construir_dataset.py` genera `dataset_ml.csv` (una fila cada 0,5 s con rasgos de los últimos 2 s). `etiquetas.csv` dice qué etiqueta tiene cada tramo de cada sesión. `dataset_a_excel.py` lo convierte en `dataset_ml.xlsx`, listo para leer (filtros, colores, diccionario y resumen). `unir_datasets.py` junta los datasets ya creados de cada sesión. `construir_todo.py` construye el dataset de TODAS las sesiones de una vez a partir de la plantilla. `preparar_zip.py` crea un zip ligero con lo necesario de cada sesión. `entrenar_random_forest.py` entrena y evalúa un Random Forest dejando una sesión entera fuera cada vez. |
| `analisis/` | `reproducir_sesiones.py` repite el detector sobre grabaciones ya hechas (sin placa) para comparar ajustes. `presence_detect_original.py` es el detector antes de mis cambios. |
| `documentos/` | `plantilla_sesiones_completa.xlsx` (una fila por sesión, ya rellena con las 36 sesiones), `plantilla_sesiones.xlsx` (en blanco), `escenarios_ML.xlsx` (matriz de 74 escenarios de captura con seguimiento) y `coherencia_RX.xlsx` (medidas de coherencia entre las dos antenas). |

## Cómo usarlo

**Grabar con la placa** (necesita `pip install numpy matplotlib pyserial`):

    cd codigo_radar
    python main.py COM10 label=nombre_de_la_prueba

- Pulsa `b` con la sala vacía para capturar el fondo y espera a que termine la recalibración.
- No pulses `n` a mitad de una sesión.
- Cierra el programa con normalidad y espera a ver `Processing finished`. Se crea una carpeta `cir_AAMMDD_HHMMSS`: renómbrala según la matriz de escenarios.

**Repetir el detector sobre grabaciones** (por ejemplo, tras cambiar `config.py`):

    python analisis/reproducir_sesiones.py CARPETA_CON_SESIONES

**Generar el dataset de UNA grabación** (la carpeta `cir_AAMMDD_HHMMSS` que crea `main.py`):

    python ml/construir_dataset.py cir_AAMMDD_HHMMSS --persona-desde 20 --persona-hasta 85 --excel

- `--persona-desde` y `--persona-hasta` son los segundos (desde que arranca el detector) en que hubo alguien. Antes y después se pone NADIE, y 3 s alrededor de cada cambio van como DUDOSO.
- Si hubo alguien todo el rato: `--etiqueta PERSONA`.
- Si no sabes los segundos, ejecútalo sin esas opciones: te dice cuánto dura la sesión y cuándo marcó presencia el detector, como pista.
- Crea `dataset_ml.csv` y, con `--excel`, `dataset_ml.xlsx` (filtros, colores, diccionario y resumen) **dentro de esa misma carpeta**.

**Generar el dataset de VARIAS grabaciones:**

    python ml/construir_dataset.py CARPETA_CON_SESIONES --excel

`CARPETA_CON_SESIONES` tiene una subcarpeta por sesión (con `cir_clean_all.npy` y `presence_track.csv`) y un `etiquetas.csv` (sesion, t_ini_s, t_fin_s, etiqueta).

**Pasar un CSV ya hecho a Excel:**

    python ml/dataset_a_excel.py ml/dataset_ml.csv ml/dataset_ml.xlsx

Necesita `pip install pandas openpyxl numpy`. Los dos scripts de `ml/` tienen que estar juntos en la misma carpeta.

## Flujo de un día de captura

1. Crea una carpeta `grabaciones` junto a `codigo_radar` y abre ahí una terminal. Las carpetas `cir_AAMMDD_HHMMSS` se crean en la carpeta desde la que ejecutas `main.py`.
2. Graba, poniendo ya la etiqueta de la sesión: `py ..\codigo_radar\main.py COM10 label=FUERA_ZONA` (cambia el COM; usa `label=DENTRO` para los de dentro). Pulsa `b` con la sala vacía y espera a que termine la recalibración: ese momento es t=0 del dataset (aproximadamente).
3. Cierra la ventana de la gráfica y espera a ver `Processing finished`. Renombra la carpeta con el ID del escenario (por ejemplo `B03_rep1`).
4. Etiqueta esa sesión (desde `ml/`):

       py construir_dataset.py ..\grabaciones\B03_rep1 --persona-desde 25 --persona-hasta 85 --etiqueta-persona FUERA_ZONA --etiqueta-nadie FUERA_NO_ZONA_O_NADIE

   Si grabaste con `label=...`, ese nombre se usa solo para el tramo con gente y no hace falta `--etiqueta-persona`. Si lo pones, manda sobre el `label=`. Para un escenario sin nadie: `--etiqueta FUERA_NO_ZONA_O_NADIE`.
5. Al final, junta todas: `py unir_datasets.py ..\grabaciones --excel` crea `dataset_total.csv` y `dataset_total.xlsx`.

Para sesiones con transiciones (entrar o salir por la puerta), usa el modo de varias sesiones con un `etiquetas.csv` que tenga una línea por tramo.

## Forma sencilla: grabar todo y etiquetar al final

1. Graba todas las sesiones con `main.py` (con `label=DENTRO` o `label=FUERA_ZONA` si quieres). Apunta en `documentos/plantilla_sesiones.xlsx` una fila por sesión: nombre de la carpeta, qué había (DENTRO, FUERA_ZONA, FUERA_NO_ZONA o NADIE) y los segundos en que entras y sales. No hace falta renombrar las carpetas si apuntas su nombre tal cual.
2. Construye todo de una vez (desde `ml/`):

       py construir_todo.py ..\documentos\plantilla_sesiones.xlsx ..\grabaciones --excel

   Crea `dataset_total.csv` y `dataset_total.xlsx` en la carpeta de grabaciones, y avisa de carpetas que faltan o etiquetas mal escritas.
3. Para guardar o enviar las grabaciones: `py preparar_zip.py ..\grabaciones ..\documentos\plantilla_sesiones.xlsx` crea `grabaciones_ligero.zip` (unos 3-4 MB por sesión).

## Entrenar el Random Forest

    py ml\entrenar_random_forest.py ..\grabaciones\dataset_total.csv --sin-detector --guardar modelo_rf.joblib

Necesita `pip install pandas scikit-learn joblib`. Quita `sesion`, `t_s` y las filas DUDOSO, convierte la fase en seno y coseno, evalúa dejando una sesión entera fuera cada vez y muestra la matriz de confusión, la tasa de falsa apertura y la importancia de cada rasgo. Con `--sin-detector` no usa las columnas que salen del detector en directo. La importancia de cada rasgo solo se calcula con `--importancia` (es lo más lento). En tiempo real hay que calcular los rasgos con la misma función `preparar_rasgos`.

## Usar el modelo entrenado sobre una grabación

    py ml\predecir.py grabaciones\dataset_B03 modelo_rf.joblib

Calcula los rasgos con las mismas funciones que el dataset y crea `predicciones.csv` dentro de esa carpeta (clase y probabilidades cada 0,5 s). Si la sesión se usó para entrenar, el resultado sale optimista: pruébalo con sesiones nuevas.

## Qué hace el detector (resumen)

1. **Clutter removal** (`clutter.py`): alinea cada notificación contra una referencia, la resta y actualiza la referencia solo en los taps sin eco, para no absorber a una persona quieta.
2. **Presencia** (`presence_detect.py`): mide la varianza temporal del residuo en cada tap, con una rama «quieta» (ventana larga) y otra de «movimiento» (ventana corta). El score es varianza / suelo, con el suelo = máximo entre la mediana local y un suelo aprendido con la sala vacía.
3. **Decisión:** SI si el score supera 2,2 durante 0,6 s; se mantiene mientras supere 1,6; tras perder el eco se retiene 2 s (1 s si el eco se está apagando).
4. **Distancia:** centroide sub-tap del pico, suavizado. Zona válida de 0,5 a 3,6 m (ajustada a una habitación de 3,5 m).

## Qué cambió en la v8 respecto al original

- Si la varianza **absoluta** en la posición de la persona cae por debajo del 60 % de la de hace 2 s durante 0,5 s, se considera que se ha ido y la retención baja a 1 s. (El score no sirve para esto: se mantiene casi constante mientras todo decae.)
- Los ecos que se apagan no se aceptan como candidatos nuevos y el reenganche a otro pico fuerte pasa de 2 s a 0,4 s.
- Alcance máximo de 8 m a 3,6 m y zona ciega de 0,8 m a 0,5 m.

Parámetros nuevos en `config.py`: `PRESENCE_HOLD_FADE_S`, `PRESENCE_FADE_RATIO`, `PRESENCE_FADE_CONFIRM_S`, `PRESENCE_REACQ_FADE_S`.

**Resultado con las grabaciones disponibles:** el NO llega unos 3-7 s después de que el CIR queda plano, frente a 12-20 s con el original (en una sesión el original nunca llegó a NO). En directo se midió ~8 s. Se probó filtrar también la rama de movimiento y acortar la ventana a 2 s, y se descartaron por provocar falsos NO.

## Avisos

- **Las etiquetas de `etiquetas.csv` son provisionales** (NADIE, PERSONA, DUDOSO): salen de los avisos del chip y de cuándo vuelve el CIR a quedar plano, no de posiciones medidas. Con ellas no se puede medir el acierto de un ML.
- **Todas las grabaciones actuales son con el radar mirando hacia dentro de la habitación.** Para el proyecto (dentro o fuera de la puerta) hay que grabar con el radar en la puerta mirando hacia fuera, siguiendo `documentos/escenarios_ML.xlsx`.
- **No probado:** la zona ciega de 0,5 m solo se ha comprobado a mano (mide bien a 0,5 m), el filtro de coherencia entre antenas no está implementado y no hay ningún modelo de ML entrenado todavía.
- No se incluyen los datasheets ni el SDK de NXP. Su licencia exige tratarlos como confidenciales y prohíbe usar el software como datos de entrenamiento de IA.


## Novedades de la v3

- **36 sesiones** (A, B hasta B20, C01-C13, D01-D06). 33 entran en el dataset; D01, D02 y D03 están PENDIENTES (faltan los segundos de cruce de la puerta).
- **Clases especiales en la plantilla:** `TRAMOS` (la sesión cambia de clase; los tramos están en `grabaciones/tramos_extra.csv`) y `PENDIENTE` (no entra).
- **`entrenar_random_forest.py --binario`:** junta DENTRO con FUERA_NO_ZONA_O_NADIE y deja dos clases, FUERA_ZONA y "no abrir".
- **Evaluación:** una sesión entera fuera cada vez (antes, con más de 15 sesiones, usaba 5 grupos).
- **Resultados con estos datos** (en `resultados/`): 3 clases 91,9 %; abrir o no abrir 95,5 % (falsa apertura 2,7 %, fallo de apertura 7,1 %).
- **Hallazgo:** a 1 m, quien está dentro casi no se distingue de la sala vacía (energía cerca ~28-29 dB frente a 59,6 dB de quien está fuera; coherencia 0,2 frente a 0,99). Ver `analisis/comparacion_dentro_fuera.png`.
