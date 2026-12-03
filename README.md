# Radar UWB (SR250) en la puerta: ¿hay que abrir? — parte de ML

El radar está en la puerta, mirando hacia fuera. El objetivo del proyecto es decidir si se abre la puerta, en dos etapas:

1. **INSIDE / OUTSIDE** (lo que está hecho): ¿hay alguien fuera, en el rango de 1,5 m de la puerta (INSIDE) o no (OUTSIDE)? El modelo solo decide esto; todavía no sabe nada de abrir.
2. **Intención** (por hacer): si hay alguien en la zona, ¿quiere entrar? Solo entonces se abre.

Para la etapa 1 se comparan tres modelos de ML (Random Forest, Gradient Boosting y SVM) con el mismo código, los mismos repartos y las mismas métricas, para poder elegir el que mejor funciona.

## Clases

`inside` quiere decir **fuera de la puerta, en el rango de 1,5 m**, no «dentro de la habitación». Las etiquetas de la placa se pasan a dos clases (`BOARD_LABEL_MAP` en `uwb/config.py`):

| Etiqueta de la placa | Qué es | Clase |
|---|---|---|
| `FUERA_ZONA` | fuera de la puerta, a menos de 1,5 m | `inside` |
| `FUERA_NO_ZONA_O_NADIE` | fuera, a más de 1,5 m, o no hay nadie | `outside` |
| `DENTRO` | dentro de la habitación | `outside` |
| `DUDOSO` | 3 s alrededor de cada cambio de etiqueta | no se usa |

El radio de 1,5 m (`UNLOCK_ZONE_M`) es un supuesto, pendiente de confirmar con MobileKnowledge.

## Puesta en marcha

El entorno `.venv` ya está creado. Si hay que rehacerlo:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Entrenar y evaluar con los datos reales

Los datos reales son la tabla que entrega el grupo de la placa (`data/real/dataset_total_DD_MM.csv`, ver «Datos»). El comando principal es uno solo:

```bash
.venv/bin/python cross_validate.py --data data/real/dataset_total_16_11.csv --note "qué ha cambiado"
```

Hace una **validación cruzada** de los tres modelos y guarda todo en `results/16_11/` (la fecha sale del nombre del dataset):

- **5 pliegues por sesiones enteras**: en cada pliegue se entrena con el 80 % de las sesiones y se prueba con el 20 % restante, que el modelo no ha visto. Las filas de una sesión se solapan (ventanas de 2 s cada 0,5 s), así que nunca se reparten filas sueltas.
- Los pliegues están **estratificados** por la etiqueta original, para que cada test tenga sesiones de FUERA_ZONA, FUERA_NO_ZONA_O_NADIE y DENTRO.
- Se **repite 6 veces** con otro orden de sesiones: 30 tests, y cada sesión está en test exactamente 6 veces. Los tres modelos usan los mismos pliegues.
- Todas las métricas y gráficas salen **solo de los tests**. Al final, cada modelo se entrena con todas las sesiones (`model.joblib`) para usarlo después.

| Opción | Qué hace |
|---|---|
| `--data` | la tabla de la placa (`.csv` o `.xlsx`) |
| `--note` | una línea sobre qué cambia en este dataset; va al historial |
| `--out` | carpeta de resultados (por defecto `results/DD_MM`) |
| `--folds 5`, `--repeats 6`, `--seed 0` | el protocolo. **No los cambiéis entre datasets**, o los resultados dejan de ser comparables |
| `--with-detector` | añade las columnas del detector en directo (`score_*`, `dist_detector_m`…), solo para comparar |
| `--no-importance` | se salta la importancia de características (más rápido) |

Tarda alrededor de un minuto. No lancéis dos entrenamientos a la vez: Gradient Boosting usa todos los núcleos y, con dos procesos, se queda casi parado.

Para pruebas rápidas siguen estando `train_all.py` (un solo reparto 80/20, con `compare.py`) y `train_all.py --loso` (una sesión fuera cada vez). No sirven para elegir modelo.

## Test final (`test_final.py`)

Con el dataset definitivo, la tabla de la placa se parte por grabaciones en `data/real/dataset_total_desarrollo.csv` (66 grabaciones: con esto se valida y se entrena) y `data/real/dataset_total_test.csv` (28 grabaciones, una repetición de cada escenario, apartadas). El flujo completo, solo con este proyecto y su `.venv`:

```bash
.venv/bin/python cross_validate.py --data data/real/dataset_total_desarrollo.csv --out results/total_desarrollo
.venv/bin/python cross_validate.py --data data/real/dataset_total_desarrollo.csv --with-detector --out results/total_desarrollo_detector
.venv/bin/python test_final.py
```

`test_final.py` carga los `model.joblib` de esas dos carpetas (entrenados con las 66 grabaciones), los prueba con las 28 del test y guarda en `results/test_final/` las mismas métricas que la validación cruzada, con la media de la validación cruzada al lado (`resumen.csv`), el acierto por grabación y por situación, las predicciones y las matrices de confusión. No entrena nada. Se para si alguna grabación del test se usó para entrenar.

El test se mira **una sola vez** y no sirve para elegir modelo, umbral ni columnas: eso se decide con la validación cruzada. Si después de mirarlo se cambia algo, su número deja de ser una prueba final.

## Cómo trabajar cuando llegan datos nuevos

No se borra nada: cada versión del dataset tiene su carpeta de resultados al lado de las anteriores.

1. Guardad la tabla nueva con su fecha en `data/real/dataset_total_DD_MM.csv`, sin sobrescribir la anterior.
2. Lanzad `cross_validate.py --data data/real/dataset_total_DD_MM.csv --note "..."`. En `--note`, una línea sobre qué ha cambiado (sesiones nuevas, etiquetas corregidas).
3. Mirad `results/historial.csv`: una línea por modelo y dataset, con las métricas medias, el número de sesiones y un hash del archivo. Si se repite un dataset, sus líneas se sustituyen.
4. Al añadir sesiones cambian los pliegues. Para ver si un cambio mejora de verdad, mirad también `sesiones.png` en las sesiones que estaban en las dos versiones.
5. Guardad aparte un **test final**: sesiones grabadas otro día o con otras personas que no se usen para elegir modelo ni umbral. Solo sirven para el número final.

Los resultados no hace falta guardarlos aparte: se regeneran a partir del dataset y el código.

## Resultados actuales (dataset del 16/11)

33 sesiones, 4.422 ventanas, sin columnas del detector. Validación cruzada de 5 pliegues × 6 repeticiones (media y desviación de los 30 tests):

| | Exactitud equilibrada | Falsos INSIDE | INSIDE no detectados | INSIDE detectados con 1 % de falsos INSIDE |
|---|---|---|---|---|
| Random Forest | 94,3 % ± 3,6 | 4,0 % ± 3,2 | 7,4 % ± 6,6 | 85 % |
| Gradient Boosting | 94,5 % ± 4,2 | 4,7 % ± 3,8 | 6,3 % ± 6,9 | 86 % |
| SVM (RBF) | 96,1 % ± 1,9 | 2,8 % ± 3,3 | 5,0 % ± 3,7 | 86 % |

- La SVM es la mejor en 17 de los 30 tests y la más estable (menos desviación). Con el umbral actual comete menos errores de los dos tipos.
- Si se exige un 1 % de falsos INSIDE, los tres detectan casi lo mismo (85–86 %): la ventaja de la SVM está sobre todo en su umbral por defecto.
- Las peores sesiones son `B08_dreta` (60° a la derecha: 46 % de error con RF, 15 % con SVM), `B13` y `B09` (peores con SVM, 28–29 %), `B04` y `D06`.
- Con los datos de un solo día y una sola persona, la diferencia entre modelos todavía es pequeña frente a lo que varía de un test a otro.

## Qué guarda `cross_validate.py`

En `results/DD_MM/`:

| Archivo | Contenido |
|---|---|
| `comparacion.png` | la gráfica para comparar los modelos (abajo) |
| `sesiones.png` | error de cada modelo en cada sesión, contando solo las veces que estuvo en test |
| `pliegues.csv` | una fila por modelo y pliegue, con todas las métricas |
| `predicciones.csv` | cada ventana de test de cada pliegue, con su predicción y probabilidad |
| `resumen.json` | qué dataset (y su hash), qué sesiones, el protocolo y las métricas medias |
| `<modelo>/confusion.png` | matriz de confusión con los 30 tests juntos |
| `<modelo>/importance.csv` / `.png` | cuánto cae el acierto en test al desordenar cada característica (media de los pliegues) |
| `<modelo>/model.joblib` | el modelo entrenado con todas las sesiones |

Y `results/historial.csv`, con una línea por modelo y dataset.

`comparacion.png`:

- A y B: falsos INSIDE (dice INSIDE y era OUTSIDE) e INSIDE no detectados (era INSIDE y dice OUTSIDE) en cada pliegue. Cada punto es un test.
- C: exactitud equilibrada en cada pliegue.
- D: curva al mover el umbral de probabilidad, con todas las ventanas de test juntas. El punto es el umbral actual; el recuadro dice cuántos INSIDE se detectan si solo se admite un 1 % de falsos INSIDE.
- E: acierto por situación (fuera a menos de 1,5 m, fuera a más de 1,5 m o nadie, dentro de la habitación).

### Cómo leer los resultados

- **Exactitud equilibrada**: la media del acierto en cada clase. Es la métrica principal, porque no se infla si hay más ventanas de una clase.
- **Falsos INSIDE**: dice INSIDE y era OUTSIDE (la persona estaba a más de 1,5 m, dentro de la habitación, o no había nadie).
- **INSIDE no detectados**: era INSIDE (alguien a menos de 1,5 m) y dice OUTSIDE.
- **Acierto por situación**: separa `dentro` de `fuera_no_zona_o_nadie`, para ver cuál de los dos casos falla.

## Datos: la tabla de la placa

El grupo de la placa graba con su programa (`placa/UWB_proyecto_v4/codigo_radar/main.py`) y construye la tabla con su `ml/construir_dataset.py`. No es CIR: es **una fila cada 0,5 s con rasgos de los últimos 2 s**, calculados con las dos antenas sobre el CIR ya sin fondo, en los taps de 0,45 a 3,6 m.

| Columna | Qué es |
|---|---|
| `sesion`, `t_s`, `etiqueta` | sesión (ID del escenario), segundo y etiqueta |
| `energia_cerca_db`, `energia_lejos_db` | energía de lo que se mueve hasta ~1,5 m y más allá |
| `pico_residuo_db`, `tap_pico_residuo_m` | altura y distancia del pico de la potencia del residuo |
| `tap_fuerte_m` | distancia del tap con más variación |
| `coherencia_RX`, `dif_fase_RX_grados`, `ratio_potencia_RX_db` | relación entre las dos antenas en ese tap (la fase se pasa a seno y coseno) |
| `score_*`, `detector_presente`, `dist_detector_m`, `dist_std_m`, `pendiente_m_s` | salen del detector de presencia en directo: por defecto **no se usan** |

- Las columnas del detector se quitan para que el modelo no copie la regla con la que se etiquetaron algunas sesiones. Las etiquetas por tramos de las sesiones que cambian de clase (B11–B18) todavía no las ha confirmado el grupo de la placa.
- La matriz de escenarios que se van a grabar está en `data/real/escenarios_ML.xlsx` (74 escenarios en bloques A–F). El dataset del 16/11 cubre 29.
- Montaje: placa en la puerta mirando hacia fuera. **Si se mueve la placa o se cambia de puerta, hay que volver a grabar y entrenar.**

## Tiempo real: estado

**Todavía no está listo para los modelos de la tabla de la placa.** `uwb/realtime.py` (`PresenceDetector`) solo sirve para los modelos entrenados con el CIR (ver el final), y rechaza a propósito los de la tabla. El `predecir.py` de la placa funciona sobre grabaciones ya hechas, no en directo.

Falta:

1. Un detector en directo que guarde los últimos 2 s del CIR sin fondo (las dos antenas) y el historial del detector, y cada 0,5 s calcule los rasgos con **la misma** función `rasgos_ventana()` de `construir_dataset.py`, los prepare como `uwb/board_table.py` (fase en seno y coseno, sin columnas del detector) y los pase al `model.joblib`.
2. La lógica de decisión: abrir solo si la probabilidad supera el umbral durante varias ventanas seguidas, y no volver a abrir enseguida. El umbral se elige con la curva D de `comparacion.png`.
3. Engancharlo a `main.py` de la placa, donde entra cada CIR limpio (`push_frame()`).

## Siguiente etapa: decidir si abrir

Estar en la zona no basta: quien pasa de largo a 0,5–1 m (B14, B15) o se acerca y se va (B17) está en la zona y no quiere entrar. Plan:

- Añadir al dataset una etiqueta aparte, `abrir` (SI/NO), sin tocar la de zona. Fuera de la zona siempre es NO. Hay que acordar en equipo desde qué momento es SI.
- Rasgos de trayectoria con más memoria (4–6 s): tendencia de la distancia, tiempo en la zona, variación de la fase entre antenas (el ángulo cambia al pasar de largo).
- Comparar una regla sencilla («en la zona y se acerca, o lleva quieto más de X s») con un clasificador de ML.
- Hacen falta más grabaciones de los casos NO (B14, B15, B17) y de acercarse y entrar.

La lista completa de lo que falta está en la to-do list del proyecto: https://claude.ai/artifact/SAHNZVqmGMXTJxmfCo7kXY

## Estructura del proyecto

```
uwb ML/
├── train_rf.py, train_gb.py, train_svm.py   entrenar cada modelo
├── cross_validate.py                        validación cruzada de los tres modelos (el comando principal)
├── test_final.py                            prueba los modelos ya entrenados con el test apartado
├── train_all.py, compare.py                 pruebas rápidas: un reparto 80/20 o --loso
├── xlsx_to_csv.py                           pasar el .xlsx de la placa a .csv
├── inspect_csv.py, plot_session.py          revisar una grabación de CIR
├── demo_realtime.py                         probar PresenceDetector con una grabación de CIR
├── generate_synthetic.py                    crear datos simulados de CIR
├── uwb/                                     el código del proyecto
├── data/
│   ├── real/                                dataset_total_DD_MM.csv/.xlsx y escenarios_ML
│   ├── pruebas/                             grabaciones sin etiqueta, solo para revisar el código
│   └── synthetic/                           datos simulados (se regeneran)
├── results/                                 una carpeta por dataset, test_final/ e historial.csv (se regeneran); lo antiguo en old/
├── placa/UWB_proyecto_v4/                   lo del grupo de la placa (no se toca)
│   ├── codigo_radar/                        su programa de captura y el detector de presencia
│   ├── ml/                                  construir_dataset.py y su Random Forest
│   ├── grabaciones/                         las sesiones (cir_clean_all.npy, presence_track.csv)
│   ├── documentos/                          plantilla de sesiones y matriz de escenarios
│   └── LEEME.txt, README_detallado.md       su documentación
└── claude/                                  conversaciones guardadas con Claude
```

## Qué hay en cada archivo de `uwb/`

| Archivo | Qué hace |
|---|---|
| `config.py` | Constantes: clases, `BOARD_LABEL_MAP`, `UNLOCK_ZONE_M`, y las del CIR (taps, cadencia, ventanas) |
| `board_table.py` | Lee la tabla de la placa y pasa sus etiquetas a `inside`/`outside` |
| `models/random_forest.py`, `gradient_boosting.py`, `svm.py` | Cada modelo: hiperparámetros y rejilla de `--tune`. Para cambiar un modelo, se edita solo su archivo |
| `training.py` | Entrenar y evaluar un modelo, métricas, reparto 80/20 y `--loso`; lo usan `cross_validate.py` y los `train_*.py` |
| `plots.py` | Gráficas |
| `dataset.py`, `preprocess.py`, `features.py` | Lectura del CIR y características por ventana (camino del CIR) |
| `realtime.py` | `PresenceDetector` para los modelos del CIR |
| `simulator.py` | Grabaciones sintéticas de CIR |

## Camino secundario: modelos con el CIR

Antes de tener la tabla de la placa, el proyecto se hizo para entrenar directamente con el CIR de cada grabación (`ml_dataset.csv`, que el programa de captura guarda en cada carpeta `cir_AAMMDD_HHMMSS/`). Sigue funcionando, pero **ahora no es el camino principal**. Sus clases son las mismas palabras con otro sentido: `inside` = alguien dentro de la sala, `outside` = sala vacía o persona fuera.

```bash
.venv/bin/python generate_synthetic.py      # 30 grabaciones simuladas en data/synthetic/
.venv/bin/python train_all.py               # por defecto usa data/synthetic
.venv/bin/python train_all.py --data data/real_cir --out results/cir   # con carpetas cir_* reales
```

- `ml_dataset.csv` tiene una fila por notificación (20 por segundo): `session, scenario, idx, time_epoch, presence, valid, dist_cm, aoa_deg, gap_ms`, el I/Q de las dos antenas (`rx1_*`, `rx2_*`, 114 taps de 15 cm; el tap 0 es 0 m) y la fase entre ellas (`pdoa_*`). Se usa la RX1.
- La etiqueta es `scenario` (`main.py scenario=...`): `dentro` → `inside`; `fuera` y `vacia` → `outside` (`LABEL_MAP`). Si se graba sin `scenario=`, no se puede entrenar.
- El CIR ya viene sin fondo; el proyecto solo resta la media de cada ventana de 6 s y calcula 23 características por franjas de distancia (20 respecto a la pared si se conoce su distancia).
- `sesiones.csv` (opcional, `file,room,person,activity,room_depth_m`) sirve para repartir salas enteras o dar la distancia a la pared.
- `inspect_csv.py` y `plot_session.py` resumen y dibujan una grabación antes de entrenar. `data/pruebas/cir_261027_125142/` es una grabación sin etiqueta para probarlos.
- Los porcentajes con datos simulados **no dicen nada del rendimiento real**: el eco de la persona y la pared del simulador son inventados. Solo demuestran que el código funciona.
- Los modelos de este camino sí funcionan con `PresenceDetector`:

```python
from uwb.realtime import PresenceDetector

detector = PresenceDetector("results/cir/gb/model.joblib", frame_rate=20)
result = detector.push(trama)   # trama: CIR sin fondo, 114 taps (o 120 muestras, o [antenas, taps])
if result is not None:          # una decisión por segundo, tras los primeros 6 s
    clase, p_inside = result
```
