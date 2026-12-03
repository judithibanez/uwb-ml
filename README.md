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

Los datos reales son la tabla que entrega el grupo de la placa (ver «Datos»). El dataset con el que se trabaja ahora es `data/real/dataset_total_desarrollo.csv`. El comando principal es uno solo:

```bash
.venv/bin/python cross_validate.py --data data/real/dataset_total_desarrollo.csv --out results/total_desarrollo --note "qué ha cambiado"
```

Hace una **validación cruzada** de los tres modelos y guarda todo en la carpeta de `--out`. Sin `--out`, la carpeta es `results/DD_MM/` si el nombre del dataset lleva fecha, o `results/<nombre del dataset>/` si no la lleva:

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

Con el dataset definitivo, la tabla de la placa se parte por grabaciones en `data/real/dataset_total_desarrollo.csv` (66 grabaciones: con esto se valida y se entrena) y `data/real/dataset_total_test.csv` (28 grabaciones apartadas: una repetición de 28 de los 32 escenarios; A04, B07_d, B08_i y B16_di no tienen ninguna en el test). Ninguna grabación está en los dos. Como el test tiene otras repeticiones de escenarios que también están en desarrollo, mide si el modelo acierta con **grabaciones nuevas de situaciones conocidas**, no con situaciones que no ha visto nunca. El flujo completo, solo con este proyecto y su `.venv`:

```bash
.venv/bin/python cross_validate.py --data data/real/dataset_total_desarrollo.csv --out results/total_desarrollo
.venv/bin/python cross_validate.py --data data/real/dataset_total_desarrollo.csv --with-detector --out results/total_desarrollo_detector
.venv/bin/python test_final.py
```

`test_final.py` carga los `model.joblib` de esas dos carpetas (entrenados con las 66 grabaciones), los prueba con las 28 del test y guarda en `results/test_final/` las mismas métricas que la validación cruzada, con la media y la desviación de la validación cruzada al lado (`resumen.csv`), una gráfica resumen (`resumen.png`), el acierto por grabación y por situación, las predicciones y las matrices de confusión. También escribe el resumen en la consola. No entrena nada. Se para si alguna grabación del test se usó para entrenar.

El test se mira **una sola vez** y no sirve para elegir modelo, umbral ni columnas: eso se decide con la validación cruzada. Si después de mirarlo se cambia algo, su número deja de ser una prueba final.

## Cómo trabajar cuando llegan datos nuevos

No se borra nada: cada versión del dataset tiene su carpeta de resultados al lado de las anteriores.

1. Guardad la tabla nueva con su fecha en `data/real/dataset_total_DD_MM.csv`, sin sobrescribir la anterior.
2. Lanzad `cross_validate.py --data data/real/dataset_total_DD_MM.csv --note "..."`. En `--note`, una línea sobre qué ha cambiado (sesiones nuevas, etiquetas corregidas).
3. Mirad `results/historial.csv`: una línea por modelo y dataset, con las métricas medias, el número de sesiones y un hash del archivo. Si se repite un dataset, sus líneas se sustituyen.
4. Al añadir sesiones cambian los pliegues. Para ver si un cambio mejora de verdad, mirad también `sesiones.png` en las sesiones que estaban en las dos versiones.
5. Guardad aparte un **test final**: grabaciones que no se usen para elegir modelo ni umbral, y que solo sirvan para el número final. El del dataset definitivo ya está apartado (`dataset_total_test.csv`) y ya se ha mirado. Si llegan grabaciones de otro día o de otras personas, conviene apartar un test nuevo con ellas.

Los resultados no hace falta guardarlos aparte: se regeneran a partir del dataset y el código.

## Resultados actuales (dataset definitivo, 3/12)

| | Grabaciones | Ventanas | INSIDE (`FUERA_ZONA`) | OUTSIDE |
|---|---|---|---|---|
| Desarrollo (`dataset_total_desarrollo.csv`) | 66 | 1.328 | 391 | 937 |
| Test (`dataset_total_test.csv`) | 28 | 543 | 137 | 406 |

Los modelos se entrenaron con el `.venv` de este proyecto (scikit-learn 1.6.1), con y sin las columnas del detector. Todos usan su umbral por defecto: no se ha ajustado nada con el test.

La gráfica resumen (`results/test_final/resumen.png`, la genera `test_final.py`). Arriba, para cada modelo: el punto lleno es el test, y el punto hueco con su línea es la validación cruzada (media ± desviación). Abajo, el acierto de cada modelo en cada situación del test.

![Resumen de resultados](results/test_final/resumen.png)

### Validación cruzada (66 grabaciones de desarrollo)

5 pliegues × 6 repeticiones: media y desviación de los 30 tests (`results/total_desarrollo/` y `results/total_desarrollo_detector/`).

| Columnas | Modelo | Exactitud equilibrada | Falsos INSIDE | INSIDE no detectados | INSIDE detectados con 1 % de falsos INSIDE |
|---|---|---|---|---|---|
| sin detector | Random Forest | 93,2 % ± 4,9 | 3,1 % ± 3,7 | 10,6 % ± 8,9 | 82,7 % |
| sin detector | Gradient Boosting | 92,9 % ± 3,8 | 5,3 % ± 5,1 | 8,8 % ± 7,4 | 80,0 % |
| sin detector | SVM (RBF) | 91,9 % ± 5,3 | 7,6 % ± 6,9 | 8,6 % ± 8,3 | 57,2 % |
| con detector | Random Forest | 93,4 % ± 4,9 | 3,4 % ± 3,6 | 9,9 % ± 9,0 | 80,8 % |
| con detector | Gradient Boosting | 93,8 % ± 3,5 | 4,0 % ± 3,7 | 8,3 % ± 7,3 | 81,1 % |
| con detector | SVM (RBF) | 93,4 % ± 4,1 | 8,0 % ± 6,4 | 5,3 % ± 5,2 | 55,8 % |

### Test final (28 grabaciones apartadas)

Los `model.joblib` entrenados con las 66 grabaciones de desarrollo, probados una sola vez con el test (`results/test_final/`):

| Columnas | Modelo | Exactitud equilibrada | Falsos INSIDE | INSIDE no detectados | AUC | INSIDE detectados con 1 % de falsos INSIDE | Exactitud equilibrada en validación cruzada |
|---|---|---|---|---|---|---|---|
| sin detector | Random Forest | 92,1 % | 0,5 % | 15,3 % | 0,987 | 86,1 % | 93,2 % |
| sin detector | Gradient Boosting | 93,7 % | 0,2 % | 12,4 % | 0,981 | 91,2 % | 92,9 % |
| sin detector | SVM (RBF) | 94,0 % | 5,4 % | 6,6 % | 0,977 | 75,2 % | 91,9 % |
| con detector | Random Forest | 92,9 % | 1,0 % | 13,1 % | 0,992 | 86,9 % | 93,4 % |
| con detector | Gradient Boosting | 93,1 % | 0,7 % | 13,1 % | 0,991 | 86,9 % | 93,8 % |
| con detector | SVM (RBF) | 94,4 % | 6,2 % | 5,1 % | 0,983 | 62,8 % | 93,4 % |

Acierto por situación en el test:

| Situación | RF | GB | SVM | RF + detector | GB + detector | SVM + detector |
|---|---|---|---|---|---|---|
| `FUERA_ZONA` (INSIDE) | 84,7 % | 87,6 % | 93,4 % | 86,9 % | 86,9 % | 94,9 % |
| `FUERA_NO_ZONA_O_NADIE` | 99,3 % | 100 % | 92,2 % | 98,6 % | 99,3 % | 90,1 % |
| `DENTRO` | 99,6 % | 99,6 % | 95,9 % | 99,3 % | 99,3 % | 95,9 % |

### Cómo leer estos resultados

- **El test confirma la validación cruzada.** Ninguno de los 6 modelos cambia más de 2,1 puntos de exactitud equilibrada de uno a otro, así que no hay señal de sobreajuste.
- **Hay dos tipos de modelo.** RF y GB casi nunca dan un INSIDE falso (como mucho un 1 % en el test), pero se les escapan entre un 12 % y un 15 % de las ventanas INSIDE. La SVM detecta más INSIDE (se le escapan un 5–7 %), pero da como INSIDE un 5–6 % de las que no lo son. Si lo más grave es un falso INSIDE, RF y GB son la opción más segura.
- **La SVM separa peor las clases cuando se exige muy pocos falsos INSIDE.** Con un 1 % de falsos INSIDE detecta mucho menos (56–75 %) que RF y GB (80–91 %). Su ventaja está solo en su umbral por defecto.
- **Las columnas del detector apenas cambian nada.** La diferencia es de menos de un punto en casi todas las métricas.
- **Las grabaciones difíciles son las mismas en la validación cruzada y en el test:** `D07`, `D06` y `B10_1.70` (a 1,70 m, cerca del límite de 1,5 m). En el test también falla `B09_3`.
- **Las cifras del test tienen bastante margen.** Son 28 grabaciones, y solo 9 son de `FUERA_ZONA`, así que una o dos grabaciones difíciles mueven bastante los porcentajes. Las diferencias de un punto entre modelos no permiten decir cuál es mejor.

### Resultados anteriores

Con el dataset del 16/11 (33 sesiones, 4.422 ventanas) la validación cruzada daba un 94–96 % de exactitud equilibrada. No se puede comparar directamente con el dataset definitivo, porque las grabaciones y las sesiones son otras. Esos resultados ya no están en `results/`, pero se pueden recuperar en git, en el commit `2943ebc` (`results/old/16_11/`). El dataset sigue en `data/real/old/`.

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

- Las columnas del detector se quitan para que el modelo no copie la regla con la que se etiquetaron algunas sesiones.
- El dataset definitivo (`data/real/dataset_total.csv`) tiene 94 grabaciones de 32 escenarios, contando por separado las variantes (`_d`/`_i`, distancias de B10). Se parte en desarrollo y test como se explica en «Test final».
- No incluye 45 grabaciones cuyos tramos están pendientes de etiquetar (B11, B12, B14, B15, B17, B18, B21, B22 y D01–D04), listadas en `data/real/tramos_pendientes.csv`.
- La matriz de escenarios que se van a grabar está en `data/real/escenarios_MLxlsx.xlsx` (74 escenarios en bloques A–F).
- Montaje: placa en la puerta mirando hacia fuera. **Si se mueve la placa o se cambia de puerta, hay que volver a grabar y entrenar.**

## Tiempo real (`tiempo_real.py`)

El modelo INSIDE / OUTSIDE funciona en directo con la placa. Se usa el Random Forest sin detector (`results/total_desarrollo/rf/model.joblib`). No se cambia ningún archivo de la placa.

### En el PC con la placa (Windows)

Paso a paso, con todos los comandos y las pruebas que hay que hacer: [GUIA_TIEMPO_REAL.md](GUIA_TIEMPO_REAL.md).

Instalación, una sola vez, en una terminal en la carpeta del proyecto. Hace falta Python 3.9 o más nuevo.

```bat
py -m pip install -r requirements.txt
```

`requirements.txt` fija **scikit-learn 1.6.1**, la versión con la que se guardaron los modelos. Con otra versión, `tiempo_real.py` se para y avisa, porque el modelo podría dar resultados sin sentido sin decir nada.

Para lanzarlo, con la placa conectada (cambiad `COM10` por su puerto):

```bat
py tiempo_real.py en-vivo COM10
```

- Arranca el `main.py` de la placa tal cual, con sus ventanas y sus teclas. Antes de empezar, con la zona vacía, pulsad `b` para capturar el fondo, como al grabar.
- Lo que va detrás del puerto se le pasa a `main.py` (`label=...`, `noplot`…).
- Abre además una ventana con **INSIDE / OUTSIDE** en grande y la probabilidad de los últimos 30 s.
- En la consola escribe una línea cada vez que cambia el estado. Con `--todas`, escribe todas las decisiones.
- Guarda una fila por decisión (rasgos, `p_inside` y estado) en `tiempo_real.csv`, dentro de la carpeta `cir_...` de la captura.

| Opción | Qué hace |
|---|---|
| `--modelo` | otro `model.joblib` de `cross_validate.py`; tiene que ser **sin detector** |
| `--umbral 0.6` | probabilidad a partir de la cual una ventana cuenta como INSIDE |
| `--entrar 2`, `--salir 2` | ventanas seguidas por encima del umbral para pasar a INSIDE, y por debajo para volver a OUTSIDE |
| `--sin-ventana` | no abre la ventana de INSIDE / OUTSIDE |
| `--ver-cir` | deja que `main.py` escriba su línea `[CIR]` de cada imagen (por defecto se calla, para que se vean las decisiones) |

### Cómo funciona

- `main.py` guarda cada CIR limpio en una lista (`state.cir_clean_all`). Un hilo la va leyendo en orden, sin saltarse ninguna imagen.
- **Cada 10 imágenes, calcula los rasgos de las últimas 40**, con la misma cuenta que `rasgos_ventana()` de la placa. El grupo de la placa construyó `dataset_total.csv` así: contando imágenes, no segundos. A 20 imágenes por segundo son 2 s cada 0,5 s. En las grabaciones a 13 imágenes por segundo, la ventana dura unos 3 s.
- Los rasgos se preparan con la misma función que en el entrenamiento (`prepare_features()` de `uwb/board_table.py`): la fase en seno y coseno, y sin las columnas del detector. Así se calcula la probabilidad de INSIDE.
- **Decisión:** pasa a INSIDE cuando la probabilidad supera 0,6 en 2 ventanas seguidas, y vuelve a OUTSIDE tras 2 ventanas por debajo. Se eligió con las predicciones de la validación cruzada, no con el test. Así salen un 1,1 % de ventanas en INSIDE falso, frente al 2,8 % de decidir con cada ventana suelta y umbral 0,5, y medio segundo de retraso típico. **Es provisional:** la tabla no tiene grabaciones de alguien entrando en la zona, que es justo lo que importa en directo.
- Cada decisión tarda unos 8 ms, y entre decisiones hay 0,5 s.
- Mientras se captura el fondo, las imágenes son ceros y no hay decisión: el estado es `SIN DATOS`.
- Los modelos con las columnas del detector no se pueden usar en directo. En el dataset, esas columnas se reconstruyeron después de grabar, y en directo saldrían de otra forma.

### Sin placa: con una grabación

```bash
.venv/bin/python tiempo_real.py grabacion data/real/dataset_B01_1
.venv/bin/python tiempo_real.py grabacion todas
```

Pasa el `cir_clean_all.npy` de la grabación imagen a imagen por **el mismo código que en directo**. Guarda en `results/tiempo_real/` una fila por decisión (`<grabacion>.csv`) y un resumen (`resumen.csv`). Si la grabación está en `dataset_total.csv`, comprueba además que los rasgos salen iguales que en la tabla.

- Con las 94 grabaciones, **1.807 de las 1.871 filas de la tabla salen exactas**. Las otras 64 difieren como si la ventana tuviera una imagen distinta: ~0,1 dB en las energías, y la fase cuando la coherencia entre antenas es muy baja.
- Sirve para comprobar el código, **no para medir el modelo**. Las 66 grabaciones de desarrollo son las del entrenamiento del modelo final, y el test ya se mide con `test_final.py`. Tampoco hay que ajustar el umbral con estos resultados.
- También se ha comprobado sin placa el modo en directo, con un hilo que va añadiendo imágenes como `main.py`: da exactamente las mismas decisiones que con la grabación.

`uwb/realtime.py` y `demo_realtime.py` siguen siendo los del camino secundario, el del CIR (ver el final).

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
├── tiempo_real.py                           el modelo en directo con la placa, o con una grabación
├── train_all.py, compare.py                 pruebas rápidas: un reparto 80/20 o --loso
├── feature_study.py                         qué variables sirven más a cada modelo
├── open_study.py                            estudio de la decisión de abrir (siguiente etapa)
├── xlsx_to_csv.py                           pasar el .xlsx de la placa a .csv
├── inspect_csv.py, plot_session.py          revisar una grabación de CIR
├── demo_realtime.py                         probar PresenceDetector con una grabación de CIR
├── generate_synthetic.py                    crear datos simulados de CIR
├── uwb/                                     el código del proyecto
├── data/
│   ├── real/                                dataset_total.csv (todo), _desarrollo.csv, _test.csv, escenarios; lo antiguo en old/
│   ├── pruebas/                             grabaciones sin etiqueta, solo para revisar el código
│   └── synthetic/                           datos simulados (se regeneran)
├── results/
│   ├── total_desarrollo/                    validación cruzada y modelos finales, sin columnas del detector
│   ├── total_desarrollo_detector/           lo mismo, con las columnas del detector
│   ├── test_final/                          los 6 modelos probados con el test apartado
│   ├── tiempo_real/                         decisiones de tiempo_real.py grabacion (una por grabación)
│   └── historial.csv                        una línea por modelo y ejecución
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
| `tiempo_real.py` | Tiempo real con los modelos de la tabla de la placa: rasgos, decisión y el hilo que lee de `main.py` |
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
