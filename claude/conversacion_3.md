# Conversación con Claude — proyecto de ML en `uwb ML` (3)

Exportada el 9 de noviembre de 2026. Continúa `conversacion_2.md`. Recoge las preguntas y las respuestas en orden, resumidas. Los archivos adjuntos no se reproducen, solo se nombran.

---

## 1. Separar entrenamiento (80 %) y test (20 %)

**Pregunta:** en la carpeta claude tienes el contexto. Hay datos sintéticos, es decir, falsos. Quiero usar el 80 % para entrenar los modelos y el 20 % para testearlos y ver los resultados. Haz los cambios necesarios en el código, sin tocar lo que hay dentro de placa. Creo que ahora mismo la comparación de los tres modelos usa todos los datos para entrenar.

**Respuesta:**

No era exactamente así. Las métricas salían de **validación cruzada**: cada ventana la predecía un modelo que no había visto esa grabación. Pero el `model.joblib` se entrenaba con todos los datos y no había un conjunto de test apartado.

Se cambió a una separación 80/20:

| Archivo | Cambio |
|---|---|
| `uwb/training.py` | Separa las grabaciones en entrenamiento y test antes de nada, siempre **grabaciones enteras** y el 20 % **de cada escenario**. El modelo solo ve el entrenamiento (también con `--tune`). Métricas, matriz de confusión, importancia y `predictions.csv` salen solo del test. `metrics.json` guarda qué grabaciones son de cada parte. Opciones nuevas: `--test-size` (0.2) y `--seed` (0). Se quitó `--folds` |
| `compare.py` | Comprueba que los tres modelos usaron el mismo test y lo muestra |
| `README.md`, `train_all.py` | Explican la separación |

Con la misma `--seed`, los tres modelos se prueban con las mismas grabaciones. Con 6 grabaciones por escenario, el 20 % se redondea a una por escenario: 25 de entrenamiento y 5 de test (125 ventanas).

Resultados en test con `data/synthetic`:

| | RF | GB | SVM |
|---|---|---|---|
| Exactitud equilibrada | 89,0 % | 90,0 % | 92,0 % |
| Falsas alarmas | 0 % | 0 % | 0 % |
| Inside no detectado | 22 % | 20 % | 16 % |
| Dentro quieto | 56 % | 60 % | 68 % |

Empeora respecto a antes porque en test cayó `room0_dentro_quieto_3`, la grabación difícil, y con un test tan pequeño pesa mucho. Con `--seed 1` sale un 100 %. Con tan pocas grabaciones, el resultado depende de cuáles caen en test y las diferencias entre modelos no bastan para elegir uno.

---

## 2. Cómo leer los resultados

**Pregunta:** dentro de results, ¿cómo leo bien los resultados? Veo gráficos pero no los entiendo bien.

**Respuesta:**

Todo sale del test: grabaciones que el modelo no vio al entrenar. Cada ventana de 6 s es una decisión `inside` u `outside`.

```
results/
├── comparison.png / .csv     los tres modelos juntos (empezar por aquí)
├── rf/   gb/   svm/
│   ├── confusion.png         en qué se equivoca
│   ├── importance.png/.csv   en qué se fija
│   ├── predictions.csv       la decisión de cada ventana
│   ├── metrics.json          todos los números
│   └── model.joblib          el modelo (lo usa demo_realtime.py)
```

- **`comparison.png`**: cada grupo de barras es una métrica y cada color un modelo.
  - **Exactitud equilibrada:** la nota global.
  - **F1 inside:** combina las dos siguientes.
  - **Detecta a quien está dentro:** si hay alguien, cuántas veces lo ve.
  - **Acierta cuando dice inside:** cuando dice que hay alguien, si es verdad.

  Los tres modelos nunca dan falsas alarmas; su problema es no ver a alguien que sí está dentro.
- **`confusion.png`**: filas = lo que pasaba de verdad, columnas = lo que dijo el modelo. La diagonal son aciertos. El porcentaje es sobre la fila. La casilla clave es «había alguien y dijo outside» (8 ventanas en el SVM).
- **`importance.png`**: cuánto cae el acierto si se desordena cada característica. En el SVM domina `band_4_6m_slow_db` (respiración a 4–6 m, donde está la pared simulada). Los nombres se leen así:
  - `band_X_Ym`: franja de distancia a la placa.
  - `slow`: movimiento lento (respiración).
  - `all_`: toda la distancia.
  - `peak_m`: dónde está lo que más se mueve.
- **`predictions.csv`**: una fila por ventana, con `label` (la verdad), `pred` (lo que dijo el modelo) y `p_inside` (lo seguro que estaba). Los 8 fallos del SVM son todos de `room0_dentro_quieto_3`.

Orden recomendado: `comparison.png`, después la `confusion.png` del mejor modelo, después `predictions.csv` o el acierto por escenario, y por último `importance.png` para entender el modelo, no para elegirlo.

---

## 3. ¿Sirven los sintéticos para saber qué características importan?

**Pregunta:** para saber qué parámetros nos importan en la decisión, ¿podemos usar los datos sintéticos, ver qué funciona para cada modelo y después tenerlo en cuenta con el dataset real?

**Respuesta:**

Solo en parte. Los sintéticos sirven para **probar el método**, no para **sacar conclusiones** sobre las características. Lo que sale como importante lo decidimos al escribir el simulador:

| Lo que aprende el modelo | De dónde sale en el simulador |
|---|---|
| `band_4_6m_slow_db` es clave | La pared simulada está entre 3 y 6 m y la persona «fuera» justo detrás. En la sala real será otra franja |
| Fuera y dentro se distinguen bien | La atenuación de la pared (6–16 dB) es inventada |
| La persona quieta es difícil | La amplitud de la respiración también es una suposición |
| Los tres modelos funcionan casi igual | Las señales simuladas son limpias y regulares |

Qué sí sirve de los sintéticos:
- comprobar que todo el proceso funciona;
- aprender a leer los resultados;
- prever que la persona quieta dentro será el caso difícil, y por eso grabar muchas `dentro_quieto`;
- ver que las características tienen sentido físico.

Con datos reales:
1. Entrenar con todas las características.
2. Repetir con varias semillas y quedarse con las características importantes en todas.
3. Comprobar que tienen sentido para la sala.
4. Elegir modelo por «detecta a quien está dentro» y `dentro/still`.

Se ofrecieron, sin hacerlos todavía:
- un script que repita el entrenamiento con varias semillas y haga la media;
- una prueba de robustez cambiando parámetros del simulador.

---

## 4. Entrenar con `data/synthetic2`

**Pregunta:** tenemos una nueva tanda de datos sintéticos en synthetic2. ¿Se pueden entrenar los modelos con el 80 % y hacer un test con el otro 20 %? Guarda los resultados en results2.

**Respuesta:**

`data/synthetic2` tiene 17 CSV de 60 s con el mismo formato de columnas que la placa, pero:

1. no se llaman `ml_dataset.csv` ni van en una carpeta por grabación;
2. las etiquetas de `scenario` son nuevas (`persona_sentada_150cm`, `sala_vacia_config_1`…), y con `persona_…` no se sabe la clase;
3. `ds_entrada_salida.csv` tiene una sola etiqueta, pero la persona está fuera de 0 a 15 s, dentro de 15 a 45 s y fuera de 45 a 60 s.

Cambios, sin tocar los CSV ni `placa/`:
- `uwb/dataset.py`: `sesiones.csv` admite una columna opcional `scenario` que sustituye la etiqueta del CSV en toda la grabación (explicado en el README).
- `data/synthetic2/sesiones.csv` (nuevo) traduce cada archivo:
  - `sala_vacia*` → `vacia`
  - `persona_fuera*` → `fuera_andando`
  - `persona_movimiento*` → `dentro_andando`
  - `persona_sentada*` → `dentro_quieto`
- `entrada_salida` se deja fuera del entrenamiento y del test.

Resultados en test (`--seed 0`): 12 grabaciones de entrenamiento (660 ventanas) y 4 de test (220 ventanas).

| | RF | GB | SVM |
|---|---|---|---|
| Exactitud equilibrada | 100 % | 100 % | 96,4 % |
| Falsas alarmas | 0 % | 0 % | 7,3 % (8 ventanas de `persona_fuera_var1`) |
| Inside no detectado | 0 % | 0 % | 0 % |

Con `--seed 1`, `2` y `3`, los tres sacan un 100 %.

Con `demo_realtime.py` sobre `entrada_salida`, los tres detectan la entrada con ~1 s de retraso y la salida con ~6 s (la duración de la ventana).

**Por qué es tan fácil:**
1. **La persona de fuera no deja señal**: sus grabaciones son iguales que la sala vacía (movimiento rápido ~1,5 y lento ~5,5, frente a ~1,4 y ~5). Falta el caso difícil de verdad, alguien justo detrás de la pared. Casi todo el peso va a `all_fast_peak_db`.
2. **La persona sentada da más señal de respiración que la que anda** (48–51 frente a 31–43). Con datos reales suele ser al revés.

Estos datos sirven para ver que todo funciona con otro generador, pero no para elegir modelo. Al generador le faltan una persona fuera que se vea débil a través de la pared y una respiración más débil que el movimiento.

```bash
.venv/bin/python train_all.py --data data/synthetic2 --out results2
.venv/bin/python demo_realtime.py results2/rf/model.joblib data/synthetic2/ds_entrada_salida.csv
```

---

## 5. Guardar la conversación

**Pregunta:** guarda esta conversación en la carpeta de claude como conversacion_3.md.

**Respuesta:** guardada en `claude/conversacion_3.md`.
