# synthetic/: camino del CIR y datos simulados

Antes de tener la tabla de la placa, el proyecto entrenaba los modelos directamente con el CIR de cada grabación (`ml_dataset.csv`). Para montar y probar ese código sin esperar a los datos reales, se hizo un **simulador**: crea grabaciones con el mismo formato que el programa de captura, con las dos antenas y el fondo quitado como lo hace la placa.

El modelo actual no usa nada de esta carpeta. El modelo actual es el Random Forest entrenado con la tabla de la placa, con `cross_validate.py`, `test_final.py` y `tiempo_real.py`.

Dos cosas importantes:
- **Los resultados con datos simulados no dicen nada del rendimiento real.** El eco de la persona y la pared son inventados. Solo demuestran que el código funciona.
- **En este camino, `inside` significa «alguien dentro de la sala».** No es el INSIDE del modelo actual, «persona en la zona de la puerta».

## Qué hay

| Archivo | Qué hace |
|---|---|
| `simulator.py` | El simulador de CIR |
| `generate_synthetic.py` | Crea las grabaciones simuladas (por defecto, 30 en `data/synthetic/`) |
| `train_rf.py`, `train_gb.py`, `train_svm.py` | Entrenan cada modelo con carpetas de CIR (por defecto `data/synthetic`) y guardan en `synthetic/results/<modelo>/` |
| `train_all.py` | Lanza los tres y después `compare.py` |
| `compare.py` | Compara los modelos de `synthetic/results/` |
| `demo_realtime.py` | Pasa una grabación imagen a imagen por el detector del CIR (`uwb/realtime.py`), como en directo |
| `inspect_csv.py`, `plot_session.py` | Resumen y mapa distancia-tiempo de una grabación (`ml_dataset.csv`); también sirven con grabaciones reales |
| `results/` | Los modelos (RF, GB y SVM) entrenados con los datos simulados, y sus comparaciones |

Los datos simulados están en `data/synthetic/`. Esa carpeta no se sube a GitHub y se regenera con `generate_synthetic.py`.

## Cómo se lanza

Desde la carpeta del proyecto (no desde `synthetic/`), con `PYTHONPATH=.` para que encuentre `uwb/`:

```bash
PYTHONPATH=. .venv/bin/python synthetic/generate_synthetic.py
PYTHONPATH=. .venv/bin/python synthetic/train_all.py
PYTHONPATH=. .venv/bin/python synthetic/demo_realtime.py synthetic/results/rf/model.joblib data/synthetic/room0_dentro_andando_0
```

En Windows:

```bat
set PYTHONPATH=.
py synthetic\generate_synthetic.py
py synthetic\train_all.py
```

Los `train_*.py` guardan en `synthetic/results/` salvo que se les pase `--out`, para no mezclarse con `results/` del modelo actual. **Ojo: volver a lanzarlos sobrescribe los modelos de `synthetic/results/`.**

## Lo que sigue en `uwb/`

Este camino también usa `uwb/dataset.py`, `uwb/preprocess.py`, `uwb/features.py`, `uwb/training.py` y `uwb/realtime.py`. Se quedan en `uwb/` porque el modelo actual o la carpeta `ui/` también los importan.
