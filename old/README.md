# old/: lo que no usa el modelo actual

Aquí hay scripts que **no hacen falta** para el modelo actual: el Random Forest entrenado con la tabla de la placa, con `split_dataset.py`, `cross_validate.py`, `test_final.py` y `tiempo_real.py`. No se ha borrado nada: se movieron aquí el 7/12 para no mezclarlos.

- Lo relacionado con el CIR y los datos simulados está aparte, en `synthetic/`.
- Los módulos de `uwb/` que ya no se usan están en `uwb/old/`.

## Qué hay

| Archivo | Qué hace |
|---|---|
| `feature_study.py` | Qué variables de la tabla sirven más a cada modelo (se hizo con la tabla del 16/11) |
| `open_study.py` | Estudio de la decisión de abrir (en zona + acercándose). Es la base de la siguiente etapa |
| `xlsx_to_csv.py` | Pasa un Excel de la placa a CSV. No suele hacer falta: `cross_validate.py` también lee `.xlsx` |
| `../uwb/old/recordings.py` | Lectura de las grabaciones en bruto de noviembre. Ya no lo usa nada |

## Cómo se lanzan

Desde la carpeta del proyecto (no desde `old/`), con `PYTHONPATH=.` para que encuentren `uwb/`:

```bash
PYTHONPATH=. .venv/bin/python old/open_study.py
```

En Windows:

```bat
set PYTHONPATH=.
py old\open_study.py
```

Las rutas por defecto (`data/...`, `results/...`, `placa/...`) se cuentan desde la carpeta del proyecto, como antes.

## Lo que sigue en `uwb/` aunque el modelo actual no lo use

- `dataset.py`, `preprocess.py`, `features.py`: `cross_validate.py` usa `feature_columns()` de `dataset.py`, y los otros dos se cargan con él.
- `realtime.py`, `position.py`, `calibrate_pdoa.py`, `pdoa_calibration.json`: los usan las fuentes antiguas de `ui/` (`--source live` y `--source csv`). Si se movieran, esas fuentes dejarían de arrancar.
