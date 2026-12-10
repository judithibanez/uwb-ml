# Guía: tiempo real con la placa (PC con Windows)

Cómo poner en marcha el modelo INSIDE / OUTSIDE con la placa conectada. Todos los comandos se escriben en una terminal (`cmd`).

El modelo es el Random Forest sin detector (`results/total_desarrollo/rf/model.joblib`). Usa las dos antenas, que `main.py` tiene en memoria mientras captura. Por eso no se lee `live.csv`, que solo trae la antena 1. Más detalles en el README, sección «Tiempo real».

## 1. Traer el código nuevo

Ve a la carpeta del proyecto. Cambia la ruta si en ese PC está en otro sitio.

```bat
cd C:\Users\AriannaCornejoDíaz\Desktop\UWB_judith\uwb-ml
git status
git pull
```

Si `git pull` avisa de que hay cambios locales que se sobrescribirían, **para y pásale el mensaje a Judith**. Puede haber cambios en el código de la placa (por ejemplo, el que escribe `live.csv`), y no hay que perderlos.

Si el proyecto no está en ese PC, clónalo:

```bat
git clone https://github.com/judithibanez/uwb-ml.git
cd uwb-ml
```

## 2. Instalar las versiones correctas (solo la primera vez)

```bat
py --version
py -m pip install -r requirements.txt
py -c "import sklearn, numpy; print(sklearn.__version__, numpy.__version__)"
```

- **Python** tiene que ser 3.9–3.13.
- **El último comando** tiene que mostrar `1.6.1` y una versión `2.x`. El modelo se guardó con scikit-learn 1.6.1: con otra versión, `tiempo_real.py` se para y avisa.

## 3. Comprobar que el modelo carga

```bat
py -c "from uwb.tiempo_real import ClasificadorPuerta; ClasificadorPuerta('results/total_desarrollo/rf/model.joblib'); print('modelo OK')"
```

Tiene que escribir `modelo OK`.

## 4. Saber el puerto de la placa

Con la placa conectada por USB:

```bat
py -m serial.tools.list_ports
```

Apunta el puerto que aparezca (por ejemplo, `COM10`).

## 5. Lanzarlo

Desde la carpeta del proyecto, cambiando `COM10` por vuestro puerto:

```bat
py tiempo_real.py en-vivo COM10
```

Se abren tres ventanas:
- **La gráfica de `main.py`**, con el CIR de las dos antenas.
- **El radar**, con la distancia y el ángulo.
- **«Puerta: INSIDE / OUTSIDE»**, con el estado en grande y la probabilidad de los últimos 30 s.

En la consola sale una línea cada vez que cambia el estado.

### Opciones útiles

| Opción | Qué hace |
|---|---|
| `--todas` | escribe en la consola todas las decisiones (una cada 0,5 s), no solo los cambios |
| `--umbral 0.6` | probabilidad a partir de la cual una ventana cuenta como INSIDE |
| `--entrar 2`, `--salir 2` | ventanas seguidas para pasar a INSIDE, y para volver a OUTSIDE |
| `--sin-ventana` | no abre la ventana de INSIDE / OUTSIDE |
| `--ver-cir` | deja que `main.py` escriba su línea `[CIR]` de cada imagen |

Lo que va después del puerto se le pasa a `main.py`, por ejemplo `py tiempo_real.py en-vivo COM10 label=prueba`.

## 6. Qué hacer cuando arranque

1. Espera a que salgan las ventanas.
2. Con la zona **vacía**, haz clic en la gráfica principal y pulsa **`b`**. No te muevas hasta que deje de poner «CAPTURANDO FONDO». Mientras tanto, el estado es `SIN DATOS`.
3. Haz estas pruebas, de unos 20 s cada una:

| Prueba | Debería salir |
|---|---|
| Nadie | OUTSIDE |
| Quieto fuera, a 1 m de la puerta | INSIDE |
| Quieto fuera, a 2,5 m | OUTSIDE |
| Dentro de la habitación, cerca de la puerta | OUTSIDE |
| Acercarse andando desde 3 m hasta 1 m | pasa a INSIDE |

   Apunta más o menos a qué hora empieza cada prueba.
4. Para terminar, pulsa **Ctrl+C** en la terminal. Así `main.py` guarda todo antes de cerrarse.

### Opcional: verlo en el navegador

Con la captura en marcha, abre **otra** terminal en la carpeta del proyecto:

```bat
py ui\server.py --source tiempo_real --live placa\UWB_proyecto_v4\codigo_radar
```

Abre <http://127.0.0.1:8000>. Sale INSIDE / OUTSIDE, la probabilidad, la distancia y el ángulo de la placa en un radar, y **PUERTA ABIERTA** cuando el estado es INSIDE y la placa mide 1,5 m o menos. Más detalles en `ui\README.md`.

## 7. Qué guardar para revisarlo después

- **El texto de la terminal**, sobre todo si sale algún error.
- **La carpeta de la captura**, `placa\UWB_proyecto_v4\codigo_radar\cir_<fecha>\`, sobre todo:
  - `tiempo_real.csv`: una fila por decisión, con los rasgos, `p_inside`, el estado y la medida de la placa (presencia, distancia y ángulo).
  - `cir_clean_all.npy`: el CIR sin fondo de las dos antenas. Con él se comprueba que los rasgos en directo salen igual que en el entrenamiento.
- **Las horas de cada prueba.**

## Errores típicos

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| `Fail to open COM10` | La placa no está conectada, el puerto es otro u otro programa lo está usando | Comprueba el puerto (paso 4) y cierra los programas que lo usen |
| «se entrenó con otra versión de scikit-learn» | No está instalada la 1.6.1 | Repite el paso 2 |
| `ModuleNotFoundError` | Falta algún paquete | Repite el paso 2 |
| La ventana se queda en `SIN DATOS` | Todavía se está capturando el fondo, o no llegan datos | Espera a que termine el fondo y mira que la gráfica de `main.py` se mueve |
| Cualquier otro error | — | Copia el mensaje completo y pásaselo a Judith |
