# Radar con distancia y angulo (nuevo en v4)

Dibuja a la persona en un semicirculo: distancia = la del detector, angulo = diferencia de fase entre las dos antenas,
con la calibracion YA incluida (hecha con B01-B05 a 0 grados, B07 a +-30 y B08 a +-60). No hace falta calibrar.

## Instalar (una vez)
    py -m pip install numpy matplotlib pillow pandas scikit-learn joblib pyserial

## 1. Ver una grabacion ya hecha (sin placa)
Desde esta carpeta:
    py codigo_radar\radar_polar.py grabaciones\dataset_B15                 (se abre la ventana)
    py codigo_radar\radar_polar.py grabaciones\dataset_B15 --velocidad 3   (mas rapido)
    py codigo_radar\radar_polar.py grabaciones\dataset_B15 --gif radar.gif (guarda la animacion)
O doble clic en  4_ver_radar.bat  (abre B15; edita el nombre de la sesion dentro del .bat).
Sesiones para comprobar: B03 (0 grados), B07_izq / B07_dreta (-30 / +30), B08_izq / B08_dreta (-60 / +60), B15 (pasada en paralelo a 1 m).

## 2. En tiempo real, con la placa
Ya esta enganchado: plot_live.py abre una segunda ventana "RADAR EN VIVO" al lado de la grafica de siempre. Ejecuta como siempre:
    cd codigo_radar
    py main.py COM10 label=prueba          (cambia COM10 por tu puerto)
Pasos: espera a que arranque la grafica, pulsa  b  con la sala VACIA para capturar el fondo y no te muevas hasta que termine.
Despues, camina delante del radar y mira la ventana del radar. Si no quieres la ventana, borra las 3 lineas de RadarVivo en plot_live.py.
Mensajes cuando no hay punto: sin presencia / coherencia baja / capturando fondo / sin datos del radar.

## 3. Features y prediccion del modelo en tiempo real (opcional, no activado)
codigo_radar\tiempo_real_ml.py calcula las features con las mismas funciones del dataset y puede cargar el modelo (modelo_rf.joblib):
    from tiempo_real_ml import MLEnVivo
    ml = MLEnVivo(st, presence_detect.det, ruta_modelo="..\\modelo_rf.joblib", csv_salida=os.path.join(st.cir_dir, "rasgos_vivo.csv"))
    ml.iniciar()          # ml.ultimo["abrir"] es True/False; ml.cola tiene las filas de features para el codigo de ML
Ponlo en main.py despues de arrancar la captura. No se ha probado con la placa.

## Que esta comprobado y que no
- Calibracion de angulo: error de 3,5 grados (mediana) dejando fuera cada sesion; pasadas en paralelo a 0,5 / 1 / 2 m dan 0,61 / 1,01 / 1,90 m.
- Probado sobre grabaciones y simulando la llegada de datos en directo. NO probado todavia con la placa conectada.
- Una sala, persona quieta a +-30/+-60 y de frente. Mas alla de +-60 grados es extrapolar. Una sola persona.
