1. Terminal 1: captura

cd C:\Users\AriannaCornejoDíaz\Desktop\UWB_judith\uwb-ml\placa\UWB_proyecto_v4\codigo_radar
python main.py COM3 noplot

noplot evita abrir la ventana de gráficas de la captura. Quítalo si la quieres.

Debe salir:

Port:COM3   Timestamp:True   IPC:False   CIR save:True ...
CIR directory: ...\codigo_radar\cir_AAMMDD_HHMMSS
Serial port configured
[CIR] ntf_gid09_oid0A_00001.bin (1034 bytes) [seq=1 rx=1 ...]

• Si hay presencia: Presence Detected! presence_distance : 720cm, y las líneas [CIR] acaban con [radar dist=720 cm AoA=26 deg].
• Si no hay nadie: Presence Lost....

Si ves Fail to open COM3, la placa no está conectada o algo más usa el puerto.

2. Terminal 2: UI

Abre una terminal nueva:

cd C:\Users\AriannaCornejoDíaz\Desktop\UWB_judith\uwb-ml
python ui\server.py --source live --model results_synthetic\rf\model.joblib --live placa\UWB_proyecto_v4\codigo_radar

Debe salir (los avisos de sklearn son normales):

INFO:     Started server process [...]
InconsistentVersionWarning ...
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000

Al abrir el navegador, añade:

INFO:     127.0.0.1:xxxxx - "GET /config HTTP/1.1" 200 OK
INFO:     127.0.0.1:xxxxx - "WebSocket /ws" [accepted]
INFO:     connection open

3. Navegador

Abre http://127.0.0.1:8000.

• Los primeros ~6 s aparece warming_up.
• Después sale la clase (inside u outside) y su probabilidad.
• Distancia y ángulo aparecen solo con Presence Detected; sin presencia, "Sin medida".
• El punto del radar aparece cuando la placa detecta a alguien, y no se mueve hasta que cambie su estado.

Errores típicos

• error 10048 en la terminal 2: el puerto 8000 sigue ocupado. Cierra el servidor anterior o añade --port 8001.
• Página en blanco o sin datos: comprueba que la terminal 1 sigue mostrando [CIR].