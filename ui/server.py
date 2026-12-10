"""Servidor de la interfaz (FastAPI). No contiene lógica de ML: solo reenvía eventos del contrato por WebSocket.

  python ui\\server.py --source sim
  python ui\\server.py --source csv --model results\\gb\\model.joblib --csv placa\\dataset_D07\\ml_dataset.csv
  python ui\\server.py --source live --model results\\gb\\model.joblib --live placa\\UWB_proyecto_v4\\codigo_radar
  python ui\\server.py --source tiempo_real --live placa\\UWB_proyecto_v4\\codigo_radar   (modelo de la tabla, con tiempo_real.py)
"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

UI_DIR = Path(__file__).resolve().parent
CFG = json.loads((UI_DIR / "config.json").read_text(encoding="utf-8"))
ARGS = {"source": "sim", "model": None, "csv": None, "session": None}
clients = set()
last_event = None


async def pump():
    global last_event
    if ARGS["source"] == "csv":
        from sources.ml_adapter import events
        gen = events(CFG, ARGS["csv"], ARGS["model"], ARGS["session"])
    elif ARGS["source"] == "tiempo_real":
        from sources.tiempo_real_adapter import events
        gen = events(CFG, ARGS["live"])
    elif ARGS["source"] == "live":
        from sources.live_adapter import events
        gen = events(CFG, ARGS["live"], ARGS["model"])
    else:
        from sources.sim import events
        gen = events(CFG)
    async for ev in gen:
        last_event = ev
        text = json.dumps(ev, allow_nan=False)
        for ws in list(clients):
            try:
                await ws.send_text(text)
            except Exception:
                clients.discard(ws)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(pump())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/config")
def get_config():
    return CFG


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


@app.get("/")
def index():
    return FileResponse(UI_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=UI_DIR / "static"), name="static")

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(UI_DIR))
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["sim", "csv", "live", "tiempo_real"], default="sim")
    p.add_argument("--model", help=".joblib (con --source csv o live)")
    p.add_argument("--csv", help="ml_dataset.csv (solo con --source csv)")
    p.add_argument("--live", help="--source live: live.csv, carpeta cir_* o carpeta de sesiones de la placa; "
                   "--source tiempo_real: tiempo_real.csv, carpeta cir_* o carpeta de sesiones de la placa")
    p.add_argument("--session")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if a.source == "csv" and not (a.model and a.csv):
        p.error("--source csv necesita --model y --csv")
    if a.source == "live" and not (a.model and a.live):
        p.error("--source live necesita --model y --live")
    if a.source == "tiempo_real" and not a.live:
        p.error("--source tiempo_real necesita --live (el modelo lo carga tiempo_real.py, no la UI)")
    ARGS.update(source=a.source, model=a.model, csv=a.csv, live=a.live, session=a.session)
    server = uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port))
    if sys.platform == "win32":
        # El loop Proactor lanza ConnectionResetError al cerrar sockets; Selector no.
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(server.serve())
    else:
        asyncio.run(server.serve())
