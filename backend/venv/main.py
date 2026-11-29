import asyncio, random, time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="HESTIM QualityLab API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

VARS = ["pression", "t_chauffe", "t_moule", "temps_cycle", "couple", "vibration", "conso"]
MU = [38, 110, 28, 6.2, 1.8, 2.1, 4.5]      # moyennes "normales" (à recalibrer avec les données du labo)
SD = [0.6, 1.5, 0.4, 0.08, 0.05, 0.15, 0.12]
TH = 4.0                                      # seuil d'anomalie (en écarts-types)


def read_cycle(n: int):
    """SIMULATION. À remplacer par la lecture réelle des capteurs / de l'automate du labo."""
    k = n % 160
    v = [random.gauss(m, s) for m, s in zip(MU, SD)]
    if k >= 100:                      # dérive : chute de pression + baisse du couple de vissage
        d = k - 100
        v[0] -= 0.12 * d
        v[4] -= 0.006 * d
    return v


def analyse(n: int, v):
    """Score d'anomalie. À remplacer par Isolation Forest / LSTM-AE + SHAP."""
    z = [(x - m) / s for x, m, s in zip(v, MU, SD)]
    a = [abs(x) for x in z]
    sc = max(a)
    return {"t": n, "ts": time.time(), "values": dict(zip(VARS, v)), "z": dict(zip(VARS, z)),
            "score": sc, "top": VARS[a.index(sc)], "th": TH, "anomaly": sc > TH}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.websocket("/ws")
async def stream(ws: WebSocket):
    await ws.accept()
    n = 0
    try:
        while True:
            n += 1
            await ws.send_json(analyse(n, read_cycle(n)))
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass