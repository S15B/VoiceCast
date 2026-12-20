"""Локальный интерфейс анализа одной реплики."""

from contextlib import asynccontextmanager
from hashlib import file_digest
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from .voice import MAX_SIZE, ROOT, PLAYER_MODEL, Encoder, decode, rank

RIDGE = PLAYER_MODEL / "ridge.pt"


def ridge_prediction(vector, model):
    scores = (vector - model["center"]) @ model["weight"]
    actors = rank(model["names"], scores)
    if model.get("scale"):
        probabilities = (scores.double() * model["scale"]).softmax(0)
        by_name = dict(zip(model["names"], probabilities.tolist()))
        for actor in actors:
            actor["probability"] = by_name[actor["name"]]
    return actors


def is_new_role(vector, model):
    """Сравниваем нормированный вектор со всеми ролями независимо от прогноза актёра."""
    similarity = (model["role_centers"] @ vector).max()
    return bool(similarity < model["novelty_threshold"])


@asynccontextmanager
async def lifespan(app):
    ridge = torch.load(RIDGE, map_location="cpu", weights_only=True)
    with (PLAYER_MODEL / "embedding_model.ckpt").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ridge["encoder_sha256"]:
            raise RuntimeError("Веса Ridge рассчитаны для другой версии ECAPA.")
    centers = ridge["role_centers"]
    if (centers.ndim != 2 or not len(centers) or centers.shape[1] != ridge["center"].numel()
            or not torch.allclose(centers.norm(dim=1), torch.ones(len(centers)), atol=1e-5)
            or not -1 <= ridge["novelty_threshold"] <= 1):
        raise RuntimeError("Некорректные эталоны ролей или порог новизны.")
    app.state.encoder = Encoder()
    app.state.ridge = ridge
    yield


app = FastAPI(title="VoiceCast", lifespan=lifespan)
lock = Lock()


@app.get("/api/status")
def status():
    return {"model": "ridge", "encoder": "ecapa_supcon",
            "actor_count": len(app.state.ridge["names"]), "steps": app.state.ridge["steps"]}


def classify(raw):
    with lock:
        vector = app.state.encoder(decode(raw))
        return {
            **status(),
            "actors": ridge_prediction(vector, app.state.ridge)[:5],
            "is_new_role": is_new_role(vector, app.state.ridge),
        }


@app.post("/api/analyze")
async def analyze(request: Request):
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_SIZE:
            raise HTTPException(413, "Файл больше 15 МБ.")
        raw.extend(chunk)
    try:
        return await run_in_threadpool(classify, raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


app.mount("/", StaticFiles(directory=ROOT / "app/static", html=True))
