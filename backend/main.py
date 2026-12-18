"""RigVerse server:  python -m uvicorn backend.main:app --port 8000"""
import logging
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.routes import animation, pose, training, video
from backend.services.action_recognition import current_model

logging.basicConfig(level=logging.INFO)
# Some Windows registries map .js to text/plain, which silently breaks ES modules.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("model/gltf-binary", ".glb")
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


@asynccontextmanager
async def lifespan(app):
    app.state.model_bundle = app.state.model_modified = None
    current_model(app.state)
    yield


app = FastAPI(title="RigVerse", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


for module in (pose, video, animation, training):
    app.include_router(module.router)
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
