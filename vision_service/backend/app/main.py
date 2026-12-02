import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import router
from .dependencies import settings
from .model_weights import refresh_yolo_weights


def _warm_yolo_weights() -> None:
    for message in refresh_yolo_weights(settings(), force=True):
        print(message, flush=True)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Pull the latest published checkpoint in the background so the first
    # YOLO job doesn't pay the download; no-op unless yolo_remote_enabled.
    threading.Thread(target=_warm_yolo_weights, daemon=True).start()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Canopy Detector API", version="0.1.0", lifespan=_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings().cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
