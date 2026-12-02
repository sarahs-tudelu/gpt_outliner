FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    CANOPY_DATA_DIR=/tmp/canopy \
    CANOPY_YOLO_ENABLED=true \
    CANOPY_YOLO_REQUIRE_CUDA=true \
    CANOPY_YOLO_MODEL_PATH=/app/model/weights/canopy-yolo.pt \
    CANOPY_YOLO_TILING_ENABLED=true \
    CANOPY_YOLO_TILE_SIZE=2560 \
    CANOPY_YOLO_TILE_OVERLAP=0.25 \
    CANOPY_YOLO_TILE_IMGSZ=2560 \
    CANOPY_YOLO_TILE_BATCH=1 \
    CANOPY_YOLO_TILE_INCLUDE_FULL_PAGE=true \
    CANOPY_YOLO_TILE_MAX_TILES=64 \
    CANOPY_SAM3_ENABLED=false \
    CANOPY_RUNPOD_MODEL_CATALOG_ENABLED=true

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/model/weights /tmp/ultralytics /tmp/matplotlib /tmp/canopy \
    && chmod 0777 /app/model/weights /tmp/ultralytics /tmp/matplotlib /tmp/canopy

COPY backend/requirements.txt ./requirements.txt
COPY backend/requirements-vision.txt ./requirements-vision.txt
COPY workers/runpod/requirements.txt ./requirements-runpod.txt
RUN sed -E '/^(boto3|fastapi|uvicorn|python-multipart)(\[standard\])?==/d' requirements.txt > requirements-worker.txt \
    && python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.10.0 torchvision==0.25.0 \
    && python -m pip install --no-cache-dir \
        -r requirements-worker.txt \
        -r requirements-vision.txt \
        -r requirements-runpod.txt

COPY backend/app ./app
COPY workers/runpod/handler.py ./handler.py
COPY .runpod-build/canopy-3-class.pt /app/model/weights/canopy-3-class.pt
COPY .runpod-build/canopy-12-class.pt /app/model/weights/canopy-12-class.pt
COPY .runpod-build/canopy-latest-12-class.pt .runpod-build/canopy-plan-r16-epoch6.pt .runpod-build/canopy-plan-r17-epoch12.pt /app/model/weights/

CMD ["python", "-u", "handler.py"]
