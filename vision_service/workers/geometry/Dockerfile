FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/model/weights /tmp/ultralytics /tmp/matplotlib \
    && chmod 0777 /app/model/weights /tmp/ultralytics /tmp/matplotlib

COPY backend/requirements.txt ./requirements.txt
COPY backend/requirements-vision.txt ./requirements-vision.txt
RUN pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt

COPY backend/app ./app
COPY workers/geometry/worker.py ./worker.py

CMD ["python", "worker.py"]
