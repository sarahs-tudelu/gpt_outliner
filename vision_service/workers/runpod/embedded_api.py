"""Private loopback API shared by VECTRIM extraction and RunPod YOLO jobs."""
from app.main import app
from app.pipeline.runner import GPU_PIPELINE_LOCK
from handler import handler
from fastapi.responses import JSONResponse
from app.remote_errors import safe_error_detail


@app.post("/gpu-inference")
def gpu_inference(job: dict) -> dict:
    with GPU_PIPELINE_LOCK:
        try:
            return handler(job)
        except Exception as exc:
            return JSONResponse({"error": {"type": type(exc).__name__, "message": safe_error_detail(str(exc))}},
                                status_code=500)
