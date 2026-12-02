from __future__ import annotations

from io import BytesIO

from fastapi.responses import FileResponse, StreamingResponse

from ..dependencies import storage


def stream_artifact(key: str, media_type: str) -> StreamingResponse | FileResponse:
    store = storage()
    path = store.local_path(key)
    if path and path.exists():
        return FileResponse(path, media_type=media_type)
    return StreamingResponse(BytesIO(store.get_bytes(key)), media_type=media_type)
