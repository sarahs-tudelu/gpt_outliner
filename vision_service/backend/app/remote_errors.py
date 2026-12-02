"""Bounded diagnostics safe to persist without credentials or signed URLs."""
import json
import re
from typing import Any


def safe_error_detail(value: Any, _depth: int = 0) -> str:
    if _depth > 5:
        return ""
    if isinstance(value, dict):
        value = value.get("error_message") or value.get("message") or value.get("detail") or value.get("error") or ""
        if isinstance(value, dict):
            return safe_error_detail(value, _depth + 1)
    if not isinstance(value, str):
        return ""
    if value.lstrip().startswith('{') and len(value) <= 65536:
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            pass
        else:
            if isinstance(parsed, dict):
                return safe_error_detail(parsed, _depth + 1)
    value = re.sub(r"https?://[^\s<>\"']+", "[remote URL]", value)
    value = re.sub(r"\b(?:sk-[A-Za-z0-9_-]+|AKIA[A-Z0-9]{16})\b", "[redacted]", value)
    value = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [redacted]", value)
    value = re.sub(r'''(?i)((?:api[_-]?key|token|secret|password)["']?\s*[=:]\s*["']?)[^\s,"'}]+''', r"\1[redacted]", value)
    return " ".join(value.split())[:1000]
