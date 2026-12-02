from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api import routes


def test_global_model_selection_is_disabled_without_admin_token(monkeypatch) -> None:
    monkeypatch.setattr(routes, "settings", lambda: SimpleNamespace(model_admin_token=None))

    with pytest.raises(HTTPException) as exc_info:
        routes._require_model_admin(None)

    assert exc_info.value.status_code == 503


def test_global_model_selection_rejects_wrong_admin_token(monkeypatch) -> None:
    monkeypatch.setattr(routes, "settings", lambda: SimpleNamespace(model_admin_token="configured-secret"))

    with pytest.raises(HTTPException) as exc_info:
        routes._require_model_admin("wrong-secret")

    assert exc_info.value.status_code == 403


def test_global_model_selection_accepts_matching_admin_token(monkeypatch) -> None:
    monkeypatch.setattr(routes, "settings", lambda: SimpleNamespace(model_admin_token="configured-secret"))

    routes._require_model_admin("configured-secret")
