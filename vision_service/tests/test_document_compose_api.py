from __future__ import annotations

from fastapi import HTTPException
import pytest

from app.api import routes
from app.models import DocumentComposeRequest


def _candidate(feature_id: str, references: list[str]) -> dict:
    return {
        "type": "Feature", "id": feature_id,
        "properties": {"class": "projection_candidate", "system_type": "wall_borne_ambiguous", "needs_review": True,
                       "diagnostics": {"identity_state": "unresolved",
                                       "review_reasons": ["identity_unresolved", "type_undetermined"],
                                       "callout_references": [{"sheet_code": ref} for ref in references]}},
    }


def test_compose_endpoint_joins_pages_without_touching_job_state() -> None:
    request = DocumentComposeRequest.model_validate({
        "document_id": "set-1",
        "pages": [
            {"page_number": 13, "view_family": "elevation", "sheet_code": "A5.1",
             "features": [{"type": "Feature", "id": "det-001",
                           "properties": {"class": "canopy", "system_type": "cantilever", "needs_review": False,
                                          "diagnostics": {}}}]},
            {"page_number": 8, "view_family": "plan", "features": [_candidate("det-001", ["A5.1"])]},
        ],
    })
    result = routes.compose_document_results(request)
    assert result["document_id"] == "set-1"
    assert result["summary"] == {
        "elevation_systems": 1, "plan_canopies": 1, "projection_candidates": 0,
        "cross_view_resolutions": 1, "plan_pages": 1,
    }
    assert result["pages"][1]["features"][0]["properties"]["system_type"] == "cantilever"


def test_compose_endpoint_requires_pages() -> None:
    with pytest.raises(HTTPException) as info:
        routes.compose_document_results(DocumentComposeRequest(pages=[]))
    assert info.value.status_code == 400


def test_compose_request_rejects_unknown_family() -> None:
    with pytest.raises(ValueError):
        DocumentComposeRequest.model_validate({"pages": [{"page_number": 1, "view_family": "section"}]})
