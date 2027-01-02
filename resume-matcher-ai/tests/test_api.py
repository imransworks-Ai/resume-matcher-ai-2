"""FastAPI TestClient suite covering startup lifespan, valid matches, and 422 bounds."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
import pytest

from matcher.api.app import create_app
from matcher.api.schemas import MAX_RESUME_BYTES
from matcher.ranking.hybrid_matcher import HybridMatcher

VALID_PAYLOAD: dict[str, Any] = {
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git.",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"],
}


def test_healthz_returns_ok_and_model_version() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/healthz")
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {"status", "model_version"}
        assert body["status"] == "ok"
        assert body["model_version"] == client.app.state.matcher.model_version


def test_lifespan_fits_matcher_once_and_never_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_fit = HybridMatcher.fit
    fit_calls = 0

    def counting_fit(self: HybridMatcher, corpus_texts: list[str]) -> HybridMatcher:
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(self, corpus_texts)

    monkeypatch.setattr(HybridMatcher, "fit", counting_fit)

    with TestClient(create_app()) as client:
        assert fit_calls == 1
        assert client.app.state.matcher._is_fitted is True
        assert client.app.state.taxonomy_skill_count >= 60

        for _ in range(3):
            resp = client.post("/api/v1/match", json=VALID_PAYLOAD)
            assert resp.status_code == 200

        assert fit_calls == 1


def test_match_valid_payload_contract() -> None:
    with TestClient(create_app()) as client:
        health = client.get("/healthz").json()
        resp = client.post("/api/v1/match", json=VALID_PAYLOAD)
        assert resp.status_code == 200

        body = resp.json()
        required_keys = {
            "score",
            "matched_required",
            "missing_required",
            "model_version",
            "latency_ms",
            "request_id",
        }
        assert required_keys.issubset(body.keys())
        assert body["matched_required"] == ["fastapi", "python", "sql"]
        assert body["missing_required"] == ["docker"]
        assert 0.0 <= body["score"] <= 100.0
        assert body["latency_ms"] >= 0.0
        assert body["model_version"] == health["model_version"]
        assert body["request_id"].startswith("req_")
        assert resp.headers["X-Request-ID"] == body["request_id"]
        assert body["cap_applied"] is False


def test_match_normalizes_aliases_and_blocks_false_positives() -> None:
    payload = {
        "candidate_resume": (
            "Built projects with NodeJS, Vue 3, C++, sklearn, Google Sheets & good leadership."
        ),
        "candidate_years_exp": 2.0,
        "job_title": "Fullstack Engineer",
        "required_skills": ["Node.js", "Vue.js", "C++", "scikit-learn", "Go"],
        "preferred_skills": [],
    }
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/match", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["matched_required"] == ["cpp", "nodejs", "scikit-learn", "vue"]
        assert body["missing_required"] == ["go"]


def test_match_applies_mandatory_cap_below_half() -> None:
    payload = {
        "candidate_resume": (
            "Junior Backend Engineer experienced with Python, FastAPI, Docker, and Git services."
        ),
        "candidate_years_exp": 1.0,
        "job_title": "Junior Backend Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest", "Redis"],
        "preferred_skills": ["Docker", "Git"],
    }
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/match", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["cap_applied"] is True
        assert body["score"] == 55.0
        assert body["cap_reason"] is not None


def test_match_allows_empty_skill_lists_without_error() -> None:
    payload = {
        **VALID_PAYLOAD,
        "required_skills": [],
        "preferred_skills": [],
    }
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/match", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["matched_required"] == []
        assert body["missing_required"] == []
        assert 0.0 <= body["score"] <= 100.0
        assert body["cap_applied"] is False


@pytest.mark.parametrize(
    "missing_field",
    ["candidate_resume", "candidate_years_exp", "job_title", "required_skills"],
)
def test_match_missing_required_field_returns_422(missing_field: str) -> None:
    payload = dict(VALID_PAYLOAD)
    payload.pop(missing_field)
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/match", json=payload)
        assert resp.status_code == 422


@pytest.mark.parametrize(
    "override",
    [
        {"candidate_years_exp": -0.5},
        {"candidate_years_exp": 65.0},
        {"candidate_years_exp": "two"},
        {"candidate_resume": "   "},
        {"job_title": "   "},
        {"job_title": "x" * 201},
        {"required_skills": ["python", "   "]},
        {"required_skills": ["x" * 101]},
        {"required_skills": "python"},
        {"unexpected_extra_field": True},
    ],
)
def test_match_invalid_payloads_return_422(override: dict[str, Any]) -> None:
    payload = {**VALID_PAYLOAD, **override}
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/match", json=payload)
        assert resp.status_code == 422


def test_match_resume_size_boundary_50kb() -> None:
    with TestClient(create_app()) as client:
        exact_ok = {**VALID_PAYLOAD, "candidate_resume": "a" * MAX_RESUME_BYTES}
        assert client.post("/api/v1/match", json=exact_ok).status_code == 200

        one_over = {**VALID_PAYLOAD, "candidate_resume": "a" * (MAX_RESUME_BYTES + 1)}
        assert client.post("/api/v1/match", json=one_over).status_code == 422

        # Multi-byte UTF-8: 20,000 chars (< 50k chars) but 60,000 bytes (> 50 KB).
        multibyte_over = {**VALID_PAYLOAD, "candidate_resume": "\u20ac" * 20_000}
        assert client.post("/api/v1/match", json=multibyte_over).status_code == 422

        # Whitespace-padded > 50 KB must also be rejected before stripping.
        spaces_over = {**VALID_PAYLOAD, "candidate_resume": " " * (MAX_RESUME_BYTES + 500)}
        assert client.post("/api/v1/match", json=spaces_over).status_code == 422


def test_match_skill_count_boundary_100() -> None:
    with TestClient(create_app()) as client:
        exact_100 = {
            **VALID_PAYLOAD,
            "required_skills": [f"customskill{i}" for i in range(60)],
            "preferred_skills": [f"prefskill{i}" for i in range(40)],
        }
        assert client.post("/api/v1/match", json=exact_100).status_code == 200

        req_over = {
            **VALID_PAYLOAD,
            "required_skills": [f"customskill{i}" for i in range(101)],
            "preferred_skills": [],
        }
        assert client.post("/api/v1/match", json=req_over).status_code == 422

        pref_over = {
            **VALID_PAYLOAD,
            "required_skills": ["python"],
            "preferred_skills": [f"prefskill{i}" for i in range(101)],
        }
        assert client.post("/api/v1/match", json=pref_over).status_code == 422

        combined_over = {
            **VALID_PAYLOAD,
            "required_skills": [f"customskill{i}" for i in range(60)],
            "preferred_skills": [f"prefskill{i}" for i in range(50)],
        }
        assert client.post("/api/v1/match", json=combined_over).status_code == 422


def test_match_malformed_json_returns_422() -> None:
    with TestClient(create_app()) as client:
        resp = client.post(
            "/api/v1/match",
            content="{bad json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422


def test_match_is_deterministic_with_unique_request_ids() -> None:
    with TestClient(create_app()) as client:
        first = client.post("/api/v1/match", json=VALID_PAYLOAD).json()
        second = client.post("/api/v1/match", json=VALID_PAYLOAD).json()
        assert first["score"] == second["score"]
        assert first["matched_required"] == second["matched_required"]
        assert first["missing_required"] == second["missing_required"]
        assert first["request_id"] != second["request_id"]


def test_endpoints_return_503_when_lifespan_not_run() -> None:
    client = TestClient(create_app())
    assert client.get("/healthz").status_code == 503
    assert client.post("/api/v1/match", json=VALID_PAYLOAD).status_code == 503
