"""Deterministic unit tests for HybridMatcher config loading, guardrail cap, bounds, and metrics."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from matcher.ranking.hybrid_matcher import HybridMatcher, load_matcher_config

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    cfg_path = tmp_path / "matcher.json"
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    return cfg_path


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "scripts" / "run_benchmark.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_loads_and_weights_sum_to_one() -> None:
    cfg = load_matcher_config()
    total = sum(float(v) for v in cfg["weights"].values())
    assert total == pytest.approx(1.0, abs=1e-6)
    assert cfg["guardrail"]["mandatory_cap_threshold"] == 0.50
    assert cfg["guardrail"]["mandatory_cap_score"] == 55.0


def test_invalid_config_weights_sum_raises(tmp_path: Path) -> None:
    cfg = load_matcher_config()
    cfg["weights"]["mandatory_skill_coverage"] = 0.75
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_matcher_config(_write_config(tmp_path, cfg))


def test_negative_config_weight_raises(tmp_path: Path) -> None:
    cfg = load_matcher_config()
    cfg["weights"]["mandatory_skill_coverage"] = 0.65
    cfg["weights"]["experience_alignment"] = -0.10
    with pytest.raises(ValueError, match="non-negative"):
        load_matcher_config(_write_config(tmp_path, cfg))


def test_missing_config_section_raises(tmp_path: Path) -> None:
    cfg = load_matcher_config()
    del cfg["guardrail"]
    with pytest.raises(ValueError, match="missing sections"):
        load_matcher_config(_write_config(tmp_path, cfg))


def test_mandatory_cap_triggers_under_half_when_raw_exceeds_55() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "J1",
        "title": "Junior Python FastAPI Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
        "preferred_skills": ["Docker", "Git", "REST API"],
        "description": "FastAPI REST API services Docker Git Python FastAPI PostgreSQL Pytest",
    }
    # Only 1/4 required (25% < 50%), but full preferred, in-band exp, and dense overlapping text.
    candidate = {
        "candidate_id": "C1",
        "years_exp": 1,
        "raw_skills": ["Python", "Docker", "Git", "REST API"],
        "resume_text": "Junior Python FastAPI Engineer services with Docker Git REST API PostgreSQL",
    }
    # Put PostgreSQL only in raw text? Wait — extract_skills catches text too, so omit it from prose.
    candidate["resume_text"] = (
        "Junior Python engineer building services with Docker Git REST API engineering workflows."
    )
    res = matcher.score_pair(candidate, job)

    assert res["matched_required"] == ["python"]
    assert res["missing_required"] == ["fastapi", "postgresql", "pytest"]
    assert res["component_scores"]["mandatory_skill_coverage"] == 25.0
    # 0.55*25 + 0.20*100 + 0.15*text + 0.10*100 = 43.75 + 0.15*text.
    # Add second case with 2/5 (40% < 50%) where raw comfortably clears 55.0.
    job_five = {
        "job_id": "J5",
        "title": "Junior Backend Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest", "Redis"],
        "preferred_skills": ["Docker", "Git"],
        "description": "Junior Backend Engineer building Docker Git services",
    }
    cand_two_of_five = {
        "candidate_id": "C5",
        "years_exp": 1,
        "raw_skills": ["Python", "FastAPI", "Docker", "Git"],
        "resume_text": "Junior Backend Engineer building Docker Git services with Python FastAPI.",
    }
    res_five = matcher.score_pair(cand_two_of_five, job_five)
    assert res_five["component_scores"]["mandatory_skill_coverage"] == 40.0
    assert res_five["raw_score_before_cap"] > 55.0
    assert res_five["score"] == 55.0
    assert res_five["cap_applied"] is True
    assert res_five["cap_reason"] is not None
    assert 0.0 <= res["score"] <= 55.0


def test_mandatory_cap_not_triggered_at_exact_half() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "J2",
        "title": "Junior Python Backend Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
        "preferred_skills": ["Docker", "Git"],
        "description": "Junior Python Backend Engineer building Docker Git microservices.",
    }
    candidate = {
        "candidate_id": "C2",
        "years_exp": 1,
        "raw_skills": ["Python", "FastAPI", "Docker", "Git"],
        "resume_text": "Junior Python Backend Engineer building Docker Git microservices with Python FastAPI.",
    }
    res = matcher.score_pair(candidate, job)

    assert res["component_scores"]["mandatory_skill_coverage"] == 50.0
    assert res["cap_applied"] is False
    assert res["cap_reason"] is None
    assert res["score"] == res["raw_score_before_cap"]
    assert res["score"] > 55.0


def test_mandatory_cap_zero_required_does_not_boost_low_score() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "J3",
        "title": "Senior Rust Engineer",
        "required_skills": ["Rust", "Kubernetes", "Terraform", "AWS"],
        "preferred_skills": ["Docker", "Linux"],
        "description": "Distributed infrastructure systems in Rust.",
    }
    candidate = {
        "candidate_id": "C3",
        "years_exp": 0,
        "raw_skills": [],
        "resume_text": "",
    }
    res = matcher.score_pair(candidate, job)

    assert res["score"] == 0.0
    assert res["raw_score_before_cap"] == 0.0
    assert res["cap_applied"] is False
    for val in res["component_scores"].values():
        assert 0.0 <= val <= 100.0


def test_perfect_match_and_component_bounds() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "J4",
        "title": "Junior ML Engineer",
        "required_skills": ["Python", "scikit-learn", "pandas", "SQL"],
        "preferred_skills": ["Docker", "Git"],
        "description": "Train ML models using Python, scikit-learn, pandas, SQL, Docker, and Git.",
    }
    candidate = {
        "candidate_id": "C4",
        "years_exp": 1,
        "raw_skills": ["py", "sklearn", "pandas", "ANSI SQL", "Docker", "Git"],
        "resume_text": "Train ML models using Python, scikit-learn, pandas, SQL, Docker, and Git.",
    }
    res = matcher.score_pair(candidate, job)

    assert 90.0 <= res["score"] <= 100.0
    assert res["missing_required"] == []
    assert res["missing_preferred"] == []
    assert res["cap_applied"] is False
    for val in res["component_scores"].values():
        assert 0.0 <= val <= 100.0
    for val in res["weighted_breakdown"].values():
        assert 0.0 <= val <= 100.0
    assert sum(res["weighted_breakdown"].values()) == pytest.approx(res["raw_score_before_cap"], abs=0.05)


@pytest.mark.parametrize("text", ["", "   ", "the and or of in to for"])
def test_empty_and_stopwords_only_inputs_stay_bounded(text: str) -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JE",
        "title": "the and or",
        "required_skills": ["Python"],
        "preferred_skills": ["Docker"],
        "description": text,
    }
    cand = {"candidate_id": "CE", "years_exp": 0, "raw_skills": [], "resume_text": text}
    res = matcher.score_pair(cand, job)

    assert 0.0 <= res["score"] <= 100.0
    for val in res["component_scores"].values():
        assert 0.0 <= val <= 100.0


@pytest.mark.parametrize("years", [-3, 0, 1, 2, 10, 50])
def test_extreme_and_negative_experience_bounds(years: int) -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JX",
        "title": "Junior Data Engineer",
        "required_skills": ["Python"],
        "preferred_skills": [],
    }
    res = matcher.score_pair({"candidate_id": "CX", "years_exp": years, "raw_skills": ["Python"]}, job)
    assert 0.0 <= res["component_scores"]["experience_alignment"] <= 100.0
    assert 0.0 <= res["score"] <= 100.0


def test_alias_normalization_matches_week2_taxonomy() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JA",
        "title": "Fullstack Engineer",
        "required_skills": ["PostgreSQL", "scikit-learn", "Vue.js", "Node.js"],
        "preferred_skills": [],
    }
    cand = {
        "candidate_id": "CA",
        "years_exp": 2,
        "raw_skills": ["Postgres", "sklearn", "Vue 3", "NodeJS"],
        "resume_text": "Built fullstack tools.",
    }
    res = matcher.score_pair(cand, job)
    assert res["component_scores"]["mandatory_skill_coverage"] == 100.0
    assert res["missing_required"] == []


def test_required_wins_when_skill_appears_in_both_lists() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JB",
        "title": "Backend Engineer",
        "required_skills": ["Python", "FastAPI"],
        "preferred_skills": ["FastAPI", "Docker"],
    }
    cand = {
        "candidate_id": "CB",
        "years_exp": 2,
        "raw_skills": ["Python", "Docker"],
        "resume_text": "Built services in Python.",
    }
    res = matcher.score_pair(cand, job)
    assert res["missing_required"] == ["fastapi"]
    assert res["matched_preferred"] == ["docker"]
    assert "fastapi" not in res["missing_preferred"]


def test_unknown_skill_preserved_instead_of_dropped() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JU",
        "title": "Data Platform Engineer",
        "required_skills": ["Snowflake", "Python"],
        "preferred_skills": [],
    }
    cand = {"candidate_id": "CU", "years_exp": 2, "raw_skills": ["snowflake", "python"]}
    res = matcher.score_pair(cand, job)
    assert res["matched_required"] == ["python", "snowflake"]
    assert res["missing_required"] == []


def test_flask_microservices_beats_buzzword_hard_negative() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JF",
        "title": "Junior Python FastAPI Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
        "preferred_skills": ["Docker", "REST API", "Git"],
        "description": "Build tested REST microservices in FastAPI backed by PostgreSQL and Docker.",
    }
    flask_cand = {
        "candidate_id": "CF",
        "years_exp": 1,
        "raw_skills": ["Python", "Flask", "Postgres"],
        "resume_text": "Built REST microservices in Flask backed by PostgreSQL with automated tests and Docker.",
    }
    buzzword_cand = {
        "candidate_id": "CBZ",
        "years_exp": 3,
        "raw_skills": ["Java", "Spring Boot", "Oracle"],
        "resume_text": "Senior Backend Engineer skilled in scalable microservices, agile delivery, RESTful design, and cloud alignment.",
    }
    flask_res = matcher.score_pair(flask_cand, job)
    buzz_res = matcher.score_pair(buzzword_cand, job)

    assert flask_res["score"] > buzz_res["score"]
    assert buzz_res["score"] <= 55.0
    assert flask_res["cap_applied"] is False


def test_custom_config_changes_score_without_code_edit(tmp_path: Path) -> None:
    default_matcher = HybridMatcher()
    cfg = load_matcher_config()
    cfg["weights"] = {
        "mandatory_skill_coverage": 0.10,
        "preferred_skill_coverage": 0.10,
        "text_similarity_cosine": 0.70,
        "experience_alignment": 0.10,
    }
    custom_matcher = HybridMatcher(config_path=_write_config(tmp_path, cfg))

    job = {
        "job_id": "JC",
        "title": "Junior Backend Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
        "preferred_skills": ["Docker"],
        "description": "API backend engineering.",
    }
    cand = {
        "candidate_id": "CC",
        "years_exp": 1,
        "raw_skills": ["Python", "FastAPI", "Docker"],
        "resume_text": "Short note.",
    }
    assert default_matcher.score_pair(cand, job)["score"] != custom_matcher.score_pair(cand, job)["score"]


def test_scoring_is_deterministic() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "JD",
        "title": "Junior ML Engineer",
        "required_skills": ["Python", "scikit-learn"],
        "preferred_skills": ["Docker"],
    }
    cand = {
        "candidate_id": "CD",
        "years_exp": 1,
        "raw_skills": ["py", "sklearn"],
        "resume_text": "Trained regression models.",
    }
    assert matcher.score_pair(cand, job) == matcher.score_pair(cand, job)


def test_benchmark_metrics_helpers() -> None:
    bench = _load_benchmark_module()
    assert bench.compute_precision_at_k([3, 2, 0, 1, 0], k=5, rel_threshold=2) == pytest.approx(0.4)
    assert bench.compute_ndcg_at_k([3, 3, 2, 2, 1, 1, 0, 0, 0, 0], k=10) == pytest.approx(1.0)
    assert bench.compute_ndcg_at_k([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], k=10) == 0.0
    assert bench.compute_ndcg_at_k([0, 0, 0, 0, 3], k=10) < 1.0


def test_golden_eval_checksum_if_present() -> None:
    eval_path = ROOT / "data" / "eval" / "golden_eval_v1.0.jsonl"
    manifest_path = ROOT / "data" / "eval" / "golden_eval_v1.0.manifest.json"
    if not (eval_path.exists() and manifest_path.exists()):
        pytest.skip("Golden eval files not generated yet.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    assert actual_sha == manifest["sha256"]
    assert manifest["pair_count"] == 120
