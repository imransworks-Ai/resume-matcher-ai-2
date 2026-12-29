"""Tests ensuring synthetic data generation is repeatable and realistic."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from matcher.data_gen import (
    NUM_CANDIDATES,
    NUM_JOBS,
    NUM_OUTCOMES,
    SKILL_VARIANTS,
    generate_dataset,
    sha256_file,
)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _parse_iso(timestamp: str) -> datetime:
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


def test_two_runs_with_same_seed_are_byte_identical(tmp_path: Path) -> None:
    run_one = tmp_path / "run_one"
    run_two = tmp_path / "run_two"

    generate_dataset(seed=42, output_dir=run_one)
    generate_dataset(seed=42, output_dir=run_two)

    for filename in ("candidates.jsonl", "jobs.jsonl", "outcomes.jsonl"):
        file_one = run_one / filename
        file_two = run_two / filename
        assert file_one.read_bytes() == file_two.read_bytes(), f"{filename} bytes differ"
        assert sha256_file(file_one) == sha256_file(file_two), f"{filename} hash differs"


def test_different_seed_changes_output(tmp_path: Path) -> None:
    run_a = tmp_path / "seed_42"
    run_b = tmp_path / "seed_99"

    generate_dataset(seed=42, output_dir=run_a)
    generate_dataset(seed=99, output_dir=run_b)

    assert (run_a / "candidates.jsonl").read_bytes() != (run_b / "candidates.jsonl").read_bytes()


def test_counts_schemas_and_referential_integrity(tmp_path: Path) -> None:
    generate_dataset(seed=42, output_dir=tmp_path)

    candidates = _read_jsonl(tmp_path / "candidates.jsonl")
    jobs = _read_jsonl(tmp_path / "jobs.jsonl")
    outcomes = _read_jsonl(tmp_path / "outcomes.jsonl")

    assert len(candidates) == NUM_CANDIDATES
    assert len(jobs) == NUM_JOBS
    assert len(outcomes) == NUM_OUTCOMES

    candidate_keys = {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
    job_keys = {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
    outcome_keys = {"candidate_id", "job_id", "applied_at", "shortlisted"}

    for cand in candidates:
        assert set(cand.keys()) == candidate_keys
    for job in jobs:
        assert set(job.keys()) == job_keys

    valid_cand_ids = {c["candidate_id"] for c in candidates}
    valid_job_ids = {j["job_id"] for j in jobs}
    seen_pairs: set[tuple[str, str]] = set()

    for row in outcomes:
        assert set(row.keys()) == outcome_keys
        assert row["candidate_id"] in valid_cand_ids
        assert row["job_id"] in valid_job_ids
        assert type(row["shortlisted"]) is int and row["shortlisted"] in (0, 1)

        pair = (row["candidate_id"], row["job_id"])
        assert pair not in seen_pairs, f"Duplicate application pair found: {pair}"
        seen_pairs.add(pair)


def test_messy_skills_and_fresh_grad_profiles(tmp_path: Path) -> None:
    generate_dataset(seed=42, output_dir=tmp_path)

    candidates = _read_jsonl(tmp_path / "candidates.jsonl")
    jobs = _read_jsonl(tmp_path / "jobs.jsonl")

    all_skills = [skill for c in candidates for skill in c["raw_skills"]]
    all_skills.extend(s for j in jobs for s in j["required_skills"] + j["preferred_skills"])

    assert any(s != s.strip() for s in all_skills), "Expected trailing or leading whitespace"
    assert any(s == s.lower() for s in all_skills), "Expected lowercase skill strings"
    assert any(s != s.lower() for s in all_skills), "Expected mixed/uppercase skill strings"

    groups_with_multiple_aliases = sum(
        1 for variants in SKILL_VARIANTS.values() if len({s for s in all_skills if s in variants}) >= 2
    )
    assert groups_with_multiple_aliases >= 5, "Expected skill aliases/casing variations"

    fresh_grads = [c for c in candidates if c["years_exp"] == 0 and len(c["raw_skills"]) <= 3]
    assert len(fresh_grads) >= 15, "Expected sparse/fresh-grad candidate profiles"


def test_six_month_timestamp_window_and_order(tmp_path: Path) -> None:
    generate_dataset(seed=42, output_dir=tmp_path)

    jobs = _read_jsonl(tmp_path / "jobs.jsonl")
    outcomes = _read_jsonl(tmp_path / "outcomes.jsonl")

    job_created = {j["job_id"]: _parse_iso(j["created_at"]) for j in jobs}
    all_timestamps = list(job_created.values())

    for row in outcomes:
        applied_dt = _parse_iso(row["applied_at"])
        assert applied_dt > job_created[row["job_id"]]
        all_timestamps.append(applied_dt)

    span_days = (max(all_timestamps) - min(all_timestamps)).days
    assert 150 <= span_days <= 181
