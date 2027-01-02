"""Pydantic v2 request and response schemas for the matching API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_RESUME_BYTES = 50 * 1024  # 51,200 bytes (50 KB)
MAX_SKILLS_PER_LIST = 100
MAX_TOTAL_SKILLS = 100
MAX_SKILL_LENGTH = 100
MAX_JOB_TITLE_LENGTH = 200


class HealthResponse(BaseModel):
    """Liveness and active model version payload for GET /healthz."""

    status: Literal["ok"]
    model_version: str


class MatchRequest(BaseModel):
    """Strictly validated payload for POST /api/v1/match."""

    model_config = ConfigDict(extra="forbid")

    candidate_resume: str
    candidate_years_exp: float = Field(..., ge=0.0, le=60.0, allow_inf_nan=False)
    job_title: str = Field(..., max_length=MAX_JOB_TITLE_LENGTH)
    required_skills: list[str] = Field(..., max_length=MAX_SKILLS_PER_LIST)
    preferred_skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_PER_LIST)

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_text(cls, value: str) -> str:
        # Measure raw UTF-8 bytes before stripping so padded or multi-byte payloads stay capped.
        if len(value.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError("candidate_resume exceeds maximum allowed size of 50 KB.")
        cleaned = value.replace("\x00", " ").strip()
        if not cleaned:
            raise ValueError("candidate_resume must not be empty.")
        return cleaned

    @field_validator("job_title")
    @classmethod
    def validate_job_title(cls, value: str) -> str:
        cleaned = value.replace("\x00", " ").strip()
        if not cleaned:
            raise ValueError("job_title must not be empty.")
        return cleaned

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def validate_skill_items(cls, items: list[str]) -> list[str]:
        cleaned_items: list[str] = []
        for raw in items:
            skill = raw.replace("\x00", " ").strip()
            if not skill:
                raise ValueError("Skill entries must not be empty or whitespace-only.")
            if len(skill) > MAX_SKILL_LENGTH:
                raise ValueError(f"Each skill must be at most {MAX_SKILL_LENGTH} characters.")
            cleaned_items.append(skill)
        return cleaned_items

    @model_validator(mode="after")
    def validate_total_skill_count(self) -> MatchRequest:
        total = len(self.required_skills) + len(self.preferred_skills)
        if total > MAX_TOTAL_SKILLS:
            raise ValueError(
                f"Combined required and preferred skills must not exceed {MAX_TOTAL_SKILLS}."
            )
        return self


class MatchResponse(BaseModel):
    """Explainable match result returned by POST /api/v1/match."""

    score: float = Field(..., ge=0.0, le=100.0)
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float = Field(..., ge=0.0)
    request_id: str
    cap_applied: bool
    cap_reason: str | None = None
    component_scores: dict[str, float]
