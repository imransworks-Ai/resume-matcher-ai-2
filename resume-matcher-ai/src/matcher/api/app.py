"""FastAPI service wrapping the skill normalizer and config-driven HybridMatcher."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response

from matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse
from matcher.ranking.hybrid_matcher import DEFAULT_CONFIG_PATH, HybridMatcher
from matcher.taxonomy.normalizer import (
    DEFAULT_TAXONOMY_PATH,
    compile_skill_pattern,
    extract_skills,
    load_taxonomy,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SYNTHETIC_DIR = REPO_ROOT / "data" / "synthetic"
DEFAULT_EVAL_JOBS_PATH = REPO_ROOT / "data" / "eval" / "golden_eval_jobs_v1.0.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_background_corpus(
    synthetic_dir: Path = DEFAULT_SYNTHETIC_DIR,
    eval_jobs_path: Path = DEFAULT_EVAL_JOBS_PATH,
) -> tuple[list[str], str]:
    """Load unlabeled text for one-time TF-IDF fitting without touching eval labels."""
    synth_jobs = synthetic_dir / "jobs.jsonl"
    synth_cands = synthetic_dir / "candidates.jsonl"
    texts: list[str] = []

    if synth_jobs.exists() and synth_cands.exists():
        for job in _read_jsonl(synth_jobs):
            parts = [str(job.get("title") or "")]
            parts.extend(str(s) for s in (job.get("required_skills") or []))
            parts.extend(str(s) for s in (job.get("preferred_skills") or []))
            texts.append(" ".join(parts))
        for cand in _read_jsonl(synth_cands):
            parts = [str(cand.get("resume_text") or "")]
            parts.extend(str(s) for s in (cand.get("raw_skills") or []))
            texts.append(" ".join(parts))
        if texts:
            return texts, "data/synthetic"

    if eval_jobs_path.exists():
        for job in _read_jsonl(eval_jobs_path):
            parts = [str(job.get("title") or ""), str(job.get("description") or "")]
            parts.extend(str(s) for s in (job.get("required_skills") or []))
            parts.extend(str(s) for s in (job.get("preferred_skills") or []))
            texts.append(" ".join(parts))
        if texts:
            return texts, "data/eval/golden_eval_jobs_v1.0.jsonl"

    raise RuntimeError(
        "No TF-IDF background corpus found. Expected data/synthetic/*.jsonl or "
        "data/eval/golden_eval_jobs_v1.0.jsonl."
    )


def _get_ready_matcher(request: Request) -> HybridMatcher:
    matcher = getattr(request.app.state, "matcher", None)
    if matcher is None:
        raise HTTPException(status_code=503, detail="Matcher service is not initialized.")
    return matcher


def create_app(
    config_path: Path | str | None = None,
    taxonomy_path: Path | str | None = None,
    synthetic_dir: Path | None = None,
    eval_jobs_path: Path | None = None,
    corpus_texts: list[str] | None = None,
) -> FastAPI:
    """Create the FastAPI application with startup-loaded normalizer and matcher."""
    resolved_config = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    resolved_taxonomy = Path(taxonomy_path) if taxonomy_path is not None else DEFAULT_TAXONOMY_PATH
    resolved_synth = synthetic_dir if synthetic_dir is not None else DEFAULT_SYNTHETIC_DIR
    resolved_eval_jobs = eval_jobs_path if eval_jobs_path is not None else DEFAULT_EVAL_JOBS_PATH

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        # Validate taxonomy and warm the cached regex matcher once before accepting traffic.
        taxonomy = load_taxonomy(resolved_taxonomy)
        compile_skill_pattern(taxonomy)
        extract_skills("")

        if corpus_texts is not None:
            texts = [t for t in corpus_texts if isinstance(t, str) and t.strip()]
            source_label = "provided_corpus"
        else:
            texts, source_label = load_background_corpus(resolved_synth, resolved_eval_jobs)

        if not texts:
            raise RuntimeError("Background corpus for TF-IDF fitting cannot be empty.")

        matcher = HybridMatcher(config_path=resolved_config).fit(texts)
        if not matcher._is_fitted:
            raise RuntimeError("HybridMatcher TF-IDF vectorizer failed to fit at startup.")

        fastapi_app.state.matcher = matcher
        fastapi_app.state.taxonomy_skill_count = len(taxonomy)
        fastapi_app.state.taxonomy_alias_count = sum(len(v) for v in taxonomy.values())
        fastapi_app.state.corpus_source = source_label
        fastapi_app.state.corpus_doc_count = len(texts)

        yield

        fastapi_app.state.matcher = None

    fastapi_app = FastAPI(
        title="Resume Matcher AI API",
        description="Explainable hybrid resume-to-job matching microservice.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @fastapi_app.get("/healthz", response_model=HealthResponse, tags=["ops"])
    def healthz(request: Request) -> HealthResponse:
        matcher = _get_ready_matcher(request)
        return HealthResponse(status="ok", model_version=matcher.model_version)

    @fastapi_app.post("/api/v1/match", response_model=MatchResponse, tags=["matching"])
    def match_candidate(
        payload: MatchRequest,
        request: Request,
        response: Response,
    ) -> MatchResponse:
        matcher = _get_ready_matcher(request)
        request_id = f"req_{uuid4().hex[:8]}"
        response.headers["X-Request-ID"] = request_id

        t0 = time.perf_counter()
        result = matcher.score_pair(
            candidate={
                "candidate_id": request_id,
                "years_exp": payload.candidate_years_exp,
                "raw_skills": [],
                "resume_text": payload.candidate_resume,
            },
            job={
                "job_id": "api_request",
                "title": payload.job_title,
                "description": "",
                "required_skills": payload.required_skills,
                "preferred_skills": payload.preferred_skills,
            },
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return MatchResponse(
            score=result["score"],
            matched_required=result["matched_required"],
            missing_required=result["missing_required"],
            model_version=result["model_version"],
            latency_ms=latency_ms,
            request_id=request_id,
            cap_applied=result["cap_applied"],
            cap_reason=result["cap_reason"],
            component_scores=result["component_scores"],
        )

    return fastapi_app


app = create_app()
