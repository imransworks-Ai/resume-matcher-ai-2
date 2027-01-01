"""Config-driven hybrid candidate-to-job matcher using skills, TF-IDF cosine, and experience."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.normalizer import extract_skills

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "hybrid_matcher.json"

REQUIRED_WEIGHT_KEYS = (
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "text_similarity_cosine",
    "experience_alignment",
)
REQUIRED_SECTIONS = ("weights", "guardrail", "score_bounds", "defaults", "experience", "tfidf")


def load_matcher_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate matcher scoring configuration from JSON."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    if not isinstance(config, dict):
        raise ValueError("Matcher config must be a JSON object.")

    missing_sections = [key for key in REQUIRED_SECTIONS if key not in config]
    if missing_sections:
        raise ValueError(f"Matcher config missing sections: {missing_sections}")

    weights = config["weights"]
    missing_weights = [key for key in REQUIRED_WEIGHT_KEYS if key not in weights]
    if missing_weights:
        raise ValueError(f"Matcher config missing weights: {missing_weights}")

    weight_total = 0.0
    for key in REQUIRED_WEIGHT_KEYS:
        val = float(weights[key])
        if val < 0.0 or not math.isfinite(val):
            raise ValueError(f"Weight '{key}' must be a non-negative finite number, got {val}.")
        weight_total += val

    if not math.isclose(weight_total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Weights must sum to 1.0, got {weight_total:.6f}.")

    bounds = config["score_bounds"]
    if float(bounds["min"]) >= float(bounds["max"]):
        raise ValueError("score_bounds.min must be strictly less than score_bounds.max.")

    cap_threshold = float(config["guardrail"]["mandatory_cap_threshold"])
    if not (0.0 <= cap_threshold <= 1.0):
        raise ValueError("guardrail.mandatory_cap_threshold must be between 0.0 and 1.0.")

    cap_score = float(config["guardrail"]["mandatory_cap_score"])
    if not (float(bounds["min"]) <= cap_score <= float(bounds["max"])):
        raise ValueError("guardrail.mandatory_cap_score must sit within score_bounds.")

    return config


def _clean_fallback_token(raw: str) -> str:
    return " ".join(raw.strip().lower().split())


def normalize_skill_list(skills: list[str] | tuple[str, ...] | None) -> set[str]:
    """Normalize skill strings through the Week 2 taxonomy without dropping unknown terms."""
    normalized: set[str] = set()
    if not skills:
        return normalized

    for entry in skills:
        if not isinstance(entry, str) or not entry.strip():
            continue
        found = extract_skills(entry)["canonical_skills"]
        if found:
            normalized.update(found)
        else:
            fallback = _clean_fallback_token(entry)
            if fallback:
                normalized.add(fallback)
    return normalized


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))


class HybridMatcher:
    """Scores candidate-job pairs with transparent skill, text, and experience components."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self.config = load_matcher_config(self.config_path)
        self.weights = {k: float(self.config["weights"][k]) for k in REQUIRED_WEIGHT_KEYS}
        self.model_version = str(self.config.get("version", "hybrid-tfidf-v1.0"))

        tfidf_cfg = self.config["tfidf"]
        ngram_range = tuple(int(n) for n in tfidf_cfg["ngram_range"])
        self._tfidf_params: dict[str, Any] = {
            "ngram_range": ngram_range,
            "sublinear_tf": bool(tfidf_cfg["sublinear_tf"]),
            "stop_words": tfidf_cfg.get("stop_words"),
            "max_features": tfidf_cfg.get("max_features"),
        }
        self._vectorizer: TfidfVectorizer | None = None
        self._is_fitted = False

    def fit(self, corpus_texts: list[str]) -> HybridMatcher:
        """Fit TF-IDF once on background corpus text for stable IDF weighting."""
        cleaned = [text.strip() for text in corpus_texts if isinstance(text, str) and text.strip()]
        if not cleaned:
            self._vectorizer = None
            self._is_fitted = False
            return self

        vectorizer = TfidfVectorizer(**self._tfidf_params)
        try:
            vectorizer.fit(cleaned)
        except ValueError:
            self._vectorizer = None
            self._is_fitted = False
            return self

        self._vectorizer = vectorizer
        self._is_fitted = True
        return self

    def _build_candidate_text(self, candidate: dict[str, Any]) -> str:
        parts = [str(candidate.get("resume_text") or "")]
        raw_skills = candidate.get("raw_skills") or []
        if raw_skills:
            parts.append(" ".join(str(item) for item in raw_skills if item))
        return " ".join(piece.strip() for piece in parts if piece and piece.strip())

    def _build_job_text(self, job: dict[str, Any]) -> str:
        parts = [str(job.get("title") or ""), str(job.get("description") or "")]
        for field in ("required_skills", "preferred_skills"):
            items = job.get(field) or []
            if items:
                parts.append(" ".join(str(item) for item in items if item))
        return " ".join(piece.strip() for piece in parts if piece and piece.strip())

    def _text_similarity(self, candidate_text: str, job_text: str) -> float:
        if not candidate_text.strip() or not job_text.strip():
            return 0.0

        try:
            if self._is_fitted and self._vectorizer is not None:
                matrix = self._vectorizer.transform([candidate_text, job_text])
            else:
                pair_vectorizer = TfidfVectorizer(**self._tfidf_params)
                matrix = pair_vectorizer.fit_transform([candidate_text, job_text])
            sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
        except ValueError:
            return 0.0

        return _clamp(sim, 0.0, 1.0)

    def _infer_experience_band(self, job: dict[str, Any]) -> tuple[float, float]:
        if job.get("min_years_exp") is not None and job.get("max_years_exp") is not None:
            low = max(0.0, float(job["min_years_exp"]))
            high = max(low, float(job["max_years_exp"]))
            return low, high

        exp_cfg = self.config["experience"]
        lowered_title = str(job.get("title") or "").lower()
        for entry in exp_cfg["title_bands"]:
            for keyword in entry["keywords"]:
                if re.search(rf"\b{re.escape(keyword.lower())}\b", lowered_title):
                    low, high = entry["band"]
                    return float(low), float(high)

        low, high = exp_cfg["default_band"]
        return float(low), float(high)

    def _experience_alignment(self, candidate: dict[str, Any], job: dict[str, Any]) -> float:
        exp_cfg = self.config["experience"]
        min_years, max_years = self._infer_experience_band(job)
        raw_years = candidate.get("years_exp", 0.0)
        years = max(0.0, float(0.0 if raw_years is None else raw_years))

        if years < min_years:
            if min_years <= 0.0:
                return 1.0
            return _clamp(years / min_years, 0.0, 1.0)
        if years <= max_years:
            return 1.0

        penalty_per_year = float(exp_cfg["over_max_penalty_per_year"])
        floor_score = float(exp_cfg["over_max_min_score"])
        return _clamp(1.0 - (years - max_years) * penalty_per_year, floor_score, 1.0)

    def score_pair(self, candidate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        """Compute hybrid match score (0.0-100.0), skill gaps, and per-component breakdown."""
        score_min = float(self.config["score_bounds"]["min"])
        score_max = float(self.config["score_bounds"]["max"])
        cap_threshold = float(self.config["guardrail"]["mandatory_cap_threshold"])
        cap_score = float(self.config["guardrail"]["mandatory_cap_score"])
        defaults = self.config["defaults"]

        required_skills = normalize_skill_list(job.get("required_skills"))
        preferred_skills = normalize_skill_list(job.get("preferred_skills")) - required_skills

        resume_text = str(candidate.get("resume_text") or "")
        candidate_skills = set(extract_skills(resume_text)["canonical_skills"])
        candidate_skills.update(normalize_skill_list(candidate.get("raw_skills")))

        matched_required = sorted(required_skills & candidate_skills)
        missing_required = sorted(required_skills - candidate_skills)
        matched_preferred = sorted(preferred_skills & candidate_skills)
        missing_preferred = sorted(preferred_skills - candidate_skills)

        if required_skills:
            mandatory_cov = _clamp(len(matched_required) / len(required_skills), 0.0, 1.0)
        else:
            mandatory_cov = _clamp(float(defaults["empty_mandatory_coverage"]), 0.0, 1.0)

        if preferred_skills:
            preferred_cov = _clamp(len(matched_preferred) / len(preferred_skills), 0.0, 1.0)
        else:
            preferred_cov = _clamp(float(defaults["empty_preferred_coverage"]), 0.0, 1.0)

        cand_text = self._build_candidate_text(candidate)
        job_text = self._build_job_text(job)
        text_sim = self._text_similarity(cand_text, job_text)
        exp_align = self._experience_alignment(candidate, job)

        raw_components = {
            "mandatory_skill_coverage": mandatory_cov,
            "preferred_skill_coverage": preferred_cov,
            "text_similarity_cosine": text_sim,
            "experience_alignment": exp_align,
        }

        component_scores = {
            key: round(_clamp(val * score_max, score_min, score_max), 2)
            for key, val in raw_components.items()
        }
        weighted_breakdown = {
            key: round(_clamp(self.weights[key] * val * score_max, score_min, score_max), 2)
            for key, val in raw_components.items()
        }

        raw_total = sum(self.weights[key] * raw_components[key] for key in REQUIRED_WEIGHT_KEYS)
        raw_score = _clamp(raw_total * score_max, score_min, score_max)

        below_cap_threshold = bool(required_skills) and (mandatory_cov < cap_threshold - 1e-12)
        cap_applied = below_cap_threshold and raw_score > cap_score
        final_score = cap_score if cap_applied else raw_score
        cap_reason = None
        if cap_applied:
            cap_reason = (
                f"Matched {len(matched_required)}/{len(required_skills)} required skills "
                f"(<{int(round(cap_threshold * 100))}%); score capped at {cap_score:.1f}."
            )

        return {
            "candidate_id": candidate.get("candidate_id"),
            "job_id": job.get("job_id"),
            "score": round(final_score, 2),
            "raw_score_before_cap": round(raw_score, 2),
            "cap_applied": cap_applied,
            "cap_reason": cap_reason,
            "matched_required": matched_required,
            "missing_required": missing_required,
            "matched_preferred": matched_preferred,
            "missing_preferred": missing_preferred,
            "component_scores": component_scores,
            "weighted_breakdown": weighted_breakdown,
            "model_version": self.model_version,
        }
