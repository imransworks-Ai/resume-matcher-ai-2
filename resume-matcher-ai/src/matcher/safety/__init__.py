"""Fairness checks and prompt-safety guardrails."""

from matcher.safety.guardrails import (
    CareerFeedback,
    SafeFeedbackResult,
    build_offline_feedback,
    generate_safe_career_feedback,
    redact_pii,
    sanitize_untrusted_text,
    strip_invisible_chars,
    strip_prompt_injections,
    validate_grounded_feedback,
)

__all__ = [
    "CareerFeedback",
    "SafeFeedbackResult",
    "build_offline_feedback",
    "generate_safe_career_feedback",
    "redact_pii",
    "sanitize_untrusted_text",
    "strip_invisible_chars",
    "strip_prompt_injections",
    "validate_grounded_feedback",
]
