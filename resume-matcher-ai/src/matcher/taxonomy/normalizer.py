"""Skill taxonomy loader and boundary-safe skill extractor."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Block letters, digits, underscores, +, #, and leading dots (so "file.py" and "Go" inside "Google" stay blocked).
LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#.])"
# Only block a trailing dot when another identifier char follows it (keeps "go.mod" out, lets "Go." match).
RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#]|\.(?=[A-Za-z0-9_]))"


def _normalize_alias(alias: str) -> str:
    return " ".join(alias.strip().lower().split())


def load_taxonomy(path: Path | str = DEFAULT_TAXONOMY_PATH) -> dict[str, list[str]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError("Taxonomy JSON must be an object mapping canonical skills to alias lists.")
    return data


def compile_skill_pattern(
    taxonomy: dict[str, list[str]],
) -> tuple[re.Pattern[str], dict[str, str]]:
    alias_to_canonical: dict[str, str] = {}

    for canonical, aliases in taxonomy.items():
        if not isinstance(aliases, list):
            raise ValueError(f"Aliases for '{canonical}' must be a list.")

        for raw_alias in aliases:
            norm = _normalize_alias(raw_alias)
            if not norm:
                continue
            if norm in alias_to_canonical and alias_to_canonical[norm] != canonical:
                raise ValueError(
                    f"Duplicate alias '{norm}' found under '{alias_to_canonical[norm]}' and '{canonical}'."
                )
            alias_to_canonical[norm] = canonical

    # Longest aliases first so "GitHub Actions" wins over "GitHub" and "Postgre Sql" wins over "SQL".
    ordered_aliases = sorted(alias_to_canonical.keys(), key=lambda item: (-len(item), item))
    if not ordered_aliases:
        return re.compile(r"(?!x)x"), alias_to_canonical

    escaped = [re.escape(alias).replace(r"\ ", r"[ \t]+") for alias in ordered_aliases]
    pattern = re.compile(
        rf"{LEFT_BOUNDARY}(?:{'|'.join(escaped)}){RIGHT_BOUNDARY}",
        flags=re.IGNORECASE,
    )
    return pattern, alias_to_canonical


@lru_cache(maxsize=1)
def _default_matcher() -> tuple[re.Pattern[str], dict[str, str]]:
    return compile_skill_pattern(load_taxonomy(DEFAULT_TAXONOMY_PATH))


def extract_skills(text: str) -> dict[str, list[str]]:
    """Extract unique sorted canonical skills and raw matched aliases from free text."""
    if not isinstance(text, str) or not text.strip():
        return {"canonical_skills": [], "matched_aliases": []}

    pattern, alias_to_canonical = _default_matcher()

    canonical_set: set[str] = set()
    matched_aliases: list[str] = []
    seen_raw: set[str] = set()

    for match in pattern.finditer(text):
        raw = match.group(0)
        lookup_key = _normalize_alias(raw)
        canonical = alias_to_canonical.get(lookup_key)
        if canonical is None:
            continue

        canonical_set.add(canonical)
        if raw not in seen_raw:
            seen_raw.add(raw)
            matched_aliases.append(raw)

    return {
        "canonical_skills": sorted(canonical_set),
        "matched_aliases": matched_aliases,
    }
