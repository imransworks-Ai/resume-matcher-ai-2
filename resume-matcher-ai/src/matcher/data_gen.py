"""Generate repeatable, realistic synthetic hiring data for Week 1."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any

DEFAULT_SEED = 42
NUM_CANDIDATES = 300
NUM_JOBS = 60
NUM_OUTCOMES = 1200

# Fixed anchor date so outputs stay identical no matter what day the script runs.
WINDOW_START = datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc)
WINDOW_DAYS = 180

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"

CITIES = [
    "London",
    "Toronto",
    "Berlin",
    "Austin",
    "Singapore",
    "Dublin",
    "Chicago",
    "Amsterdam",
    "Remote",
]

# Canonical skill key -> messy real-world spellings, casing, and trailing spaces.
SKILL_VARIANTS: dict[str, list[str]] = {
    "python": ["Python", "python", "python ", "Python3", " python"],
    "javascript": ["JavaScript", "javascript", "JS", "js ", "Javascript"],
    "typescript": ["TypeScript", "typescript", "TS", "ts "],
    "nodejs": ["Node.js", "NodeJS", "node js", "node.js ", "Node Js"],
    "react": ["React", "React.js", "ReactJS", "react ", "reactjs"],
    "fastapi": ["FastAPI", "fastapi", "Fast API", "fast-api "],
    "django": ["Django", "django", "Django ", "django framework"],
    "sql": ["SQL", "sql", "Sql ", "ANSI SQL"],
    "postgresql": ["PostgreSQL", "Postgres", "postgres ", "psql", "Postgre Sql"],
    "mongodb": ["MongoDB", "mongo", "Mongo DB", "mongodb "],
    "docker": ["Docker", "docker", "docker ", "Docker Engine"],
    "kubernetes": ["Kubernetes", "K8s", "k8s ", "kubernetes"],
    "aws": ["AWS", "aws", "Amazon Web Services", "aws cloud "],
    "git": ["Git", "git", "git ", "GitHub", "Git/GitHub"],
    "rest_api": ["REST API", "RESTful APIs", "rest api ", "REST"],
    "scikit_learn": ["scikit-learn", "Scikit-Learn", "sklearn", "sklearn "],
    "pandas": ["Pandas", "pandas", "pandas ", "PANDAS"],
    "pytorch": ["PyTorch", "pytorch", "Py Torch", "torch"],
    "nlp": ["NLP", "nlp", "Natural Language Processing", "nlp "],
    "linux": ["Linux", "linux", "Ubuntu Linux", "linux "],
    "ci_cd": ["CI/CD", "ci/cd", "GitHub Actions", "CI CD "],
    "redis": ["Redis", "redis", "redis cache "],
    "html_css": ["HTML/CSS", "html, css", "HTML5/CSS3", "html css "],
    "tensorflow": ["TensorFlow", "tensorflow", "tf", "Tensor Flow"],
}

SENIORITY_PREFIXES = ["Junior", "Associate", "", "Senior", "Lead"]

JOB_BLUEPRINTS: list[tuple[str, list[str]]] = [
    ("Backend Engineer", ["python", "fastapi", "django", "sql", "postgresql", "redis", "docker", "rest_api", "git", "linux"]),
    ("Frontend Developer", ["javascript", "typescript", "react", "html_css", "rest_api", "git", "nodejs"]),
    ("Full-Stack Developer", ["javascript", "typescript", "react", "nodejs", "python", "sql", "postgresql", "mongodb", "docker", "git"]),
    ("ML Engineer", ["python", "scikit_learn", "pytorch", "tensorflow", "pandas", "sql", "docker", "aws", "linux", "git"]),
    ("AI Engineer", ["python", "nlp", "pytorch", "fastapi", "rest_api", "docker", "aws", "git", "pandas"]),
    ("Data Scientist", ["python", "pandas", "scikit_learn", "sql", "postgresql", "nlp", "tensorflow", "git"]),
    ("DevOps Engineer", ["docker", "kubernetes", "aws", "linux", "ci_cd", "git", "python", "redis"]),
    ("Data Engineer", ["python", "sql", "postgresql", "pandas", "aws", "docker", "linux", "ci_cd", "redis"]),
    ("Python Developer", ["python", "fastapi", "django", "sql", "postgresql", "rest_api", "docker", "git", "linux", "redis"]),
    ("Software Engineer", ["python", "javascript", "nodejs", "sql", "rest_api", "git", "docker", "linux", "ci_cd"]),
]


def _format_utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_resume_text(
    rng: random.Random,
    bio_style: str,
    city: str,
    years_exp: int,
    raw_skills: list[str],
) -> str:
    cleaned_preview = list(dict.fromkeys(s.strip() for s in raw_skills[:5]))
    skills_str = ", ".join(cleaned_preview)

    if bio_style == "fresh_grad":
        options = [
            f"Fresh CS grad based in {city}. Worked with {skills_str} in coursework and small side projects.",
            f"Entry-level developer ({city}). Skills: {skills_str}.",
            f"Recent graduate in {city} looking for an internship or junior role using {skills_str}.",
        ]
    elif bio_style == "junior":
        options = [
            f"Junior developer in {city} with {years_exp} yr(s) building small web apps and scripts using {skills_str}.",
            f"{years_exp}-year engineer ({city}). Day-to-day work covers {skills_str} and bug fixing across team repos.",
            f"Developer based in {city} ({years_exp} yr exp), mostly focused on {skills_str}.",
        ]
    elif bio_style == "mid":
        options = [
            f"Software engineer in {city} ({years_exp} years exp). Built and maintained production services with {skills_str}.",
            f"Mid-level engineer based in {city} with {years_exp} years of hands-on work in {skills_str} and code reviews.",
            f"{years_exp} years delivering backend and data workflows in {city}. Core tools: {skills_str}.",
        ]
    else:
        options = [
            f"Senior engineer in {city} with {years_exp} years leading architecture, mentoring juniors, and shipping with {skills_str}.",
            f"Experienced engineer ({years_exp} yrs, {city}). Strong track record across {skills_str}, scaling APIs, and reliability.",
            f"Senior developer based in {city} ({years_exp}+ yrs). Focus areas: {skills_str} and system design.",
        ]

    return rng.choice(options)


def generate_candidates(
    rng: random.Random,
    count: int = NUM_CANDIDATES,
) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    all_canon_skills = list(SKILL_VARIANTS.keys())
    candidates: list[dict[str, Any]] = []
    candidate_canon_map: dict[str, set[str]] = {}

    for idx in range(1, count + 1):
        candidate_id = f"CAND-{idx:04d}"
        city = rng.choice(CITIES)

        roll = rng.random()
        if roll < 0.22:
            # Sparse fresh-grad profiles
            years_exp = 0
            skill_count = rng.randint(1, 3)
            bio_style = "fresh_grad"
        elif roll < 0.50:
            years_exp = rng.randint(1, 2)
            skill_count = rng.randint(2, 4)
            bio_style = "junior"
        elif roll < 0.80:
            years_exp = rng.randint(3, 5)
            skill_count = rng.randint(3, 6)
            bio_style = "mid"
        else:
            years_exp = rng.randint(6, 11)
            skill_count = rng.randint(4, 7)
            bio_style = "senior"

        chosen_canon = rng.sample(all_canon_skills, k=skill_count)
        raw_skills = [rng.choice(SKILL_VARIANTS[skill]) for skill in chosen_canon]

        # Occasionally duplicate a skill in a different spelling/case like real resumes do.
        if len(chosen_canon) >= 2 and rng.random() < 0.15:
            dup_key = rng.choice(chosen_canon)
            raw_skills.append(rng.choice(SKILL_VARIANTS[dup_key]))

        rng.shuffle(raw_skills)

        candidates.append(
            {
                "candidate_id": candidate_id,
                "city": city,
                "years_exp": years_exp,
                "raw_skills": raw_skills,
                "resume_text": _build_resume_text(rng, bio_style, city, years_exp, raw_skills),
            }
        )
        candidate_canon_map[candidate_id] = set(chosen_canon)

    return candidates, candidate_canon_map


def generate_jobs(
    rng: random.Random,
    count: int = NUM_JOBS,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    jobs: list[dict[str, Any]] = []
    job_meta: dict[str, dict[str, Any]] = {}

    # Leave the last 30 days open so every posting can realistically gather applications.
    max_created_minutes = (WINDOW_DAYS - 30) * 24 * 60

    for idx in range(1, count + 1):
        job_id = f"JOB-{idx:04d}"
        base_title, skill_pool = rng.choice(JOB_BLUEPRINTS)
        prefix = rng.choice(SENIORITY_PREFIXES)
        title = f"{prefix} {base_title}".strip()

        req_count = rng.randint(3, 4)
        pref_count = rng.randint(1, 3)
        sampled = rng.sample(skill_pool, k=req_count + pref_count)
        req_canon = sampled[:req_count]
        pref_canon = sampled[req_count:]

        created_dt = WINDOW_START + timedelta(minutes=rng.randint(0, max_created_minutes))

        jobs.append(
            {
                "job_id": job_id,
                "title": title,
                "required_skills": [rng.choice(SKILL_VARIANTS[s]) for s in req_canon],
                "preferred_skills": [rng.choice(SKILL_VARIANTS[s]) for s in pref_canon],
                "created_at": _format_utc(created_dt),
            }
        )
        job_meta[job_id] = {
            "title": title,
            "required": set(req_canon),
            "preferred": set(pref_canon),
            "created_dt": created_dt,
        }

    return jobs, job_meta


def generate_outcomes(
    rng: random.Random,
    candidates: list[dict[str, Any]],
    candidate_canon_map: dict[str, set[str]],
    job_ids: list[str],
    job_meta: dict[str, dict[str, Any]],
    count: int = NUM_OUTCOMES,
) -> list[dict[str, Any]]:
    window_end = WINDOW_START + timedelta(days=WINDOW_DAYS)
    seen_pairs: set[tuple[str, str]] = set()
    outcomes: list[dict[str, Any]] = []

    while len(outcomes) < count:
        cand = candidates[rng.randrange(len(candidates))]
        job_id = job_ids[rng.randrange(len(job_ids))]
        pair = (cand["candidate_id"], job_id)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        meta = job_meta[job_id]
        created_dt: datetime = meta["created_dt"]
        max_delay_minutes = int((window_end - created_dt).total_seconds() // 60)
        delay_minutes = rng.randint(60, max_delay_minutes)
        applied_dt = created_dt + timedelta(minutes=delay_minutes)

        cand_skills = candidate_canon_map[cand["candidate_id"]]
        req_skills: set[str] = meta["required"]
        pref_skills: set[str] = meta["preferred"]

        req_overlap = len(cand_skills & req_skills) / len(req_skills)
        pref_overlap = len(cand_skills & pref_skills) / len(pref_skills)

        title: str = meta["title"]
        years_exp: int = cand["years_exp"]
        if title.startswith(("Junior", "Associate")):
            exp_bonus = 0.12 if years_exp <= 2 else 0.04
        elif title.startswith(("Senior", "Lead")):
            exp_bonus = 0.12 if years_exp >= 5 else (-0.12 if years_exp <= 1 else 0.0)
        else:
            exp_bonus = 0.10 if 2 <= years_exp <= 6 else 0.0

        prob = 0.08 + (0.50 * req_overlap) + (0.15 * pref_overlap) + exp_bonus
        prob = max(0.04, min(0.90, prob))
        shortlisted = 1 if rng.random() < prob else 0

        outcomes.append(
            {
                "candidate_id": cand["candidate_id"],
                "job_id": job_id,
                "applied_at": _format_utc(applied_dt),
                "shortlisted": shortlisted,
            }
        )

    outcomes.sort(key=lambda row: (row["applied_at"], row["candidate_id"], row["job_id"]))
    return outcomes


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Force LF line endings and UTF-8 so hashes match across Windows, macOS, and Linux.
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_dataset(
    seed: int = DEFAULT_SEED,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, dict[str, Any]]:
    rng = random.Random(seed)

    candidates, candidate_canon_map = generate_candidates(rng)
    jobs, job_meta = generate_jobs(rng)
    job_ids = [job["job_id"] for job in jobs]
    outcomes = generate_outcomes(rng, candidates, candidate_canon_map, job_ids, job_meta)

    files = {
        "candidates.jsonl": candidates,
        "jobs.jsonl": jobs,
        "outcomes.jsonl": outcomes,
    }

    summary: dict[str, dict[str, Any]] = {}
    for filename, rows in files.items():
        path = output_dir / filename
        write_jsonl(path, rows)
        summary[filename] = {
            "path": path,
            "count": len(rows),
            "sha256": sha256_file(path),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic hiring data.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where JSONL files will be written.",
    )
    args = parser.parse_args()

    summary = generate_dataset(seed=args.seed, output_dir=args.output_dir)
    print(f"Generated synthetic data with seed={args.seed} in {args.output_dir}:")
    for filename, info in summary.items():
        print(f"  {filename}: {info['count']} rows (sha256: {info['sha256']})")


if __name__ == "__main__":
    main()
