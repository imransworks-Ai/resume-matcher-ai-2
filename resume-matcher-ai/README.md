# Resume Matcher AI

A CPU-friendly, reproducible synthetic hiring dataset generator and project scaffold built for Week 1. Runs locally with zero paid API keys.

## Project Layout

- `src/matcher/data_gen.py` — Seeded synthetic generator (`seed=42`) producing messy resumes, jobs, and 6 months of application outcomes
- `src/matcher/taxonomy/` — Placeholder for Week 2 skill normalization
- `src/matcher/ranking/` — Placeholder for Week 3 hybrid matcher
- `src/matcher/safety/` — Placeholder for Week 4 fairness & prompt guardrails
- `src/matcher/api/` — Placeholder for Week 3 FastAPI routes
- `tests/test_data_gen.py` — Checks byte-identical repeatability, schemas, messy skills, and timestamp ordering
- `data/synthetic/` — Generated JSONL outputs

## 3-Step Local Setup

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # macOS / Linux:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```

2. **Install pinned dependencies and the local package**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. **Generate the dataset and run tests**
   ```bash
   python -m matcher.data_gen --seed 42
   pytest -v
   ```

## Sample Output Counts (`seed=42`)

Running `python -m matcher.data_gen --seed 42` writes three UTF-8 LF JSONL files into `data/synthetic/`:

| File | Rows | Key Fields | SHA-256 |
|---|---|---|---|
| `candidates.jsonl` | 300 | `candidate_id`, `city`, `years_exp`, `raw_skills`, `resume_text` | `7d54049e34b83bfa8557a6ccc9393d8ba621905adf50ad0b4c0b77a374e545d8` |
| `jobs.jsonl` | 60 | `job_id`, `title`, `required_skills`, `preferred_skills`, `created_at` | `9f2f8fe514e1796d0db6075cb7d3d10665581d7220d9bb94a69527f0c1752c98` |
| `outcomes.jsonl` | 1,200 | `candidate_id`, `job_id`, `applied_at`, `shortlisted` (`0`/`1`) | `350c90d2e2b13fb75337b69f6d71a6fca13c47c18c5d44c3ca5c5ca3e6df3436` |

### Dataset Snapshot
- **Fresh-grad profiles:** 67 candidates with `years_exp == 0` (60 sparse profiles with 1–3 skills)
- **Job posting window:** `2026-06-03` to `2026-10-28` UTC
- **Application window:** `2026-06-05` to `2026-11-28` UTC (~6 months)
- **Shortlist rate:** 21.5% (258 shortlisted / 1,200 applications)

Re-running the generator produces the exact same SHA-256 hashes on every machine.

## Environment Config

Copy `.env.example` to `.env` if you want local overrides later. No secrets or paid API keys are needed for Week 1.
