# RFC-001: Smart Resume-to-Job Matching Assistant Architecture

- **Author:** Imran Ahmed
- **Status:** Proposed (Week 1 Core Milestone — Task 2 of 3)
- **Target Scale:** 50,000 candidates · 5,000 active jobs
- **Stack:** Python 3.11+, FastAPI (Pydantic v2), scikit-learn, FAISS, sentence-transformers
- **Latency Goal:** Stage 1 `< 25 ms` · Stage 2 `< 125 ms` · End-to-end `< 150 ms`

---

## Why We're Writing This

Showing a fresh graduate or a hiring manager *"64% Match"* with no explanation doesn't help anyone. Candidates feel judged by a mystery score, and recruiters end up ignoring the ranking because they can't verify it.

Instead of scoring every candidate against all 5,000 jobs in one heavy black-box pass (`50,000 × 5,000 = 250M` possible pairs), this RFC lays out a simple two-stage setup. Stage 1 finds the 100 best-looking jobs fast. Stage 2 scores those 100 jobs with transparent math, lists the exact skills matched and missing, and returns one practical tip the candidate can act on.

---

## 1. Two-Stage Architecture Flow

Precompute everything we can on the **write path** (when a job is posted or a resume is uploaded): normalize skills, strip personal identifiers, and compute text embeddings once. That keeps live matching fast and cheap.

```text
Candidate Resume (50K pool)
        │  [offline/upload: normalize skills + redact PII + embed text]
        ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 1 — Fast Recall (Target: < 25 ms, Top-100 Jobs)       │
│  • Branch A: Canonical Skill Inverted Index (~1–3 ms)       │
│  • Branch B: Dense Vector Search (FAISS IndexFlatIP, ~2 ms) │
│  • Filter inactive jobs + merge lists via RRF (k = 60)      │
└───────────────────────────────┬─────────────────────────────┘
                                │ Top 100 candidate jobs
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ STAGE 2 — Explainable Re-Ranker (Target: < 125 ms)          │
│  • Required skills coverage       (45 pts)                  │
│  • Preferred skills coverage      (15 pts)                  │
│  • Semantic text similarity       (25 pts)                  │
│  • Experience range fit           (15 pts)                  │
│  • Build matched/missing lists + deterministic upskill tip  │
└───────────────────────────────┬─────────────────────────────┘
                                ▼
                FastAPI JSON Response (0–100 score)
```

### Stage 1: Fast Recall (`< 25 ms` → Top 100 jobs)
- **Inverted index (exact skill match):** Maps each canonical skill (e.g., `postgresql`) to the set of active `job_id`s that ask for it. In the MVP this lives in memory as a Python `dict[str, set[str]]`; in production Postgres it becomes a GIN index on the skills array. Lookup takes roughly 1–3 ms.
- **Dense vector search (semantic match):** Embeds resume and job text with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, ~80 MB on disk) and stores L2-normalized vectors in a `FAISS IndexFlatIP` index, where inner product equals cosine similarity. For 5,000 jobs, the whole matrix takes only `~7.7 MB` of RAM (`5,000 × 384 × 4 bytes`), so exact search runs in a couple of milliseconds on CPU with no need for approximate indexing yet. If active jobs ever cross 100,000, we can swap in HNSW without changing anything upstream.
- **Merging:** Combine both ranked lists using Reciprocal Rank Fusion (`k = 60`), drop closed/inactive jobs, and pass only the top 100 jobs to Stage 2. Even with a cold-cache buffer, Stage 1 sits comfortably under `25 ms` (expected p95 around `10–18 ms`).

### Stage 2: Explainable Re-Ranker (`< 125 ms` → Final 0–100 score)
Running Stage 2 on only 100 jobs (2% of the catalog) keeps CPU time around `25–45 ms` p95 — plenty of room under the `125 ms` ceiling. Every score is an exact sum of four plain parts:

1. **Required skills (45 pts):** `(matched_required / total_required) × 45`.
2. **Preferred skills (15 pts):** `(matched_preferred / total_preferred) × 15`. If a job lists zero preferred skills, those 15 points shift to required skills (making required worth 60) so fresh grads aren't unfairly capped at 85.
3. **Semantic similarity (25 pts):** L2-normalized cosine similarity clamped to `[0, 1]`, multiplied by `25`. This catches related wording (e.g., "built REST endpoints" vs. "API development") even when exact skill tags miss it.
4. **Experience fit (15 pts):** Full 15 points when `years_exp` falls in the job's target band (e.g., `0–2` years). Linear drop below the minimum; no harsh cutoff for being slightly above on entry-level roles.

Anyone looking at a score can add those four numbers up on a napkin and see exactly where every point came from.

---

## 2. Canonical Skill Taxonomy Design

Raw resumes and job posts spell the same tool five different ways. If we don't standardize them first, a candidate writing `Postgres` and `Vue3` gets punished against a job asking for `PostgreSQL` and `Vue.js`.

### Normalization Pipeline
Before lookup, every raw skill string goes through four small steps in `src/matcher/taxonomy/`:
1. Lowercase and strip extra spaces, trailing slashes, and filler words (`"experience in"`, `"basic"`).
2. Protect punctuation that actually changes meaning (`c++`, `c#`, `.net`).
3. Strip trailing minor version tags when appropriate (`vue 3` / `vue3` → `vue`, `react 18` → `react`).
4. Map through a versioned JSON alias dictionary (`taxonomy.json`).

### Sample Alias Mappings (12 Core Entries)

| Raw Variations (Aliases) | Canonical ID | Category |
| :--- | :--- | :--- |
| `Vue3`, `Vue.js`, `VueJS`, `vue 3` | `vue` | Frontend |
| `scikit-learn`, `sklearn`, `sci-kit learn` | `scikit-learn` | ML / Data |
| `Postgres`, `PostgreSQL`, `psql` | `postgresql` | Database |
| `React.js`, `ReactJS`, `react 18` | `react` | Frontend |
| `FastAPI`, `Fast API`, `fast-api` | `fastapi` | Backend |
| `Node.js`, `NodeJS`, `node` | `nodejs` | Backend |
| `PyTorch`, `torch` | `pytorch` | ML / Data |
| `JS`, `JavaScript`, `ECMAScript` | `javascript` | Language |
| `TS`, `TypeScript` | `typescript` | Language |
| `K8s`, `Kubernetes` | `kubernetes` | DevOps |
| `Docker`, `docker-compose`, `containers` | `docker` | DevOps |
| `AWS`, `Amazon Web Services` | `aws` | Cloud |

**What about unknown skills?** Never drop them silently. Keep the cleaned string as-is for matching, and log unseen terms weekly so we can review and add real aliases to `taxonomy.json`.

### Separating Mandatory vs. Nice-to-Have Skills
Our Week 1 job schema already stores `required_skills` and `preferred_skills` separately. When real job descriptions come in as raw text, we split them before tagging:
- **Section rules:** Lines under *"Requirements"*, *"Must Have"*, *"Required Skills"*, or *"Qualifications"* go to `required_skills`. Lines under *"Preferred"*, *"Nice to Have"*, *"Bonus"*, *"Good to Have"*, or *"A Plus"* go to `preferred_skills`.
- **Conflict rule:** If the same canonical skill shows up in both lists, `required_skills` wins (deduplicate from `preferred_skills`).
- **Scoring & UI difference:** Missing a required skill costs 3× more weight than missing a preferred one, gets listed separately under `missing_required`, and drives the `upskilling_tip`. Missing a nice-to-have skill never hides a strong candidate from applying.

---

## 3. Explainable API JSON Contract

In Week 3, our FastAPI endpoint (`POST /v1/match`) validates both input and output with Pydantic v2 (`response_model=MatchResponse`). That guarantees strict types, strips any internal fields before returning JSON, publishes automatic OpenAPI docs at `/docs`, and returns `422 Unprocessable Content` on malformed requests.

```json
{
  "request_id": "req_9f3a2c81",
  "candidate_id": "cand_0142",
  "job_id": "job_042",
  "job_title": "Junior Python & ML Backend Engineer",
  "score": 76.0,
  "matched_required": [
    "python",
    "fastapi",
    "git"
  ],
  "missing_required": [
    "postgresql"
  ],
  "matched_preferred": [
    "scikit-learn"
  ],
  "missing_preferred": [
    "docker"
  ],
  "score_breakdown": {
    "required_skills_score": 33.75,
    "required_skills_max": 45.0,
    "preferred_skills_score": 7.5,
    "preferred_skills_max": 15.0,
    "semantic_score": 19.75,
    "semantic_max": 25.0,
    "semantic_cosine_raw": 0.79,
    "experience_score": 15.0,
    "experience_max": 15.0
  },
  "model_version": "matcher-v1.0.0-hybrid-minilm-l6-v2",
  "stage1_method": "skill_inverted_index+faiss_flatip",
  "fallback_used": false,
  "latency_ms": {
    "stage1_recall": 12.4,
    "stage2_rerank": 28.6,
    "total": 41.0
  },
  "upskilling_tip": "You already match 3 of 4 required skills (Python, FastAPI, Git). Building one small FastAPI CRUD project backed by PostgreSQL (joins, indexes, migrations) would close your main gap and raise this score by up to 11.25 points."
}
```

**Why this contract works:** Every breakdown number adds up straight to `76.0` (`33.75 + 7.5 + 19.75 + 15.0`). The UI can show green tags for `matched_required`, a clear gap badge for `missing_required`, and one honest, doable `upskilling_tip`. Notice also how `model_version` is stamped on every response — if we ever compare v1.0 against v1.1 or trigger fallback mode, logs show immediately which version scored each match.

---

## 4. Anti-Leakage Split, Fairness & Fallback Policy

### Chronological Split (Preventing Data Leakage)
Our Week 1 `outcomes.jsonl` logs every historical application with `applied_at` and `shortlisted`. When we train, calibrate weights, or evaluate offline, we **must split strictly by time**:

- **Train:** Jan 1 – Apr 30
- **Validation:** May 1 – May 31 (tune weights and score thresholds here)
- **Test:** Jun 1 – Jun 30 (touch once at the very end for honest metrics)

**Why not a random split?** A random shuffle lets the model cheat in three quiet ways:
1. **Future peeking:** Hiring demand and hot skills shift month to month. Randomly mixing June rows into training lets the model learn future patterns that won't exist when it scores real tomorrow-morning applications.
2. **Same-candidate / same-job overlap:** If one applicant applies to several jobs across spring, a random split puts some of their applications in train and others in test, inflating offline accuracy.
3. **Preprocessing leakage:** Any `TfidfVectorizer`, scaler, or weight calibration must call `.fit()` **only** on the Jan–Apr training window and `.transform()` on May and June — never fit on the whole dataset first. Post-application fields (interview notes, recruiter clicks, final `shortlisted` label) are strictly banned from input features.

### Fairness & Excluded Proxy Features
We explicitly keep personal and stereotype-heavy signals out of scoring:
- **`city` / location stereotypes:** Our Week 1 `candidates.jsonl` includes `city`, so we have to be disciplined — keep it purely for an opt-in location filter (if the user chooses "Lahore only" or "Remote"), **never** as a scoring feature.
- **Gender:** No gender field, no pronouns, no names or honorifics (`Mr.`, `Ms.`).
- **Age:** No date of birth, age, or graduation-year weighting.
- **University name / tier:** Do not reward or penalize specific campuses; judge skills and project evidence instead.

Because raw `resume_text` can still leak these indirectly, our preprocessing step masks contact details, candidate names, city names, graduation years, and university names before generating embeddings. In our test suite (`src/matcher/safety/`), we will run two checks before shipping:
1. **Counterfactual invariance:** Take the same resume, swap only the name, city, and university, and assert in `pytest` that the score changes by `0.0`.
2. **Group parity audit:** Check shortlist/top-10 match-rate gaps across cohorts on the June test set so unintended skew shows up early.

### Embedding Model Fallback Policy
Local laptops and free-tier containers run out of RAM, hit Hugging Face timeouts, or miss cached model files. If `all-MiniLM-L6-v2` fails to load at startup (10-second timeout inside FastAPI's `lifespan` hook), **the API must not crash with a 500 error**.

We degrade gracefully across three tiers:

| Tier | Trigger | Retrieval & Scoring Method | `model_version` | `fallback_used` |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Normal)** | Startup check passes | Skill inverted index + FAISS (`all-MiniLM-L6-v2`) | `matcher-v1.0.0-hybrid-minilm-l6-v2` | `false` |
| **Tier 2 (Fallback)** | Embedding load timeout, missing file, or OOM | Skill inverted index + pre-fitted `scikit-learn` `TfidfVectorizer` (1–2 n-grams, L2-normalized cosine similarity, offline, tiny RAM) | `matcher-v1.0.0-tfidf-fallback` | `true` |
| **Tier 3 (Minimal)** | Even TF-IDF artifact is missing | Skill inverted index + required/preferred overlap + experience only (re-weight remaining scores to 0–100) | `matcher-v1.0.0-skills-only` | `true` |

In Tier 2 and Tier 3, the JSON contract stays identical so the frontend keeps working cleanly, `/health` reports `"embedding_model": "fallback_tfidf"` (triggering an alert log), and a background retry can reload the neural model once memory/network recovers.

---

## Success Criteria Before Moving to Week 2
- [ ] All 4 RFC sections reviewed and committed under `docs/RFC-001-matching-engine.md`.
- [ ] Alias table tested in `src/matcher/taxonomy/` so at least the 12 core mappings resolve identically.
- [ ] Chronological split helper locks Jan–Apr / May / Jun boundaries with zero overlap check.
- [ ] Fallback smoke test simulates a broken embedding load and verifies HTTP `200` with `fallback_used: true`.