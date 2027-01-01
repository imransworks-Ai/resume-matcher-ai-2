"""Build the frozen 120-pair Week 2 Golden Benchmark (seed=42, UTF-8 LF, SHA-256 manifest)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from matcher.ranking.hybrid_matcher import normalize_skill_list
from matcher.taxonomy.normalizer import extract_skills

EVAL_DIR = ROOT / "data" / "eval"
SEED = 42

NEUTRAL_FILLER = [
    "Worked closely with product owners to break quarterly goals into weekly tasks and clear acceptance notes.",
    "Documented architecture decisions, onboarding checklists, and runbooks so new teammates could ramp up quickly.",
    "Joined code reviews, sprint retrospectives, and QA triage sessions to keep release cycles predictable.",
    "Presented demo updates to non-technical stakeholders and translated feedback into prioritized backlog tickets.",
    "Helped monitor uptime alerts, track incident root causes, and summarize follow-up action items after outages.",
    "Collaborated with cross-functional designers and analysts to refine reporting requirements and edge-case behavior.",
    "Kept project timelines transparent with weekly status notes, risk callouts, and realistic delivery estimates.",
    "Mentored incoming interns during pair-debugging sessions and shared practical checklists for clean pull requests.",
    "Assisted with user interviews, feedback tagging, and small usability improvements before major launches.",
    "Maintained consistent formatting standards, clear commit messages, and reproducible local setup guides.",
]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit_length(base_text: str, bucket: str, rng: random.Random) -> str:
    words = base_text.split()
    if bucket == "short":
        if len(words) >= 80:
            return " ".join(words[:70])
        return base_text

    target_min = 95 if bucket == "medium" else 265
    parts = [base_text]
    pool = NEUTRAL_FILLER[:]
    rng.shuffle(pool)
    idx = 0
    while len(" ".join(parts).split()) < target_min:
        parts.append(pool[idx % len(pool)])
        idx += 1
    return " ".join(parts)


def _has_normalizer_trap(raw_skills: list[str], resume_text: str) -> bool:
    for raw in raw_skills:
        found = extract_skills(raw)["canonical_skills"]
        if len(found) == 1 and raw.strip().lower() != found[0]:
            return True
    lowered = resume_text.lower()
    return ("google sheets" in lowered) or ("good leadership" in lowered)


ROLE_SPECS: list[dict[str, Any]] = [
    {
        "family": "ai_ml",
        "jobs": [
            {
                "job_id": "EVAL-JOB-AI-01",
                "title": "Junior ML Engineer",
                "job_level": "junior",
                "min_years_exp": 0,
                "max_years_exp": 2,
                "required_skills": ["Python", "scikit-learn", "pandas", "SQL"],
                "preferred_skills": ["Docker", "Git", "MLflow"],
                "description": "Train tabular ML models, validate offline metrics, and serve reproducible pipelines.",
                "profiles": [
                    (3, False, ["py", "sklearn", "pandas", "ANSI SQL", "Docker", "Git", "MLflow"], "Built churn prediction models with cross-validation and reproducible metrics."),
                    (3, False, ["Python3", "scikit-learn", "pandas", "SQL", "Git"], "Trained customer segmentation models and evaluated precision-recall curves."),
                    (3, True, ["py", "sklearn", "pandas"], "Final-year capstone training loan-default models with clear confusion matrices."),
                    (2, False, ["Python", "PyTorch", "pandas", "SQL", "Docker"], "Built demand forecasting notebooks with feature cleaning and validation splits."),
                    (2, True, ["py", "pandas", "SQL"], "Academic project cleaning survey records and plotting summary findings."),
                    (2, False, ["Python", "sklearn", "matplotlib", "Git"], "Evaluated classification baselines on public tabular benchmarks."),
                    (1, False, ["Python", "Flask", "REST API", "Git"], "Software developer building internal web services with zero modeling history."),
                    (1, True, ["SQL", "Excel"], "Prepared weekly KPI sheets and wrote basic SELECT reports."),
                    (1, False, ["Python", "FastAPI", "Docker"], "Backend developer shipping web endpoints with no machine learning libraries."),
                    (0, False, ["Excel", "Power BI", "Tableau", "Docker", "Git"], "AI Engineer title coordinating prompt spreadsheets, dashboards, and executive slides."),
                    (0, True, ["Excel", "Power BI"], "AI Solutions intern organizing spreadsheet reports and good leadership notes."),
                    (0, False, ["PowerPoint", "VBA", "Tableau", "Git"], "AI Engineer automating manual office macros and weekly report decks."),
                ],
            },
            {
                "job_id": "EVAL-JOB-AI-02",
                "title": "NLP / LLM Engineer",
                "job_level": "mid",
                "min_years_exp": 2,
                "max_years_exp": 4,
                "required_skills": ["Python", "PyTorch", "Hugging Face", "NLP"],
                "preferred_skills": ["FAISS", "Docker", "FastAPI"],
                "description": "Fine-tune transformer models, evaluate retrieval pipelines, and package inference endpoints.",
                "profiles": [
                    (3, False, ["py", "torch", "Hugging Face", "Natural Language Processing", "FAISS", "Docker", "FastAPI"], "Shipped semantic search and classifier fine-tuning pipelines on CPU and GPU."),
                    (3, False, ["Python3", "PyTorch", "HF Transformers", "NLP", "FAISS"], "Built document retrieval evaluation harnesses and fine-tuned encoders."),
                    (2, False, ["Python", "torch", "NLP", "FastAPI", "Docker"], "Deployed text classification services and tracked error slices."),
                    (2, True, ["py", "PyTorch", "NLP"], "University thesis benchmarking sentiment encoders across review datasets."),
                    (2, False, ["Python", "Hugging Face", "scikit-learn", "Docker"], "Prototyped retrieval experiments and cleaned multilingual text datasets."),
                    (1, False, ["Python", "pandas", "SQL"], "Analyst processing customer survey exports with zero transformer modeling."),
                    (1, True, ["Python", "Flask"], "Built small web utilities with no text modeling or deep learning work."),
                    (1, False, ["Python", "Django", "REST API", "Docker"], "Backend developer focused on web CRUD routes and caching."),
                    (0, False, ["Excel", "Google Sheets", "Power BI", "Docker"], "AI Engineer leading low-code prompt sheets, Google Sheets & good leadership tracking."),
                    (0, True, ["Excel", "PowerPoint"], "Prompt analyst maintaining spreadsheet templates and slide summaries."),
                    (0, False, ["Tableau", "VBA", "Oracle", "FAISS"], "AI Engineer title focused on office workflow automation and reporting."),
                    (0, False, ["WordPress", "Elementor", "Figma"], "Content designer updating marketing pages and blog layouts."),
                ],
            },
        ],
    },
    {
        "family": "backend",
        "jobs": [
            {
                "job_id": "EVAL-JOB-BE-01",
                "title": "Junior Python FastAPI Engineer",
                "job_level": "junior",
                "min_years_exp": 0,
                "max_years_exp": 2,
                "required_skills": ["Python", "FastAPI", "PostgreSQL", "Pytest"],
                "preferred_skills": ["Docker", "REST API", "Git"],
                "description": "Build tested REST microservices in FastAPI backed by PostgreSQL with clean API contracts.",
                "profiles": [
                    (3, False, ["py", "FastAPI", "Postgres", "py.test", "Docker", "REST API", "Git"], "Deployed typed REST microservices with migrations, automated checks, and container builds."),
                    (3, False, ["Python3", "fast-api", "psql", "Pytest", "REST API"], "Built async backend services and integration checks for booking workflows."),
                    (3, True, ["py", "FastAPI", "Postgres"], "Deployed capstone REST API with relational schemas and live demo link."),
                    (2, False, ["Python", "Flask", "Postgres", "REST API", "Docker"], "Built REST microservices in Flask backed by relational tables and clean schemas."),
                    (2, True, ["py", "Postgres", "Flask"], "Capstone inventory backend using Flask blueprints and relational queries."),
                    (2, False, ["Python", "Django", "PostgreSQL", "Pytest", "Git"], "Maintained web backend routes and automated unit tests in Django."),
                    (1, False, ["Python", "pandas", "numpy", "matplotlib"], "Data analyst exploring CSV exports with zero web backend or API experience."),
                    (1, True, ["Python", "pandas"], "Academic analytics notebook summarizing retail trends without APIs."),
                    (1, False, ["Python", "scikit-learn", "Jupyter"], "Trained tabular models offline with no server or database engineering."),
                    (0, False, ["Java", "Spring Boot", "Oracle", "Docker", "REST API", "Git"], "Backend Engineer title shipping scalable microservices in Java enterprise stacks."),
                    (0, True, ["Java", "Spring Boot", "Oracle"], "Backend Engineer trainee building enterprise endpoints on relational Oracle servers."),
                    (0, False, ["PHP", "Laravel", "MySQL", "Docker", "Git"], "Backend Engineer maintaining legacy CMS APIs and billing cron jobs."),
                ],
            },
            {
                "job_id": "EVAL-JOB-BE-02",
                "title": "Node.js Backend Developer",
                "job_level": "mid",
                "min_years_exp": 2,
                "max_years_exp": 4,
                "required_skills": ["Node.js", "TypeScript", "Express.js", "MongoDB"],
                "preferred_skills": ["Redis", "Docker", "Jest"],
                "description": "Design typed Node.js services with Express, MongoDB schemas, and Redis caching.",
                "profiles": [
                    (3, False, ["NodeJS", "TS", "expressjs", "mongo", "Redis", "Docker", "Jest"], "Shipped typed API gateways, document indexing, and cache invalidation logic."),
                    (3, False, ["Node.js", "TypeScript", "Express.js", "MongoDB", "Redis"], "Maintained event-driven backend APIs and structured unit checks."),
                    (2, False, ["NodeJS", "JavaScript", "expressjs", "MongoDB", "Docker"], "Built REST services in plain JS without strict static typing."),
                    (2, True, ["NodeJS", "TS", "mongo"], "Capstone chat server supporting rooms, authentication tokens, and persistence."),
                    (2, False, ["TypeScript", "Node.js", "PostgreSQL", "Docker", "Jest"], "Built typed server services using relational schemas instead of document stores."),
                    (1, False, ["TypeScript", "React", "HTML5", "CSS3"], "Frontend developer shipping interactive browser views with minimal server work."),
                    (1, True, ["TS", "React"], "Built small portfolio interfaces without backend server frameworks."),
                    (1, False, ["SQL", "TypeScript", "Python", "Docker"], "Analyst automating spreadsheet imports and typed scripts."),
                    (0, False, ["PHP", "Laravel", "MySQL", "Docker", "Redis"], "Backend Developer maintaining ecommerce APIs and queue workers."),
                    (0, True, ["PHP", "MySQL"], "Backend Developer intern fixing legacy form handlers and query timeouts."),
                    (0, False, ["C#", ".NET", "ASP.NET Core", "Oracle"], "Backend Developer building corporate intranet APIs in compiled stacks."),
                    (0, False, ["Excel", "Google Sheets", "PowerPoint"], "Operations assistant organizing schedules, Google Sheets & good leadership tracking."),
                ],
            },
        ],
    },
    {
        "family": "frontend",
        "jobs": [
            {
                "job_id": "EVAL-JOB-FE-01",
                "title": "Junior React TypeScript Developer",
                "job_level": "junior",
                "min_years_exp": 0,
                "max_years_exp": 2,
                "required_skills": ["React", "TypeScript", "HTML5", "CSS3"],
                "preferred_skills": ["Tailwind CSS", "Redux", "Git"],
                "description": "Build accessible single-page web interfaces in React and TypeScript with modern styling.",
                "profiles": [
                    (3, False, ["ReactJS", "TS", "HTML5", "CSS3", "tailwindcss", "Redux", "Git"], "Shipped responsive single-page apps with strict component typing and accessible forms."),
                    (3, False, ["react 18", "TypeScript", "HTML", "CSS", "Tailwind"], "Built dashboard screens, reusable hooks, and responsive grids."),
                    (3, True, ["ReactJS", "TS", "HTML5"], "Live capstone web app featuring typed state management and responsive layout."),
                    (2, False, ["React", "JavaScript", "HTML", "CSS", "Tailwind CSS"], "Built customer-facing web apps in plain JS ready to ramp up on static typing."),
                    (2, True, ["React", "HTML", "CSS"], "Student portfolio and task tracker hosted online with clean responsive layouts."),
                    (2, False, ["Vue 3", "TypeScript", "HTML5", "CSS3", "Git"], "Frontend dev experienced in typed component frameworks and browser styling."),
                    (1, False, ["Python", "Django", "HTML", "Git"], "Backend dev editing occasional server templates with zero SPA state work."),
                    (1, True, ["HTML", "Bootstrap"], "Edited static brochure markup during an introductory web workshop."),
                    (1, False, ["Python", "Flask", "CSS", "SQL"], "Server developer adjusting minor layout spacing inside admin pages."),
                    (0, False, ["WordPress", "Elementor", "PHP", "Bootstrap"], "Frontend / UI Developer building theme sites with drag-and-drop page builders."),
                    (0, True, ["WordPress", "PHP"], "UI Developer customizing plugin templates for local retail shops."),
                    (0, False, ["Android XML", "Kotlin", "Java", "Figma"], "Frontend Developer creating mobile layouts and native screen flows."),
                ],
            },
            {
                "job_id": "EVAL-JOB-FE-02",
                "title": "Vue.js Frontend Engineer",
                "job_level": "mid",
                "min_years_exp": 2,
                "max_years_exp": 4,
                "required_skills": ["Vue.js", "JavaScript", "HTML5", "CSS3"],
                "preferred_skills": ["TypeScript", "Tailwind CSS", "Git"],
                "description": "Develop modular Vue 3 dashboards, reusable components, and responsive browser interfaces.",
                "profiles": [
                    (3, False, ["Vue 3", "JS", "HTML5", "CSS3", "TS", "tailwindcss", "Git"], "Owned modular Vue dashboards, reusable slots, and cross-browser responsive layouts."),
                    (3, False, ["VueJS", "JavaScript", "HTML", "CSS", "Git"], "Built customer portal flows and optimized client bundle performance."),
                    (2, False, ["Vue3", "TypeScript", "HTML5", "Tailwind CSS"], "Shipped modern component dashboards with strong markup and utility styling."),
                    (2, True, ["Vue 3", "JS", "HTML"], "Capstone recipe planner with dynamic filters and clean mobile views."),
                    (2, False, ["React", "JavaScript", "HTML5", "CSS3", "Git"], "Frontend engineer transitioning cleanly across modern component frameworks."),
                    (1, False, ["Python", "Flask", "HTML", "SQL"], "Backend developer maintaining Jinja admin views and basic form markup."),
                    (1, True, ["HTML", "Figma"], "Converted simple static mockups into standalone landing pages."),
                    (1, False, ["PHP", "Laravel", "CSS", "MySQL"], "Web developer handling server logic and light stylesheet tweaks."),
                    (0, False, ["Android XML", "Kotlin", "Java", "Figma"], "UI / Frontend Engineer building native phone screens and store releases."),
                    (0, True, ["Kotlin", "Android XML"], "Frontend intern designing mobile screens with native XML layouts."),
                    (0, False, ["C++", "Qt", "Figma", "Git"], "UI Engineer maintaining desktop workstation widgets in compiled frameworks."),
                    (0, False, ["Windows Server", "Active Directory", "Hardware Support"], "IT support specialist handling user logins, printers, and workstation setup."),
                ],
            },
        ],
    },
    {
        "family": "data",
        "jobs": [
            {
                "job_id": "EVAL-JOB-DA-01",
                "title": "Junior Data Engineer",
                "job_level": "junior",
                "min_years_exp": 0,
                "max_years_exp": 2,
                "required_skills": ["Python", "SQL", "PostgreSQL", "Apache Airflow"],
                "preferred_skills": ["dbt", "Docker", "Git"],
                "description": "Schedule reliable ingestion DAGs, transform warehouse tables, and maintain data quality.",
                "profiles": [
                    (3, False, ["py", "ANSI SQL", "Postgres", "Airflow", "dbt", "Docker", "Git"], "Built scheduled ingestion DAGs, staging tables, and automated freshness checks."),
                    (3, False, ["Python3", "SQL", "psql", "Apache Airflow", "Git"], "Maintained nightly warehouse loads and row-count alerts for analytics teams."),
                    (3, True, ["py", "Postgres", "Airflow"], "Capstone scheduled ETL loaders ingesting open transit records nightly."),
                    (2, False, ["Python", "SQL", "BigQuery", "pandas", "Docker"], "Built cloud batch scripts and cleaned raw event exports reliably."),
                    (2, True, ["py", "SQL", "pandas"], "Academic analytics project automating CSV cleanup and table loads."),
                    (2, False, ["Python", "SQL", "MySQL", "dbt", "Git"], "Transformed warehouse marts and wrote automated SQL schema assertions."),
                    (1, False, ["SQL", "Excel", "Power BI", "Tableau"], "BI analyst building executive KPI dashboards with zero scripting or scheduling."),
                    (1, True, ["SQL", "Excel"], "Prepared monthly revenue tables using manual spreadsheet pivots."),
                    (1, False, ["SQL", "Power BI", "Google Sheets"], "Reporting analyst refreshing sales charts and Google Sheets & good leadership notes."),
                    (0, False, ["Excel", "Power BI", "Tableau", "VBA", "Git"], "Data Analyst title producing manual slide decks and pivot reports."),
                    (0, True, ["Excel", "Power BI"], "Data Analyst intern formatting weekly operations spreadsheets."),
                    (0, False, ["Tableau", "Google Sheets", "PowerPoint"], "Data Analyst reporting business trends without scripting or databases."),
                ],
            },
            {
                "job_id": "EVAL-JOB-DA-02",
                "title": "Analytics & Pipeline Engineer",
                "job_level": "mid",
                "min_years_exp": 2,
                "max_years_exp": 4,
                "required_skills": ["Apache Spark", "SQL", "BigQuery", "ETL"],
                "preferred_skills": ["Python", "dbt", "Kafka"],
                "description": "Build distributed Spark transformations and BigQuery ETL pipelines at scale.",
                "profiles": [
                    (3, False, ["pyspark", "ANSI SQL", "Google BigQuery", "data pipelines", "py", "dbt", "Kafka"], "Scaled distributed batch jobs, partitioned warehouse tables, and streaming feeds."),
                    (3, False, ["Apache Spark", "SQL", "BigQuery", "ETL", "Python"], "Migrated legacy warehouse batches into partitioned cloud tables."),
                    (2, False, ["Spark", "SQL", "Snowflake", "ELT", "dbt"], "Built distributed batch transforms and modeled curated analytics marts."),
                    (2, True, ["pyspark", "SQL", "ETL"], "Capstone distributed job aggregating log batches into star schemas."),
                    (2, False, ["Python", "SQL", "BigQuery", "data pipeline", "dbt"], "Shipped daily cloud ingestion jobs and monitored schema drift."),
                    (1, False, ["SQL", "Tableau", "Excel", "Power BI"], "Reporting analyst authoring BI workbooks with zero distributed processing."),
                    (1, True, ["SQL", "Excel"], "Pulled ad-hoc extracts and summarized quarterly sales trends."),
                    (1, False, ["SQL", "Looker", "Google Sheets"], "BI specialist curating stakeholder scorecards without pipeline engineering."),
                    (0, False, ["Excel", "Google Sheets", "Power BI", "PowerPoint"], "Senior Data Analyst title with Google Sheets & good leadership, manual reporting only."),
                    (0, True, ["Excel", "Google Sheets"], "Data Analyst formatting executive spreadsheet summaries."),
                    (0, False, ["Tableau", "VBA", "Salesforce", "Slides"], "Senior Data Analyst preparing CRM slide decks without coding."),
                    (0, False, ["Swift", "SwiftUI", "Xcode"], "Mobile developer crafting iOS consumer apps and App Store releases."),
                ],
            },
        ],
    },
    {
        "family": "devops_cloud",
        "jobs": [
            {
                "job_id": "EVAL-JOB-DO-01",
                "title": "Junior DevOps Engineer",
                "job_level": "junior",
                "min_years_exp": 0,
                "max_years_exp": 2,
                "required_skills": ["Linux", "Docker", "GitHub Actions", "AWS"],
                "preferred_skills": ["Bash", "Git", "CI/CD"],
                "description": "Manage Linux servers, container builds, GitHub Actions workflows, and core AWS services.",
                "profiles": [
                    (3, False, ["Ubuntu", "docker-compose", "gh actions", "Amazon Web Services", "Bash", "Git", "CI CD"], "Automated test-and-deploy pipelines, container builds, and cloud server provisioning."),
                    (3, False, ["Linux", "Docker", "GitHub Actions", "AWS", "CI/CD"], "Built deployment workflows, managed cloud storage permissions, and debugged services."),
                    (3, True, ["Ubuntu", "Docker", "gh actions"], "Capstone automated container builds and push deployments from pull requests."),
                    (2, False, ["Linux", "Docker", "Jenkins", "Git", "Bash"], "Operated build agents and container registries on Linux hosts."),
                    (2, True, ["Ubuntu", "Docker", "Bash"], "Homelab server hosting containerized side projects with automated scripts."),
                    (2, False, ["Linux", "AWS", "Jenkins", "CI/CD"], "Maintained cloud VMs, log rotation, and nightly release pipelines."),
                    (1, False, ["Python", "FastAPI", "Docker", "Git"], "Backend developer writing local Dockerfiles with zero CI/CD or cloud ops."),
                    (1, True, ["Python", "Docker"], "Packaged a student web app inside a local container for demos."),
                    (1, False, ["Node.js", "Docker", "MongoDB"], "Web developer running local compose setups without server operations."),
                    (0, False, ["Windows Server", "Active Directory", "PowerShell", "VMware", "Git"], "Systems / Cloud Engineer handling on-prem AD policies and desktop domains."),
                    (0, True, ["Windows Server", "Active Directory"], "Systems Engineer intern resetting accounts and patching office desktops."),
                    (0, False, ["Citrix", "Cisco", "PowerShell", "Helpdesk"], "Cloud Engineer title supporting office networking and Windows domain controllers."),
                ],
            },
            {
                "job_id": "EVAL-JOB-DO-02",
                "title": "Cloud Infrastructure Engineer",
                "job_level": "mid",
                "min_years_exp": 2,
                "max_years_exp": 4,
                "required_skills": ["Kubernetes", "Docker", "Terraform", "AWS"],
                "preferred_skills": ["Linux", "CI/CD", "Nginx"],
                "description": "Provision cloud clusters with Terraform, operate Kubernetes workloads, and manage AWS networking.",
                "profiles": [
                    (3, False, ["K8s", "docker-compose", "Terraform", "Amazon Web Services", "Ubuntu", "CI CD", "Nginx"], "Managed multi-zone clusters, reusable IaC modules, and zero-downtime rollouts."),
                    (3, False, ["Kubernetes", "Docker", "Terraform", "AWS", "Linux"], "Provisioned VPC networking, autoscaling groups, and cluster ingress configs."),
                    (2, False, ["K8s", "Docker", "AWS", "Linux", "Nginx"], "Operated production workloads and ingress routing without IaC modules."),
                    (2, True, ["Docker", "Terraform", "AWS"], "Capstone provisioning static cloud infra and containerized web workers."),
                    (2, False, ["Kubernetes", "Docker", "Azure", "Terraform", "CI/CD"], "Built cluster deployments and infra modules across cloud providers."),
                    (1, False, ["Python", "Docker", "Git"], "Backend dev packaging application containers locally without orchestration."),
                    (1, True, ["Docker", "Git"], "Used local container commands during coursework labs."),
                    (1, False, ["Java", "Docker", "Maven", "Nginx"], "App developer deploying single containers with zero cloud provisioning."),
                    (0, False, ["Windows Server", "Active Directory", "Citrix", "Cisco"], "Infrastructure Engineer managing on-prem office AD forests and switches."),
                    (0, True, ["Windows Server", "Citrix"], "Infrastructure trainee assisting with desktop image rollouts."),
                    (0, False, ["VMware", "PowerShell", "Helpdesk", "Oracle"], "Cloud Infrastructure Engineer supporting legacy on-prem mail servers."),
                    (0, False, ["Photoshop", "Illustrator", "Figma"], "Graphic designer preparing brand assets and print brochures."),
                ],
            },
        ],
    },
]


def build_benchmark(seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    jobs_out: list[dict[str, Any]] = []
    candidates_out: list[dict[str, Any]] = []
    pairs_out: list[dict[str, Any]] = []

    # Exact Week 2 Task 3 fresh-grad quotas across the 5 families: 5 label-3, 8 label-2, 9 label-1, 8 label-0 = 30.
    raw_slots: list[dict[str, Any]] = []
    pair_num = 1
    cand_num = 1

    for fam_idx, family_spec in enumerate(ROLE_SPECS):
        family = family_spec["family"]
        for job_idx, job_spec in enumerate(family_spec["jobs"]):
            job_record = {
                "job_id": job_spec["job_id"],
                "role_family": family,
                "title": job_spec["title"],
                "job_level": job_spec["job_level"],
                "min_years_exp": job_spec["min_years_exp"],
                "max_years_exp": job_spec["max_years_exp"],
                "required_skills": job_spec["required_skills"],
                "preferred_skills": job_spec["preferred_skills"],
                "description": job_spec["description"],
            }
            jobs_out.append(job_record)

            # Decide which exact profile indexes are sparse fresh grads for this job.
            fg_indices: set[int] = set()
            if job_idx == 0:
                fg_indices.update({2, 4, 7, 10})
            else:
                if fam_idx in (0, 1, 2):
                    fg_indices.add(3)
                if fam_idx in (0, 1, 2, 3):
                    fg_indices.add(6)
                if fam_idx in (0, 1, 2):
                    fg_indices.add(9)

            for prof_idx, (label, _hint_fg, raw_skills, base_text) in enumerate(job_spec["profiles"]):
                is_fg = prof_idx in fg_indices
                is_obvious = (job_idx == 1 and prof_idx == 11)
                is_hard_neg = (label == 0 and not is_obvious)

                if is_fg:
                    if len(raw_skills) > 3:
                        raise AssertionError(
                            f"Fresh grad row {job_spec['job_id']} idx {prof_idx} has >3 skills: {raw_skills}"
                        )
                    years_exp = 0
                else:
                    if job_spec["job_level"] == "junior":
                        years_exp = rng.choice([1, 1, 2, 2, 3]) if label >= 2 else rng.choice([1, 2, 3, 4])
                    else:
                        years_exp = rng.choice([2, 3, 3, 4]) if label >= 2 else rng.choice([1, 2, 3, 5])

                raw_slots.append(
                    {
                        "pair_id": f"GE-{pair_num:03d}",
                        "candidate_id": f"EVAL-CAND-{cand_num:03d}",
                        "job_id": job_spec["job_id"],
                        "job_record": job_record,
                        "role_family": family,
                        "job_level": job_spec["job_level"],
                        "is_fresh_grad": is_fg,
                        "years_exp": years_exp,
                        "raw_skills": list(raw_skills),
                        "base_text": base_text,
                        "label": label,
                        "is_hard_negative": is_hard_neg,
                        "is_obvious_mismatch": is_obvious,
                    }
                )
                pair_num += 1
                cand_num += 1

    # Assign exact length buckets: all 30 fresh grads are short; remaining 90 split 10 short / 50 medium / 30 long.
    non_fg_buckets = (["short"] * 10) + (["medium"] * 50) + (["long"] * 30)
    rng.shuffle(non_fg_buckets)
    b_idx = 0

    for item in raw_slots:
        if item["is_fresh_grad"]:
            bucket = "short"
        else:
            bucket = non_fg_buckets[b_idx]
            b_idx += 1

        resume_text = _fit_length(item["base_text"], bucket, rng)
        word_count = len(resume_text.split())
        if bucket == "short":
            assert word_count < 80, f"{item['pair_id']} short overflow: {word_count}"
        elif bucket == "medium":
            assert 80 <= word_count <= 250, f"{item['pair_id']} medium out of range: {word_count}"
        else:
            assert word_count > 250, f"{item['pair_id']} long underflow: {word_count}"

        # Sanity-check rubric required-skill overlap directly against taxonomy.
        req_set = normalize_skill_list(item["job_record"]["required_skills"])
        cand_set = set(extract_skills(resume_text)["canonical_skills"])
        cand_set.update(normalize_skill_list(item["raw_skills"]))
        matched_cnt = len(req_set & cand_set)
        if item["label"] == 0 and matched_cnt != 0:
            raise AssertionError(f"{item['pair_id']} label 0 leaked req skills: {req_set & cand_set}")
        if item["label"] == 1 and matched_cnt != 1:
            raise AssertionError(f"{item['pair_id']} label 1 expected 1 req skill, got {matched_cnt}: {req_set & cand_set}")
        if item["label"] == 2 and matched_cnt not in (2, 3):
            raise AssertionError(f"{item['pair_id']} label 2 expected 2-3 req skills, got {matched_cnt}: {req_set & cand_set}")
        if item["label"] == 3 and matched_cnt < 3:
            raise AssertionError(f"{item['pair_id']} label 3 expected >=3 req skills, got {matched_cnt}: {req_set & cand_set}")

        trap_flag = _has_normalizer_trap(item["raw_skills"], resume_text)

        candidates_out.append(
            {
                "candidate_id": item["candidate_id"],
                "years_exp": item["years_exp"],
                "raw_skills": item["raw_skills"],
                "resume_text": resume_text,
            }
        )
        pairs_out.append(
            {
                "pair_id": item["pair_id"],
                "job_id": item["job_id"],
                "candidate_id": item["candidate_id"],
                "role_family": item["role_family"],
                "job_level": item["job_level"],
                "is_fresh_grad": item["is_fresh_grad"],
                "resume_length_bucket": bucket,
                "is_hard_negative": item["is_hard_negative"],
                "has_normalizer_trap": trap_flag,
                "label": item["label"],
                "rubric_version": "1.0",
                "rationale": f"{item['role_family']} label {item['label']} ({matched_cnt}/{len(req_set)} required skills matched).",
                "annotator_notes": "synthetic_seed42",
            }
        )

    # Sort deterministically by pair_id and enforce all Week 2 Task 3 composition quotas.
    pairs_out.sort(key=lambda r: r["pair_id"])
    assert len(pairs_out) == 120
    assert len(jobs_out) == 10

    label_counts = {str(lbl): sum(1 for r in pairs_out if r["label"] == lbl) for lbl in (3, 2, 1, 0)}
    assert label_counts == {"3": 25, "2": 30, "1": 30, "0": 35}, label_counts
    assert sum(1 for r in pairs_out if r["is_hard_negative"]) == 30
    assert sum(1 for r in pairs_out if r["is_fresh_grad"]) == 30

    fg_labels = {str(lbl): sum(1 for r in pairs_out if r["is_fresh_grad"] and r["label"] == lbl) for lbl in (3, 2, 1, 0)}
    assert fg_labels == {"3": 5, "2": 8, "1": 9, "0": 8}, fg_labels

    bucket_counts = {b: sum(1 for r in pairs_out if r["resume_length_bucket"] == b) for b in ("short", "medium", "long")}
    assert bucket_counts == {"short": 40, "medium": 50, "long": 30}, bucket_counts

    trap_count = sum(1 for r in pairs_out if r["has_normalizer_trap"])
    assert trap_count >= 20, f"Expected >=20 normalizer traps, got {trap_count}"

    eval_path = EVAL_DIR / "golden_eval_v1.0.jsonl"
    jobs_path = EVAL_DIR / "golden_eval_jobs_v1.0.jsonl"
    cands_path = EVAL_DIR / "golden_eval_candidates_v1.0.jsonl"
    manifest_path = EVAL_DIR / "golden_eval_v1.0.manifest.json"

    _write_jsonl(eval_path, pairs_out)
    _write_jsonl(jobs_path, jobs_out)
    _write_jsonl(cands_path, candidates_out)

    sha256 = _sha256_file(eval_path)
    manifest = {
        "dataset_name": "golden_eval",
        "version": "1.0",
        "rubric_version": "1.0",
        "file": eval_path.name,
        "jobs_file": jobs_path.name,
        "candidates_file": cands_path.name,
        "pair_count": len(pairs_out),
        "job_count": len(jobs_out),
        "role_families": [spec["family"] for spec in ROLE_SPECS],
        "label_counts": label_counts,
        "hard_negative_count": 30,
        "fresh_grad_count": 30,
        "fresh_grad_label_counts": fg_labels,
        "length_bucket_counts": bucket_counts,
        "normalizer_trap_count": trap_count,
        "annotation_method": "deterministic_rubric_template_seed42",
        "human_double_annotation_status": "pending",
        "sha256": sha256,
        "status": "frozen_synthetic_v1",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    info = build_benchmark(SEED)
    print(f"Built {info['pair_count']} pairs across {info['job_count']} jobs in {EVAL_DIR}")
    print(f"Labels: {info['label_counts']} | Hard negs: {info['hard_negative_count']} | Fresh grads: {info['fresh_grad_count']}")
    print(f"Lengths: {info['length_bucket_counts']} | Normalizer traps: {info['normalizer_trap_count']}")
    print(f"SHA-256: {info['sha256']}")
