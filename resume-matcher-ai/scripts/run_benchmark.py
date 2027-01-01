"""Offline benchmark comparing pure keyword overlap baseline vs. HybridMatcher."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from matcher.ranking.hybrid_matcher import HybridMatcher

EVAL_DIR = ROOT / "data" / "eval"
SYNTHETIC_DIR = ROOT / "data" / "synthetic"
DEFAULT_EVAL_FILE = EVAL_DIR / "golden_eval_v1.0.jsonl"
DEFAULT_JOBS_FILE = EVAL_DIR / "golden_eval_jobs_v1.0.jsonl"
DEFAULT_CANDS_FILE = EVAL_DIR / "golden_eval_candidates_v1.0.jsonl"
DEFAULT_MANIFEST_FILE = EVAL_DIR / "golden_eval_v1.0.manifest.json"
REPORT_FILE = EVAL_DIR / "eval_report_w3_t1.json"
RUNS_LOG_FILE = EVAL_DIR / "eval_runs.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def score_keyword_baseline(candidate: dict[str, Any], job: dict[str, Any]) -> float:
    """Pure case-insensitive exact phrase overlap without taxonomy aliases, weights, or cap."""
    raw_terms = list(job.get("required_skills") or []) + list(job.get("preferred_skills") or [])
    unique_terms = list(dict.fromkeys(t.strip().lower() for t in raw_terms if isinstance(t, str) and t.strip()))
    if not unique_terms:
        return 0.0

    cand_text = " ".join(
        [
            " ".join(str(s) for s in (candidate.get("raw_skills") or [])),
            str(candidate.get("resume_text") or ""),
        ]
    ).lower()

    matched = 0
    for term in unique_terms:
        pattern = rf"(?<![A-Za-z0-9_+#]){re.escape(term)}(?![A-Za-z0-9_+#])"
        if re.search(pattern, cand_text):
            matched += 1
    return round((matched / len(unique_terms)) * 100.0, 2)


def compute_precision_at_k(relevances: list[int], k: int = 5, rel_threshold: int = 2) -> float:
    top_k = relevances[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for rel in top_k if rel >= rel_threshold)
    return hits / len(top_k)


def _dcg(relevances: list[int], k: int) -> float:
    return sum(((2**rel) - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]))


def compute_ndcg_at_k(relevances: list[int], k: int = 10) -> float:
    ideal = sorted(relevances, reverse=True)
    idcg = _dcg(ideal, k)
    if idcg == 0.0:
        return 0.0
    return _dcg(relevances, k) / idcg


def compute_mrr(relevances: list[int], ideal_label: int = 3) -> float:
    for idx, rel in enumerate(relevances):
        if rel >= ideal_label:
            return 1.0 / (idx + 1)
    return 0.0


def _aggregate_ranking(scored_rows: list[dict[str, Any]], score_key: str) -> dict[str, float]:
    by_job: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        by_job[row["job_id"]].append(row)

    p5_vals: list[float] = []
    ndcg10_vals: list[float] = []
    mrr_vals: list[float] = []

    for job_rows in by_job.values():
        ranked = sorted(job_rows, key=lambda r: (-r[score_key], r["candidate_id"]))
        rels = [int(r["label"]) for r in ranked]
        p5_vals.append(compute_precision_at_k(rels, k=5, rel_threshold=2))
        ndcg10_vals.append(compute_ndcg_at_k(rels, k=10))
        mrr_vals.append(compute_mrr(rels, ideal_label=3))

    hard_negs = [r for r in scored_rows if r["is_hard_negative"]]
    hn_leaks = sum(1 for r in hard_negs if r[score_key] > 55.0)
    hn_avg = (sum(r[score_key] for r in hard_negs) / len(hard_negs)) if hard_negs else 0.0

    return {
        "precision_at_5": round(sum(p5_vals) / len(p5_vals), 4),
        "ndcg_at_10": round(sum(ndcg10_vals) / len(ndcg10_vals), 4),
        "mrr": round(sum(mrr_vals) / len(mrr_vals), 4),
        "hard_neg_leak_rate": round(hn_leaks / len(hard_negs), 4) if hard_negs else 0.0,
        "hard_neg_avg_score": round(hn_avg, 2),
    }


def _load_background_corpus(jobs: dict[str, dict[str, Any]]) -> tuple[list[str], str]:
    synth_jobs = SYNTHETIC_DIR / "jobs.jsonl"
    synth_cands = SYNTHETIC_DIR / "candidates.jsonl"
    texts: list[str] = []

    if synth_jobs.exists() and synth_cands.exists():
        for j in _read_jsonl(synth_jobs):
            parts = [str(j.get("title") or "")]
            parts.extend(str(s) for s in (j.get("required_skills") or []))
            parts.extend(str(s) for s in (j.get("preferred_skills") or []))
            texts.append(" ".join(parts))
        for c in _read_jsonl(synth_cands):
            parts = [str(c.get("resume_text") or "")]
            parts.extend(str(s) for s in (c.get("raw_skills") or []))
            texts.append(" ".join(parts))
        return texts, "data/synthetic (360 unlabeled docs)"

    for j in jobs.values():
        parts = [str(j.get("title") or ""), str(j.get("description") or "")]
        parts.extend(str(s) for s in (j.get("required_skills") or []))
        parts.extend(str(s) for s in (j.get("preferred_skills") or []))
        texts.append(" ".join(parts))
    return texts, "golden_eval_jobs_v1.0 (10 job postings)"


def main() -> None:
    if not DEFAULT_EVAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing {DEFAULT_EVAL_FILE}. Run 'python scripts/build_golden_eval.py' first."
        )

    actual_sha = _sha256_file(DEFAULT_EVAL_FILE)
    if DEFAULT_MANIFEST_FILE.exists():
        manifest = json.loads(DEFAULT_MANIFEST_FILE.read_text(encoding="utf-8"))
        expected_sha = manifest.get("sha256")
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch on {DEFAULT_EVAL_FILE.name}: expected {expected_sha}, got {actual_sha}"
            )

    pairs = _read_jsonl(DEFAULT_EVAL_FILE)
    jobs = {row["job_id"]: row for row in _read_jsonl(DEFAULT_JOBS_FILE)}
    cands = {row["candidate_id"]: row for row in _read_jsonl(DEFAULT_CANDS_FILE)}

    corpus_texts, corpus_source = _load_background_corpus(jobs)
    matcher = HybridMatcher().fit(corpus_texts)

    scored_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for pair in pairs:
        job = jobs[pair["job_id"]]
        cand = cands[pair["candidate_id"]]
        base_score = score_keyword_baseline(cand, job)
        hyb = matcher.score_pair(cand, job)
        scored_rows.append(
            {
                **pair,
                "baseline_score": base_score,
                "hybrid_score": hyb["score"],
                "raw_score_before_cap": hyb["raw_score_before_cap"],
                "cap_applied": hyb["cap_applied"],
                "missing_required": hyb["missing_required"],
                "matched_required": hyb["matched_required"],
                "component_scores": hyb["component_scores"],
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    overall_base = _aggregate_ranking(scored_rows, "baseline_score")
    overall_hyb = _aggregate_ranking(scored_rows, "hybrid_score")

    role_slices: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["role_family"] for r in scored_rows}):
        subset = [r for r in scored_rows if r["role_family"] == fam]
        role_slices[fam] = {
            "n": len(subset),
            "baseline": _aggregate_ranking(subset, "baseline_score"),
            "hybrid": _aggregate_ranking(subset, "hybrid_score"),
        }

    # Candidate-level slices (mean score gap between label 3 and label 0 shows separation).
    cand_slices: dict[str, dict[str, Any]] = {}
    slice_defs = {
        "fresh_grad": [r for r in scored_rows if r["is_fresh_grad"]],
        "experienced": [r for r in scored_rows if not r["is_fresh_grad"]],
        "short": [r for r in scored_rows if r["resume_length_bucket"] == "short"],
        "medium": [r for r in scored_rows if r["resume_length_bucket"] == "medium"],
        "long": [r for r in scored_rows if r["resume_length_bucket"] == "long"],
        "normalizer_trap": [r for r in scored_rows if r["has_normalizer_trap"]],
    }
    for name, subset in slice_defs.items():
        l3 = [r for r in subset if r["label"] == 3]
        l0 = [r for r in subset if r["label"] == 0]
        base_gap = (
            (sum(r["baseline_score"] for r in l3) / len(l3))
            - (sum(r["baseline_score"] for r in l0) / len(l0))
            if l3 and l0
            else None
        )
        hyb_gap = (
            (sum(r["hybrid_score"] for r in l3) / len(l3))
            - (sum(r["hybrid_score"] for r in l0) / len(l0))
            if l3 and l0
            else None
        )
        cand_slices[name] = {
            "n": len(subset),
            "baseline_l3_l0_gap": round(base_gap, 2) if base_gap is not None else None,
            "hybrid_l3_l0_gap": round(hyb_gap, 2) if hyb_gap is not None else None,
        }

    print(f"Benchmark: {DEFAULT_EVAL_FILE.name} (n={len(scored_rows)}, jobs={len(jobs)})")
    print(f"SHA-256 verified: {actual_sha}")
    print(f"TF-IDF background corpus: {corpus_source}")
    print(f"Total eval runtime (baseline + hybrid): {elapsed_ms:.2f} ms ({elapsed_ms / len(scored_rows):.3f} ms/pair)\n")

    print("### Overall Comparison (copy straight into PR description)\n")
    print("| Metric | Baseline (Keyword Overlap) | Hybrid Matcher | Delta |")
    print("| :--- | :---: | :---: | :---: |")
    print(
        f"| Precision@5 (rel >= 2) | {overall_base['precision_at_5']:.4f} | "
        f"{overall_hyb['precision_at_5']:.4f} | "
        f"{overall_hyb['precision_at_5'] - overall_base['precision_at_5']:+.4f} |"
    )
    print(
        f"| NDCG@10 | {overall_base['ndcg_at_10']:.4f} | "
        f"{overall_hyb['ndcg_at_10']:.4f} | "
        f"{overall_hyb['ndcg_at_10'] - overall_base['ndcg_at_10']:+.4f} |"
    )
    print(
        f"| MRR (first label 3) | {overall_base['mrr']:.4f} | "
        f"{overall_hyb['mrr']:.4f} | "
        f"{overall_hyb['mrr'] - overall_base['mrr']:+.4f} |"
    )
    print(
        f"| Hard-Neg Leak Rate (> 55.0) | {overall_base['hard_neg_leak_rate']:.2%} | "
        f"{overall_hyb['hard_neg_leak_rate']:.2%} | "
        f"{(overall_hyb['hard_neg_leak_rate'] - overall_base['hard_neg_leak_rate']) * 100:+.2f} pp |"
    )
    print(
        f"| Hard-Neg Avg Score | {overall_base['hard_neg_avg_score']:.2f} | "
        f"{overall_hyb['hard_neg_avg_score']:.2f} | "
        f"{overall_hyb['hard_neg_avg_score'] - overall_base['hard_neg_avg_score']:+.2f} |"
    )

    print("\n### Role Family Slices (2 jobs / n=24 each)\n")
    print("| Role Family | n | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for fam, data in role_slices.items():
        print(
            f"| {fam} | {data['n']} | {data['baseline']['precision_at_5']:.4f} | "
            f"{data['hybrid']['precision_at_5']:.4f} | "
            f"{data['baseline']['ndcg_at_10']:.4f} | {data['hybrid']['ndcg_at_10']:.4f} |"
        )

    print("\n### Candidate Slices (Label-3 minus Label-0 Mean Score Gap)\n")
    print("| Slice | n | Baseline Gap | Hybrid Gap |")
    print("| :--- | :---: | :---: | :---: |")
    for name, data in cand_slices.items():
        bg = f"{data['baseline_l3_l0_gap']:.2f}" if data["baseline_l3_l0_gap"] is not None else "n/a"
        hg = f"{data['hybrid_l3_l0_gap']:.2f}" if data["hybrid_l3_l0_gap"] is not None else "n/a"
        print(f"| {name} | {data['n']} | {bg} | {hg} |")

    caps_triggered = sum(1 for r in scored_rows if r["cap_applied"])
    print(f"\nGuardrail caps triggered (>55.0 clamped down to 55.0): {caps_triggered}")

    report = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "model_version": matcher.model_version,
        "git_commit_sha": _git_commit_sha(),
        "eval_file": DEFAULT_EVAL_FILE.name,
        "eval_file_sha256": actual_sha,
        "tfidf_corpus_source": corpus_source,
        "runtime_ms_total": round(elapsed_ms, 2),
        "runtime_ms_per_pair": round(elapsed_ms / len(scored_rows), 4),
        "overall_baseline": overall_base,
        "overall_hybrid": overall_hyb,
        "role_slices": role_slices,
        "candidate_slices": cand_slices,
        "caps_triggered": caps_triggered,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    with RUNS_LOG_FILE.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
