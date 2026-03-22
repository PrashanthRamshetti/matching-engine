"""
eval/evaluate.py
----------------
Evaluation framework for the resume matching system.

Metrics used:
  1. Spearman Rank Correlation (ρ) — measures whether our ranking order
     matches the human-labelled ground truth order. Preferred over Pearson
     because we care about relative rank, not absolute score values.

  2. Precision@K — of the top-K results we return, what fraction are
     "Good Match" (label=1.0)? Directly maps to recruiter time savings.

  3. nDCG@K (Normalized Discounted Cumulative Gain) — the gold-standard
     ranking metric for information retrieval. Accounts for position:
     a Good Match at rank 1 is better than one at rank 5.
     Used by search engines and recommendation systems for exactly this
     reason — ranking quality matters, not just whether we found the right
     candidates, but whether we surfaced them first.

  4. Score–Label Comparison Table — the most intuitive output for
     stakeholder presentations. Shows exact model scores vs. human labels.

Why these metrics?
  In a real deployment, a recruiter reviews the top 5–10 results.
  We don't need perfect recall of all Good Matches — we need the
  top of the ranked list to be high quality. nDCG@K and Precision@K
  capture this "top-heavy" requirement better than overall accuracy.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from eval.synthetic_data import SYNTHETIC_RESUMES, SAMPLE_JD, GROUND_TRUTH, LABEL_TEXT, JD_TITLE


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------

def _gt_get(name: str, lookup: dict, default=0.0):
    """Lookup with fallback normalisation (handles .txt suffix and _ vs space)."""
    if name in lookup:
        return lookup[name]
    normalised = name.replace(".txt", "").replace(".pdf", "").replace(".docx", "").replace("_", " ").lower()
    for key, val in lookup.items():
        key_norm = key.replace(".txt", "").replace(".pdf", "").replace(".docx", "").replace("_", " ").lower()
        if key_norm == normalised:
            return val
    return default


def precision_at_k(results, ground_truth: dict, k: int = 3) -> float:
    """
    Precision@K: fraction of top-K results that are "Good Match" (label >= 0.75).
    Results should already be sorted by score descending.
    """
    top_k = results[:k]
    relevant = sum(1 for r in top_k if _gt_get(r.resume_name, ground_truth) >= 0.75)
    return relevant / k if k > 0 else 0.0


def ndcg_at_k(results, ground_truth: dict, k: int = 5) -> float:
    """
    nDCG@K: Normalized Discounted Cumulative Gain at rank K.

    DCG = sum of (relevance_i / log2(i+2)) for i in 0..K-1
    Ideal DCG = DCG of a perfect ranking (sorted by ground truth label)
    nDCG = DCG / Ideal DCG

    Relevance values map to our label scale (0.0, 0.5, 1.0).
    """
    top_k = results[:k]

    # Actual DCG
    dcg = 0.0
    for i, r in enumerate(top_k):
        rel = _gt_get(r.resume_name, ground_truth, default=0.0)
        dcg += rel / np.log2(i + 2)

    # Ideal DCG (sort ground truth labels descending)
    ideal_rels = sorted(ground_truth.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


def spearman_correlation(results, ground_truth: dict) -> tuple[float, float]:
    """
    Spearman rank correlation between model scores and ground-truth labels.
    Returns (rho, p_value).
    rho close to 1.0 = model ranking matches human ranking.
    """
    names = [r.resume_name for r in results]
    scores = [r.final_score for r in results]
    labels = [_gt_get(n, ground_truth, default=0.0) for n in names]

    if len(set(labels)) < 2:
        return 0.0, 1.0  # Can't compute with constant labels

    rho, pval = spearmanr(scores, labels)
    return float(rho), float(pval)


# ---------------------------------------------------------------------------
# Full evaluation runner
# ---------------------------------------------------------------------------

def _gt_lookup(name: str, lookup: dict):
    """
    Look up a resume name in a ground-truth dict that may use a different
    format (e.g. 'Alice_Chen_Senior_MLE.txt' vs 'Alice Chen Senior MLE').
    Returns the value or None if not found.
    """
    if name in lookup:
        return lookup[name]
    # Try normalising both sides to lowercase, no ext, underscores→spaces
    normalised = name.replace(".txt", "").replace(".pdf", "").replace(".docx", "").replace("_", " ").lower()
    for key, val in lookup.items():
        key_norm = key.replace(".txt", "").replace(".pdf", "").replace(".docx", "").replace("_", " ").lower()
        if key_norm == normalised:
            return val
    return None


def run_evaluation(results, ground_truth: dict = None) -> dict:
    """
    Run all evaluation metrics on a set of MatchResults.

    Parameters
    ----------
    results      : list of MatchResult, sorted by score descending
    ground_truth : dict of {resume_name: label}. Defaults to GROUND_TRUTH.

    Returns
    -------
    Dict with all metric values and the comparison DataFrame.
    """
    if ground_truth is None:
        ground_truth = GROUND_TRUTH

    rho, pval = spearman_correlation(results, ground_truth)
    p3 = precision_at_k(results, ground_truth, k=3)
    p5 = precision_at_k(results, ground_truth, k=5)
    ndcg3 = ndcg_at_k(results, ground_truth, k=3)
    ndcg5 = ndcg_at_k(results, ground_truth, k=5)

    # Build comparison table
    rows = []
    for rank, r in enumerate(results, 1):
        gt_label = _gt_lookup(r.resume_name, ground_truth)
        gt_text  = _gt_lookup(r.resume_name, LABEL_TEXT) or "—"
        correct  = "✅" if (gt_label is not None and abs(r.final_score - gt_label) < 0.35) else "❌"
        rows.append({
            "Rank": rank,
            "Candidate": r.resume_name.replace(".txt", "").replace("_", " "),
            "Model Score": round(r.final_score, 3),
            "Semantic": round(r.semantic_score, 3),
            "Skill Overlap": round(r.skill_score, 3),
            "Human Label": gt_label if gt_label is not None else "—",
            "Human Category": gt_text,
            "Match?": correct,
        })

    comparison_df = pd.DataFrame(rows)

    return {
        "spearman_rho": round(rho, 4),
        "spearman_pvalue": round(pval, 4),
        "precision_at_3": round(p3, 4),
        "precision_at_5": round(p5, 4),
        "ndcg_at_3": round(ndcg3, 4),
        "ndcg_at_5": round(ndcg5, 4),
        "comparison_df": comparison_df,
    }


def format_metrics_summary(eval_results: dict) -> str:
    """
    Format evaluation results as a readable string for README / presentation.
    """
    lines = [
        "## Evaluation Results",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Spearman ρ (rank correlation) | {eval_results['spearman_rho']:.3f} |",
        f"| Spearman p-value | {eval_results['spearman_pvalue']:.3f} |",
        f"| Precision@3 | {eval_results['precision_at_3']:.3f} |",
        f"| Precision@5 | {eval_results['precision_at_5']:.3f} |",
        f"| nDCG@3 | {eval_results['ndcg_at_3']:.3f} |",
        f"| nDCG@5 | {eval_results['ndcg_at_5']:.3f} |",
        "",
        "### Interpretation",
        "- **Spearman ρ > 0.7** = strong rank correlation with human labels",
        "- **Precision@3 = 1.0** = top 3 results are all Good Matches",
        "- **nDCG@5 > 0.8** = ranking quality is production-ready for top-5 review",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Quick runner — run from command line for validation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    from matcher.scorer import rank_resumes
    from matcher.explainer import enrich_results

    print("Running evaluation on synthetic dataset...")

    resumes = [(r["name"], r["text"]) for r in SYNTHETIC_RESUMES]
    results = rank_resumes(SAMPLE_JD, resumes)
    results = enrich_results(results, jd_title=JD_TITLE)

    eval_out = run_evaluation(results)

    print("\n" + format_metrics_summary(eval_out))
    print("\nDetailed comparison:")
    print(eval_out["comparison_df"].to_string(index=False))
