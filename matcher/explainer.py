"""
explainer.py
------------
Generates human-readable rationale for each match result.

Since we're running fully local (no LLM API), this module produces
structured rule-based explanations that are still informative and
presentation-ready. The design mirrors what an LLM would say, but
is deterministic and explainable — a feature, not a limitation,
for an enterprise compliance context.

In production, this would be replaced with a local LLM (e.g. Ollama/Mistral)
or an API call — the interface is identical, only the backend changes.
"""

from matcher.scorer import MatchResult


# Score bands with plain-English labels
SCORE_BANDS = [
    (0.80, 1.00, "Strong Match", "✅"),
    (0.60, 0.80, "Good Match",   "🟢"),
    (0.40, 0.60, "Partial Match","🟡"),
    (0.20, 0.40, "Weak Match",   "🟠"),
    (0.00, 0.20, "Poor Match",   "🔴"),
]


def get_band(score: float) -> tuple[str, str]:
    for lo, hi, label, icon in SCORE_BANDS:
        if lo <= score <= hi:
            return label, icon
    return "Unknown", "⚪"


def generate_rationale(result: MatchResult, jd_title: str = "this role") -> str:
    """
    Produce a structured, plain-English rationale for a MatchResult.
    Covers: overall verdict, semantic alignment, skill gaps, strengths.
    """
    label, icon = get_band(result.final_score)

    lines = [f"{icon} **{label}** (Score: {result.final_score:.2f})"]
    lines.append("")

    # Semantic framing
    if result.semantic_score >= 0.75:
        lines.append(
            f"**Semantic Alignment:** Strong — the resume's overall content "
            f"closely mirrors the language and context of {jd_title}."
        )
    elif result.semantic_score >= 0.55:
        lines.append(
            f"**Semantic Alignment:** Moderate — there is meaningful overlap in "
            f"domain vocabulary, but some areas of the JD are not well represented."
        )
    else:
        lines.append(
            f"**Semantic Alignment:** Low — the resume reads as a different domain "
            f"or uses sufficiently different terminology to score below threshold."
        )

    # Skill strengths
    if result.matched_skills:
        top_matched = sorted(result.matched_skills)[:6]
        lines.append(
            f"**Key Matching Skills:** {', '.join(top_matched)}"
            + (" (and more)" if len(result.matched_skills) > 6 else "")
        )
    else:
        lines.append("**Key Matching Skills:** None detected from the required skill set.")

    # Skill gaps
    if result.missing_skills:
        top_missing = sorted(result.missing_skills)[:5]
        lines.append(
            f"**Skill Gaps:** {', '.join(top_missing)}"
            + (" (and others)" if len(result.missing_skills) > 5 else "")
        )
    else:
        lines.append("**Skill Gaps:** None — all required skills appear to be present.")

    # Extra skills (signal of a T-shaped candidate)
    if len(result.extra_skills) >= 3:
        extras = sorted(result.extra_skills)[:4]
        lines.append(
            f"**Additional Strengths:** Candidate brings skills beyond the JD scope "
            f"({', '.join(extras)}), suggesting broader versatility."
        )

    # Recommendation
    lines.append("")
    if result.final_score >= 0.70:
        lines.append("**Recommendation:** Advance to screening call.")
    elif result.final_score >= 0.45:
        lines.append(
            "**Recommendation:** Consider for screening if pipeline is thin; "
            "verify skill gaps directly."
        )
    else:
        lines.append(
            "**Recommendation:** Does not meet minimum threshold. "
            "Archive unless role requirements change."
        )

    return "\n".join(lines)


def enrich_results(results: list, jd_title: str = "this role") -> list:
    """
    Attach rationale strings to a list of MatchResult objects in-place.
    Returns the same list for convenience.
    """
    for r in results:
        r.rationale = generate_rationale(r, jd_title=jd_title)
    return results
