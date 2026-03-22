"""
matcher package
---------------
Core resume-JD matching engine.
"""
from matcher.scorer import rank_resumes, MatchResult
from matcher.explainer import enrich_results
from matcher.preprocessor import load_document

__all__ = ["rank_resumes", "MatchResult", "enrich_results", "load_document"]
