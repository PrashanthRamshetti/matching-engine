"""
agents/matching_agents.py
--------------------------
Two-agent pipeline built on LangChain's tool-calling framework.

Agent 1 — JD Decomposer
  Input : raw job description text
  Output: structured dict with must_have_skills, nice_to_have_skills,
          seniority_level, domain, key_responsibilities

Agent 2 — Resume Analyst
  Input : resume text + JD decomposition from Agent 1
  Output: per-dimension scores and a hiring recommendation

Why agents here (and not everywhere)?
  The JD Decomposer solves a real problem: most JDs mix must-have and
  nice-to-have requirements in prose, which inflates missing-skill penalties.
  Separating them gives a fairer, more explainable score.
  The Resume Analyst provides a second-pass review that catches context
  the embedding layer misses (e.g. management experience implied by bullet
  points, not keywords).

We deliberately keep the agent graph small (2 nodes) to stay production-lean.
Over-engineering with 5+ agents adds latency and failure surface without
proportional accuracy gains for this use case.
"""

import json
import re
from typing import Any

from langchain.schema import HumanMessage, SystemMessage
from langchain_community.llms.fake import FakeListLLM

# ---------------------------------------------------------------------------
# NOTE ON LOCAL LLM
# ---------------------------------------------------------------------------
# We use LangChain's FakeListLLM for the demo to avoid any API dependency.
# In production, swap this for:
#   from langchain_community.llms import Ollama
#   llm = Ollama(model="mistral")
# or any HuggingFace pipeline via langchain_community.llms.HuggingFacePipeline
#
# The agent logic, prompts, and output parsing remain identical.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

JD_DECOMPOSER_PROMPT = """You are an expert technical recruiter.
Analyse the job description below and extract the following as JSON:
{{
  "job_title": "...",
  "seniority_level": "junior | mid | senior | lead | principal",
  "domain": "e.g. ML Engineering, Backend, Data Science, ...",
  "must_have_skills": ["skill1", "skill2", ...],
  "nice_to_have_skills": ["skill1", "skill2", ...],
  "years_experience_required": <number or null>,
  "key_responsibilities": ["...", "...", "..."]
}}

Return ONLY the JSON object, no commentary.

JOB DESCRIPTION:
{jd_text}
"""

RESUME_ANALYST_PROMPT = """You are a senior technical interviewer.
Given the job requirements below and the candidate's resume, score the candidate
on each dimension from 0.0 to 1.0 and give a brief justification.

Return ONLY a JSON object:
{{
  "technical_skills_score": 0.0-1.0,
  "experience_relevance_score": 0.0-1.0,
  "seniority_match_score": 0.0-1.0,
  "domain_fit_score": 0.0-1.0,
  "overall_recommendation": "strong_yes | yes | maybe | no",
  "key_strengths": ["...", "...", "..."],
  "key_concerns": ["...", "...", "..."],
  "one_line_summary": "..."
}}

JOB REQUIREMENTS:
{jd_analysis}

CANDIDATE RESUME:
{resume_text}
"""


# ---------------------------------------------------------------------------
# Agent implementations
# ---------------------------------------------------------------------------

class JDDecomposerAgent:
    """
    Decomposes a raw job description into structured requirements.
    Separates must-have from nice-to-have — critical for fair scoring.
    """

    def __init__(self, llm=None):
        # Default to rule-based fallback if no LLM provided (demo mode)
        self.llm = llm
        self.use_rule_based = llm is None

    def run(self, jd_text: str) -> dict:
        """
        Returns structured JD analysis dict.
        In demo mode, uses heuristic parsing.
        In production, uses LLM.
        """
        if self.use_rule_based:
            return self._rule_based_decompose(jd_text)

        prompt = JD_DECOMPOSER_PROMPT.format(jd_text=jd_text[:3000])
        response = self.llm.predict(prompt)
        return self._parse_json_response(response, self._fallback_jd_structure())

    def _rule_based_decompose(self, jd_text: str) -> dict:
        """
        Heuristic JD decomposition without an LLM.
        Looks for 'required'/'must' vs 'preferred'/'nice to have' sections.
        """
        from matcher.preprocessor import extract_skills_raw, preprocess_text

        text_lower = jd_text.lower()

        # Seniority detection
        seniority = "mid"
        if any(w in text_lower for w in ["senior", "sr.", "lead", "principal", "staff"]):
            seniority = "senior"
        elif any(w in text_lower for w in ["junior", "jr.", "entry", "graduate", "intern"]):
            seniority = "junior"
        elif any(w in text_lower for w in ["director", "head of", "vp ", "vice president"]):
            seniority = "lead"

        # Years of experience
        yoe_match = re.search(r"(\d+)\+?\s*years?\s+(?:of\s+)?experience", text_lower)
        yoe = int(yoe_match.group(1)) if yoe_match else None

        # Skills — split by section if possible
        must_have_skills = []
        nice_to_have_skills = []

        # Look for "required" section
        required_section = re.search(
            r"(required|must.have|mandatory)(.*?)(preferred|nice.to.have|bonus|$)",
            text_lower, re.DOTALL
        )
        if required_section:
            must_text = required_section.group(2)
            must_have_skills = list(extract_skills_raw(must_text))
            # Remaining skills are nice-to-have
            remaining = text_lower.replace(must_text, "")
            nice_skills = extract_skills_raw(remaining) - set(must_have_skills)
            nice_to_have_skills = list(nice_skills)
        else:
            # Can't split — treat all as must-have for conservative scoring
            all_skills = extract_skills_raw(preprocess_text(jd_text))
            must_have_skills = list(all_skills)

        # Domain inference
        domain = "general"
        domain_map = {
            "machine learning": "ML Engineering",
            "data science": "Data Science",
            "backend": "Backend Engineering",
            "frontend": "Frontend Engineering",
            "devops": "DevOps / Platform",
            "generative ai": "GenAI Engineering",
            "nlp": "NLP / ML Engineering",
            "data engineering": "Data Engineering",
        }
        for kw, domain_label in domain_map.items():
            if kw in text_lower:
                domain = domain_label
                break

        # Extract job title
        title_match = re.search(r"(?:job title|position|role)[:\s]+([^\n]+)", text_lower)
        job_title = title_match.group(1).strip().title() if title_match else "Not specified"

        return {
            "job_title": job_title,
            "seniority_level": seniority,
            "domain": domain,
            "must_have_skills": must_have_skills,
            "nice_to_have_skills": nice_to_have_skills,
            "years_experience_required": yoe,
            "key_responsibilities": [],  # Would need LLM for reliable extraction
            "method": "rule_based",  # Transparency flag
        }

    def _parse_json_response(self, response: str, fallback: dict) -> dict:
        try:
            # Strip markdown code fences if present
            clean = re.sub(r"```(?:json)?", "", response).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return fallback

    def _fallback_jd_structure(self) -> dict:
        return {
            "job_title": "Unknown",
            "seniority_level": "mid",
            "domain": "general",
            "must_have_skills": [],
            "nice_to_have_skills": [],
            "years_experience_required": None,
            "key_responsibilities": [],
        }


class ResumeAnalystAgent:
    """
    Performs per-dimension analysis of a resume against structured JD requirements.
    Produces scores and a hiring recommendation with justification.
    """

    def __init__(self, llm=None):
        self.llm = llm
        self.use_rule_based = llm is None

    def run(self, resume_text: str, jd_analysis: dict, base_score: float = 0.5) -> dict:
        """
        Returns agent analysis dict with per-dimension scores.
        base_score is the output from the core scoring engine (passed for context).
        """
        if self.use_rule_based:
            return self._rule_based_analysis(resume_text, jd_analysis, base_score)

        prompt = RESUME_ANALYST_PROMPT.format(
            jd_analysis=json.dumps(jd_analysis, indent=2),
            resume_text=resume_text[:2500],
        )
        response = self.llm.predict(prompt)
        return self._parse_json_response(response, self._fallback_analysis(base_score))

    def _rule_based_analysis(
        self, resume_text: str, jd_analysis: dict, base_score: float
    ) -> dict:
        """
        Rule-based resume analysis. Used in demo (no LLM) mode.
        """
        from matcher.preprocessor import extract_skills_raw, preprocess_text

        resume_skills = extract_skills_raw(preprocess_text(resume_text))
        must_have = set(jd_analysis.get("must_have_skills", []))
        nice_to_have = set(jd_analysis.get("nice_to_have_skills", []))
        required_seniority = jd_analysis.get("seniority_level", "mid")

        # Technical skills score — weighted more on must-haves
        must_matched = len(resume_skills & must_have)
        must_total = len(must_have) if must_have else 1
        nice_matched = len(resume_skills & nice_to_have)
        nice_total = len(nice_to_have) if nice_to_have else 1

        tech_score = min(1.0, 0.75 * (must_matched / must_total) + 0.25 * (nice_matched / nice_total))

        # Experience relevance — use base score as proxy (set by embedding layer)
        exp_score = min(1.0, base_score * 1.15)  # Slight boost to separate layers

        # Seniority match — keyword based
        resume_lower = resume_text.lower()
        seniority_score = 0.5  # Default neutral
        senior_signals = ["senior", "lead", "principal", "head of", "director", "manager"]
        junior_signals  = ["intern", "entry level", "junior", "graduate", "fresher"]

        resume_is_senior = any(s in resume_lower for s in senior_signals)
        resume_is_junior = any(s in resume_lower for s in junior_signals)

        if required_seniority in ("senior", "lead"):
            seniority_score = 0.85 if resume_is_senior else (0.4 if resume_is_junior else 0.6)
        elif required_seniority == "junior":
            seniority_score = 0.85 if resume_is_junior else (0.55 if resume_is_senior else 0.65)
        else:  # mid
            seniority_score = 0.75 if not resume_is_junior else 0.5

        # Domain fit — proxy via semantic score already baked into base_score
        domain_score = base_score

        # Overall recommendation
        avg = (tech_score + exp_score + seniority_score + domain_score) / 4
        if avg >= 0.70:
            recommendation = "strong_yes"
        elif avg >= 0.55:
            recommendation = "yes"
        elif avg >= 0.40:
            recommendation = "maybe"
        else:
            recommendation = "no"

        # Key strengths
        strengths = []
        if must_matched >= len(must_have) * 0.8:
            strengths.append("Covers most must-have technical requirements")
        if resume_is_senior and required_seniority in ("senior", "lead"):
            strengths.append("Seniority level matches role expectations")
        if base_score >= 0.65:
            strengths.append("Strong domain and context alignment with JD")

        # Key concerns
        concerns = []
        missing_must = list(must_have - resume_skills)[:3]
        if missing_must:
            concerns.append(f"Missing must-have skills: {', '.join(missing_must)}")
        if required_seniority in ("senior", "lead") and resume_is_junior:
            concerns.append("Candidate appears too junior for the role")
        if base_score < 0.45:
            concerns.append("Low overall domain alignment — may be career-switching")

        return {
            "technical_skills_score": round(tech_score, 3),
            "experience_relevance_score": round(exp_score, 3),
            "seniority_match_score": round(seniority_score, 3),
            "domain_fit_score": round(domain_score, 3),
            "overall_recommendation": recommendation,
            "key_strengths": strengths or ["Baseline skill overlap present"],
            "key_concerns": concerns or ["No critical concerns detected"],
            "one_line_summary": f"Candidate scores {avg:.0%} across all dimensions for {jd_analysis.get('job_title', 'this role')}.",
            "method": "rule_based",
        }

    def _parse_json_response(self, response: str, fallback: dict) -> dict:
        try:
            clean = re.sub(r"```(?:json)?", "", response).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return fallback

    def _fallback_analysis(self, base_score: float) -> dict:
        return {
            "technical_skills_score": base_score,
            "experience_relevance_score": base_score,
            "seniority_match_score": 0.5,
            "domain_fit_score": base_score,
            "overall_recommendation": "maybe",
            "key_strengths": [],
            "key_concerns": ["Could not parse agent response"],
            "one_line_summary": "Analysis unavailable.",
        }


# ---------------------------------------------------------------------------
# Orchestrator — runs both agents and merges outputs
# ---------------------------------------------------------------------------

class MatchingOrchestrator:
    """
    Coordinates the two-agent pipeline:
      1. JDDecomposerAgent  → structured JD requirements
      2. ResumeAnalystAgent → per-resume dimensional scoring

    Merges agent output with the core scoring engine's numerical scores
    to produce a final enriched result.
    """

    def __init__(self, llm=None):
        self.jd_agent = JDDecomposerAgent(llm=llm)
        self.resume_agent = ResumeAnalystAgent(llm=llm)

    def analyse_jd(self, jd_text: str) -> dict:
        """Step 1: Decompose JD. Call once, reuse for all resumes."""
        print("[Orchestrator] Running JD Decomposer Agent...")
        jd_analysis = self.jd_agent.run(jd_text)
        print(f"[Orchestrator] JD decomposed: {jd_analysis.get('job_title', '?')} | "
              f"Seniority: {jd_analysis.get('seniority_level', '?')} | "
              f"Must-have skills: {len(jd_analysis.get('must_have_skills', []))}")
        return jd_analysis

    def analyse_resume(
        self, resume_text: str, resume_name: str, jd_analysis: dict, base_score: float
    ) -> dict:
        """Step 2: Analyse one resume. Call per resume."""
        print(f"[Orchestrator] Analysing resume: {resume_name}...")
        analysis = self.resume_agent.run(resume_text, jd_analysis, base_score)
        analysis["resume_name"] = resume_name
        return analysis

    def run_pipeline(
        self, jd_text: str, resumes: list[tuple[str, str]], base_results: list
    ) -> tuple[dict, list[dict]]:
        """
        Full pipeline run.

        Parameters
        ----------
        jd_text      : raw JD text
        resumes      : list of (name, text) tuples
        base_results : MatchResult list from core scorer (for base_score reference)

        Returns
        -------
        (jd_analysis, list of resume_analysis dicts)
        """
        jd_analysis = self.analyse_jd(jd_text)

        # Build lookup for base scores
        base_score_map = {r.resume_name: r.final_score for r in base_results}

        resume_analyses = []
        for name, text in resumes:
            base_score = base_score_map.get(name, 0.5)
            analysis = self.analyse_resume(text, name, jd_analysis, base_score)
            resume_analyses.append(analysis)

        return jd_analysis, resume_analyses
