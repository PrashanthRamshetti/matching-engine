"""
run_demo.py
-----------
Quick test script — runs the matcher against the sample files in data/.
No Gradio UI needed. Run from the repo root:

    python run_demo.py

Expected ranking:
    1. Aisha  (strong match  ~0.75+)
    2. Marcus (partial match ~0.45–0.60)
    3. Sophie (poor match    ~0.15–0.30)
"""

import sys
sys.path.insert(0, ".")

from matcher.preprocessor import load_document
from matcher.scorer import rank_resumes
from matcher.explainer import enrich_results
from matcher.agents.matching_agents import MatchingOrchestrator

JD_PATH = "data/jd_senior_ml_engineer.txt"
RESUME_PATHS = [
    ("Aisha_Patel",   "data/resume_aisha_strong_match.txt"),
    ("Marcus_Webb",   "data/resume_marcus_partial_match.txt"),
    ("Sophie_Chen",   "data/resume_sophie_poor_match.txt"),
]

def main():
    print("=" * 60)
    print("Resume Matching Engine — Quick Demo")
    print("=" * 60)

    # Load JD
    jd_text = load_document(JD_PATH)
    print(f"\nJD loaded: {JD_PATH}")

    # Load resumes
    resumes = []
    for name, path in RESUME_PATHS:
        text = load_document(path)
        resumes.append((name, text))
        print(f"Resume loaded: {path}")

    # Run matching
    print("\nRunning dual-layer scoring...")
    results = rank_resumes(jd_text, resumes, alpha=0.65, beta=0.35)
    results = enrich_results(results, jd_title="Senior ML Engineer")

    # Print ranked results
    print("\n--- RANKED RESULTS ---\n")
    for i, r in enumerate(results, 1):
        print(f"Rank {i}: {r.resume_name}")
        print(f"  Final Score   : {r.final_score:.3f}")
        print(f"  Semantic Score: {r.semantic_score:.3f}")
        print(f"  Skill Score   : {r.skill_score:.3f}")
        print(f"  Matched Skills: {', '.join(sorted(r.matched_skills)[:5]) or 'none'}")
        print(f"  Missing Skills: {', '.join(sorted(r.missing_skills)[:4]) or 'none'}")
        print()

    # Run agent pipeline
    print("--- AGENT INSIGHTS ---\n")
    orchestrator = MatchingOrchestrator(llm=None)
    jd_analysis, resume_analyses = orchestrator.run_pipeline(jd_text, resumes, results)

    print(f"JD Domain    : {jd_analysis.get('domain')}")
    print(f"Seniority    : {jd_analysis.get('seniority_level')}")
    print(f"Must-have    : {', '.join(jd_analysis.get('must_have_skills', [])[:6])}")
    print()

    for a in resume_analyses:
        print(f"{a['resume_name']} → {a['overall_recommendation'].upper()}")
        print(f"  {a['one_line_summary']}")
    print()

    print("Done. Launch app.py for the full Gradio interface.")

if __name__ == "__main__":
    main()
