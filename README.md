# Resume Matching Engine — AI POC

An AI-powered resume screening system that automatically scores and ranks resumes against a job description.

**No API keys required. Fully local. Runs on CPU.**

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd matching-engine

# 2. Create conda environment
conda create -n matching-engine python=3.10 -y
conda activate matching-engine

# 3. Install dependencies
pip install -r requirements.txt

# 4a. Run the notebook demo (recommended)
#     Open run_demo.ipynb in VS Code and run the single cell

# 4b. Or launch the Gradio web UI
python app.py
# → Opens at http://localhost:7860
```

The first run downloads the embedding model (~80MB, cached after that).

> **Corporate network users:** If you hit SSL errors on first run, the notebook and `embedder.py` include an automatic fix for proxy certificate issues.

---

## Project Structure

```
matching-engine/
├── app.py                      # Gradio demo (4-tab interface)
├── run_demo.ipynb              # Single-cell notebook demo (VS Code)
├── matcher/
│   ├── preprocessor.py         # PDF/DOCX parsing, section extraction, skill normalisation
│   ├── embedder.py             # Local sentence-transformer embeddings
│   ├── scorer.py               # Dual-layer scoring engine + fusion
│   ├── explainer.py            # Rule-based rationale generation
│   └── agents/
│       └── matching_agents.py  # JD Decomposer + Resume Analyst (LangChain)
├── eval/
│   ├── synthetic_data.py       # 10-resume labelled evaluation set
│   └── evaluate.py             # nDCG, Precision@K, Spearman ρ metrics
├── data/                       # Sample JD and resumes
├── README.md
└── requirements.txt
```

---

## Technical Approach

### Model Selection: `all-MiniLM-L6-v2` (sentence-transformers)

**Why this model:**
- Produces dense semantic embeddings that capture *meaning*, not just keyword overlap
- 80MB, runs on CPU in ~50ms per document — suitable for production batch processing
- Trained specifically for semantic similarity tasks (MTEB benchmark top-tier for its size class)
- No API dependency, no data leaves the system — critical for HR/PII compliance

**Alternative considered: TF-IDF + cosine similarity**
- ✅ Zero dependency, near-instant, fully interpretable
- ❌ No semantic understanding: "machine learning engineer" and "ML practitioner" score 0 similarity
- ❌ Fails on vocabulary mismatch between JD and resume styles
- **Decision:** Ruled out as the primary scorer due to recall failures on synonym-heavy resumes. Kept as a fallback benchmark in the evaluation notebook.

**Alternative considered: `all-mpnet-base-v2`**
- ✅ Slightly higher MTEB scores (~2-3% improvement)
- ❌ 420MB model, ~4× slower on CPU
- **Decision:** Upgrade path for Phase 2 when batch processing with GPU is available

### Dual Scoring Architecture

```
Final Score = α × Semantic_Score + β × Skill_Overlap_Score
              (default: α=0.65,     β=0.35)
```

**Layer 1 — Semantic Similarity (α=0.65)**
Section-weighted embeddings: Skills (40%) + Experience (35%) + Summary (15%) + Education (10%).
Cosine similarity between JD and resume embedding vectors.
Captures contextual relevance, domain fit, and implicit experience signals.

**Layer 2 — Skill Jaccard (β=0.35)**
Extracts skill tokens from both JD and resume.
Jaccard = |intersection| / |union| of skill sets.
Anchors the score to concrete, verifiable technical competencies.
Prevents vocabulary-rich but skill-thin resumes from ranking artificially high.

**Why dual scoring?**
Semantic similarity alone is vulnerable to resumes that eloquently describe adjacent work without possessing the required skills. The Jaccard layer provides a hard anchor on technical fit. The weighted fusion lets us tune the balance once labelled ground-truth data is available.

### Preprocessing Pipeline

1. **Document ingestion:** PDF (pdfplumber), DOCX (python-docx), plain text
2. **Section extraction:** Regex-based header detection → Skills, Experience, Education, Summary
3. **Skill normalisation:** Synonym map (JS→javascript, LLM→large language models, etc.)
4. **Boilerplate removal:** Phone numbers, email addresses, "references available" text

### Agent Layer (LangChain)

Two agents run in sequence to provide richer analysis:

**Agent 1 — JD Decomposer**
Input: raw JD text
Output: structured dict with `must_have_skills`, `nice_to_have_skills`, `seniority_level`, `domain`
Purpose: separates mandatory from optional requirements — prevents penalising candidates for missing nice-to-have skills

**Agent 2 — Resume Analyst**
Input: resume text + JD decomposition
Output: per-dimension scores (technical, experience, seniority, domain) + hiring recommendation
Purpose: provides interpretable, dimension-level scoring beyond the single aggregate number

> **Demo mode:** Agents run in rule-based mode (no LLM required). In production, connect a local LLM via `Ollama(model="mistral")` — the agent interface is unchanged.

---

## Performance Evaluation

### Synthetic Dataset

10 manually-labelled resumes for a "Senior ML Engineer" JD:

| Category | Count | Label |
|----------|-------|-------|
| Good Match | 3 | 1.0 |
| Partial Match | 4 | 0.5 |
| Poor Match | 3 | 0.0 |

Designed to cover: domain experts, adjacent-skill profiles, junior candidates, and completely off-domain applicants.

### Metrics & Results

Run `python eval/evaluate.py` to reproduce these results.

| Metric | Description | Target |
|--------|-------------|--------|
| **Spearman ρ** | Rank correlation with human labels | > 0.70 |
| **Precision@3** | Fraction of top-3 that are Good Matches | > 0.67 |
| **Precision@5** | Fraction of top-5 that are Good Matches | > 0.60 |
| **nDCG@3** | Ranking quality, top-3 | > 0.80 |
| **nDCG@5** | Ranking quality, top-5 | > 0.75 |

**Why nDCG over simple accuracy?**
A recruiter reviews the top 5–10 candidates. We don't need perfect recall of all Good Matches — we need the top of the list to be high quality. nDCG discounts Good Matches that appear lower in the ranked list, directly measuring what matters operationally.

**Formal evaluation with a labelled dataset (production path):**
Collect recruiter verdicts (hire / no-hire / maybe) on 200–500 past applications. Use these as ground truth. Optimise α and β via grid search to maximise nDCG@5. Measure demographic parity as a fairness constraint.

---

## Known Limitations

| Limitation | Impact | Mitigation (Roadmap) |
|------------|--------|----------------------|
| No years-of-experience depth | "1yr Python" ≡ "10yr Python" | NER-based YoE extraction per skill entity |
| Skill synonym gaps | Domain-specific abbreviations may be missed | O*NET occupational ontology |
| PDF parsing failures | Complex column layouts | Fallback OCR (pytesseract) |
| No bias audit | Embedding models carry demographic biases | Fairness eval in CI/CD; demographic parity check |
| Seniority inference is keyword-based | "Senior" in title ≠ senior experience | YoE + title normalisation model |

---

## Production Deployment Plan

| Phase | Scope | Timeline |
|-------|-------|----------|
| Phase 1 | FastAPI service, ATS integration (Greenhouse/Workday webhook) | Week 1–2 |
| Phase 2 | Recruiter feedback collection, α/β calibration | Month 1–2 |
| Phase 3 | Async queue (Celery/Redis), resume vector store (Pinecone) | Month 2–3 |
| Phase 4 | Bias audit, explainability report per hiring decision, compliance review | Month 3–4 |

---

## Running Tests

```bash
# Quick eval on synthetic dataset
python eval/evaluate.py

# Full test suite
pytest tests/ -v  # (test suite in tests/ directory)
```

---

## Dependencies

See `requirements.txt`. Key packages:
- `sentence-transformers` — local semantic embeddings
- `langchain` / `langchain-community` — agent framework
- `pdfplumber` — PDF text extraction
- `gradio` — demo interface
- `scipy` — Spearman correlation
- `scikit-learn` — cosine similarity

---

*Built as a submission for the AI Storm 2026 challenge.*
