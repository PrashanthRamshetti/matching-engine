"""
app.py
------
Single Circle — Unified intelligence for better hires
"""

import gradio as gr
import pandas as pd
import os
import shutil

from matcher.scorer import get_index, rank_resumes
from matcher.explainer import enrich_results
from matcher.preprocessor import load_document
from eval.synthetic_data import SAMPLE_JD, GROUND_TRUTH, LABEL_TEXT, JD_TITLE
from eval.evaluate import run_evaluation

# ---------------------------------------------------------------------------
# Folder paths
# ---------------------------------------------------------------------------

JDS_DIR     = os.path.join(os.path.dirname(__file__), "jds")
RESUMES_DIR = os.path.join(os.path.dirname(__file__), "resumes")

os.makedirs(JDS_DIR,     exist_ok=True)
os.makedirs(RESUMES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Build the resume index once at startup
# Each resume = 1 Gemini API call (batched). Cached to disk after first run.
# ---------------------------------------------------------------------------

_IDX = get_index()
print(f"[startup] Building resume index from {RESUMES_DIR} ...")
_n_new = _IDX.build(RESUMES_DIR)
print(f"[startup] Index ready — {_IDX.size} resumes ({_n_new} newly embedded)")


# ---------------------------------------------------------------------------
# Folder helpers
# ---------------------------------------------------------------------------

def list_jds() -> list[str]:
    files = sorted(f for f in os.listdir(JDS_DIR)
                   if f.endswith((".txt", ".pdf", ".docx")))
    return [os.path.splitext(f)[0].replace("_", " ") for f in files]


def _jd_display_to_path(display: str) -> str | None:
    for ext in (".txt", ".pdf", ".docx"):
        candidate = os.path.join(JDS_DIR, display.replace(" ", "_") + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def list_resumes() -> list[str]:
    files = sorted(f for f in os.listdir(RESUMES_DIR)
                   if f.endswith((".txt", ".pdf", ".docx")))
    return [os.path.splitext(f)[0].replace("_", " ") for f in files]


# ---------------------------------------------------------------------------
# Core matching — called by both Auto and Manual modes
# ---------------------------------------------------------------------------

def _do_match(jd_text: str, jd_label: str, alpha: float, beta: float):
    """Shared matching logic. Returns (df, status_md, results_visible)."""
    if not jd_text or not jd_text.strip():
        return None, "No JD text provided.", gr.update(visible=False)
    if _IDX.size == 0:
        return None, "Resume index is empty. Upload resumes first.", gr.update(visible=False)
    try:
        results = _IDX.rank(jd_text, alpha=alpha, beta=beta)
        results = enrich_results(results, jd_title=jd_label)

        df = pd.DataFrame([{
            "Rank":           i + 1,
            "Candidate":      r.resume_name,
            "Score":          round(r.final_score, 3),
            "Semantic":       round(r.semantic_score, 3),
            "Skill Overlap":  round(r.skill_score, 3),
            "Matched Skills": ", ".join(sorted(r.matched_skills)[:6]) or "—",
            "Missing Skills": ", ".join(sorted(r.missing_skills)[:5]) or "—",
        } for i, r in enumerate(results)])

        status = (f"Ranked **{len(results)}** candidates against **{jd_label}** "
                  f"· Top match: **{results[0].resume_name}** · Score {results[0].final_score:.3f}")
        return df, status, gr.update(visible=True)
    except Exception as e:
        return None, f"Error during matching: {e}", gr.update(visible=False)


def run_matching_auto(jd_display, alpha, beta):
    """Auto mode: load JD from saved file."""
    if not jd_display:
        return None, "Please select a Job Description.", gr.update(visible=False)
    jd_path = _jd_display_to_path(jd_display)
    if not jd_path:
        return None, f"JD file not found for: {jd_display}", gr.update(visible=False)
    try:
        jd_text = load_document(jd_path)
    except Exception as e:
        return None, f"Error reading JD: {e}", gr.update(visible=False)
    return _do_match(jd_text, jd_display, alpha, beta)


def run_matching_manual(jd_text, alpha, beta):
    """Manual mode: use pasted/typed JD text directly."""
    return _do_match(jd_text, "Pasted JD", alpha, beta)


# ---------------------------------------------------------------------------
# Upload handlers
# ---------------------------------------------------------------------------

def upload_resumes(files):
    if not files:
        return "No files selected.", gr.update(choices=list_resumes())
    saved = []
    for f in files:
        dest = os.path.join(RESUMES_DIR, os.path.basename(f.name))
        shutil.copy(f.name, dest)
        try:
            text = load_document(dest)
            name = os.path.splitext(os.path.basename(f.name))[0].replace("_", " ")
            _IDX.add(name, text, file_path=dest)
        except Exception:
            pass
        saved.append(os.path.basename(f.name))
    return f"Saved & indexed {len(saved)} file(s): {', '.join(saved)}", gr.update(choices=list_resumes())


def upload_jd(file):
    if not file:
        return "No file selected.", gr.update(choices=list_jds())
    dest = os.path.join(JDS_DIR, os.path.basename(file.name))
    shutil.copy(file.name, dest)
    name = os.path.splitext(os.path.basename(file.name))[0]
    return f"Saved JD: {name}", gr.update(choices=list_jds())


def upload_resumes_manual(files):
    """Manual mode: upload files and add to index, return status only."""
    if not files:
        return "No files selected."
    saved = []
    for f in files:
        dest = os.path.join(RESUMES_DIR, os.path.basename(f.name))
        shutil.copy(f.name, dest)
        try:
            text = load_document(dest)
            name = os.path.splitext(os.path.basename(f.name))[0].replace("_", " ")
            _IDX.add(name, text, file_path=dest)
        except Exception:
            pass
        saved.append(os.path.basename(f.name))
    return f"Saved & indexed {len(saved)} resume(s): {', '.join(saved)}"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation_tab(alpha, beta):
    try:
        from eval.synthetic_data import SYNTHETIC_RESUMES
        resumes = [(r["name"].replace(".txt", "").replace("_", " "), r["text"])
                   for r in SYNTHETIC_RESUMES]
        results = rank_resumes(SAMPLE_JD, resumes, alpha=alpha, beta=beta)
        results = enrich_results(results, jd_title=JD_TITLE)
        eval_out = run_evaluation(results, GROUND_TRUTH)

        df = eval_out["comparison_df"].rename(columns={
            "Resume": "Candidate",
            "GT Label": "Human Label (0/0.5/1)",
            "GT Category": "Human Category",
        })

        metrics_md = f"""
**What this measures** — we scored all 10 synthetic resumes against the Senior ML Engineer JD,
then checked whether our ranking agrees with how a human recruiter labelled them.

| Metric | Score | Target | Meaning |
|--------|-------|--------|---------|
| Spearman ρ | **{eval_out['spearman_rho']:.3f}** | > 0.70 | Rank order correlation with human labels |
| Precision@3 | **{eval_out['precision_at_3']:.3f}** | > 0.67 | Fraction of top-3 that are Good Matches |
| Precision@5 | **{eval_out['precision_at_5']:.3f}** | > 0.60 | Fraction of top-5 that are Good Matches |
| nDCG@3 | **{eval_out['ndcg_at_3']:.3f}** | > 0.80 | Ranking quality at top-3 (position-weighted) |
| nDCG@5 | **{eval_out['ndcg_at_5']:.3f}** | > 0.75 | Ranking quality at top-5 (position-weighted) |

✅ = model score within 0.35 of human label &nbsp;·&nbsp; ❌ = significant disagreement
"""
        return df, metrics_md, gr.update(visible=True)
    except Exception as e:
        return None, f"Error: {e}", gr.update(visible=False)


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global ── */
body, .gradio-container {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
    background: #f4f4f2 !important;
    color: #1e1e1e !important;
}
.gradio-container { padding: 0 !important; }
footer { display: none !important; }

/* ── Header ── */
.sc-header {
    display: flex;
    align-items: center;
    padding: 20px 40px 16px 40px;
    background: #ffffff;
    border-bottom: 1px solid #e2e2e0;
}
.sc-logo { display: flex; align-items: center; gap: 12px; }
.sc-logo-mark {
    width: 32px; height: 32px;
    background: #1e1e1e;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.sc-logo-mark svg { display: block; }
.sc-logo-text h1 {
    font-size: 15px !important; font-weight: 700 !important;
    color: #1e1e1e !important; margin: 0 !important; padding: 0 !important;
    line-height: 1.2 !important; letter-spacing: -0.2px !important;
}
.sc-logo-text p {
    font-size: 11px !important; color: #888886 !important;
    margin: 0 !important; padding: 0 !important;
}

/* ── Tabs ── */
.tabs > .tab-nav {
    background: #ffffff !important;
    border-bottom: 1px solid #e2e2e0 !important;
    padding: 0 40px !important; gap: 0 !important;
}
.tabs > .tab-nav > button {
    font-size: 13px !important; font-weight: 500 !important;
    color: #888886 !important; background: transparent !important;
    border: none !important; border-bottom: 2px solid transparent !important;
    border-radius: 0 !important; padding: 11px 18px !important;
    transition: color 0.15s, border-color 0.15s !important;
}
.tabs > .tab-nav > button:hover { color: #1e1e1e !important; }
.tabs > .tab-nav > button.selected {
    color: #1e1e1e !important; font-weight: 600 !important;
    border-bottom: 2px solid #6b6b69 !important;
    background: transparent !important;
}
.tabitem { padding: 24px 40px 40px 40px !important; background: #f4f4f2 !important; }

/* ── Labels ── */
.sc-label {
    font-size: 10px !important; font-weight: 600 !important;
    letter-spacing: 1.4px !important; text-transform: uppercase !important;
    color: #888886 !important; margin: 0 0 8px 0 !important; display: block !important;
}

/* ── Cards ── */
.upload-panel {
    background: #ffffff !important; border: 1px solid #e2e2e0 !important;
    border-radius: 12px !important; padding: 16px 18px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
}
.mode-pill {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.5px;
    background: #f0f0ee; color: #6b6b69; margin-bottom: 10px;
}

/* ── Dropdowns / Selects ── */
.gradio-dropdown select, select {
    background: #f9f9f7 !important; border: 1px solid #e2e2e0 !important;
    border-radius: 8px !important; color: #1e1e1e !important;
    font-size: 13px !important; padding: 8px 12px !important;
    font-family: inherit !important;
}
.gradio-dropdown select:focus, select:focus {
    border-color: #6b6b69 !important; outline: none !important;
    box-shadow: 0 0 0 3px rgba(107,107,105,0.12) !important;
}

/* ── File upload ── */
.gradio-file, [data-testid="file"] {
    background: #f9f9f7 !important; border: 1.5px dashed #d0d0ce !important;
    border-radius: 8px !important; color: #888886 !important; min-height: 58px !important;
}
.gradio-file:hover, [data-testid="file"]:hover {
    border-color: #6b6b69 !important; background: #f4f4f2 !important;
}

/* ── Textboxes ── */
textarea, .gradio-textbox textarea {
    background: #f9f9f7 !important; border: 1px solid #e2e2e0 !important;
    border-radius: 8px !important; color: #1e1e1e !important;
    font-size: 12.5px !important; font-family: inherit !important;
    resize: vertical !important; line-height: 1.55 !important;
}
textarea:focus {
    border-color: #6b6b69 !important; outline: none !important;
    box-shadow: 0 0 0 3px rgba(107,107,105,0.12) !important;
}
label span, .gradio-textbox label span, .gradio-file label span,
.gradio-dropdown label span {
    font-size: 10.5px !important; font-weight: 600 !important;
    color: #888886 !important; text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}

/* ── Buttons ── */
.gr-button-primary, button.primary {
    background: #1e1e1e !important; color: #f4f4f2 !important;
    border: none !important; border-radius: 8px !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 10px 22px !important; letter-spacing: 0.1px !important;
    transition: background 0.15s, transform 0.1s !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.14) !important;
}
.gr-button-primary:hover, button.primary:hover {
    background: #333331 !important; transform: translateY(-1px) !important;
}
button.secondary {
    background: #ffffff !important; color: #1e1e1e !important;
    border: 1px solid #d0d0ce !important; border-radius: 8px !important;
    font-size: 13px !important; font-weight: 500 !important;
    padding: 9px 18px !important; transition: background 0.15s, border-color 0.15s !important;
}
button.secondary:hover {
    background: #f4f4f2 !important; border-color: #6b6b69 !important;
}

/* ── Sliders ── */
input[type=range] { accent-color: #6b6b69 !important; }
.gradio-slider { margin-bottom: 2px !important; }
.gradio-slider label span { color: #888886 !important; font-size: 11px !important; }

/* ── Status bar ── */
.status-bar {
    background: #ffffff; border: 1px solid #e2e2e0;
    border-left: 3px solid #6b6b69; border-radius: 8px;
    padding: 10px 16px; font-size: 12.5px; color: #4a4a48; margin: 12px 0;
}

/* ── DataFrames ── */
.gradio-dataframe table {
    background: #ffffff !important; border-radius: 10px !important;
    overflow: hidden !important; border: 1px solid #e2e2e0 !important;
}
.gradio-dataframe th {
    background: #f9f9f7 !important; color: #888886 !important;
    font-size: 10.5px !important; font-weight: 600 !important;
    text-transform: uppercase !important; letter-spacing: 0.9px !important;
    border-bottom: 1px solid #e2e2e0 !important; padding: 10px 14px !important;
}
.gradio-dataframe td {
    background: #ffffff !important; color: #1e1e1e !important;
    font-size: 13px !important; border-bottom: 1px solid #f0f0ee !important;
    padding: 10px 14px !important;
}
.gradio-dataframe tr:hover td { background: #f9f9f7 !important; }

/* ── Markdown ── */
.gradio-markdown { color: #3a3a38 !important; font-size: 13.5px !important; line-height: 1.75 !important; }
.gradio-markdown h2 { color: #1e1e1e !important; font-size: 16px !important; font-weight: 600 !important; margin-top: 0 !important; margin-bottom: 12px !important; }
.gradio-markdown h3 { color: #1e1e1e !important; font-size: 14px !important; font-weight: 600 !important; margin-top: 20px !important; margin-bottom: 6px !important; }
.gradio-markdown table { width: 100% !important; border-collapse: collapse !important; border: 1px solid #e2e2e0 !important; }
.gradio-markdown th { background: #f9f9f7 !important; color: #888886 !important; font-size: 10.5px !important; text-transform: uppercase !important; letter-spacing: 0.8px !important; padding: 9px 13px !important; border: 1px solid #e2e2e0 !important; }
.gradio-markdown td { color: #3a3a38 !important; padding: 9px 13px !important; border: 1px solid #e2e2e0 !important; font-size: 13px !important; }
.gradio-markdown code { background: #ebebea !important; color: #3a3a38 !important; border-radius: 4px !important; padding: 2px 6px !important; font-size: 12px !important; }
.gradio-markdown pre { background: #f9f9f7 !important; border: 1px solid #e2e2e0 !important; border-radius: 8px !important; padding: 14px !important; }
.gradio-markdown strong { color: #1e1e1e !important; }
hr { border-color: #e2e2e0 !important; margin: 20px 0 !important; }
.gradio-accordion { background: #ffffff !important; border: 1px solid #e2e2e0 !important; border-radius: 10px !important; }
"""


# ---------------------------------------------------------------------------
# Architecture / Workflow content
# ---------------------------------------------------------------------------

WORKFLOW_MD = """
## User Workflow

```
HR selects a Job Description (Auto) or pastes text (Manual)
          │
          ▼
System scores all resumes in the resumes/ folder
          │
          ▼
Each resume embedded via Gemini (gemini-embedding-001, 3072-dim)
Embeddings cached to disk — warm runs skip all API calls
          │
          ▼
Dual scoring:
  ├── Semantic similarity  (65%)  — JD vs resume cosine similarity
  └── Skill Jaccard        (35%)  — exact skill token overlap
          │
          ▼
Candidate Rankings table (best match first)
```

## Adding New Resumes or JDs

| Action | How |
|--------|-----|
| Add a resume | Upload file (PDF/DOCX/TXT) via the **Match** tab — saved to `resumes/` and indexed immediately |
| Add a JD | Upload file or paste text directly in Manual mode |
| Remove a file | Delete from `resumes/` or `jds/` folder directly |
"""

ARCH_MD = """
## Technical Architecture

```
  INPUT              PREPROCESSING            SCORING               OUTPUT
  ─────              ─────────────            ───────               ──────
  JD (file/paste) →  Section Extract      →   embed_text()      →   Ranked Table
  Resumes (folder)→  Skill Normalise      →   embed_batch()     →   Score Details
  PDF/DOCX/TXT    →  Boilerplate Remove   →   Skill Jaccard     →   Status
                                          →   α·sem + β·skill
```

## Scoring Formula

```
Final Score  =  α × Semantic_Score  +  β × Skill_Jaccard
Default         0.65                    0.35
```

**Semantic Score** — Cosine similarity between JD (`RETRIEVAL_QUERY`) and resume
(`RETRIEVAL_DOCUMENT`) embeddings via `gemini-embedding-001` (3072-dim).
Section-weighted concatenation: Skills → Experience → Summary → Education.

**Skill Jaccard** — `|intersection| / |union|` of extracted skill token sets.
Prevents vocabulary-rich-but-skill-thin resumes from ranking artificially high.

## Embedding Model

| Property | Value |
|----------|-------|
| Model | gemini-embedding-001 |
| Dimensions | 3072 |
| Task type | Asymmetric (RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT) |
| Caching | Disk cache (.cache/embeddings/) — warm runs: 0 API calls |

## Known Limitations & Roadmap

| Limitation | Production Fix |
|------------|----------------|
| No years-of-experience per skill | NER-based YoE extraction |
| Skill synonym coverage is hand-coded | O*NET occupational ontology |
| No bias / fairness audit | Demographic parity checks in CI |
| Complex multi-column PDFs | OCR fallback (pytesseract) |
"""


# ---------------------------------------------------------------------------
# Build app
# ---------------------------------------------------------------------------

def build_app():
    with gr.Blocks(title="Single Circle", css=CSS) as app:

        # ── Header ────────────────────────────────────────────────────────
        gr.HTML("""
        <div class="sc-header">
          <div class="sc-logo">
            <div class="sc-logo-mark">
              <svg width="15" height="15" viewBox="0 0 15 15" fill="none">
                <circle cx="7.5" cy="7.5" r="5.2" stroke="#f4f4f2" stroke-width="1.3" fill="none"/>
                <circle cx="7.5" cy="7.5" r="1.9" fill="#f4f4f2"/>
              </svg>
            </div>
            <div class="sc-logo-text">
              <h1>Single Circle</h1>
              <p>Unified intelligence for better hires</p>
            </div>
          </div>
        </div>
        """)

        with gr.Tabs(elem_classes="tabs"):

            # ── Tab 1: Match ───────────────────────────────────────────────
            with gr.Tab("Match", elem_classes="tabitem"):

                # Scoring weights + run button
                with gr.Row(equal_height=True):
                    alpha_slider = gr.Slider(0.1, 0.9, value=0.65, step=0.05,
                                             label="α  Semantic weight", scale=2)
                    beta_slider  = gr.Slider(0.1, 0.9, value=0.35, step=0.05,
                                             label="β  Skill weight", scale=2)

                # Mode toggle
                mode_radio = gr.Radio(
                    choices=["Auto — select from saved JDs", "Manual — paste or type JD"],
                    value="Auto — select from saved JDs",
                    label="JD Input Mode",
                )

                # ── AUTO mode panel ────────────────────────────────────────
                with gr.Column(visible=True) as auto_panel:
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3, elem_classes="upload-panel"):
                            gr.HTML('<span class="sc-label">Select Job Description</span>')
                            jd_dropdown = gr.Dropdown(
                                choices=list_jds(),
                                value=list_jds()[0] if list_jds() else None,
                                label="Job Description",
                                interactive=True,
                            )
                            gr.HTML('<span class="sc-label" style="margin-top:14px;display:block">Upload New JD</span>')
                            jd_upload_file = gr.File(
                                label="Drop a JD file here (PDF · DOCX · TXT)",
                                file_types=[".pdf", ".docx", ".txt"],
                                height=60,
                            )
                            jd_upload_status = gr.Markdown(visible=True, value="")

                        with gr.Column(scale=3, elem_classes="upload-panel"):
                            gr.HTML('<span class="sc-label">Resume Pool</span>')
                            resume_list = gr.Dropdown(
                                choices=list_resumes(),
                                value=None,
                                label=f"Resumes in pool ({len(list_resumes())} loaded)",
                                interactive=False,
                                multiselect=True,
                            )
                            gr.HTML('<span class="sc-label" style="margin-top:14px;display:block">Upload New Resumes</span>')
                            resume_upload_files = gr.File(
                                label="Drop resume files here — PDF · DOCX · TXT · multiple OK",
                                file_types=[".pdf", ".docx", ".txt"],
                                file_count="multiple",
                                height=60,
                            )
                            resume_upload_status = gr.Markdown(visible=True, value="")

                    auto_run_btn = gr.Button("Match Candidates →", variant="primary")

                # ── MANUAL mode panel ──────────────────────────────────────
                with gr.Column(visible=False) as manual_panel:
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3, elem_classes="upload-panel"):
                            gr.HTML('<span class="sc-label">Job Description Text</span>')
                            jd_paste_box = gr.Textbox(
                                label="Paste or type the full JD here",
                                placeholder="Paste job description text...\n\nYou can copy from any source — email, Word doc, website, etc.",
                                lines=14,
                            )

                        with gr.Column(scale=3, elem_classes="upload-panel"):
                            gr.HTML('<span class="sc-label">Resume Pool</span>')
                            gr.Markdown(
                                f"**{_IDX.size} resumes indexed** — all resumes in the `resumes/` folder are scored automatically.",
                                elem_classes="info-panel",
                            )
                            gr.HTML('<span class="sc-label" style="margin-top:14px;display:block">Upload Additional Resumes</span>')
                            manual_resume_upload = gr.File(
                                label="Drop resume files here — PDF · DOCX · TXT · multiple OK",
                                file_types=[".pdf", ".docx", ".txt"],
                                file_count="multiple",
                                height=60,
                            )
                            manual_upload_status = gr.Markdown(visible=True, value="")

                    manual_run_btn = gr.Button("Match Candidates →", variant="primary")

                # ── Mode toggle logic ──────────────────────────────────────
                def switch_mode(mode):
                    is_auto = mode.startswith("Auto")
                    return gr.update(visible=is_auto), gr.update(visible=not is_auto)

                mode_radio.change(
                    fn=switch_mode,
                    inputs=[mode_radio],
                    outputs=[auto_panel, manual_panel],
                )

                # ── Wire uploads ───────────────────────────────────────────
                jd_upload_file.change(
                    fn=upload_jd,
                    inputs=[jd_upload_file],
                    outputs=[jd_upload_status, jd_dropdown],
                )
                resume_upload_files.change(
                    fn=upload_resumes,
                    inputs=[resume_upload_files],
                    outputs=[resume_upload_status, resume_list],
                )
                manual_resume_upload.change(
                    fn=upload_resumes_manual,
                    inputs=[manual_resume_upload],
                    outputs=[manual_upload_status],
                )

                # ── Shared results area ────────────────────────────────────
                status_out = gr.Markdown(
                    value="Select a JD (Auto) or paste one (Manual), then click **Match Candidates**.",
                    elem_classes="status-bar",
                )

                with gr.Column(visible=False) as results_section:
                    gr.HTML('<span class="sc-label" style="display:block;margin:20px 0 8px">Candidate Rankings</span>')
                    results_table = gr.DataFrame(interactive=False)

                auto_run_btn.click(
                    fn=run_matching_auto,
                    inputs=[jd_dropdown, alpha_slider, beta_slider],
                    outputs=[results_table, status_out, results_section],
                )
                manual_run_btn.click(
                    fn=run_matching_manual,
                    inputs=[jd_paste_box, alpha_slider, beta_slider],
                    outputs=[results_table, status_out, results_section],
                )

            # ── Tab 2: Evaluation ──────────────────────────────────────────
            with gr.Tab("Evaluation", elem_classes="tabitem"):

                gr.Markdown("""
## Benchmark — does the engine agree with a human recruiter?

We have **10 synthetic resumes** pre-labelled by a human as *Good Match (1.0)*, *Partial Match (0.5)*, or *Poor Match (0.0)* against a Senior ML Engineer JD.
When you run the benchmark, the engine scores all 10 and we compare its ranking to those human labels row-by-row, then compute aggregate quality metrics.
                """)

                with gr.Row():
                    eval_alpha = gr.Slider(0.1, 0.9, value=0.65, step=0.05,
                                           label="α  Semantic weight", scale=2)
                    eval_beta  = gr.Slider(0.1, 0.9, value=0.35, step=0.05,
                                           label="β  Skill weight", scale=2)
                    eval_btn   = gr.Button("Run Benchmark →", variant="primary", scale=1)

                with gr.Column(visible=False) as eval_results_section:
                    gr.HTML('<span class="sc-label" style="display:block;margin:20px 0 8px">Model vs Human — Row by Row</span>')
                    eval_table = gr.DataFrame(interactive=False)
                    gr.HTML('<span class="sc-label" style="display:block;margin:20px 0 8px">Aggregate Metrics</span>')
                    eval_metrics = gr.Markdown()

                eval_btn.click(
                    fn=run_evaluation_tab,
                    inputs=[eval_alpha, eval_beta],
                    outputs=[eval_table, eval_metrics, eval_results_section],
                )

            # ── Tab 3: How It Works ────────────────────────────────────────
            with gr.Tab("How It Works", elem_classes="tabitem"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown(WORKFLOW_MD)
                    with gr.Column(scale=1):
                        gr.Markdown(ARCH_MD)

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)
