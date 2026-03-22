"""
scorer.py
---------
Dual-layer scoring engine:
  1. Semantic Score  — section-weighted embedding cosine similarity
  2. Skill Overlap Score — Jaccard similarity on extracted skill sets

Final score = α * semantic + β * skill_overlap
where α=0.65, β=0.35 by default (tunable).

Two usage modes:
  - ResumeIndex (used by app.py): build index once at startup, rank many times fast
  - rank_resumes() (used by eval/notebooks): stateless, re-embeds every call
"""

import os
import numpy as np
from dataclasses import dataclass

from matcher.preprocessor import (
    load_document,
    preprocess_text,
    extract_sections,
    extract_skills_raw,
)
from matcher.embedder import (
    embed_text,
    embed_batch,
    semantic_similarity,
    EMBEDDING_DIM,
)


# ---------------------------------------------------------------------------
# Result dataclass — clean interface for the UI and agent layers
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    resume_name: str
    final_score: float          # 0.0 – 1.0, the headline number
    semantic_score: float       # sub-score from embedding similarity
    skill_score: float          # sub-score from skill Jaccard
    matched_skills: list        # skills present in both JD and resume
    missing_skills: list        # JD skills not found in resume
    extra_skills: list          # resume skills not required by JD
    rationale: str = ""         # filled in by explainer or agent layer

    def to_dict(self) -> dict:
        return {
            "Resume": self.resume_name,
            "Final Score": round(self.final_score, 3),
            "Semantic Score": round(self.semantic_score, 3),
            "Skill Score": round(self.skill_score, 3),
            "Matched Skills": ", ".join(sorted(self.matched_skills)) or "—",
            "Missing Skills": ", ".join(sorted(self.missing_skills)) or "—",
            "Rationale": self.rationale,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def skill_jaccard(jd_skills: set, resume_skills: set) -> tuple:
    if not jd_skills and not resume_skills:
        return 0.0, [], [], []
    intersection = jd_skills & resume_skills
    union        = jd_skills | resume_skills
    jaccard      = len(intersection) / len(union) if union else 0.0
    return float(jaccard), list(intersection), list(jd_skills - resume_skills), list(resume_skills - jd_skills)


def _section_text(sections: dict) -> str:
    """Concatenate sections in priority order for a single embed call."""
    priority = ["skills", "experience", "summary", "education", "full"]
    parts, seen = [], set()
    for key in priority:
        text = sections.get(key, "").strip()
        if text and text not in seen:
            parts.append(text)
            seen.add(text)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# JD / Resume parsers (used by stateless rank_resumes)
# ---------------------------------------------------------------------------

def parse_jd(jd_text: str) -> dict:
    clean    = preprocess_text(jd_text)
    sections = extract_sections(jd_text)
    skills   = extract_skills_raw(clean)
    # Single API call: concatenate sections in priority order
    embedding = embed_text(_section_text(sections) or clean, task_type="RETRIEVAL_QUERY")
    return {"clean_text": clean, "sections": sections, "required_skills": skills, "embedding": embedding}


def parse_resume(resume_text: str, name: str = "resume") -> dict:
    clean    = preprocess_text(resume_text)
    sections = extract_sections(resume_text)
    skills   = extract_skills_raw(clean)
    # Single API call: concatenate sections in priority order
    embedding = embed_text(_section_text(sections) or clean, task_type="RETRIEVAL_DOCUMENT")
    return {"name": name, "clean_text": clean, "sections": sections, "skills": skills, "embedding": embedding}


def score_single_resume(jd_parsed: dict, resume_parsed: dict, alpha: float = 0.65, beta: float = 0.35) -> MatchResult:
    sem_score = semantic_similarity(jd_parsed["embedding"], resume_parsed["embedding"])
    jac_score, matched, missing, extra = skill_jaccard(jd_parsed["required_skills"], resume_parsed["skills"])
    final = alpha * sem_score + beta * jac_score
    return MatchResult(
        resume_name    = resume_parsed["name"],
        final_score    = round(final, 4),
        semantic_score = round(sem_score, 4),
        skill_score    = round(jac_score, 4),
        matched_skills = matched,
        missing_skills = missing,
        extra_skills   = extra,
    )


# ---------------------------------------------------------------------------
# In-memory Resume Index — build once, rank many times (used by app.py)
# ---------------------------------------------------------------------------

class ResumeIndex:
    """
    Pre-computes and caches embeddings for all resumes in a folder.
    Build once at startup; each rank() call only embeds the JD (1 API call).
    New uploads handled via .add() without full rebuild.
    """

    def __init__(self):
        self._names:       list  = []
        self._skills:      list  = []
        self._matrix:      np.ndarray = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self._file_mtimes: dict  = {}

    def build(self, resumes_dir: str) -> int:
        """
        Index all resume files in resumes_dir. Skips unchanged files (mtime check).
        Returns number of newly embedded resumes.
        """
        files = sorted(
            f for f in os.listdir(resumes_dir)
            if f.endswith((".txt", ".pdf", ".docx"))
        )

        new_names, new_skills, new_texts, new_paths = [], [], [], []

        for fname in files:
            path  = os.path.join(resumes_dir, fname)
            mtime = os.path.getmtime(path)
            name  = os.path.splitext(fname)[0].replace("_", " ")

            # Already indexed and unchanged — reuse
            if path in self._file_mtimes and self._file_mtimes[path] == mtime:
                idx = self._names.index(name) if name in self._names else -1
                if idx >= 0:
                    new_names.append(self._names[idx])
                    new_skills.append(self._skills[idx])
                    new_texts.append(None)  # sentinel — already embedded
                    new_paths.append(path)
                    continue

            try:
                raw    = load_document(path)
                clean  = preprocess_text(raw)
                secs   = extract_sections(raw)
                skills = extract_skills_raw(clean)
                text   = _section_text(secs) or clean
            except Exception:
                text, skills = "", set()

            new_names.append(name)
            new_skills.append(skills)
            new_texts.append(text)
            new_paths.append(path)

        # Batch-embed only new/changed resumes
        to_embed_idx   = [i for i, t in enumerate(new_texts) if t is not None]
        to_embed_texts = [new_texts[i] for i in to_embed_idx]

        new_matrix = np.zeros((len(new_names), EMBEDDING_DIM), dtype=np.float32)

        # Copy existing embeddings for unchanged files
        for i, t in enumerate(new_texts):
            if t is None:
                name = new_names[i]
                old_idx = self._names.index(name) if name in self._names else -1
                if old_idx >= 0:
                    new_matrix[i] = self._matrix[old_idx]

        if to_embed_texts:
            batch = embed_batch(to_embed_texts, task_type="RETRIEVAL_DOCUMENT")
            for row, orig_i in enumerate(to_embed_idx):
                new_matrix[orig_i] = batch[row]

        self._names       = new_names
        self._skills      = new_skills
        self._matrix      = new_matrix
        self._file_mtimes = {p: os.path.getmtime(p) for p in new_paths}

        return len(to_embed_texts)

    def add(self, name: str, text: str, file_path: str = None) -> None:
        """Add a single new resume to the live index without rebuilding."""
        clean    = preprocess_text(text)
        secs     = extract_sections(text)
        skills   = extract_skills_raw(clean)
        combined = _section_text(secs) or clean
        vec      = embed_text(combined, task_type="RETRIEVAL_DOCUMENT")

        if name in self._names:
            idx = self._names.index(name)
            self._skills[idx] = skills
            self._matrix[idx] = vec
        else:
            self._names.append(name)
            self._skills.append(skills)
            self._matrix = (
                np.vstack([self._matrix, vec.reshape(1, -1)])
                if self._matrix.shape[0] > 0
                else vec.reshape(1, -1)
            )

        if file_path:
            self._file_mtimes[file_path] = os.path.getmtime(file_path)

    def rank(self, jd_text: str, alpha: float = 0.65, beta: float = 0.35) -> list:
        """
        Embed the JD (1 API call, cached), then score all resumes via
        dot-product on the in-memory matrix. Returns sorted MatchResult list.
        """
        if not self._names:
            return []

        jd_clean    = preprocess_text(jd_text)
        jd_secs     = extract_sections(jd_text)
        jd_skills   = extract_skills_raw(jd_clean)
        jd_combined = _section_text(jd_secs) or jd_clean
        jd_vec      = embed_text(jd_combined, task_type="RETRIEVAL_QUERY")

        # Both matrices are L2-normalised → dot product == cosine similarity
        scores = self._matrix @ jd_vec  # shape (N,)

        results = []
        for i, name in enumerate(self._names):
            sem   = float(np.clip(scores[i], 0.0, 1.0))
            jac, matched, missing, extra = skill_jaccard(jd_skills, self._skills[i])
            final = alpha * sem + beta * jac
            results.append(MatchResult(
                resume_name    = name,
                final_score    = round(final, 4),
                semantic_score = round(sem, 4),
                skill_score    = round(jac, 4),
                matched_skills = matched,
                missing_skills = missing,
                extra_skills   = extra,
            ))

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results

    @property
    def size(self) -> int:
        return len(self._names)


# ---------------------------------------------------------------------------
# Module-level singleton — shared across all Gradio requests
# ---------------------------------------------------------------------------

_INDEX = ResumeIndex()


def get_index() -> ResumeIndex:
    return _INDEX


# ---------------------------------------------------------------------------
# Stateless helper — for eval/notebook use (re-embeds every call)
# ---------------------------------------------------------------------------

def rank_resumes(
    jd_text: str,
    resumes: list,   # list of (name, text) tuples
    alpha: float = 0.65,
    beta: float = 0.35,
) -> list:
    jd_parsed = parse_jd(jd_text)
    results = []
    for name, text in resumes:
        resume_parsed = parse_resume(text, name=name)
        result = score_single_resume(jd_parsed, resume_parsed, alpha=alpha, beta=beta)
        results.append(result)
    results.sort(key=lambda r: r.final_score, reverse=True)
    return results
