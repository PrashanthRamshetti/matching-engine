"""
preprocessor.py
---------------
Handles all document ingestion and text preparation.
Supports PDF, DOCX, and plain text inputs.
Extracts structured sections (Skills, Experience, Education) for targeted scoring.
"""

import re
import string
import pdfplumber
import docx
from pathlib import Path


# ---------------------------------------------------------------------------
# Section header patterns — covers most resume formats
# ---------------------------------------------------------------------------
SECTION_PATTERNS = {
    "skills": re.compile(
        r"(technical\s+skills?|skills?|core\s+competencies|technologies|tools|stack)",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"(work\s+experience|experience|employment|professional\s+background|career)",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"(education|academic|qualifications|degrees?)",
        re.IGNORECASE,
    ),
    "summary": re.compile(
        r"(summary|profile|objective|about\s+me|overview)",
        re.IGNORECASE,
    ),
}

# ---------------------------------------------------------------------------
# Skill synonym normalisation map — expands as needed
# ---------------------------------------------------------------------------
SKILL_SYNONYMS = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    "pt": "pytorch",
    "pg": "postgresql",
    "es": "elasticsearch",
    "llm": "large language models",
    "genai": "generative ai",
    "rag": "retrieval augmented generation",
}

# Boilerplate phrases to strip from resumes before scoring
BOILERPLATE_PHRASES = [
    "references available on request",
    "references available upon request",
    "curriculum vitae",
    "page \\d+ of \\d+",
    "confidential",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_document(file_path: str) -> str:
    """
    Load a resume or JD from PDF, DOCX, or TXT.
    Returns raw extracted text as a single string.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path)
    elif suffix in (".docx", ".doc"):
        return _extract_docx(path)
    elif suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use PDF, DOCX, or TXT.")


def preprocess_text(raw_text: str) -> str:
    """
    Clean raw text:
      - Lowercase
      - Remove boilerplate
      - Collapse excess whitespace
      - Strip non-printable characters
    """
    text = raw_text.lower()

    # Remove boilerplate
    for phrase in BOILERPLATE_PHRASES:
        text = re.sub(phrase, "", text, flags=re.IGNORECASE)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Remove phone numbers
    text = re.sub(r"[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]", "", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def extract_sections(raw_text: str) -> dict:
    """
    Split resume text into labelled sections.
    Falls back to returning the full text under 'full' if no headers found.

    Returns dict with keys: summary, skills, experience, education, full
    """
    lines = raw_text.split("\n")
    sections = {key: [] for key in SECTION_PATTERNS}
    sections["other"] = []
    current_section = "other"

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Check if this line is a section header
        matched = False
        for section_name, pattern in SECTION_PATTERNS.items():
            # A header line is short and matches a pattern
            if len(stripped) < 60 and pattern.search(stripped):
                current_section = section_name
                matched = True
                break

        if not matched:
            sections[current_section].append(stripped)

    # Convert lists to strings
    result = {k: " ".join(v) for k, v in sections.items()}
    result["full"] = preprocess_text(raw_text)
    return result


def extract_skills_raw(text: str) -> set:
    """
    Lightweight skill extraction using keyword matching + normalisation.
    Returns a set of normalised skill tokens.

    In production this would use a fine-tuned NER model (e.g. spaCy with
    a custom skills component or GLiNER), but this approach is dependency-light
    and fully explainable to a TL audience.
    """
    # Common tech skills vocabulary — extend for each domain
    SKILL_VOCAB = {
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
        "sql", "nosql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
        "pytorch", "tensorflow", "scikit-learn", "keras", "hugging face",
        "langchain", "llamaindex", "openai", "anthropic", "gemini",
        "machine learning", "deep learning", "natural language processing",
        "computer vision", "reinforcement learning",
        "large language models", "generative ai", "retrieval augmented generation",
        "transformers", "bert", "gpt", "llama", "mistral",
        "docker", "kubernetes", "aws", "gcp", "azure", "terraform",
        "fastapi", "flask", "django", "react", "node",
        "spark", "kafka", "airflow", "dbt", "mlflow",
        "vector database", "pinecone", "weaviate", "chroma", "faiss",
        "rag", "fine-tuning", "prompt engineering", "embeddings",
        "agile", "scrum", "product management", "data engineering",
    }

    text_lower = text.lower()

    # Apply synonym normalisation
    for abbrev, full in SKILL_SYNONYMS.items():
        text_lower = re.sub(r"\b" + abbrev + r"\b", full, text_lower)

    found = set()
    for skill in SKILL_VOCAB:
        if skill in text_lower:
            found.add(skill)

    return found


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_pdf(path: Path) -> str:
    """Extract all text from a PDF using pdfplumber (handles multi-column layouts better than PyPDF2)."""
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n".join(pages)


def _extract_docx(path: Path) -> str:
    """Extract text from a DOCX file preserving paragraph breaks."""
    doc = docx.Document(path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    return "\n".join(paragraphs)
