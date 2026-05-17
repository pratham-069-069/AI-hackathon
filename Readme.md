# Automated Resume Ranking Framework — Project Roadmap

## Problem Statement
Build an automated resume ranking system that accepts resumes in PDF or DOCX format
(free-format, no fixed template) and ranks them against a given Job Description (JD).

---

## Architecture Overview
Resume (PDF/DOCX) → Text Extraction → LLM Parsing → Structured JSON
↓
JD Input (text) ————————————————————————————→ Section-Level Embedding
↓
Weighted Composite Scoring
↓
Ranked Output

---

## Tech Stack

| Layer | Tool |
|---|---|
| Resume text extraction | `pdfplumber` (PDF), `python-docx` (DOCX) |
| LLM parsing | Gemini-flash-1.5 api |
| Structured output enforcement | `Pydantic` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Similarity scoring | `scikit-learn` cosine_similarity |
| Optional reranker | `BAAI/bge-reranker-large` (top 10 only) |
| UI | `Streamlit` |

---

## Phase 1 — File Ingestion & Text Extraction

### Goal
Accept PDF or DOCX resume files and extract raw text without scrambling layout.

### Key Problem
Multi-column resume layouts get mixed up by default extractors.
`pdfplumber` handles layout better than `PyMuPDF` for free-format resumes.

### Implementation
- Accept file via Streamlit file uploader (PDF or DOCX)
- If PDF: use `pdfplumber` to extract text page by page
- If DOCX: use `python-docx` to extract paragraphs and tables
- Concatenate all extracted text into a single raw string per resume
- No preprocessing or cleaning at this stage — pass raw to Phase 2

```python
# PDF extraction
import pdfplumber
def extract_pdf(file) -> str:
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

# DOCX extraction
from docx import Document
def extract_docx(file) -> str:
    doc = Document(file)
    return "\n".join([para.text for para in doc.paragraphs])
```

---

## Phase 2 — LLM-Based Structured Parsing

### Goal
Convert raw resume text into a clean, structured JSON object using an LLM.
Avoids writing fragile NER rules or regex patterns for free-format resumes.

### Key Problem
Generic spaCy NER cannot reliably extract skills, titles, and experience
from arbitrary resume formats in hackathon time.

### Pydantic Schema

```python
from pydantic import BaseModel
from typing import List, Optional

class Skill(BaseModel):
    name: str
    context: Optional[str]  # e.g. "used in production backend"
    years: Optional[float]

class Experience(BaseModel):
    title: str
    company: Optional[str]
    duration_years: Optional[float]
    responsibilities: str  # brief summary

class ResumeSchema(BaseModel):
    name: str
    skills: List[Skill]
    total_years_experience: float
    education_level: str         # e.g. "Bachelor's", "Master's", "PhD"
    education_field: Optional[str]
    experiences: List[Experience]
```



### Notes
- Set temperature to 0.1 for deterministic structured output
- Wrap in try/except — fallback to empty schema if parsing fails
- Add retry logic for rate limits (GEmini free tier: ~30 req/min)

---

## Phase 3 — JD Parsing

### Goal
Parse the Job Description into the same structured format so comparison
is apples-to-apples.

### JD Schema

```python
class JDSchema(BaseModel):
    required_skills: List[str]
    preferred_skills: List[str]
    min_years_experience: float
    required_education_level: str    # e.g. "Bachelor's"
    required_education_field: Optional[str]
    role_responsibilities: str       # full summary of what the role does
```

### Implementation
- Same Gemini API call, different prompt and schema
- JD text can be pasted directly into Streamlit text area
- Parse once per session, reuse for all resumes

---

## Phase 4 — Section-Level Embedding & Scoring

### Goal
Score each resume against the JD section by section.
Avoids embedding dilution caused by whole-document cosine similarity.

### Embedding Setup

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text: str):
    return model.encode(text, normalize_embeddings=True)
```

### Composite Scoring Formula
Final Score = (Skills Score × 0.40)
+ (Role Score × 0.30)
+ (Experience Score × 0.20)
+ (Education Score × 0.10)

### Scoring Logic Per Section

**Skills Score (40%)**
- Embed JD required_skills as a joined string
- Embed candidate skills (name + context) as a joined string
- Cosine similarity between the two embeddings

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def skills_score(resume: dict, jd: dict) -> float:
    resume_skills = " ".join([s["name"] for s in resume["skills"]])
    jd_skills = " ".join(jd["required_skills"] + jd["preferred_skills"])
    sim = cosine_similarity([embed(resume_skills)], [embed(jd_skills)])
    return float(sim[0][0])
```

**Role Score (30%)**
- Embed JD role_responsibilities
- Embed all candidate experience responsibilities joined together
- Cosine similarity

**Experience Score (20%)**
- Ratio: min(candidate_years / jd_min_years, 1.0)
- Capped at 1.0 — more experience than required doesn't hurt but doesn't help

```python
def experience_score(resume: dict, jd: dict) -> float:
    candidate = resume["total_years_experience"]
    required = jd["min_years_experience"]
    if required == 0:
        return 1.0
    return min(candidate / required, 1.0)
```

**Education Score (10%)**
- Boolean check: does candidate's education_level meet or exceed requirement?
- Map education levels to integers for comparison

```python
EDUCATION_RANK = {"High School": 0, "Bachelor's": 1, "Master's": 2, "PhD": 3}

def education_score(resume: dict, jd: dict) -> float:
    candidate = EDUCATION_RANK.get(resume["education_level"], 0)
    required = EDUCATION_RANK.get(jd["required_education_level"], 0)
    return 1.0 if candidate >= required else 0.0
```

---

## Phase 5 — Ranking & Output

### Goal
Aggregate section scores into a final rank with explainability.

```python
def rank_resumes(resumes: list, jd: dict) -> list:
    results = []
    for resume in resumes:
        s = skills_score(resume, jd)
        r = role_score(resume, jd)
        e = experience_score(resume, jd)
        ed = education_score(resume, jd)
        final = (s * 0.40) + (r * 0.30) + (e * 0.20) + (ed * 0.10)
        results.append({
            "name": resume["name"],
            "final_score": round(final * 100, 2),
            "skills_score": round(s * 100, 2),
            "role_score": round(r * 100, 2),
            "experience_score": round(e * 100, 2),
            "education_score": round(ed * 100, 2),
        })
    return sorted(results, key=lambda x: x["final_score"], reverse=True)
```

### Output Table (Streamlit)
Show ranked candidates with score breakdown per section.
Highlight matched skills vs JD required skills.

---

## Phase 6 — Optional Reranker (Top 10 Only)

### Goal
Improve ranking accuracy for the final top 10 using a cross-encoder reranker.
Only run if >10 resumes submitted — adds latency.

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("BAAI/bge-reranker-large")

def rerank(top_resumes: list, jd_text: str) -> list:
    pairs = [(jd_text, r["raw_text"]) for r in top_resumes]
    scores = reranker.predict(pairs)
    for i, r in enumerate(top_resumes):
        r["rerank_score"] = float(scores[i])
    return sorted(top_resumes, key=lambda x: x["rerank_score"], reverse=True)
```

---

## Phase 7 — Streamlit UI

### Pages / Flow
1. **Upload JD** — paste JD text → parse → show extracted JD fields for confirmation
2. **Upload Resumes** — multi-file uploader (PDF/DOCX)
3. **Run Ranking** — progress bar per resume (extract → parse → score)
4. **Results Table** — ranked list with score breakdown
5. **Candidate Detail** — click any candidate → see their parsed JSON + matched skills

---

## Error Handling Checklist

- [ ] LLM returns malformed JSON → catch JSONDecodeError → fallback to empty schema
- [ ] gemini rate limit hit → exponential backoff retry (max 3 attempts)
- [ ] pdfplumber returns empty text → flag resume as "unreadable"
- [ ] Division by zero in experience score → guard with `if required == 0`
- [ ] Unknown education level → default to 0 rank

---

## No Custom Dataset Required

This system is entirely retrieval-based. No model training needed.
The JD itself serves as the ground truth at runtime.
For demo purposes, use 5-10 diverse resumes from:
- Kaggle: "Resume Dataset" by Gaurav Dutta (2400+ resumes)
- Manually created test resumes with varying formats and column layouts

---

## Project Structure
resume-ranker/
│
├── app.py                  # Streamlit entry point
├── extractor.py            # PDF and DOCX text extraction
├── parser.py               # gemini API calls, Pydantic schemas
├── embedder.py             # MiniLM embedding functions
├── scorer.py               # Section-level scoring logic
├── ranker.py               # Composite score aggregation
├── reranker.py             # Optional bge-reranker logic
├── requirements.txt
└── README.md

---

## Requirements.txt
pdfplumber
python-docx
gemini
pydantic
sentence-transformers
scikit-learn
streamlit
numpy
