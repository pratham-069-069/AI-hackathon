from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from embedder import embed

EDUCATION_RANK = {"High School": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}

def skills_score(resume: dict, jd: dict) -> float:
    """Calculates cosine similarity between resume skills and JD skills."""
    resume_skills = " ".join([s["name"] for s in resume.get("skills", [])])
    jd_skills = " ".join(jd.get("required_skills", []) + jd.get("preferred_skills", []))
    
    if not resume_skills.strip() or not jd_skills.strip():
        return 0.0
        
    sim = cosine_similarity([embed(resume_skills)], [embed(jd_skills)])
    return float(sim[0][0])

def role_score(resume: dict, jd: dict) -> float:
    """Calculates cosine similarity between resume responsibilities and JD responsibilities."""
    resume_resp = " ".join([exp.get("responsibilities", "") for exp in resume.get("experiences", [])])
    jd_resp = jd.get("role_responsibilities", "")
    
    if not resume_resp.strip() or not jd_resp.strip():
        return 0.0
        
    sim = cosine_similarity([embed(resume_resp)], [embed(jd_resp)])
    return float(sim[0][0])

def experience_score(resume: dict, jd: dict) -> float:
    """
    Graduated experience scoring:
    - Candidate meets/exceeds required: scores based on closeness (100% at exact match,
      slight penalty for way over or under)
    - Candidate has less than required: proportional score
    """
    candidate = resume.get("total_years_experience", 0)
    required = jd.get("min_years_experience", 0)
    
    if required == 0:
        # No experience required — score based on having any experience at all
        # More experience = slightly better, but diminishing returns
        if candidate == 0:
            return 0.5
        return min(0.5 + (candidate / 20.0) * 0.5, 1.0)  # caps at 10+ years = 1.0
    
    ratio = candidate / required
    
    if ratio >= 1.0:
        # Meets or exceeds: full score but slight curve for being way over
        # e.g., JD asks 3 years, candidate has 15 — still good but not proportionally better
        return min(1.0, 0.8 + 0.2 * (1.0 / (1.0 + (ratio - 1.0) * 0.5)))
    else:
        # Under-qualified: proportional score
        return ratio * 0.8  # Max 80% if just barely under

def education_score(resume: dict, jd: dict) -> float:
    """
    Graduated education scoring instead of binary pass/fail:
    - Exact match: 100%
    - One level above: 100% (overqualified is fine)
    - One level below: 50%
    - Two levels below: 25%
    - Missing/unknown: 20%
    """
    candidate_level = resume.get("education_level", "")
    required_level = jd.get("required_education_level", "")
    
    candidate_rank = EDUCATION_RANK.get(candidate_level, 0)
    required_rank = EDUCATION_RANK.get(required_level, 0)
    
    if required_rank == 0:
        # No education requirement specified
        return 0.7 + min(candidate_rank * 0.1, 0.3)
    
    if candidate_rank == 0:
        # Unknown/unparsed education
        return 0.2
    
    diff = candidate_rank - required_rank
    
    if diff >= 0:
        # Meets or exceeds requirement
        return 1.0
    elif diff == -1:
        # One level below (e.g., Bachelor's when Master's required)
        return 0.5
    elif diff == -2:
        # Two levels below
        return 0.25
    else:
        return 0.1
