from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from embedder import embed

EDUCATION_RANK = {"High School": 0, "Bachelor's": 1, "Master's": 2, "PhD": 3}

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
    """Calculates experience score based on years of experience ratio."""
    candidate = resume.get("total_years_experience", 0)
    required = jd.get("min_years_experience", 0)
    if required == 0:
        return 1.0
    return min(candidate / required, 1.0)

def education_score(resume: dict, jd: dict) -> float:
    """Calculates education score based on education level rank."""
    candidate = EDUCATION_RANK.get(resume.get("education_level", ""), 0)
    required = EDUCATION_RANK.get(jd.get("required_education_level", ""), 0)
    return 1.0 if candidate >= required else 0.0
