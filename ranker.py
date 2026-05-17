from scorer import skills_score, role_score, experience_score, education_score

def rank_resumes(resumes: list, jd: dict) -> list:
    """Aggregates section scores into a final rank with explainability."""
    results = []
    for resume in resumes:
        # If resume is a Pydantic model, convert to dict
        resume_dict = resume.model_dump() if hasattr(resume, "model_dump") else resume
        jd_dict = jd.model_dump() if hasattr(jd, "model_dump") else jd
        
        s = skills_score(resume_dict, jd_dict)
        r = role_score(resume_dict, jd_dict)
        e = experience_score(resume_dict, jd_dict)
        ed = education_score(resume_dict, jd_dict)
        
        final = (s * 0.40) + (r * 0.30) + (e * 0.20) + (ed * 0.10)
        
        results.append({
            "name": resume_dict.get("name", "Unknown"),
            "final_score": round(final * 100, 2),
            "skills_score": round(s * 100, 2),
            "role_score": round(r * 100, 2),
            "experience_score": round(e * 100, 2),
            "education_score": round(ed * 100, 2),
            "raw_parsed": resume_dict
        })
    
    # Sort by final score descending
    return sorted(results, key=lambda x: x["final_score"], reverse=True)
