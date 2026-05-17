import os
import json
from google import genai
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini Client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class Skill(BaseModel):
    name: str
    context: Optional[str]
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

class JDSchema(BaseModel):
    required_skills: List[str]
    preferred_skills: List[str]
    min_years_experience: float
    required_education_level: str    # e.g. "Bachelor's"
    required_education_field: Optional[str]
    role_responsibilities: str       # full summary of what the role does

def parse_resume(text: str) -> ResumeSchema:
    prompt = f"""
    Extract the following information from the resume text into a structured JSON format according to the schema:
    - name: string
    - skills: list of objects (name, context, years)
    - total_years_experience: float
    - education_level: string (High School, Bachelor's, Master's, PhD)
    - education_field: string
    - experiences: list of objects (title, company, duration_years, responsibilities)

    Resume Text:
    {text}

    Return ONLY the raw JSON.
    """
    
    try:
        response = client.models.generate_content(
            model='gemini-3-flash-preview',
            contents=prompt,
            config={
                'response_mime_type': 'application/json',
                'response_schema': ResumeSchema,
            }
        )
        return ResumeSchema.model_validate_json(response.text)
    except Exception as e:
        print(f"Error parsing resume: {e}")
        raise

def parse_jd(text: str) -> JDSchema:
    prompt = f"""
    Extract the following information from the Job Description (JD) text into a structured JSON format:
    - required_skills: list of strings
    - preferred_skills: list of strings
    - min_years_experience: float
    - required_education_level: string (High School, Bachelor's, Master's, PhD)
    - required_education_field: string
    - role_responsibilities: string (brief summary)

    JD Text:
    {text}

    Return ONLY the raw JSON.
    """
    
    try:
        response = client.models.generate_content(
            model='gemini-3-flash-preview',
            contents=prompt,
            config={
                'response_mime_type': 'application/json',
                'response_schema': JDSchema,
            }
        )
        return JDSchema.model_validate_json(response.text)
    except Exception as e:
        print(f"Error parsing JD: {e}")
        raise
