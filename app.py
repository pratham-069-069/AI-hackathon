import streamlit as st
import pandas as pd
from extractor import extract_text
from parser import parse_resume, parse_jd
from ranker import rank_resumes
import json

st.set_page_config(page_title="AI Resume Ranker", layout="wide")

st.title("🚀 Automated Resume Ranking Framework")
st.markdown("""
Rank resumes against a Job Description using Gemini-1.5-Flash and Semantic Embeddings.
""")

# Sidebar for JD Input
with st.sidebar:
    st.header("1. Job Description")
    jd_text = st.text_area("Paste the Job Description here:", height=300)
    parse_jd_button = st.button("Parse & Set JD")

# Session state to store parsed JD and results
if 'parsed_jd' not in st.session_state:
    st.session_state.parsed_jd = None
if 'ranking_results' not in st.session_state:
    st.session_state.ranking_results = []

if parse_jd_button and jd_text:
    with st.spinner("Parsing JD with Gemini..."):
        try:
            st.session_state.parsed_jd = parse_jd(jd_text)
            st.success("JD parsed successfully!")
        except Exception as e:
            st.error(f"Error parsing JD: {e}")

if st.session_state.parsed_jd:
    st.subheader("Current JD Details")
    col1, col2, col3 = st.columns(3)
    col1.metric("Min Experience", f"{st.session_state.parsed_jd.min_years_experience} yrs")
    col2.metric("Education", st.session_state.parsed_jd.required_education_level)
    col3.write(f"**Required Skills:** {', '.join(st.session_state.parsed_jd.required_skills)}")
    
    with st.expander("See Full Parsed JD JSON"):
        st.json(st.session_state.parsed_jd.model_dump())

st.divider()

# Resume Upload
st.header("2. Upload Resumes")
uploaded_files = st.file_uploader("Choose PDF or DOCX files", type=["pdf", "docx"], accept_multiple_files=True)

if uploaded_files and st.session_state.parsed_jd:
    if st.button("Run Ranking"):
        resumes_parsed = []
        progress_bar = st.progress(0)
        
        for i, uploaded_file in enumerate(uploaded_files):
            try:
                # 1. Extraction
                text = extract_text(uploaded_file, uploaded_file.name)
                
                # 2. Parsing
                with st.spinner(f"Parsing {uploaded_file.name}..."):
                    parsed_resume = parse_resume(text)
                    resumes_parsed.append(parsed_resume)
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")
        
        # 3. Ranking
        if resumes_parsed:
            with st.spinner("Calculating scores and ranking..."):
                results = rank_resumes(resumes_parsed, st.session_state.parsed_jd)
                st.session_state.ranking_results = results
                st.success(f"Ranked {len(results)} resumes!")

# Display Results
if st.session_state.ranking_results:
    st.header("3. Ranking Results")
    
    # Prepare dataframe for display
    df_data = []
    for r in st.session_state.ranking_results:
        df_data.append({
            "Name": r["name"],
            "Final Score (%)": r["final_score"],
            "Skills Score": r["skills_score"],
            "Role Match": r["role_score"],
            "Experience Match": r["experience_score"],
            "Education Match": r["education_score"]
        })
    
    df = pd.DataFrame(df_data)
    st.dataframe(df.style.highlight_max(axis=0, color='lightgreen', subset=["Final Score (%)"]), use_container_width=True)
    
    # Candidate Detail Selection
    st.subheader("Candidate Details")
    selected_candidate = st.selectbox("Select a candidate to view details:", [r["name"] for r in st.session_state.ranking_results])
    
    if selected_candidate:
        candidate_data = next(r for r in st.session_state.ranking_results if r["name"] == selected_candidate)
        c1, c2 = st.columns(2)
        with c1:
            st.json(candidate_data["raw_parsed"])
        with c2:
            st.write("### Score Breakdown")
            st.bar_chart({
                "Skills": candidate_data["skills_score"],
                "Role": candidate_data["role_score"],
                "Experience": candidate_data["experience_score"],
                "Education": candidate_data["education_score"]
            })

elif not st.session_state.parsed_jd and uploaded_files:
    st.warning("Please parse a Job Description first!")
