import io
import re
from typing import List, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="Resume vs. JD Matcher", page_icon="📄", layout="wide")

# Curated technical skill taxonomy (lowercase)
TECH_SKILLS = [
    # Languages
    "python", "sql", "r", "java", "c++", "javascript", "typescript", "html", "css", "bash",
    # Data & Analytics
    "pandas", "numpy", "matplotlib", "seaborn", "plotly", "excel", "tableau", "power bi",
    "eda", "exploratory data analysis", "statistics", "probability", "a/b testing",
    "hypothesis testing", "time series", "data cleaning", "data visualization",
    # Machine Learning & AI
    "scikit-learn", "machine learning", "deep learning", "nlp", "natural language processing",
    "tf-idf", "classification", "regression", "clustering", "k-means", "random forest",
    "logistic regression", "xgboost", "lightgbm", "pytorch", "tensorflow", "keras",
    "transformers", "llm", "feature engineering", "cross-validation", "roc-auc",
    "recommendation system", "computer vision", "opencv",
    # Databases & Engineering
    "mysql", "postgresql", "sqlite", "mongodb", "git", "github", "docker", "linux",
    "streamlit", "flask", "fastapi", "rest api", "etl", "spark", "airflow",
    # Cloud
    "aws", "gcp", "google cloud", "azure", "bigquery", "colab", "jupyter",
]

SAMPLE_RESUME = """Parth Khandelwal — B.Tech Data Science (3rd Year)
Skills: Python, SQL, SQLite, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Scikit-Learn,
Git, GitHub, Streamlit, Jupyter, Colab, EDA, Classification, Regression, Clustering,
K-Means, TF-IDF, NLP, Random Forest, Logistic Regression, Cross-Validation, ROC-AUC,
Time Series, Recommendation System, HTML, CSS, JavaScript.
Projects:
- IPL Cricket EDA analyzing match outcomes, toss impact, and top players.
- House Price Prediction using Linear Regression, Random Forest, and Streamlit.
- Credit Card Fraud Detection handling imbalanced data with ROC-AUC and PR-AUC.
- E-Commerce Sales Analysis using SQLite JOINs, CTEs, and CASE WHEN.
- Interactive Retail Sales Dashboard built with Plotly and Streamlit.
"""

SAMPLE_JD = """Data Science Intern — FinTech Analytics Team
Responsibilities:
- Perform exploratory data analysis (EDA) and data cleaning on large transaction datasets.
- Build and evaluate machine learning models for classification, fraud detection, and churn.
- Write SQL queries (JOINs, CTEs, aggregations) using PostgreSQL or SQLite.
- Communicate insights using dashboards (Streamlit, Tableau, or Power BI).
Requirements:
- Strong proficiency in Python, Pandas, NumPy, Scikit-Learn, and SQL.
- Understanding of statistics, hypothesis testing, cross-validation, and ROC-AUC.
- Familiarity with Git, GitHub, NLP, XGBoost, and Docker is a plus.
- Bonus: Experience with AWS or GCP and REST API deployment.
"""


def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(io.BytesIO(uploaded_file.read()))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def find_skills(text: str, skills: List[str] = TECH_SKILLS) -> Set[str]:
    lowered = text.lower()
    found: Set[str] = set()
    for skill in skills:
        escaped = re.escape(skill)
        # Word-boundary-like check that works for symbols like c++, a/b testing, power bi
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(skill)
    return found


def compute_similarity(resume_text: str, jd_text: str) -> float:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def top_missing_jd_terms(resume_text: str, jd_text: str, top_n: int = 12) -> List[Tuple[str, float]]:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=300)
    jd_matrix = vectorizer.fit_transform([jd_text])
    feature_names = vectorizer.get_feature_names_out()
    weights = jd_matrix.toarray()[0]

    resume_lower = resume_text.lower()
    missing = []
    for term, weight in zip(feature_names, weights):
        if weight <= 0 or len(term) < 3 or term.isdigit():
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        if not re.search(pattern, resume_lower):
            missing.append((term, float(weight)))
    missing.sort(key=lambda x: x[1], reverse=True)
    return missing[:top_n]


def build_report_markdown(
    similarity: float,
    skill_cov: float,
    matched: List[str],
    missing: List[str],
    missing_terms: List[Tuple[str, float]],
) -> str:
    return (
        "# Resume-to-Job Tailoring Report\n\n"
        "> Note: Resume-to-Job Similarity measures TF-IDF text overlap, not how an employer's screening system will rank a resume.\n\n"
        f"- **Resume-to-Job Similarity (TF-IDF):** {similarity:.1f}%\n"
        f"- **Technical Skill Coverage:** {skill_cov:.1f}%\n\n"
        f"## Matched Skills ({len(matched)})\n"
        + (", ".join(matched) if matched else "None detected")
        + f"\n\n## Missing Skills ({len(missing)})\n"
        + (", ".join(missing) if missing else "None — great coverage!")
        + "\n\n## Top Missing JD Keywords\n"
        + (", ".join(term for term, _ in missing_terms) if missing_terms else "None")
        + "\n"
    )


def render_skill_pills(items: List[str], bg: str, color: str):
    if not items:
        st.caption("None")
        return
    pills = " ".join(
        f"<span style='display:inline-block;margin:3px 4px 3px 0;padding:4px 10px;"
        f"border-radius:999px;background:{bg};color:{color};font-size:0.84rem;font-weight:600;'>"
        f"{item}</span>"
        for item in items
    )
    st.markdown(pills, unsafe_allow_html=True)


st.title("📄 Resume vs. Job Description Matcher")
st.caption("Day 12 · A tailoring helper measuring resume-to-job text similarity and technical skill coverage (not an employer screening predictor).")

use_sample = st.checkbox("Try with sample Data Science Intern resume & JD", value=True)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("1. Your Resume")
    pdf_file = st.file_uploader("Upload PDF Resume (optional)", type=["pdf"])
    resume_text = ""
    if pdf_file is not None:
        try:
            resume_text = extract_pdf_text(pdf_file)
            st.success(f"Extracted {len(resume_text.split())} words from {pdf_file.name}")
        except Exception as exc:
            st.error(f"Could not read PDF: {exc}")
    default_resume = SAMPLE_RESUME if (use_sample and not resume_text) else resume_text
    resume_text = st.text_area("Or paste resume text here", value=default_resume, height=240)

with col_right:
    st.subheader("2. Target Job Description")
    default_jd = SAMPLE_JD if use_sample else ""
    jd_text = st.text_area("Paste the Job Description here", value=default_jd, height=285)

if st.button("Analyze Match", type="primary", use_container_width=True):
    if not resume_text.strip() or not jd_text.strip():
        st.warning("Please provide both a resume and a job description.")
        st.stop()

    sim_pct = compute_similarity(resume_text, jd_text) * 100
    resume_skills = find_skills(resume_text)
    jd_skills = find_skills(jd_text)

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    skill_cov = (len(matched) / len(jd_skills) * 100) if jd_skills else None
    missing_terms = top_missing_jd_terms(resume_text, jd_text)

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Resume-to-Job Similarity (TF-IDF)", f"{sim_pct:.1f}%")
    if skill_cov is not None:
        m2.metric("Technical Skill Coverage", f"{skill_cov:.1f}%", f"{len(matched)}/{len(jd_skills)} skills")
    else:
        m2.metric("Technical Skill Coverage", "N/A", "No tracked skills in JD")

    st.info(
        "**Tailoring guide only:** TF-IDF similarity measures text overlap with the job description, "
        "not how an employer's screening system will rank your resume."
    )

    g_col, s_col = st.columns((1, 1.4))
    with g_col:
        bar_color = "#16a34a" if sim_pct >= 60 else "#d97706" if sim_pct >= 35 else "#dc2626"
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(sim_pct, 1),
                number={"suffix": "%"},
                title={"text": "Resume-to-Job Similarity"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": bar_color},
                    "steps": [
                        {"range": [0, 35], "color": "#fee2e2"},
                        {"range": [35, 60], "color": "#fef3c7"},
                        {"range": [60, 100], "color": "#dcfce7"},
                    ],
                },
            )
        )
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with s_col:
        st.markdown(f"#### ✅ Matched Skills ({len(matched)})")
        render_skill_pills(matched, "#dcfce7", "#166534")
        st.markdown(f"#### ❌ Missing Skills to Add ({len(missing)})")
        render_skill_pills(missing, "#fee2e2", "#991b1b")

    if missing_terms:
        st.markdown("#### 🔍 Top Missing Keywords from Job Description")
        kw_df = pd.DataFrame(
            [{"Keyword / Phrase": term, "JD Importance": round(w, 3)} for term, w in missing_terms]
        )
        st.dataframe(kw_df, use_container_width=True, hide_index=True)

    report_md = build_report_markdown(sim_pct, skill_cov if skill_cov is not None else 0.0, matched, missing, missing_terms)
    st.download_button(
        "Download Tailoring Report (.md)",
        data=report_md.encode("utf-8"),
        file_name="resume_tailoring_report.md",
        mime="text/markdown",
    )
