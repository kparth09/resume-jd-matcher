# Resume vs. Job Description Matcher (Streamlit + NLP)

**Day 12** of my December Challenge: a live web app that parses any **PDF resume** and compares it against a target **Job Description** using **TF-IDF Cosine Similarity** and a curated **technical skill extractor**—no API key required.

## Features
- **PDF Resume Parser:** Upload any `.pdf` resume (`pypdf`) or paste text directly.
- **Dual Scoring Engine:** Combines **TF-IDF Cosine Similarity** (unigrams + bigrams) with exact **Technical Skill Coverage** (65+ Data Science, ML, SQL, Web & Cloud skills).
- **Visual Match Gauge:** Interactive Plotly score gauge with color-coded thresholds.
- **Matched vs. Missing Skills:** Highlights exact matched skills, missing JD skills, and top missing keywords to tailor your resume.
- **Exportable Report:** Download a clean Markdown audit report in one click.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free
Push `app.py`, `requirements.txt`, and `README.md` to GitHub and deploy in one click on [share.streamlit.io](https://share.streamlit.io).
