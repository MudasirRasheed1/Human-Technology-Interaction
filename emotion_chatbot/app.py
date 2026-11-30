"""
Emotion-aware chatbot (HTI project): one entry point, three pages.

    /study  participant study flow (default): chat -> quiz -> form, twice     views/study.py
    /admin  researcher dashboard, open it in a second tab or screen           views/admin.py
    /lab    the lab chatbot (K-EmoCon replay, affect monitor, demo scenarios)  views/lab.py

Run from this folder with the `torch` conda env:
    conda activate torch
    python train_va_model.py      # once: creates models/va_model.joblib (lab page)
    streamlit run app.py
Your OpenAI key goes in .env (OPENAI_API_KEY=...).
"""
import streamlit as st

st.set_page_config(page_title="Emotion-aware assistant", page_icon=":material/forum:", layout="wide")

study = st.Page("views/study.py", title="Study", url_path="study")


def home():
    """The root URL opens the study page (a default page cannot have its own path, and /study must work)."""
    st.switch_page(study)


pages = [st.Page(home, title="Study", default=True), study,
         st.Page("views/admin.py", title="Admin", url_path="admin"),
         st.Page("views/lab.py", title="Lab chat", url_path="lab")]
st.navigation(pages, position="hidden").run()
