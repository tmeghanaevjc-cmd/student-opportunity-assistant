"""
Student Opportunity Assistant - built on an Adaption AI (Invent a Dataset) dataset.
Run:  pip install streamlit pandas scikit-learn
      streamlit run app.py
Put the downloaded Adaption file (csv / json / jsonl) in the same folder and
set DATA_FILE below.
"""
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = "indian_btech_opportunity_qa.csv"   # <- change to your downloaded file name


@st.cache_data
def load(path: str) -> pd.DataFrame:
    if path.endswith(".jsonl"):
        df = pd.read_json(path, lines=True)
    elif path.endswith(".json"):
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path)
    def find(keys, fallback):
        for k in keys:
            for c in df.columns:
                if k in str(c).lower():
                    return c
        return fallback

    q = find(("prompt", "question", "instruction", "input"), df.columns[0])
    a = find(("completion", "answer", "response", "output"), df.columns[1])
    out = df[[q, a]].dropna().astype(str)
    out.columns = ["question", "answer"]
    return out.drop_duplicates().reset_index(drop=True)


@st.cache_resource
def build_index(questions: tuple):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    return vec, vec.fit_transform(questions)


st.set_page_config(page_title="Student Opportunity Assistant", page_icon="🎓")
st.title("🎓 Student Opportunity Assistant")
st.caption("Guidance on internships, hackathons, scholarships and scams for Indian B.Tech students. "
           "Powered by a dataset created and improved with Adaption AI.")

df = load(DATA_FILE)
vec, matrix = build_index(tuple(df["question"] + " " + df["answer"]))

with st.sidebar:
    st.header("About")
    st.write(f"Knowledge base: **{len(df):,}** Q&A pairs")
    st.write("Dataset: created with Adaption AI *Invent a Dataset*, then evaluated and improved.")
    top_k = st.slider("Answers to show", 1, 5, 3)

query = st.text_input("Ask a question", placeholder="How do I spot a fake internship?")
examples = ["How do I spot a fake internship?", "What should my GitHub profile have?",
            "How do I prepare for a hackathon?"]
cols = st.columns(len(examples))
for c, ex in zip(cols, examples):
    if c.button(ex):
        query = ex

if query:
    sims = cosine_similarity(vec.transform([query]), matrix).ravel()
    best = sims.argsort()[::-1][:top_k]
    if sims[best[0]] < 0.05:
        st.warning("I couldn't find a close answer. Try rephrasing your question.")
    for rank, i in enumerate(best, 1):
        if sims[i] < 0.05:
            continue
        with st.expander(f"{rank}. {df.loc[i, 'question']}", expanded=(rank == 1)):
            st.write(df.loc[i, "answer"])
            st.caption(f"Match score: {sims[i]:.2f}")
    st.info("Always verify deadlines and details on the official website before applying.")
