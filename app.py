import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
from openai import OpenAI
from dotenv import load_dotenv
from pypdf import PdfReader

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="AI Resume Generator (RAG)", layout="centered")

st.title("🧠 AI Resume & Cover Letter Generator")
st.write("Powered by Retrieval-Augmented Generation (RAG)")

# ----------------- LOAD ENV -----------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ----------------- LOAD MODEL & VECTOR DB -----------------
@st.cache_resource
def load_resources():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("vectorstore/resume.index")
    with open("vectorstore/resume_chunks.pkl", "rb") as f:
        resume_chunks = pickle.load(f)
    return model, index, resume_chunks

model, index, resume_chunks = load_resources()

# ----------------- USER INPUT -----------------
job_description = st.text_area(
    "📄 Paste Job Description",
    height=150,
    key="job_description"
)

uploaded_pdf = st.file_uploader(
    "📎 Upload Resume PDF",
    type=["pdf"]
)

# ----------------- PDF TEXT EXTRACTION -----------------
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# ----------------- RAG + LLM -----------------
def generate_output(jd, resume_text):
    jd_embedding = model.encode([jd])
    D, I = index.search(jd_embedding, k=3)
    retrieved_context = [resume_chunks[i] for i in I[0]]

    prompt = f"""
You are an ATS-optimized resume and cover letter writer.

Job Description:
{jd}

Candidate Resume:
{resume_text}

Retrieved Relevant Experience:
{chr(10).join(retrieved_context)}

Tasks:
1. Generate 3 strong ATS-friendly resume bullet points
2. Generate a professional tailored cover letter
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )

    return response.choices[0].message.content

# ----------------- BUTTON -----------------
if st.button("🚀 Generate Resume & Cover Letter"):
    if job_description.strip() == "" or uploaded_pdf is None:
        st.warning("Please paste Job Description and upload Resume PDF.")
    else:
        resume_text = extract_text_from_pdf(uploaded_pdf)
        result = generate_output(job_description, resume_text)
        st.subheader("📄 Generated Resume & Cover Letter")
        st.write(result)



