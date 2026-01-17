# resume-rag-generator

# 🧠 AI Resume & Cover Letter Generator (RAG)

An AI-powered Resume and Cover Letter Generator using **Retrieval-Augmented Generation (RAG)**.  
This project matches a **Job Description** with **Resume content** using semantic search and generates **ATS-optimized resumes and cover letters**.

---

## 🚀 Features

- Paste Job Description via UI
- Paste Resume Information (skills, projects, experience)
- Semantic matching using **Sentence-BERT embeddings**
- Fast retrieval using **FAISS vector database**
- Generates ATS-friendly resume & cover letter
- Simple and clean **Streamlit web interface**

---

## 🛠️ Tech Stack

- **Python**
- **Streamlit** (UI)
- **Sentence-Transformers** (Embeddings)
- **FAISS** (Vector Search)
- **LangChain**
- **PyPDF / python-docx** (Document handling)

---

## 📁 Project Structure

resume-rag-generator/
│
├── app.py # Streamlit UI
├── rag_pipeline.py # RAG logic
├── requirements.txt # Dependencies
├── vectorstore/
│ ├── resume.index # FAISS index
│ └── resume_chunks.pkl # Resume chunks
└── README.md


---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/USERNAME/resume-rag-generator.git
cd resume-rag-generator

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

streamlit run app.py
http://localhost:8501
Job Description
      ↓
Sentence-BERT Embeddings
      ↓
FAISS Semantic Search
      ↓
Relevant Resume Context
      ↓
ATS-Optimized Resume & Cover Letter

