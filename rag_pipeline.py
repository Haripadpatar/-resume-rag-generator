from sentence_transformers import SentenceTransformer
import faiss
import pickle

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
index = faiss.read_index("vectorstore/resume.index")

# Load resume chunks
with open("vectorstore/resume_chunks.pkl", "rb") as f:
    resume_chunks = pickle.load(f)

# Job Description
job_description = """
Looking for a Machine Learning Engineer with experience in Python,
NLP, Transformers, and real-world ML projects.
"""

# Convert JD to embedding
jd_embedding = model.encode([job_description])

# Retrieve top 3 resume chunks
D, I = index.search(jd_embedding, k=3)
retrieved_context = [resume_chunks[i] for i in I[0]]

# ---------------- GENERATION ---------------- #

def generate_resume_bullets(context, jd):
    bullets = []
    for line in context:
        bullets.append(f"- {line} aligned with job requirements")
    return bullets

def generate_cover_letter(context, jd):
    return f"""
Dear Hiring Manager,

I am excited to apply for the Machine Learning Engineer role. My background includes:
{chr(10).join(context)}

These experiences strongly align with your requirements in Python, NLP, and ML systems.
I am confident I can add value to your team.

Sincerely,
Haripad Patar
"""

# Generate outputs
resume_bullets = generate_resume_bullets(retrieved_context, job_description)
cover_letter = generate_cover_letter(retrieved_context, job_description)

# Display output
print("\n📄 ATS-Optimized Resume Bullets:\n")
for b in resume_bullets:
    print(b)

print("\n✉️ Generated Cover Letter:\n")
print(cover_letter)








