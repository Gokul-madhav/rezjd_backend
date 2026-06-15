from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import upload, analyze, questions, suggestions, resume, payment

app = FastAPI(
    title="RezJd API",
    description="GPT-powered ATS-friendly resume builder with gap analysis and scoring.",
    version="1.0.0",
)

# Allow requests from the Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(analyze.router)
app.include_router(questions.router)
app.include_router(suggestions.router)
app.include_router(resume.router)
app.include_router(payment.router)


@app.get("/")
def root():
    return {"status": "ok", "message": "RezJd API is running."}
