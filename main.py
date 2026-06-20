from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import upload, analyze, questions, suggestions, resume, payment

app = FastAPI(
    title="RezJd API",
    description="GPT-powered ATS-friendly resume builder with gap analysis and scoring.",
    version="1.0.0",
)

import os

# Parse origins from environment or use defaults
origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "https://rezjd.in",
    "https://www.rezjd.in"
]

env_origins = os.getenv("ALLOWED_ORIGINS")
if env_origins:
    origins.extend([origin.strip() for origin in env_origins.split(",")])

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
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
