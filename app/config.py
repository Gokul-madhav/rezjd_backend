from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ---------------------------------------------------------------------------
# Per-agent model configuration
# Each agent can use a different GPT model independently.
# Defaults to gpt-4o if not set.
# ---------------------------------------------------------------------------

# Agent 1: Analyses resume vs JD → returns ATS score, match score, gaps
MODEL_ANALYZE = os.getenv("MODEL_ANALYZE", "gpt-4o")

# Agent 2: Generates 3-10 targeted questions from identified gaps
MODEL_QUESTIONS = os.getenv("MODEL_QUESTIONS", "gpt-4o")

# Agent 3: Generates resume improvement suggestions from Q&A answers
MODEL_SUGGESTIONS = os.getenv("MODEL_SUGGESTIONS", "gpt-4o")

# Agent 4: Calculates updated ATS/match scores after accepted suggestions
MODEL_SCORES = os.getenv("MODEL_SCORES", "gpt-4o-mini")

# Agent 5: Generates the final LaTeX resume output
MODEL_LATEX = os.getenv("MODEL_LATEX", "gpt-4o")

# Agent 6: Repairs LaTeX compile errors (called up to MAX_RETRIES times)
MODEL_LATEX_REPAIR = os.getenv("MODEL_LATEX_REPAIR", "gpt-4o")

# ---------------------------------------------------------------------------
# Razorpay payment gateway
# ---------------------------------------------------------------------------
RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "")
RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "")
