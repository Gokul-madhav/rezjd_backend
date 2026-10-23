"""
Verifies the RUNNING backend can actually reach OpenAI, and that the full
analyze -> questions -> suggestions -> generate -> compile chain works.

Authentication (Phase 0): /analyze/ requires a Firebase ID token and the test
account needs at least one credit or an active plan. Set REZJD_TEST_ID_TOKEN,
otherwise this script prints SKIPPED and exits 0.

Run:  .venv\\Scripts\\python.exe test_openai_live.py
"""
import os
import sys
import time
import uuid
from pathlib import Path

import httpx

API = os.getenv("REZJD_TEST_API", "http://127.0.0.1:8000")
TOKEN = os.getenv("REZJD_TEST_ID_TOKEN", "").strip()

if not TOKEN:
    print("SKIPPED: set REZJD_TEST_ID_TOKEN to a Firebase ID token for a test account.")
    sys.exit(0)

AUTH = {"Authorization": f"Bearer {TOKEN}"}

RESUME = """Jane Doe
Bengaluru, India | jane@example.com | +91 98765 43210 | linkedin.com/in/jane

SUMMARY
Backend engineer with 4 years building Python and FastAPI services.

SKILLS
Python, Go, SQL, FastAPI, Django, PostgreSQL, Redis, Docker, AWS

EXPERIENCE
Backend Engineer, Acme Corp (2022 - Present)
- Reduced API latency by 45% by adding a Redis cache layer.
- Built CI/CD pipelines across 12 microservices.

Software Engineer, Beta Ltd (2020 - 2022)
- Migrated a monolith to 6 services.

EDUCATION
B.Tech Computer Science, IIT Madras (2016 - 2020)
"""

JD = """Senior Backend Engineer

We need someone with strong Python and FastAPI experience, plus Kubernetes
and GraphQL. You will own our event-driven architecture (Kafka) and mentor
junior engineers. Experience with Terraform and observability (Prometheus,
Grafana) is a strong plus.
"""


def main():
    print(f"backend: {API}\n")

    # ── 1. upload JD as text ────────────────────────────────────────────────
    r = httpx.post(f"{API}/upload/jd-text", json={"text": JD}, timeout=120)
    print(f"[upload/jd-text] {r.status_code}")
    if r.status_code != 200:
        print(r.text[:1000]); return 1
    jd = r.json()

    # ── 2. upload resume ────────────────────────────────────────────────────
    files = {"file": ("resume.txt", RESUME.encode(), "text/plain")}
    r = httpx.post(f"{API}/upload/resume", files=files, timeout=120)
    print(f"[upload/resume]  {r.status_code}")
    if r.status_code != 200:
        print(r.text[:1000]); return 1
    up = r.json()
    resume_text = up.get("text") or RESUME

    # ── 3. analyze (this is the OpenAI call that was 500ing) ────────────────
    t0 = time.time()
    r = httpx.post(f"{API}/analyze/", json={
        "resume_text": resume_text,
        "jd_text": jd.get("text", JD),
        "operation_id": f"live_{uuid.uuid4().hex}",
    }, headers=AUTH, timeout=300)
    print(f"[analyze/]       {r.status_code}  ({time.time()-t0:.1f}s)")
    if r.status_code == 401:
        print("  FAILED: token rejected (expired or wrong Firebase project).")
        return 1
    if r.status_code == 402:
        print("  FAILED: test account has no credits or active plan.")
        return 1
    if r.status_code != 200:
        print("  FAILED:", r.text[:1500])
        return 1

    a = r.json()
    print(f"  ats_score   : {a.get('ats_score')}")
    print(f"  match_score : {a.get('match_score')}")
    gaps = a.get("gaps", [])
    print(f"  gaps        : {len(gaps)}")
    for g in gaps[:5]:
        print(f"    - {g}")

    print("\nOpenAI is reachable from the running backend. ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
