FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

# curl_cffi, lxml and psycopg[binary] all ship manylinux wheels, so no extra
# system packages are needed for them. constraints.txt pins the versions the
# test suite passed with, so a rebuild cannot pull in an untested release.
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY . .

# Chromium is not installed in this image, so JavaScript-only career pages are
# skipped. No TeX engine is installed either: PDFs compile through texlive.net
# (keep LATEX_ALLOW_REMOTE_FALLBACK=true). Do not add pdflatex here without
# sandboxing it first - user-supplied LaTeX could read the mounted secrets.
ENV CAREER_BROWSER_RENDERING=false

# Not root. 1000 is the default login user on Ubuntu and Amazon Linux.
USER 1000:1000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]

# Keep one worker: rate limits live in process memory. The scraper engine uses
# this same image with another command (deploy/docker-compose.scraper.yml).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log", "--timeout-graceful-shutdown", "30"]
