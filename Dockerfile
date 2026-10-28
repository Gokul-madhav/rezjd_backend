FROM python:3.11-slim

WORKDIR /app

# curl_cffi, lxml and psycopg[binary] all ship manylinux wheels, so no extra
# system packages are needed for them. Playwright's own Chromium download is
# skipped here (CAREER_BROWSER_RENDERING=false by default) - that feature
# still works natively on Windows; this image exists specifically so
# curl_cffi (blocked by a Windows WDAC policy) can run at all.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV CAREER_BROWSER_RENDERING=false
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
