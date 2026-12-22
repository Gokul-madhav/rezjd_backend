# RezJd Backend

FastAPI service for RezJd: resume/JD analysis, question and suggestion generation, LaTeX resume
generation and PDF compilation, Firebase-backed credits, Razorpay payments, and admin analytics.

Phase 0 hardened authentication, billing, payments, uploads, LaTeX execution, validation and
configuration. Phase 1 adds the PostgreSQL-backed Career Workspace. See the project-level
documentation in `../docs/`:

- `../docs/PHASE0_AUDIT.md`
- `../docs/PHASE0_IMPLEMENTATION.md`
- `../docs/PHASE0_SECURITY.md`
- `../docs/PHASE0_TEST_REPORT.md`
- `../docs/PHASE1_IMPLEMENTATION.md`
- `../docs/PHASE1_SUPABASE_SETUP.md`
- `../docs/PHASE2_JOB_INTELLIGENCE.md` — Job Intelligence Engine: sources (Greenhouse / Lever
  public boards), ingestion CLI (`python -m app.scripts.ingest_jobs`), matching, API, scheduling
- `../docs/firebase-rules.json` (proposal — not deployed)

## Requirements

- Python 3.11+
- A LaTeX engine for PDF compilation (pdflatex, xelatex or lualatex) — or `tectonic` in `bin/`,
  or the remote fallback.
- Firebase project with Authentication and Realtime Database.
- Razorpay account (test keys for local development).
- OpenAI API key.
- Supabase PostgreSQL project (optional — the app boots without it; workspace endpoints return 503).

## Setup

```powershell
cd E:\Vyoma\rezjd\rezjd_backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
Copy-Item environments.secrets.example.json environments.secrets.json
```

Normal settings are in `environments.json`: `shared` applies everywhere, `local`
on the computers named in `local_computers`, and `production` everywhere else
(`REZJD_ENV=local` or `production` overrides that). An old `.env` still works, but
only for settings missing from these files.

Fill in the keys in `environments.secrets.json` (never commit it). At minimum for authenticated features:

```dotenv
APP_ENV=development
OPENAI_API_KEY=...
FIREBASE_DATABASE_URL=https://<project>-default-rtdb.<region>.firebasedatabase.app
FIREBASE_SERVICE_ACCOUNT_FILE=C:\path\to\service-account.json
# or FIREBASE_SERVICE_ACCOUNT_JSON=<single-line JSON>
RAZORPAY_KEY_ID=rzp_test_...
RAZORPAY_KEY_SECRET=...
ADMIN_UIDS=<firebase-uid>
DATABASE_URL=postgresql://postgres:<password>@db.<project-ref>.supabase.co:5432/postgres?sslmode=require
```

`FIREBASE_PROJECT_ID` is optional when the service account file/JSON identifies the project.
`DATABASE_URL` is optional; leave it empty to run without the Career Workspace (workspace endpoints
return 503). See `../docs/PHASE1_SUPABASE_SETUP.md` for Supabase setup and pooler guidance.

### Database migrations

```powershell
$env:DATABASE_URL = "postgresql://postgres:<password>@db.<project-ref>.supabase.co:5432/postgres?sslmode=require"
.venv\Scripts\python.exe -m alembic upgrade head
.venv\Scripts\python.exe -m alembic current
```

The initial revision is `0001_initial`. Migrations are dialect-neutral and are also exercised by the
test suite against SQLite.

### LaTeX

If `pdflatex` is missing, install a TeX distribution:

```powershell
winget install MiKTeX.MiKTeX
```

Engine order: preferred (`LATEX_ENGINE`) → other local engines → `bin/tectonic.exe` → TeXlive.net
(disable with `LATEX_ALLOW_REMOTE_FALLBACK=false`). Compilation is authenticated and rate-limited.

## Run

```powershell
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Job scraping runs in a separate process, on this or any other machine:

```powershell
.venv\Scripts\python.exe -m app.scraper_engine
```

It uses only the database (and R2). Run one per database; see `deploy/README.md`.

- API: `http://127.0.0.1:8000`
- Health: `GET /healthz` → `{"status":"ok","env":"development","store":"firebase"}`
- Database health: `GET /healthz/database` → `{"status":"ok","configured":true}` (or `not_configured` / 503)
- Docs (development only): `http://127.0.0.1:8000/docs`

Startup logs a redacted configuration report. A missing dependency disables the affected endpoints
with `503` rather than silently weakening security.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The suite runs against an in-memory persistence adapter, mocked OpenAI/Razorpay/Firebase, and an
isolated SQLite database for the Phase 1 models and migration. It never contacts external services.
All tests should pass (3 are skipped).

Phase 1 coverage includes auth, idempotent first-login users, CRUD validation, cross-user isolation,
duplicate handling, resume persistence/versioning, database outage behaviour and sanitized errors.
See `../docs/PHASE1_IMPLEMENTATION.md` §10.

Optional live scripts require a running backend and a Firebase ID token; without
`REZJD_TEST_ID_TOKEN` they print `SKIPPED` and exit 0:

```powershell
$env:REZJD_TEST_ID_TOKEN = "<test account token>"
$env:REZJD_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe test_api_live.py
.venv\Scripts\python.exe test_openai_live.py
.venv\Scripts\python.exe test_compile.py
.venv\Scripts\python.exe test_local_engine.py
```

Dependency audit:

```powershell
.venv\Scripts\python.exe -m pip_audit
```

## Authentication

- Protected endpoints require `Authorization: Bearer <Firebase ID token>`.
- Tokens are verified server-side with the Firebase Admin SDK; missing/invalid/expired → 401.
- Identity always comes from the verified token, never from the request body.
- There is no development auth bypass. The frontend `?dev=true` sandbox is mock-only.

### Admin provisioning

Admin status is deny-by-default and resolved only from server configuration or a trusted custom
claim:

- `ADMIN_UIDS=<uid1>,<uid2>`
- `ADMIN_EMAILS=admin@example.com` (requires `email_verified: true` in the token)
- or a Firebase custom claim `{"admin": true}` set with privileged Admin SDK tooling.

`GET /admin/analytics` returns 403 for authenticated non-admins. See
`../docs/PHASE0_SECURITY.md` §3.

## Billing model

- `/analyze/` is the only billable endpoint: one subscription use if active, otherwise one credit.
- `operation_id` (optional, 8–64 chars `[A-Za-z0-9_-]`) makes charging idempotent.
- Completed operations replay a cached result without charging; failures are refunded exactly once.
- The client can read `/billing/state` and claim the one-time free credit; it cannot set balances.
- Payment prices come from `app/services/payment_catalog.py`; verification is HMAC-SHA256 with
  constant-time comparison plus gateway amount/currency/state checks.

## API surface

Public: `/`, `/healthz`, `/upload/resume`, `/upload/jd`, `/upload/jd-text`, `/resume/templates`,
`/telemetry/visit`, `/billing/products`.

Authenticated: `/analyze/`, `/questions/`, `/suggestions/`, `/resume/generate`, `/resume/compile`,
`/payment/create-order`, `/payment/verify-payment`, `/billing/state`,
`/billing/claim-free-credit`, `/telemetry/event`, `/telemetry/login`, `/telemetry/resume`.

Career Workspace (authenticated, PostgreSQL-backed, `/api/v1`):

- `/api/v1/profile/me`, `/api/v1/profile/me/completion`
- `POST /api/v1/profile/me/import-resume` — extracts career data from resume text (OpenAI) and
  merges it into the workspace: profile fields found in the resume are updated, existing
  experience/education/projects/skills are kept, only new ones are added
- `/api/v1/education[/{id}]`, `/api/v1/experience[/{id}]`, `/api/v1/projects[/{id}]`
- `/api/v1/skills`, `/api/v1/profile/me/skills[/{id}]`
- `/api/v1/resumes`, `/api/v1/resumes/{id}`, `/api/v1/resumes/{id}/versions[/{version_id}]`

`/resume/generate` accepts optional `resume_id`, `resume_title`, `target_role`, `target_company` and
`source_resume_filename`; persistence failure never fails a successful generation.

Admin: `/admin/analytics`.

## Data storage

- Billing/telemetry: Firebase Realtime Database through the Admin SDK. Money-related writes use
  transactions.
- Career Workspace: Supabase PostgreSQL via SQLAlchemy 2.x + Psycopg 3. PostgreSQL stores only the
  new structured career data and resume metadata/LaTeX versions; PDF bytes are never stored.
- Tests/local billing: `REZJD_STORE=memory` (process-local). **Refused when `APP_ENV=production`.**
- Proposed least-privilege rules: `../docs/firebase-rules.json`. Deploy manually and only after
  review; see `../docs/PHASE0_SECURITY.md` §6.2.

## Configuration

`.env.example` documents every setting. Notable ones:

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | `production` disables docs and enables HSTS |
| `ENABLE_DOCS` | `false` | serves `/docs` in production behind a login; needs `DOCS_PASSWORD` |
| `DOCS_USERNAME` / `DOCS_PASSWORD` | `docs` / empty | login for the production docs; password of 12+ characters |
| `REZJD_STORE` | `firebase` | `firebase` or test-only `memory` |
| `ALLOWED_ORIGINS` | localhost + rezjd.in | exact CORS allowlist |
| `MAX_UPLOAD_BYTES` | 5 MB | upload cap |
| `MAX_DOCX_UNCOMPRESSED_BYTES` | 50 MB | zip-bomb guard |
| `MAX_TEXT_CHARS` | 60,000 | request text cap |
| `LATEX_TIMEOUT_SECONDS` | 60 | per compile attempt |
| `LATEX_ALLOW_REMOTE_FALLBACK` | `true` | allow TeXlive.net fallback |
| `FREE_CREDIT_AMOUNT` | 1 | one-time free credit |
| `OPERATION_LEASE_SECONDS` | 900 | stale operation refund window |
| `RATE_LIMIT_*_PER_MINUTE` | 5–120 | per-IP/per-UID limits |
| `DATABASE_URL` | empty | Supabase PostgreSQL URL; empty disables workspace endpoints with 503 |
| `DATABASE_POOL_SIZE` / `DATABASE_MAX_OVERFLOW` | 5 / 5 | conservative Free-plan pool |
| `DATABASE_STATEMENT_TIMEOUT_MS` | 15000 | server-side statement timeout |
| `DATABASE_HEALTHCHECK_TIMEOUT_SECONDS` | 5 | bound on `/healthz/database` |

Secrets never appear in logs or error responses.

## Troubleshooting

- **503 on AI endpoints** — `OPENAI_API_KEY` missing.
- **503 on auth/billing** — Firebase Admin credentials or `FIREBASE_DATABASE_URL` missing.
- **503 on payments** — Razorpay keys missing.
- **503 on `/api/v1` workspace routes** — `DATABASE_URL` missing or unreachable. Check
  `/healthz/database`, the Supabase project state and credentials; the rest of the app still works.
- **Resume generated but missing from the library** — generation succeeded and the DB write failed;
  the response contains `persistence_warning`. Check the database, then generate again or retry later.
- **Alembic cannot connect** — use the direct connection for migrations and percent-encode special
  characters in the password. See `../docs/PHASE1_SUPABASE_SETUP.md`.
- **Compile 422** — invalid LaTeX or no working engine; check server logs and `LATEX_ENGINE`.
- **Admin always 403** — allowlist empty, UID mismatch, or the email is not verified.
- **Free credit 403** — email unverified, disposable domain, or already claimed for that email.
