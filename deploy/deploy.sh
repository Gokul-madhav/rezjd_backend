#!/usr/bin/env bash
# Build, migrate the database, (re)start and health-check. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

fail() { echo "ERROR: $*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || fail "run as the normal login user, not root or sudo."
[ -f ../environments.secrets.json ] || fail "missing environments.secrets.json in the backend folder."
[ -f .env ] || fail "missing deploy/.env (copy deploy/.env.example)."
[ -d ../secrets ] || fail "missing secrets/ folder (Firebase service account)."
chmod 600 ../environments.secrets.json
chmod 700 ../secrets

# The container runs as this user so it can read the private files above.
APP_UID="$(id -u)"
APP_GID="$(id -g)"
export APP_UID APP_GID

docker compose build --pull

echo "Checking configuration..."
docker compose run --rm --no-deps -T api python - <<'PY'
import sys
from app import config

problems = config.validate_startup_config()
if "//db." in config.DATABASE_URL and ".supabase.co" in config.DATABASE_URL:
    problems.append(
        "DATABASE_URL uses Supabase's direct host, which is IPv6-only; "
        "use the session pooler URL (*.pooler.supabase.com:5432)"
    )
for problem in problems:
    print("  -", problem, file=sys.stderr)
sys.exit(1 if problems else 0)
PY

echo "Applying database migrations..."
docker compose run --rm --no-deps -T api alembic upgrade head

# Recreate even when the image is the same: the secrets and the Caddyfile are
# mounted, and a running container would keep the old ones.
docker compose up -d --remove-orphans --force-recreate --wait --wait-timeout 180 || {
  docker compose logs --tail 80
  fail "the stack did not become healthy; logs are above."
}

docker compose exec -T api python -c \
  "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/healthz/database', timeout=15).read().decode())"
docker image prune -f >/dev/null
docker compose ps
