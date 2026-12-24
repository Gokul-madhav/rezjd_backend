#!/usr/bin/env bash
# Runs on the server, started by deploy-from-pc.ps1. Puts the uploaded code and
# secrets in ~/rezjd_backend and keeps the version before it.
set -euo pipefail

domain="${1:?usage: server-install.sh <api domain>}"
[[ "$domain" =~ ^[A-Za-z0-9.-]+$ ]] || { echo "ERROR: bad domain: $domain" >&2; exit 1; }

app="$HOME/rezjd_backend"
previous="$HOME/rezjd_backend.previous"
upload="$HOME/rezjd_upload"
new="$upload/code"

mkdir -p "$new/secrets"
mv "$upload/environments.secrets.json" "$new/environments.secrets.json"
mv "$upload/rezjd-service-account.json" "$new/secrets/rezjd-service-account.json"
chmod 700 "$new/secrets"
chmod 600 "$new/environments.secrets.json" "$new/secrets/rezjd-service-account.json"

# Other settings made on the server (such as SCRAPER_CPUS) are kept.
{ [ ! -f "$app/deploy/.env" ] || grep -v '^API_DOMAIN=' "$app/deploy/.env" || true; } > "$new/deploy/.env"
echo "API_DOMAIN=$domain" >> "$new/deploy/.env"
touch "$new/.deployed-from-pc"

bash "$new/deploy/setup-ec2.sh"

if [ -f "$app/.deployed-from-pc" ]; then
  rm -rf "$previous"
  mv "$app" "$previous"
elif [ -e "$app" ]; then
  # Put there by hand: never deleted.
  mv "$app" "$app.manual-$(date +%Y%m%d-%H%M%S)"
fi
mv "$new" "$app"
rm -f "$upload/code.tgz"
echo "Code is in $app"
