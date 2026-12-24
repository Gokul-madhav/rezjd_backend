# Deploying the backend to AWS EC2

Caddy handles HTTPS on ports 80/443 and forwards to the API container. The API
itself is not exposed. PostgreSQL (Supabase), Firebase and R2 stay where they are.

## Quick way: from your Windows PC

**Once, in AWS and at your domain provider**

1. EC2 -> Launch instance: Ubuntu 24.04 LTS (64-bit x86), `t3.small`, 20 GB disk. Create a key pair and
   keep the `.pem` file, for example in `C:\Users\<you>\.ssh\rezjd.pem`.
2. Security group, inbound: port 22 from **My IP**, ports 80 and 443 from anywhere.
3. Elastic IPs -> Allocate -> Associate with the instance.
4. At your domain provider, add a DNS **A record**: name `api`, value the Elastic IP.
5. In `environments.secrets.json`, under `production`, fill in `RAZORPAY_WEBHOOK_SECRET` (see
   "Razorpay webhook" below) and your current OpenAI key.

**Every time you deploy** (the first time and for updates)

Commit your changes, then run:

```powershell
cd D:\personal\rezjd\rezjd_backend
powershell -ExecutionPolicy Bypass -File deploy\deploy-from-pc.ps1 -ServerIp <elastic-ip> -KeyFile <path to .pem>
```

It checks everything first and asks before it changes anything. When it says DONE, follow
"Switch over" below the first time.

**Go back** to the version before, if an update is bad (database migrations stay):

```bash
ssh -i <key.pem> ubuntu@<elastic-ip>
mv rezjd_backend rezjd_backend.bad && mv rezjd_backend.previous rezjd_backend
cd rezjd_backend/deploy && docker compose up -d --build --force-recreate
```

The steps below do the same by hand.

## 1. Create the instance

- Ubuntu 24.04 LTS, `t3.small` (2 GB RAM) or larger, 20 GB gp3 disk.
- Security group, inbound: 22 from **your IP only**, 80 and 443 from anywhere.
  Do not open 8000.
- Attach an Elastic IP, then add a DNS **A record** for `api.rezjd.in` (or the
  name you choose) pointing to it. HTTPS cannot work until DNS resolves.

## 2. Prepare the server

```bash
git clone https://github.com/Gokul-madhav/rezjd_backend.git
cd rezjd_backend
bash deploy/setup-ec2.sh     # then log out and back in
cp deploy/.env.example deploy/.env    # set API_DOMAIN
```

## 3. Copy the secrets (from your PC; they are not in git)

```powershell
cd D:\personal\rezjd\rezjd_backend
scp -i <key.pem> environments.secrets.json ubuntu@<elastic-ip>:~/rezjd_backend/environments.secrets.json
scp -i <key.pem> -r secrets ubuntu@<elastic-ip>:~/rezjd_backend/
```

`APP_ENV=production` and `DEBUG=false` are forced by `docker-compose.yml`, so
only the `production` part of that file is used on the server. Delete the `local`
part there if it ever holds different keys.

## 4. Deploy

```bash
bash deploy/deploy.sh
curl https://api.rezjd.in/healthz     # {"status":"ok","env":"production",...}
```

The script stops if configuration is missing, and applies pending Alembic
migrations to the database in `DATABASE_URL`.

## Razorpay webhook (required for payments)

Without this, a buyer who closes the page right after paying gets nothing.

1. Make a random secret: `openssl rand -hex 32`. Put it in `environments.secrets.json`, under `production`, as
   `RAZORPAY_WEBHOOK_SECRET` and run `deploy.sh` again.
2. Razorpay Dashboard (Live mode) -> Webhooks -> Add new webhook:
   - URL: `https://<your API domain>/payment/webhook`
   - Secret: the same value
   - Events: `payment.captured` and `order.paid`
3. In the payment capture settings, make sure payments are captured automatically.
4. Test it: buy the cheapest credit and close the tab as soon as the payment succeeds. The
   credit should still appear, and the API log should say `delivered from webhook`.

## 5. Switch over

1. Frontend (Vercel): set `VITE_API_URL=https://api.rezjd.in` and redeploy.
   Otherwise it keeps calling the old Render URL.
2. Test login, a PDF download and a payment.
3. Turn off the old Render service. It still runs the old code, which scrapes
   inside the API and would compete with the scraper engine.

## Scraper engine

The API does no scraping. A separate process does, and it can run anywhere that
can reach the database. "Scrape now", pause, stop and the schedule in the admin
panel control it through the database. Run **one** of these:

**On a Windows PC** (home IP, so fewer Cloudflare 403s; the PC must stay on):
double-click `run_scraper.bat`.

**On the API server or any other Linux machine with Docker:**

```bash
cd ~/rezjd_backend
docker compose -f deploy/docker-compose.scraper.yml up -d --build
docker compose -f deploy/docker-compose.scraper.yml logs -f
```

It is limited to half a CPU; set `SCRAPER_CPUS` in `deploy/.env` to change that.
After `git pull`, run the same `up -d --build` command to update it.

**Beside the API on Render** (no extra service): set `RUN_SCRAPER_ENGINE=true` in
the service's Environment. The API then starts the engine, and starts it again
if it dies. Delete the setting once the engine runs on another machine. A free
Render service sleeps when nobody visits, and scraping stops while it sleeps.

On a separate machine, its `environments.secrets.json` needs only `DATABASE_URL`, `R2_*`, `ADMIN_*`
and any `JOB_*`, `HIRINGCAFE_*` or `CAREER_*` settings. Leave the OpenAI,
Razorpay and Firebase secrets off it. `R2_*` must match the API's values.

Admin > Overview > Scheduler shows where the engine is running. If a second one
is started it waits, and takes over within about 3 minutes if the first dies.

## Day to day

```bash
git pull && bash deploy/deploy.sh                 # update
cd deploy && docker compose logs -f api           # logs
cd deploy && docker compose up -d --force-recreate api   # after editing environments.secrets.json
```

Roll back: `git checkout <old-commit> && bash deploy/deploy.sh`. This does not
undo database migrations, and if the old commit lacks the newest migration file
Alembic will refuse to run; in that case use
`cd deploy && docker compose up -d --build` instead.

## Limits

- Run one instance with one worker: rate limits are kept in memory.
- PDFs are compiled by the external texlive.net service, so resume content is
  sent there and PDF downloads depend on it being up.
- JavaScript-only career pages are not collected (no Chromium in the image).

## Scraper guardrails

- A job source whose scrape fails 3 times in a row (`JOB_SOURCE_FAILURE_LIMIT`)
  stops running on schedule. Admins listed in `ADMIN_UIDS` / `ADMIN_EMAILS` get
  an in-app notification (bell on the Jobs page), and it shows as blocked in
  Admin > Source health, where it can be reset.
- HiringCafe may answer 403 from EC2 even when it works from a home connection,
  because Cloudflare trusts data-centre IP addresses less. Run one scrape from
  the server and check the result before relying on it.
