# Deploys the backend from this Windows PC to an AWS EC2 server (Ubuntu).
# Run it for the first install and for every update. Steps: deploy/README.md
#
#   powershell -ExecutionPolicy Bypass -File deploy\deploy-from-pc.ps1 -ServerIp 13.200.1.2 -KeyFile C:\keys\rezjd.pem
#
# It sends the last COMMITTED code plus the secret files over SSH. The server
# needs no GitHub login. Nothing secret is printed.
param(
    [Parameter(Mandatory = $true)][string]$ServerIp,
    [Parameter(Mandatory = $true)][string]$KeyFile,
    [string]$Domain = "api.rezjd.in",
    [string]$User = "ubuntu"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Stop-Deploy([string]$Message) {
    Write-Host ""
    Write-Host "STOPPED: $Message" -ForegroundColor Red
    exit 1
}
function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "== $Message" -ForegroundColor Cyan
}

Write-Step "Checking this PC"
foreach ($tool in "git", "ssh", "scp") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Stop-Deploy "$tool is not installed." }
}
if (-not (Test-Path -LiteralPath $KeyFile -PathType Leaf)) { Stop-Deploy "key file not found: $KeyFile" }
$secretFile = Join-Path $root "environments.secrets.json"
$firebaseFile = Join-Path $root "secrets\rezjd-service-account.json"
foreach ($file in $secretFile, $firebaseFile) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { Stop-Deploy "missing file: $file" }
}
try { $live = (Get-Content -LiteralPath $secretFile -Raw | ConvertFrom-Json).production }
catch { Stop-Deploy "environments.secrets.json is not valid JSON. Check the last edit (a missing comma or quote)." }
$needed = "DATABASE_URL", "OPENAI_API_KEY", "RAZORPAY_KEY_ID", "RAZORPAY_KEY_SECRET", "RAZORPAY_WEBHOOK_SECRET"
$blank = @($needed | Where-Object { -not $live.$_ })
if ($blank.Count) { Stop-Deploy "fill these in under 'production' in environments.secrets.json: $($blank -join ', ')" }
if (-not "$($live.RAZORPAY_KEY_ID)".StartsWith("rzp_live_")) {
    Write-Host "WARNING: RAZORPAY_KEY_ID is not a live key, so real payments will not work." -ForegroundColor Yellow
}

$commit = git -C $root log -1 --format="%h %s"
if ($LASTEXITCODE -ne 0) { Stop-Deploy "could not read the git history." }
if (git -C $root status --porcelain) {
    Write-Host "WARNING: some changes are not committed. They will NOT be deployed." -ForegroundColor Yellow
}

Write-Step "Checking that $Domain points to $ServerIp"
$found = @()
try { $found = @(Resolve-DnsName -Name $Domain -Type A -DnsOnly -ErrorAction Stop | Where-Object { $_.IPAddress } | ForEach-Object { $_.IPAddress }) } catch { }
if ($found -notcontains $ServerIp) {
    $now = if ($found.Count) { $found -join ", " } else { "nothing" }
    Stop-Deploy "$Domain points to $now. Add a DNS A record: name '$($Domain.Split('.')[0])', value $ServerIp. Wait a few minutes and run this again. HTTPS cannot work without it."
}

Write-Host ""
Write-Host "Code:     $commit"
Write-Host "Server:   $User@$ServerIp"
Write-Host "Address:  https://$Domain"
Write-Host "This also applies new database migrations to the LIVE database."
if ((Read-Host "Type yes to deploy") -ne "yes") { Stop-Deploy "nothing was changed." }

$target = "$User@$ServerIp"
$ssh = @("-i", $KeyFile, "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30")
$package = Join-Path ([IO.Path]::GetTempPath()) "rezjd-code.tgz"
try {
    Write-Step "Packing the code"
    git -C $root -c core.autocrlf=false archive --format=tar.gz -o $package HEAD
    if ($LASTEXITCODE -ne 0) { Stop-Deploy "could not pack the code." }

    Write-Step "Sending it to the server"
    ssh @ssh $target "mkdir -p ~/rezjd_upload && chmod 700 ~/rezjd_upload"
    if ($LASTEXITCODE -ne 0) {
        Stop-Deploy "could not log in. Check the IP, the key file, and that the security group allows port 22 from your IP. If ssh says the key's permissions are too open, move the key into C:\Users\$env:USERNAME\.ssh"
    }
    scp @ssh $package "${target}:rezjd_upload/code.tgz"
    if ($LASTEXITCODE -ne 0) { Stop-Deploy "could not send the code." }
    scp @ssh $secretFile $firebaseFile "${target}:rezjd_upload/"
    if ($LASTEXITCODE -ne 0) { Stop-Deploy "could not send the secret files." }

    Write-Step "Preparing the server (the first time takes a few minutes)"
    ssh @ssh $target "cd ~/rezjd_upload && rm -rf code && mkdir code && tar -xzf code.tgz -C code && bash code/deploy/server-install.sh $Domain"
    if ($LASTEXITCODE -ne 0) { Stop-Deploy "the server could not be prepared. The message is above." }

    # A new login, so that a first install may use docker without sudo.
    Write-Step "Building and starting"
    ssh @ssh $target "bash ~/rezjd_backend/deploy/deploy.sh"
    if ($LASTEXITCODE -ne 0) { Stop-Deploy "the deploy failed. The reason is above. 'Go back' in deploy/README.md restores the last version." }
}
finally {
    Remove-Item -LiteralPath $package -Force -ErrorAction SilentlyContinue
}

Write-Step "Checking https://$Domain/healthz"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ok = $false
foreach ($try in 1..12) {
    try {
        $health = Invoke-RestMethod -Uri "https://$Domain/healthz" -TimeoutSec 10
        if ($health.status -eq "ok") { $ok = $true; break }
    } catch { }
    Start-Sleep -Seconds 10
}
if (-not $ok) {
    Stop-Deploy "the app runs on the server, but https://$Domain does not answer yet. Check that ports 80 and 443 are open in the security group, then open the address in a browser."
}
Write-Host ""
Write-Host "DONE. The backend is live at https://$Domain" -ForegroundColor Green
