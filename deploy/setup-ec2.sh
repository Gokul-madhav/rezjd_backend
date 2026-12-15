#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu EC2 instance: Docker plus 2 GB of swap.
set -euo pipefail

if [ "$(id -u)" -eq 0 ]; then
  echo "Run this as the normal login user (ubuntu), not root." >&2
  exit 1
fi

if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
  sudo sh /tmp/get-docker.sh
fi
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

if [ -z "$(swapon --show)" ]; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "Done. Log out and back in so you can use docker without sudo."
