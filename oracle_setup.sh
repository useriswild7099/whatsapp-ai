#!/usr/bin/env bash
set -euo pipefail

# Oracle Cloud (Ubuntu/Debian, ARM64 or x86_64) Setup Script
# Installs Ollama + qwen3:1.7b + Cloudflare Tunnel (cloudflared)
# Usage:
#   chmod +x oracle_setup.sh
#   ./oracle_setup.sh                     # Starts a free Quick Tunnel (*.trycloudflare.com)
#   CF_TUNNEL_TOKEN=<token> ./oracle_setup.sh  # Installs a persistent Cloudflare Tunnel service

MODEL="${OLLAMA_MODEL:-qwen3:1.7b}"

echo "[1/4] Updating system packages..."
sudo apt-get update -y
sudo apt-get install -y curl ca-certificates

echo "[2/4] Installing Ollama..."
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

sudo systemctl enable ollama
sudo systemctl restart ollama

echo "Waiting for Ollama API on 127.0.0.1:11434..."
for i in $(seq 1 20); do
  if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[3/4] Pulling AI model ($MODEL)..."
ollama pull "$MODEL"

echo "[4/4] Installing Cloudflare Tunnel (cloudflared)..."
if ! command -v cloudflared >/dev/null 2>&1; then
  ARCH="$(dpkg --print-architecture)"
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${ARCH}.deb" -o /tmp/cloudflared.deb
  sudo dpkg -i /tmp/cloudflared.deb
  rm -f /tmp/cloudflared.deb
fi

if [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
  echo "Installing persistent Cloudflare Tunnel systemd service..."
  sudo cloudflared service install "$CF_TUNNEL_TOKEN"
  sudo systemctl enable cloudflared
  sudo systemctl restart cloudflared
  echo "Done! Your persistent Cloudflare Tunnel is running."
  echo "Set OLLAMA_URL in Vercel to your Cloudflare Tunnel hostname (e.g. https://ollama.yourdomain.com)."
else
  echo "=================================================================="
  echo "Setup complete! Starting a free Quick Tunnel (no account needed)."
  echo "Copy the https://xxxx.trycloudflare.com URL printed below and"
  echo "set it as OLLAMA_URL in your Vercel Project Environment Variables."
  echo "Note: For a permanent URL that survives reboots, create a free"
  echo "Cloudflare Zero Trust Tunnel and re-run with CF_TUNNEL_TOKEN=..."
  echo "=================================================================="
  cloudflared tunnel --url http://127.0.0.1:11434
fi
