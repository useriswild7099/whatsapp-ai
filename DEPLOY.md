# Deploying Chat Insights (Vercel + Oracle Cloud + Cloudflare Tunnel)

## Architecture
- **Frontend & Python API**: Hosted on **Vercel** (`api/index.py` + `vercel.json`).
- **Local AI Model (`qwen3:1.7b` via Ollama)**: Hosted on an **Oracle Cloud Always Free VM** (Ubuntu).
- **Secure Bridge**: **Cloudflare Tunnel (`cloudflared`)** exposes `http://127.0.0.1:11434` over HTTPS without opening any firewall ports on Oracle Cloud.

---

## Step 1: Host Ollama on Oracle Cloud + Cloudflare Tunnel

1. Create an **Ubuntu** VM on Oracle Cloud (Always Free **Ampere A1** with 2–4 OCPUs & 12–24 GB RAM is ideal, or **AMD E2.1.Micro**).
2. SSH into your Oracle Cloud VM and run `oracle_setup.sh`:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/useriswild7099/whatsapp-ai/main/oracle_setup.sh -o oracle_setup.sh
   chmod +x oracle_setup.sh
   ./oracle_setup.sh
   ```
3. **Option A — Instant Free Quick Tunnel (No Cloudflare account needed)**:
   `oracle_setup.sh` will print a URL like `https://random-words.trycloudflare.com`.
   *(Keep it running in `tmux` or `screen` if using Quick Tunnel.)*
4. **Option B — Permanent Named Tunnel (Recommended for production)**:
   - Sign in to **Cloudflare Zero Trust** (free tier) → **Networks** → **Tunnels** → **Create a tunnel**.
   - Point the Public Hostname (e.g. `ollama.yourdomain.com`) to `http://127.0.0.1:11434`.
   - Copy the tunnel token and run:
     ```bash
     CF_TUNNEL_TOKEN="YOUR_TOKEN" ./oracle_setup.sh
     ```
   - *(Optional security)*: Add a **Cloudflare Access** Service Token policy on that hostname and copy `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET`.

---

## Step 2: Deploy to Vercel

1. Push this repository to `https://github.com/useriswild7099/whatsapp-ai`.
2. Go to [vercel.com/new](https://vercel.com/new) and import `useriswild7099/whatsapp-ai`.
3. Add the following **Environment Variables** in Vercel:
   - `OLLAMA_URL` = `https://your-tunnel-url` *(no trailing slash)*
   - `OLLAMA_MODEL` = `qwen3:1.7b`
   - *(Optional, if using Cloudflare Access Service Token)*:
     - `CF_ACCESS_CLIENT_ID` = `<your-client-id>`
     - `CF_ACCESS_CLIENT_SECRET` = `<your-client-secret>`
4. Click **Deploy**.
