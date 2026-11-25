# Deploying Chat Insights (Hybrid Local Ollama + Free Cloud API on Vercel)

## How Hybrid Mode Works (`AI_PROVIDER=auto`)
1. **Local / PC Tunnel (Ollama)**: When running locally (`start.bat`) or when your PC's Ollama is exposed via Cloudflare Tunnel (`OLLAMA_URL`), it uses your local `qwen3:1.7b` model for free.
2. **Automatic Free Cloud API Fallback (No Credit Card!)**: When Ollama isn't running (e.g., on Vercel when your PC is off), it automatically uses any free OpenAI-compatible API key you set:
   - **Groq** (`GROQ_API_KEY`) — free, no credit card, `llama-3.3-70b-versatile`
   - **Google Gemini** (`GEMINI_API_KEY`) — free, no credit card, `gemini-2.5-flash`
   - **OpenRouter** (`OPENROUTER_API_KEY`) — free, no credit card, `meta-llama/llama-3.3-70b-instruct:free`
   - **GitHub Models** (`GITHUB_TOKEN`) — free with your GitHub account, `gpt-4o-mini`

---

## Step 1: Push to GitHub (`https://github.com/useriswild7099/whatsapp-ai`)
```bash
git init
git add .
git commit -m "Make app Vercel-ready with hybrid local Ollama + free API"
git branch -M main
git remote add origin https://github.com/useriswild7099/whatsapp-ai.git
git push -u origin main
```

---

## Step 2: Deploy to Vercel
1. Go to [vercel.com/new](https://vercel.com/new) and import `useriswild7099/whatsapp-ai`.
2. Add **at least one** free API key in **Environment Variables** (so Vercel always works even when your PC is off):
   - `GROQ_API_KEY` = `gsk_...` *(free from [console.groq.com/keys](https://console.groq.com/keys), no credit card)*
   - *(or `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, or `GITHUB_TOKEN`)*
3. *(Optional)* If you also want Vercel to use your PC's local Ollama when your PC is on:
   - On your PC, run: `cloudflared tunnel --url http://127.0.0.1:11434`
   - Set `OLLAMA_URL` = `https://your-tunnel-url.trycloudflare.com` in Vercel.
   - When your PC is on, Vercel uses Ollama; when your PC is off, it automatically falls back to Groq/Gemini!
4. Click **Deploy**.
