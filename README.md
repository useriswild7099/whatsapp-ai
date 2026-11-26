# Chat Insights — Conversational Telemetry & Hybrid AI Copilot

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Local%20SLM-Qwen3%20%281.7B--2B%20Q4__K__M%29-792ee5)](https://ollama.com/library/qwen3)
[![Deployment](https://img.shields.io/badge/Deploy-Vercel%20Edge%20%2B%20Serverless-000000?logo=vercel&logoColor=white)](https://vercel.com/)
[![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local%20%2F%20Zero--Data--Retention-10B981)](#privacy--security-architecture)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An academic Machine Learning & Natural Language Processing (ML/DL) system engineered to extract behavioral telemetry, linguistic rhythms, and conversational dynamics from raw WhatsApp message archives. 

Built with a **local-first, hybrid architecture**: deterministic statistical NLP runs client/edge-side, while deep generative reasoning is orchestrated via an on-device Small Language Model (SLM) running on Ollama, with automatic failover to zero-cost cloud LLM APIs (Groq, Gemini, OpenRouter, GitHub Models) and device-level Bring-Your-Own-Key (BYOK) support.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Client["Presentation & Client Layer (Edge CDN / Browser)"]
        A["Landing Page (landing.html)"] -->|CTA Navigation| B["Interactive Dashboard (index.html)"]
        B -->|Upload .txt| C["Web File Reader (In-Memory)"]
        B -->|Optional BYOK| D["Device LocalStorage (API Keys)"]
    end

    subgraph Server["Inference & Telemetry Service (Local HTTP / Vercel Serverless)"]
        E["Request Dispatcher (server.py / api/index.py)"]
        F["Regex Stream Tokenizer (preprocessor.py)"]
        G["Feature Engineering Engine (helper.py)"]
        H["Hybrid AI Router (ai_engine.py)"]
    end

    subgraph ML_NLP["Statistical NLP & Behavioral Feature Extraction"]
        G --> I["Temporal Heatmap & Fourier Rhythms (7x24 Matrix)"]
        G --> J["Turn-Taking & Latency Metrics (Median Reply Lag)"]
        G --> K["Dialect Stopword Filter (Hinglish / Assaminglish)"]
        G --> L["RGBA Transparent WordCloud (Pillow / NumPy)"]
    end

    subgraph AI_Engine["Generative SLM / LLM Pipeline"]
        H -->|Preferred: Local| M["Ollama Service (qwen3:1.7b GGUF)"]
        H -->|Fallback / Remote| N["Cloudflare Tunnel (cloudflared)"]
        H -->|BYOK / Serverless| O["Free Cloud APIs (Groq / Gemini / OpenRouter)"]
        M --> P["Map-Reduce Chunk Summarizer"]
        N --> P
        O --> P
        P --> Q["Hierarchical Conversation TL;DR"]
        H --> R["Deep Profiler & Communication Alignment"]
        H --> S["Context-Aware Code-Mixed Next Reply Generator"]
    end

    C -->|POST /api/analyze| E
    B -->|POST /api/summarize, /api/profile, /api/reply| E
    E --> F --> G
    E --> H
```

---

## Core Scientific & Engineering Modules

### 1. Robust Transcript Normalization & Tokenization (`preprocessor.py`)
- **Heterogeneous Format Parsing**: Ingests raw exported transcripts across Android and iOS formats in both 12-hour AM/PM and 24-hour military timestamping.
- **Unicode Sanitization**: Strips invisible zero-width and non-breaking Unicode artifacts (`\u202f`, `\xa0`, `\u200e`) frequently injected by mobile WhatsApp clients.
- **Multi-line Stream Assembly**: Resolves multi-line messages and system notifications (`group_notification`) into a tabular schema: `['date', 'user', 'message', 'only_date', 'year', 'month', 'day_name', 'hour', 'period']`.

### 2. Behavioral Telemetry & Feature Engineering (`helper.py`)
- **Conversational Initiation Index**: Quantifies relationship balance by tracking conversation restart rates after $\ge 6$ hours of communication dormancy.
- **Turn-Taking & Reply Latency**: Calculates median reply lag (in minutes) exclusively on speaker-transition boundaries, filtering unengaged outliers ($> 12$ hours).
- **Double-Texting Coefficient**: Measures consecutive unprompted follow-up frequency ($\Delta t \ge 2\text{ min}$) per participant.
- **Inquiry & Curiosity Density**: Measures question frequency distribution ($P(\text{contains } ?)$) across participants to infer interpersonal engagement.
- **Diurnal Temporal Density**: Constructs a complete $7 \times 24$ activity matrix over day-of-week and hourly message volume.
- **Code-Mixed Lexicon Curation**: Filters specialized multilingual stop words covering English, Hindi/Hinglish, and Assamese/Assaminglish phonetics without external heavy dependencies.

### 3. Local-First Generative AI Engine (`ai_engine.py`)
- **Map-Reduce Hierarchical Summarization**: Overcomes finite LLM context limits by partitioning conversations into chronological windows ($k = 75$ messages), computing parallel segment-level summaries (Map), and synthesizing high-level executive summaries, decisions, and open items (Reduce).
- **Code-Mixed Dialect Adaptation**: Few-shot contextual guidance conditioned to detect and respond naturally in Assaminglish (*"ase nki"*, *"jam de"*), Hinglish (*"chal scene kya hai"*), or formal English.
- **Self-Healing Provider Fallback**: Automatically discovers live models if a targeted model returns HTTP `404`/`503` (e.g. automatically migrating from deprecated endpoints to live equivalents).
- **Bring-Your-Own-Key (BYOK)**: Enables end users on mobile or desktop to supply their personal API keys directly in the UI. Keys are stored strictly within the client browser's `localStorage` and dispatched per-request over HTTPS, preserving zero server retention.

---

## Repository Structure

```
├── api/
│   └── index.py               # Vercel Serverless entrypoint (BaseHTTPRequestHandler + WSGI app)
├── ai_engine.py               # Local Ollama & Cloud LLM hybrid router (Qwen3, Groq, Gemini)
├── preprocessor.py            # Stream parser, timestamp extraction, Unicode cleaner
├── helper.py                  # Behavioral metrics, timeline analytics, stop-word filter
├── server.py                  # Standalone Python HTTP server & request dispatcher
├── index.html                 # Apple-styled conversational telemetry dashboard
├── landing.html               # High-performance static showcase landing page
├── test_suite.py              # Automated unit and integration test suite
├── vercel.json                # Vercel Edge routing configuration & function limits
├── requirements.txt           # Minimal, lean production dependencies (Vercel-safe)
├── requirements-streamlit.txt # Streamlit & legacy visualization libraries
├── stop_hinglish.txt          # Code-mixed multilingual stop-word lexicon
├── oracle_setup.sh            # Automated bash deployment for Oracle Cloud Always Free VM
├── DEPLOY.md                  # Comprehensive cloud and local deployment guide
├── start.bat                  # One-click Windows launcher (Ollama auto-pull + server launch)
└── .env.example               # Environment variable configuration template
```

---

## Quickstart

### Prerequisites
- **Python 3.10+**
- *(Optional for Local AI)*: [Ollama](https://ollama.com/) with `qwen3:1.7b` installed:
  ```bash
  ollama pull qwen3:1.7b
  ```

### Windows (Automated One-Click)
Double-click `start.bat`. It will automatically:
1. Verify Python virtual environment.
2. Install missing packages from `requirements.txt`.
3. Check and start `ollama serve` in the background (if installed).
4. Auto-pull `qwen3:1.7b` if missing.
5. Launch the application at `http://127.0.0.1:8000`.

### Manual Local Setup (macOS / Linux / Windows)
```bash
# 1. Clone the repository
git clone https://github.com/useriswild7099/whatsapp-ai.git
cd whatsapp-ai

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install production dependencies
pip install -r requirements.txt

# 4. (Optional) Configure environment variables
cp .env.example .env

# 5. Launch local server
python server.py
```
Open **`http://127.0.0.1:8000`** in any web browser.

---

## Deployment Configuration

### Deploying to Vercel
1. Fork or push this repository to GitHub.
2. Import the project into [Vercel](https://vercel.com/new).
3. *(Optional)* Set any of the following environment variables in **Project Settings → Environment Variables**:
   - `GROQ_API_KEY` (Free via [Groq Console](https://console.groq.com/keys))
   - `GEMINI_API_KEY` (Free via [Google AI Studio](https://aistudio.google.com/apikey))
   - `OPENROUTER_API_KEY` (Free via [OpenRouter](https://openrouter.ai/keys))
   - `OLLAMA_URL` (HTTPS URL of your local PC tunneled via Cloudflare Tunnel)
4. Click **Deploy**. Vercel will serve `landing.html` and `index.html` via global Edge CDN, while dispatching `/api/*` requests through serverless Python execution.

---

## Verification & Testing

The repository includes an edge-case test suite validating timestamp parsing, media-only transcripts, and live inference:
```bash
python test_suite.py
```

Expected output:
```text
1. Testing Edge-Case Parser & Stats...
   -> PASSED
2. Testing Media-Only Chat (Empty WordCloud safety)...
   -> PASSED
3. Testing Dispatcher Routes & Vercel WSGI...
   -> PASSED
4. Testing AI Engine (Qwen3 JSON & No-Think)...
   -> PASSED: Assaminglish

ALL BACKEND & VERCEL TESTS PASSED!
```

---

## Privacy & Security Architecture
- **In-Memory Volatile Processing**: Chat records are parsed purely in-memory. No raw messages, transcripts, or user identifiers are ever written to a database or persistent server disk.
- **Client-Side Key Isolation**: Bring-Your-Own-Key credentials never touch backend environment files or configuration databases; they are stored exclusively in the user's browser `localStorage` and passed ephemerally via encrypted HTTPS requests.
- **Full Air-Gapped Operation**: When running locally with `Ollama`, no internet connectivity is required.

---

## License
Distributed under the **MIT License**. See `LICENSE` for details.
