import json
import os
import re
import time
import urllib.error
import urllib.request


def _load_local_env():
    """Loads .env file into os.environ if present (without overwriting existing env vars)."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_local_env()

AI_PROVIDER = os.environ.get("AI_PROVIDER", "auto").strip().lower()  # auto | ollama | api
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "").strip()
CF_ACCESS_CLIENT_ID = os.environ.get("CF_ACCESS_CLIENT_ID", "").strip()
CF_ACCESS_CLIENT_SECRET = os.environ.get("CF_ACCESS_CLIENT_SECRET", "").strip()
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "25"))
MAX_SUMMARY_CHUNKS = int(os.environ.get("MAX_SUMMARY_CHUNKS", "6" if os.environ.get("VERCEL") else "10"))

# Free OpenAI-compatible API providers (no credit card required)
PROVIDER_ENDPOINTS = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free"),
    "github": ("https://models.inference.ai.azure.com", "gpt-4o-mini"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
}

KEY_PREFIX_PROVIDERS = [
    ("AIza", "gemini"),
    ("gsk_", "groq"),
    ("sk-or-", "openrouter"),
    ("ghp_", "github"),
    ("github_pat_", "github"),
    ("sk-", "openai"),
]

FREE_API_PROVIDERS = [
    ("AI_API_KEY", os.environ.get("AI_API_BASE_URL", "").rstrip("/"), os.environ.get("AI_API_MODEL", "")),
    ("GROQ_API_KEY", *PROVIDER_ENDPOINTS["groq"]),
    ("GEMINI_API_KEY", *PROVIDER_ENDPOINTS["gemini"]),
    ("OPENROUTER_API_KEY", *PROVIDER_ENDPOINTS["openrouter"]),
    ("GITHUB_TOKEN", *PROVIDER_ENDPOINTS["github"]),
]


def _ollama_headers(include_json=False):
    """Builds request headers with browser User-Agent (avoids Cloudflare 1010 blocks) and optional auth."""
    headers = {"User-Agent": "ChatInsights/1.0"}
    if include_json:
        headers["Content-Type"] = "application/json"
    if OLLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {OLLAMA_API_KEY}"
    if CF_ACCESS_CLIENT_ID and CF_ACCESS_CLIENT_SECRET:
        headers["CF-Access-Client-Id"] = CF_ACCESS_CLIENT_ID
        headers["CF-Access-Client-Secret"] = CF_ACCESS_CLIENT_SECRET
    return headers


def _clean_and_parse_json(raw_text):
    """Strips reasoning blocks, markdown fences, and common LLM JSON quirks."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start == -1 or end <= start:
        raise ValueError(f"Ollama did not return valid JSON: {cleaned[:200]}")

    json_str = cleaned[start:end]
    # Remove trailing commas before closing } or ]
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
    # Normalize curly quotes that break JSON parsing
    json_str = (
        json_str.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )

    return json.loads(json_str)


def _resolve_ollama_model():
    """Verifies Ollama is running and selects DEFAULT_MODEL or the first installed model."""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", headers=_ollama_headers())
        with urllib.request.urlopen(req, timeout=2) as res:
            data = json.loads(res.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Ensure Ollama and your Cloudflare Tunnel are running."
        )

    if not models:
        raise RuntimeError(
            f"No Ollama models installed. Run 'ollama pull {DEFAULT_MODEL}' in your terminal first."
        )

    if DEFAULT_MODEL in models:
        return DEFAULT_MODEL

    base_target = DEFAULT_MODEL.split(":")[0]
    for m in models:
        if m.startswith(base_target):
            return m

    return models[0]


def ask_ollama(prompt, temperature=0.5, max_tokens=None):
    """Sends a local generation request to Ollama with repetition guards and automatic retry."""
    model = _resolve_ollama_model()
    last_error = None

    for attempt in range(2):
        current_prompt = (
            prompt
            if attempt == 0
            else f"{prompt}\n\nIMPORTANT: Return strictly valid JSON only. Escape all double quotes inside strings."
        )

        payload = json.dumps({
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise JSON assistant. Output only valid, compact JSON with no extra commentary.",
                },
                {
                    "role": "user",
                    "content": current_prompt,
                },
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": temperature if attempt == 0 else 0.35,
                "repeat_penalty": 1.15 if attempt == 0 else 1.25,
                "repeat_last_n": 64,
                "top_p": 0.9,
                "top_k": 40,
                "num_ctx": 2048,
                "num_predict": max_tokens or 600,
            },
            "think": False,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=payload,
            headers=_ollama_headers(include_json=True),
        )
        try:
            with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as res:
                data = json.loads(res.read().decode("utf-8"))
                raw_content = data.get("message", {}).get("content", "")
                if not raw_content.strip():
                    last_error = ValueError("Model returned empty response")
                    continue
                return _clean_and_parse_json(raw_content)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            if "token repeat limit reached" in detail and attempt == 0:
                last_error = RuntimeError(f"Ollama HTTP {e.code}: {detail}")
                continue
            raise RuntimeError(f"Ollama HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RuntimeError(
                f"Ollama unreachable or timed out at {OLLAMA_URL} ({e}). "
                "Make sure Ollama is running, or paste a free Groq/Gemini API key in AI Settings."
            )
        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            continue

    raise ValueError(f"Model produced malformed JSON after retry: {last_error}")


def _detect_provider_from_key(api_key):
    """Infers provider from common API key prefixes when user leaves provider on 'auto'."""
    for prefix, provider in KEY_PREFIX_PROVIDERS:
        if api_key.startswith(prefix):
            return provider
    return "groq"


def _discover_models(base_url, api_key):
    """Queries GET /models on any OpenAI-compatible endpoint to find live chat-capable models."""
    models_url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(
        models_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "ChatInsights/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            payload = json.loads(res.read().decode("utf-8"))
    except Exception:
        return []

    raw_items = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        return []

    skip_terms = ("embed", "whisper", "tts", "dall-e", "imagen", "veo", "moderation", "audio", "transcribe", "aqa")
    prefer_terms = ("flash", "free", "mini", "8b", "70b", "versatile", "gpt", "llama", "gemini", "qwen")

    candidates = []
    for item in raw_items:
        mid = (item.get("id") or item.get("name") or "").strip()
        if not mid:
            continue
        mid = mid.removeprefix("models/")
        low = mid.lower()
        if any(t in low for t in skip_terms):
            continue
        score = sum(1 for t in prefer_terms if t in low)
        candidates.append((score, mid))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [mid for _, mid in candidates[:6]]


def _resolve_free_api(ai_config=None):
    """Resolves per-request user API config first, then falls back to server env vars."""
    if ai_config and (ai_config.get("api_key") or "").strip():
        api_key = ai_config["api_key"].strip()
        provider = (ai_config.get("provider") or "auto").strip().lower()
        if provider == "auto":
            provider = _detect_provider_from_key(api_key)
        custom_model = (ai_config.get("model") or "").strip()
        if provider == "custom":
            base_url = (ai_config.get("base_url") or "").strip().rstrip("/")
            if not base_url:
                raise RuntimeError("Custom provider requires a Base URL (e.g. https://api.groq.com/openai/v1).")
            if not custom_model:
                discovered = _discover_models(base_url, api_key)
                if not discovered:
                    raise RuntimeError("Custom provider requires a Model name (auto-discovery found none).")
                custom_model = discovered[0]
            return base_url, api_key, custom_model
        base_url, default_model = PROVIDER_ENDPOINTS.get(provider, PROVIDER_ENDPOINTS["groq"])
        return base_url, api_key, custom_model or default_model

    override_model = os.environ.get("AI_API_MODEL", "").strip()
    for env_key, base_url, default_model in FREE_API_PROVIDERS:
        api_key = os.environ.get(env_key, "").strip()
        if api_key and base_url:
            return base_url, api_key, override_model or default_model
    return None


def ask_cloud_api(prompt, temperature=0.5, ai_config=None, max_tokens=None):
    """Calls any OpenAI-compatible API with automatic live model discovery if a model is 404/deprecated."""
    resolved = _resolve_free_api(ai_config=ai_config)
    if not resolved:
        raise RuntimeError(
            "No API key configured. Enter your free Groq/Gemini/OpenRouter key in AI Settings above, or set it on the server."
        )

    base_url, api_key, primary_model = resolved
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    tried_models = []
    candidate_models = [primary_model]
    last_error = None

    while candidate_models:
        model = candidate_models.pop(0)
        if model in tried_models:
            continue
        tried_models.append(model)

        for attempt in range(2):
            current_prompt = (
                prompt
                if attempt == 0
                else f"{prompt}\n\nIMPORTANT: Return strictly valid JSON only. Escape all double quotes inside strings."
            )
            payload = json.dumps({
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a precise JSON assistant. Output only valid, compact JSON with no extra commentary.",
                    },
                    {"role": "user", "content": current_prompt},
                ],
                "temperature": temperature if attempt == 0 else 0.35,
                "max_tokens": max_tokens or 700,
            }).encode("utf-8")

            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "ChatInsights/1.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as res:
                    data = json.loads(res.read().decode("utf-8"))
                    raw_content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                    if not raw_content.strip():
                        last_error = ValueError("Cloud API returned empty response")
                        continue
                    return _clean_and_parse_json(raw_content)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="ignore")
                # Self-heal on 400/404 (deprecated/unknown) or 429/5xx (high demand / rate limit):
                # discover live models on this provider and fail over to the next available model
                if e.code in (400, 404, 429, 500, 502, 503, 504) and len(tried_models) < 3:
                    if e.code in (429, 500, 502, 503, 504):
                        time.sleep(0.5)
                    suggested = re.findall(r"(?:models/|use\s+)([a-zA-Z0-9._:/-]+)", detail)
                    discovered = _discover_models(base_url, api_key)
                    for m in [*suggested, *discovered]:
                        clean_m = m.strip(".,\"'`).")
                        if clean_m and clean_m not in tried_models and clean_m not in candidate_models:
                            candidate_models.append(clean_m)
                    if candidate_models:
                        last_error = RuntimeError(f"Cloud API HTTP {e.code}: {detail[:300]}")
                        break
                raise RuntimeError(f"Cloud API HTTP {e.code}: {detail[:300]}")
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise RuntimeError(f"Cloud API unreachable or timed out ({base_url}): {e}")
            except (json.JSONDecodeError, ValueError) as e:
                last_error = e
                continue

    raise ValueError(f"Cloud API failed after trying models {tried_models}: {last_error}")


def ask_ai(prompt, temperature=0.5, ai_config=None, max_tokens=None):
    """Hybrid router: uses user's BYOK API key if provided, else local/tunneled Ollama, else server free Cloud API."""
    if ai_config and (ai_config.get("api_key") or "").strip():
        try:
            return ask_cloud_api(prompt, temperature=temperature, ai_config=ai_config, max_tokens=max_tokens)
        except Exception as api_err:
            if AI_PROVIDER == "auto":
                try:
                    return ask_ollama(prompt, temperature=temperature, max_tokens=max_tokens)
                except Exception:
                    pass
            raise api_err
    if AI_PROVIDER == "api":
        return ask_cloud_api(prompt, temperature=temperature, max_tokens=max_tokens)
    if AI_PROVIDER == "ollama":
        return ask_ollama(prompt, temperature=temperature, max_tokens=max_tokens)

    # Auto hybrid mode: skip local Ollama check if running on Vercel without a remote tunnel URL
    is_local_ollama = "127.0.0.1" in OLLAMA_URL or "localhost" in OLLAMA_URL
    if os.environ.get("VERCEL") and is_local_ollama:
        if _resolve_free_api():
            return ask_cloud_api(prompt, temperature=temperature, max_tokens=max_tokens)
        raise RuntimeError("No API key configured. Open AI Settings and paste a free Groq / Gemini / OpenRouter key.")

    try:
        return ask_ollama(prompt, temperature=temperature, max_tokens=max_tokens)
    except RuntimeError as ollama_err:
        if _resolve_free_api():
            return ask_cloud_api(prompt, temperature=temperature, max_tokens=max_tokens)
        raise RuntimeError(
            f"{ollama_err} Or paste a free Groq / Gemini / OpenRouter API key in AI Settings."
        )

def generate_deep_profile(target_user, relationship, stats_summary, sample_messages, ai_config=None):
    transcript = "\n".join(sample_messages[-45:])
    prompt = f"""You are an expert communication analyst.
Analyze participant "{target_user}" in a WhatsApp chat.
Relationship context: {relationship}.

Quantitative Telemetry:
{json.dumps(stats_summary)}

Recent Messages Sample:
{transcript}

Understand Hinglish, Assaminglish, and English nuances naturally.
Return ONLY valid JSON with these exact keys:
{{
  "communication_style": "2-sentence summary of how they text",
  "emotional_or_work_vibe": "Current warmth, engagement, or professional alignment",
  "green_flags": ["point 1", "point 2"],
  "friction_triggers": ["trigger 1", "trigger 2"],
  "how_to_communicate_better": "2 concrete tips tailored to this relationship"
}}"""
    return ask_ai(prompt, temperature=0.4, ai_config=ai_config)


def generate_next_replies(my_name, target_user, relationship, recent_messages, user_goal="", ai_config=None):
    transcript = "\n".join(recent_messages[-16:])
    prompt = f"""You are a WhatsApp reply co-pilot for "{my_name}".
Recipient: "{target_user}" | Relationship: {relationship}.
Goal: {user_goal or "Keep the conversation natural and effective"}.

LANGUAGE DETECTION & STYLE RULES:
- Detect the exact language mix in the chat:
  - Assaminglish (words like: ase, nki, moi, toi, tumi, jaba, hoise, kiba, kene, lage, korisu) -> Reply in natural Assaminglish + English.
  - Hinglish (words like: kya, bhai, yaar, hai, nahi, kab, chal, scene) -> Reply in natural Hinglish.
  - English -> Reply in natural English matching their formality.
- Never invent broken words. Keep replies short (1-2 sentences) like real WhatsApp texts.

Example (Assaminglish):
Chat: "Oi kal class ase nki? Tumi jaba ne?" | Goal: "Confirm going together"
Output:
{{
  "detected_language_style": "Assaminglish",
  "context_read": "Asking if there is class tomorrow and whether you are going.",
  "replies": [
    {{"tone": "Natural / Warm", "text": "Haan ase sage, 10ta baje. Ekloge jam de, ready hoi thakibi."}},
    {{"tone": "Witty / Engaging", "text": "Class tu ase buli hunisu, attendance r karone holeo jabo lagibo. Tumi uthiba ne time ot?"}},
    {{"tone": "Direct / Clear", "text": "Haan moi jam, 9:45 ot log pam."}}
  ]
}}

Now generate for this actual chat:
Recent Chat Context:
{transcript}

Return ONLY valid JSON with the exact same keys ("detected_language_style", "context_read", "replies")."""
    return ask_ai(prompt, temperature=0.55, ai_config=ai_config)


def _densify_transcript(formatted_messages, max_messages=75):
    """Filters low-signal chatter (one-word acknowledgments, reactions) and uniformly samples across time."""
    if not formatted_messages:
        return []

    low_signal_pattern = re.compile(
        r"^(ok+|k|hmm+|haan+|haanji|yes|yeah|no|nah|acha|accha|thik|thik ase|theek|sahi|sahi hai|nice|cool|done|bye|gn|gm|good night|good morning|lol|haha+|rofl|👍+|❤️+|😂+|🙏+|🔥+|✨+|🙌+|🎉+|💯+)$",
        re.IGNORECASE,
    )

    high_signal = []
    for line in formatted_messages:
        m_lower = line.lower()
        if "<media omitted>" in m_lower or "omitted>" in m_lower or "this message was deleted" in m_lower:
            continue

        parts = line.split(": ", 1)
        if len(parts) == 2:
            speaker_prefix, text = parts
            clean_text = text.strip()
            if low_signal_pattern.match(clean_text) or len(clean_text) <= 1:
                continue
            if len(clean_text) > 220:
                clean_text = clean_text[:220] + "..."
            high_signal.append(f"{speaker_prefix}: {clean_text}")
        else:
            high_signal.append(line)

    if not high_signal:
        high_signal = formatted_messages[:max_messages]

    if len(high_signal) <= max_messages:
        return high_signal

    # Stratified temporal sampling (30% opening, 40% middle developments, 30% recent decisions)
    head_n = int(max_messages * 0.30)
    tail_n = int(max_messages * 0.30)
    mid_n = max_messages - head_n - tail_n

    head = high_signal[:head_n]
    tail = high_signal[-tail_n:]
    mid_pool = high_signal[head_n:-tail_n]
    if len(mid_pool) > mid_n:
        step = len(mid_pool) / float(mid_n)
        mid = [mid_pool[int(i * step)] for i in range(mid_n)]
    else:
        mid = mid_pool

    return head + mid + tail


def summarize_full_chat(formatted_messages, focus_topic="", ai_config=None):
    """Summarizes an entire chat in a single ultra-fast, high-density LLM pass (2-4 seconds)."""
    if not formatted_messages:
        raise ValueError("No text messages found to summarize.")

    dense_messages = _densify_transcript(formatted_messages, max_messages=75)
    transcript = "\n".join(dense_messages)

    focus_line = f"Special focus requested by user: {focus_topic}" if focus_topic else ""

    prompt = f"""You are an executive assistant summarizing a WhatsApp conversation.
{focus_line}

Chat Transcript ({len(dense_messages)} key messages sampled across timeline):
{transcript}

Synthesize everything into a clear, structured final summary.
Understand Hinglish, Assaminglish, and English naturally.
Return ONLY valid JSON with these exact keys:
{{
  "tldr": "3-4 sentence high-level overview of the entire conversation",
  "key_topics": ["Topic 1", "Topic 2", "Topic 3", "Topic 4"],
  "decisions_and_plans": ["Decision/date/plan 1", "Decision/date/plan 2"],
  "unresolved_or_pending": ["Pending item or open question 1"]
}}"""
    return ask_ai(prompt, temperature=0.35, ai_config=ai_config, max_tokens=550)
