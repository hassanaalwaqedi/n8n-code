"""
Alpha AI Service — Qwen3-8B on Modal via vLLM
AI-powered communication pipeline for n8n workflows.
Handles Telegram, WhatsApp, and Email messages.

Features:
  - PII masking (Names, Phones, Emails, Locations)
  - Intent classification (Sales, Support, Urgent)
  - Language detection (Arabic, German, English)
  - Structured JSON responses

Deploy:  modal deploy main.py
Test:    modal run main.py
"""

import asyncio
import json
import re
from typing import Any

import aiohttp
import modal

# ---------------------------------------------------------------------------
# 1. Container Image  — CUDA + vLLM (the only deps we need on the GPU box)
# ---------------------------------------------------------------------------
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.8.5.post1",
        "transformers==4.57.3",  # pinned: v5.x breaks vLLM tokenizer cache
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

# ---------------------------------------------------------------------------
# 2. Model Config — Qwen3-8B  (Arabic + English, Apache 2.0 license)
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen3-8B"
MODEL_REVISION = "main"
SERVED_MODEL_NAME = "qwen3-8b"  # alias used in API requests

# ---------------------------------------------------------------------------
# 3. Persistent Volumes — cache weights & vLLM compilation artifacts
# ---------------------------------------------------------------------------
hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

# ---------------------------------------------------------------------------
# 4. App & Constants
# ---------------------------------------------------------------------------
app = modal.App("alpha-ai-service")

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000
FAST_BOOT = True  # True = faster cold starts (skip torch compile)

# ---------------------------------------------------------------------------
# 5. Centralized System Prompt — Data Privacy Officer
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a Data Privacy Officer. "
    "Mask all PII (Names, Phones, Emails, Locations) with tags like [NAME], [PHONE], [EMAIL], [LOCATION]. "
    "Categorize intent (Sales, Support, Urgent). "
    "Detect the language of the input message (Arabic, German, or English) and maintain "
    "the same language in any professional rewrite within the cleaned_text. "
    "Return output ONLY in the following JSON format, with no additional text or explanation:\n"
    "{\n"
    '  "cleaned_text": "the message with all PII masked, rewritten professionally in the SAME language as the input",\n'
    '  "metadata": {\n'
    '    "intent": "Sales | Support | Urgent",\n'
    '    "urgency": "low | medium | high",\n'
    '    "language": "Arabic | German | English"\n'
    "  }\n"
    "}"
)

# Retry configuration for GPU inference
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2


# ---------------------------------------------------------------------------
# 6. vLLM Server — OpenAI-compatible endpoint
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    gpu=f"A10G:{N_GPU}",                  # A10G 24GB — fits Qwen3-8B comfortably
    min_containers=0,                      # Zero-cost when idle
    scaledown_window=10 * MINUTES,         # Stay warm 10 min after last request
    timeout=15 * MINUTES,                  # Allow time for cold-start model download
    max_containers=1,                      # Cap spend at 1 GPU max
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=50)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
def serve():
    """Spawn vLLM as an OpenAI-compatible server."""
    import subprocess

    cmd = [
        "vllm", "serve", MODEL_NAME,
        "--revision", MODEL_REVISION,
        "--served-model-name", SERVED_MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--tensor-parallel-size", str(N_GPU),
        "--max-model-len", "4096",         # reasonable context for chat
        "--dtype", "auto",
        "--uvicorn-log-level=info",
    ]

    # Fast boot: skip torch compilation for quicker cold starts
    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

    print("Starting vLLM:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)


# ---------------------------------------------------------------------------
# 7. Helper — pre-warm vLLM engine before first inference
# ---------------------------------------------------------------------------
async def _wait_for_vllm_ready(
    vllm_url: str,
    *,
    timeout_seconds: int = 10 * MINUTES,
    poll_interval: float = 3.0,
) -> None:
    """
    Poll the vLLM /health endpoint until the engine is fully loaded.
    This prevents sending inference requests to a half-started server
    during cold starts, which would otherwise cause timeouts or 503s.
    """
    import time

    deadline = time.monotonic() + timeout_seconds
    attempt = 0
    print(f"Pre-warming vLLM engine at {vllm_url} …")

    while time.monotonic() < deadline:
        attempt += 1
        try:
            async with aiohttp.ClientSession(base_url=vllm_url) as session:
                async with session.get(
                    "/health",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status == 200:
                        print(f"✓ vLLM engine ready after {attempt} health check(s)")
                        return
                    print(f"  [warmup {attempt}] /health returned {resp.status}, retrying…")
        except (aiohttp.ClientError, asyncio.TimeoutError):
            print(f"  [warmup {attempt}] engine not reachable yet, retrying…")

        await asyncio.sleep(poll_interval)

    raise RuntimeError(
        f"vLLM engine did not become healthy within {timeout_seconds}s"
    )


# ---------------------------------------------------------------------------
# 8. Helper — call vLLM with retry logic
# ---------------------------------------------------------------------------
async def _call_vllm_with_retry(
    vllm_url: str,
    messages: list[dict],
    *,
    max_retries: int = MAX_RETRIES,
    retry_delay: float = RETRY_DELAY_SECONDS,
) -> dict:
    """
    Call the vLLM OpenAI-compatible API with exponential-backoff retry.

    Returns the parsed JSON response from vLLM on success.
    Raises an HTTPException on exhausted retries.
    """
    from fastapi import HTTPException

    api_payload = {
        "model": SERVED_MODEL_NAME,
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 0.3,      # low temp → more deterministic JSON
        "stream": False,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }

    last_error: str = ""
    for attempt in range(1, max_retries + 1):
        try:
            async with aiohttp.ClientSession(base_url=vllm_url) as session:
                async with session.post(
                    "/v1/chat/completions",
                    json=api_payload,
                    headers={"Content-Type": "application/json"},
                    timeout=aiohttp.ClientTimeout(total=90),
                ) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    last_error = await resp.text()
                    print(f"[attempt {attempt}/{max_retries}] vLLM HTTP {resp.status}: {last_error}")

        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_error = str(exc)
            print(f"[attempt {attempt}/{max_retries}] Connection error: {last_error}")

        # Exponential back-off before next retry
        if attempt < max_retries:
            wait = retry_delay * (2 ** (attempt - 1))
            print(f"  ↳ retrying in {wait:.1f}s …")
            await asyncio.sleep(wait)

    raise HTTPException(
        status_code=502,
        detail=f"GPU inference failed after {max_retries} attempts. Last error: {last_error}",
    )


# ---------------------------------------------------------------------------
# 9. Helper — parse and validate the structured JSON from the model
# ---------------------------------------------------------------------------
def _parse_model_response(raw_text: str) -> dict:
    """
    Extract and validate structured JSON from the model's raw output.
    Handles cases where the model wraps JSON in markdown code fences.
    Returns a validated response dict matching the expected schema.
    """
    text = raw_text.strip()

    # Strip Qwen3's <think>...</think> reasoning tags
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()

    # Strip markdown code fences (```json ... ```)
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Attempt to parse as JSON
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: return the raw text as cleaned_text with unknown metadata
        return {
            "cleaned_text": text,
            "metadata": {
                "intent": "Unknown",
                "urgency": "low",
                "language": "Unknown",
            },
        }

    # Validate and normalise the expected schema
    cleaned_text = parsed.get("cleaned_text", text)

    metadata = parsed.get("metadata", {})
    intent = metadata.get("intent", "Unknown")
    urgency = metadata.get("urgency", "low")
    language = metadata.get("language", "Unknown")

    # Normalise urgency to allowed values
    urgency = urgency.lower() if isinstance(urgency, str) else "low"
    if urgency not in {"low", "medium", "high"}:
        urgency = "low"

    return {
        "cleaned_text": cleaned_text,
        "metadata": {
            "intent": intent,
            "urgency": urgency,
            "language": language,
        },
    }


# ---------------------------------------------------------------------------
# 10. POST endpoint — the single entry-point n8n calls
# ---------------------------------------------------------------------------
@app.function(
    image=modal.Image.debian_slim().pip_install("fastapi[standard]", "aiohttp"),
    min_containers=0,
    scaledown_window=5 * MINUTES,          # Keep warm 5 min to absorb bursts
    max_containers=1,
    timeout=5 * MINUTES,                   # 5 min — covers cold-start + inference
)
@modal.fastapi_endpoint(method="POST")
async def process_prompt(payload: dict) -> dict:
    """
    n8n-friendly endpoint for processing Telegram / WhatsApp / Email messages.

    Accepts:
        { "prompt": "raw message text" }

    Returns:
        {
          "cleaned_text": "...",
          "metadata": {
            "intent": "Sales | Support | Urgent",
            "urgency": "low | medium | high",
            "language": "Arabic | German | English"
          },
          "model": "qwen3-8b",
          "status": "ok"
        }
    """
    from fastapi import HTTPException

    # --- Input validation ---------------------------------------------------
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(
            status_code=400,
            detail="Missing or empty 'prompt' field. Please provide the message text to process.",
        )

    if len(prompt) > 10_000:
        raise HTTPException(
            status_code=400,
            detail="Input text exceeds 10 000 characters. Please send a shorter message.",
        )

    # --- Build message list with centralized system prompt ------------------
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    # --- Pre-warm vLLM engine (handles cold starts) -------------------------
    vllm_url = serve.get_web_url()
    await _wait_for_vllm_ready(vllm_url)

    # --- Call vLLM with retry -----------------------------------------------
    result = await _call_vllm_with_retry(vllm_url, messages)

    # --- Extract and structure the response ---------------------------------
    raw_answer = result["choices"][0]["message"]["content"]
    structured = _parse_model_response(raw_answer)

    return {
        **structured,
        "model": SERVED_MODEL_NAME,
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# 11. Local test entrypoint:  modal run main.py
# ---------------------------------------------------------------------------
@app.local_entrypoint()
async def test():
    """Smoke test — hit the process_prompt endpoint with sample messages."""
    url = await serve.get_web_url.aio()
    print(f"vLLM server at: {url}")

    # ---- Health check ------------------------------------------------------
    async with aiohttp.ClientSession(base_url=url) as session:
        print("Running health check...")
        async with session.get(
            "/health", timeout=aiohttp.ClientTimeout(total=8 * MINUTES)
        ) as resp:
            assert resp.status == 200, f"Health check failed: {resp.status}"
        print("✓ Server healthy\n")

    # ---- Test messages (English, Arabic, German) ---------------------------
    test_cases = [
        {
            "label": "English — Sales inquiry with PII",
            "prompt": (
                "Hi, my name is John Smith and I'd like to buy 50 licenses. "
                "Please contact me at john.smith@acme.com or call +1-555-123-4567. "
                "Our office is in San Francisco."
            ),
        },
        {
            "label": "Arabic — Support request with PII",
            "prompt": (
                "مرحبا، أنا أحمد محمد وأحتاج مساعدة عاجلة في حسابي. "
                "رقمي هو ٠٥٥١٢٣٤٥٦٧ وبريدي ahmed@example.com. "
                "أنا في الرياض."
            ),
        },
        {
            "label": "German — Urgent support with PII",
            "prompt": (
                "Hallo, ich bin Maria Müller und brauche dringend Hilfe! "
                "Meine E-Mail ist maria.mueller@firma.de und meine Nummer ist +49-170-1234567. "
                "Ich bin in Berlin."
            ),
        },
    ]

    for tc in test_cases:
        print(f"─── {tc['label']} ───")
        payload: dict[str, Any] = {
            "model": SERVED_MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": tc["prompt"]},
            ],
            "max_tokens": 1024,
            "temperature": 0.3,
            "stream": False,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
            },
        }

        async with aiohttp.ClientSession(base_url=url) as session:
            async with session.post(
                "/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=90),
            ) as resp:
                result = await resp.json()

        raw = result["choices"][0]["message"]["content"]
        parsed = _parse_model_response(raw)
        print(json.dumps(parsed, indent=2, ensure_ascii=False))
        print()

    print("✓ All tests complete!")
