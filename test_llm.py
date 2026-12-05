"""
test_llm.py - check your LLM key/model/URL BEFORE starting the backend.

Uses the same environment variables as backend.py and sends one tiny question.
Nothing is downloaded.

Run (PowerShell):
  $env:LLM_API_KEY  = "your_key"
  $env:LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"   # skip for Groq
  $env:LLM_MODEL    = "gemini-3.1-flash-lite"                                      # skip for Groq
  python test_llm.py
"""

import os
import sys

import requests

base = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
key = os.environ.get("LLM_API_KEY")
model = os.environ.get("LLM_MODEL", "llama-3.1-8b-instant")
max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "1024"))

if not key:
    sys.exit("LLM_API_KEY is not set. In PowerShell run: $env:LLM_API_KEY = 'your_key'")

payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Reply with the single word OK."}],
    "max_tokens": max_tokens,
}
if os.environ.get("LLM_REASONING_EFFORT"):
    payload["reasoning_effort"] = os.environ["LLM_REASONING_EFFORT"]

print(f"URL:   {base.rstrip('/')}/chat/completions")
print(f"Model: {model}")
try:
    r = requests.post(
        base.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
        timeout=60,
    )
except requests.exceptions.RequestException as e:
    sys.exit(f"FAILED to reach the provider: {e}")

if r.status_code != 200:
    sys.exit(f"FAILED  HTTP {r.status_code}: {r.text[:400]}")

try:
    text = r.json()["choices"][0]["message"].get("content")
except (KeyError, IndexError, ValueError):
    sys.exit(f"FAILED  unexpected response: {r.text[:400]}")

if text and text.strip():
    print(f"WORKS  reply: {text.strip()[:80]}")
else:
    print("CONNECTED but the reply was empty. A 'thinking' model may have used all its tokens.")
    print("Try: $env:LLM_MAX_TOKENS = '2048'   or   $env:LLM_REASONING_EFFORT = 'low'")
