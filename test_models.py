"""
test_models.py - find out which Hugging Face models YOUR account can actually use.

Sends one tiny request (max 20 tokens) to each candidate model and prints
WORKS or FAILS. Models that fail cost nothing; each working one uses a
very small amount of your allowance.

Run (with HF_TOKEN set in this terminal):
  python test_models.py
Or test specific models:
  python test_models.py Qwen/Qwen3-32B mistralai/Mistral-7B-Instruct-v0.3
"""

import os
import sys

from huggingface_hub import InferenceClient

DEFAULT_CANDIDATES = [
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen3-32B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "openai/gpt-oss-20b",
]

token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("HF_TOKEN is not set. In PowerShell run: $env:HF_TOKEN = 'hf_...'")

for model in (sys.argv[1:] or DEFAULT_CANDIDATES):
    try:
        client = InferenceClient(model=model, token=token)
        reply = client.chat_completion(
            messages=[{"role": "user", "content": "Reply with the single word OK."}],
            max_tokens=20,
            temperature=0.1,
        )
        text = (reply.choices[0].message.content or "").strip().replace("\n", " ")
        print(f"WORKS  {model}  ->  {text[:50]}")
    except Exception as e:
        reason = str(e).replace("\n", " ")
        print(f"FAILS  {model}  ->  {reason[:160]}")
