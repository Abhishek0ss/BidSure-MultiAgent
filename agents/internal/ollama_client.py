# modules/ollama_client.py
import logging
import time
from ollama import Client

from agents.internal.monitoring import extract_ollama_tokens, log_event, sanitize_text

# Configured client pointing to local Ollama instance with high timeout for large PDFs
client = Client(
    host="http://127.0.0.1:11434",
    timeout=300
)

def ask_gemma(prompt_content: str) -> str:
    print("=" * 80)
    print("🤖 Sending prompt to Gemma")
    print(f"Prompt length : {len(prompt_content):,} characters")
    print("=" * 80)

    start = time.time()
    try:
        response = client.chat(
            model="gemma3:4b",
            format="json",
            messages=[
                {
                    "role": "user",
                    "content": prompt_content
                }
            ],
            options={"temperature": 0},
        )
        duration_ms = (time.time() - start) * 1000
        tokens = extract_ollama_tokens(response)
        log_event(
            "llm_request",
            operation="ask_gemma",
            status="completed",
            duration_ms=duration_ms,
            model="gemma3:4b",
            **tokens,
        )
        print(f"Finished in {time.time()-start:.2f} sec")
        return response["message"]["content"]
    except Exception as exc:
        duration_ms = (time.time() - start) * 1000
        log_event(
            "llm_request",
            level=logging.ERROR,
            operation="ask_gemma",
            status="failed",
            duration_ms=duration_ms,
            error_type=type(exc).__name__,
            model="gemma3:4b",
            token_usage_status="unavailable",
            prompt_eval_count=None,
            eval_count=None,
            total_tokens=None,
            error_summary=sanitize_text(exc),
        )
        raise