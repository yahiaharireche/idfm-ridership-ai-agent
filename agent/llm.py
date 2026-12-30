# Talks to the language model through OpenRouter.
# OpenRouter uses the same request format as OpenAI, so the openai package works
# as the client. It is not tied to OpenAI's own models.

import os

import openai

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "deepseek/deepseek-v4.1-flash"   # a fixed version, so it never changes by itself
KEY_FILE = ".env"


def read_key():
    """Get the OpenRouter key: from the environment first, otherwise from .env."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key

    if not os.path.exists(KEY_FILE):
        raise SystemExit(f"No OPENROUTER_API_KEY variable and no {KEY_FILE} file. "
                         "Create the file with one line: OPENROUTER_API_KEY=...")

    for line in open(KEY_FILE, encoding="utf-8"):
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY="):
            key = line[len("OPENROUTER_API_KEY="):].strip()
            if key:
                return key

    raise SystemExit(f"OPENROUTER_API_KEY is empty in {KEY_FILE}. Paste your key after the = sign.")


def connect():
    """A client for OpenRouter. Gives up on a reply after 120 s, and retries twice on a temporary failure."""
    return openai.OpenAI(base_url=BASE_URL, api_key=read_key(), timeout=120, max_retries=2)


def cost(response):
    """What one request cost in dollars. OpenRouter adds it as an extra field."""
    extra = response.usage.model_extra or {}
    return extra.get("cost")
