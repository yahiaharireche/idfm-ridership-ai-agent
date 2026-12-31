# Talks to the language model through OpenRouter, using LangChain's
# ChatOpenRouter model.

import os

from langchain_openrouter import ChatOpenRouter

from agent import settings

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


def connect(model=MODEL, reasoning=None):
    """A LangChain chat model on OpenRouter."""
    return ChatOpenRouter(
        model=model,
        api_key=read_key(),
        max_tokens=settings.MAX_TOKENS,   # longest reply allowed per step
        timeout=120_000,                  # in milliseconds: give up on a reply after 2 minutes
        max_retries=2,                    # try again twice if the service has a temporary problem
        openrouter_provider={"sort": "throughput"},   # use the fastest company serving the model
        reasoning=reasoning,
    )


def cost(message):
    """What one reply cost in dollars, or None if OpenRouter didn't say."""
    return message.response_metadata.get("cost")
