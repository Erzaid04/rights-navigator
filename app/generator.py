"""
Text generation layer with two interchangeable providers, chosen via the
LLM_PROVIDER environment variable:

  - "ollama" (default) — calls a local Ollama server. Use this for local
    dev on your own machine. Assumes `ollama serve` is running and the
    model has been pulled, e.g. `ollama pull llama3.2`.
  - "groq" — calls Groq's hosted API (OpenAI-compatible endpoint). Use
    this for any deployment judges reach over a public link (e.g. a
    Hugging Face Space), since Ollama running on your laptop isn't
    reachable from the internet. Needs a GROQ_API_KEY env var — free,
    no card required, from console.groq.com.

Nothing in app/main.py needs to change to switch providers — just set
LLM_PROVIDER (and GROQ_API_KEY if using groq) in the environment.
"""

import os

import requests

PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()

# --- Ollama (local) ---
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

# --- Groq (hosted) ---
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")  # fast + free-tier friendly


class GenerationError(Exception):
    pass


def generate(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    if PROVIDER == "groq":
        return _generate_groq(system_prompt, user_prompt, temperature)
    return _generate_ollama(system_prompt, user_prompt, temperature)


def _generate_ollama(system_prompt: str, user_prompt: str, temperature: float) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": user_prompt,
        "system": system_prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise GenerationError(
            "Could not reach Ollama at "
            f"{OLLAMA_URL}. Make sure `ollama serve` is running and you've "
            f"run `ollama pull {OLLAMA_MODEL}`."
        ) from e
    except requests.exceptions.RequestException as e:
        raise GenerationError(f"Ollama request failed: {e}") from e

    return resp.json().get("response", "").strip()


def _generate_groq(
    system_prompt: str,
    user_prompt: str,
    temperature: float
) -> str:

    if not GROQ_API_KEY:
        raise GenerationError(
            "GROQ_API_KEY is not set. Add it as an environment variable."
        )

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            GROQ_URL,
            json=payload,
            headers=headers,
            timeout=60
        )

        if not resp.ok:
            raise GenerationError(
                f"Groq API returned {resp.status_code}: {resp.text}"
            )

    except requests.exceptions.RequestException as e:
        raise GenerationError(
            f"Groq request failed: {e}"
        ) from e

    data = resp.json()

    return data["choices"][0]["message"]["content"].strip()
