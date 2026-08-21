FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Deployed builds use the hosted Groq API, not local Ollama (which isn't
# reachable from a hosted service). Set GROQ_API_KEY as an environment
# variable on the host — never bake API keys into the image itself.
ENV RETRIEVER_BACKEND=tfidf

# Render (and most PaaS Docker hosts) assign the port to listen on via
# the PORT environment variable at runtime rather than a fixed port —
# the shell form below reads it dynamically, falling back to 8000 for
# any host that doesn't set it.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
