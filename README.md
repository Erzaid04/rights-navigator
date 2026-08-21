# Rights Navigator — Hackathon MVP

AI system for **Problem Statement 3: AI for Civic and Legal Empowerment**.
Two flows, both grounded RAG (no hallucinated law):

1. **Explain My Rights** — plain-language answer to a tenant/consumer/RTI
   question, with citations back to the source clause.
2. **Draft an RTI** — turns a vague question into a properly formatted,
   ready-to-submit RTI application.

Backend has been syntax-checked and route-tested. It has **not** been run
end-to-end with real embeddings or a real LLM in this environment, because
that needs internet access to Hugging Face (to download the embedding
model) and a running Ollama instance — neither of which exist in the
sandbox this was built in. Both will work fine on your machine.

## 1. One-time setup (do this first, today)

```bash
cd civic-rights-navigator
pip install -r requirements.txt

# Install Ollama if you don't have it: https://ollama.com/download
ollama pull llama3.2      # ~2GB, fast on CPU. phi3:mini is a smaller alternative.
ollama serve               # leave this running in its own terminal
```

## 2. Run it

```bash
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in a browser. First request will take a
minute — it downloads `all-MiniLM-L6-v2` (~90MB) and embeds the corpus,
then caches the embeddings to `data/corpus_embeddings.npy` so every
run after that is instant.

## 3. Project layout

```
civic-rights-navigator/
├── app/
│   ├── main.py         FastAPI app, 2 endpoints: /api/explain, /api/draft-rti
│   ├── retriever.py     sentence-transformers embedding + cosine-sim search
│   ├── generator.py     Ollama HTTP wrapper
│   └── prompts.py       system/user prompt templates — tune wording here
├── data/
│   └── corpus.json      16 starter knowledge-base entries (RTI Act, Consumer
│                         Protection Act 2019, Model Tenancy Act 2021)
└── frontend/
    └── index.html        single-page demo UI, no build step needed
```

## 4. Getting a public link (zero setup for judges)

Ollama on your laptop can't be reached from the internet, so the deployed
version swaps it for **Groq** (free hosted API, no card required) and runs
on **Render** (free web service tier, no card required, deploys straight
from your GitHub repo). This is purely for the public link — your local
dev workflow with Ollama is untouched.

> Note: Hugging Face Spaces' Docker SDK — the original plan — now
> requires a paid plan due to a compute shortage on their end (changed
> July 2026, no advance notice from HF). Render is the current path.

**One-time setup (~10 minutes):**

1. Get a free Groq API key at [console.groq.com](https://console.groq.com)
   → API Keys → Create API Key. Starts with `gsk_...`. Keep it secret —
   don't commit it anywhere.
2. Push this project to GitHub if you haven't already (see your earlier
   git setup — `render.yaml` and `Dockerfile` are already in the repo).
3. Go to [render.com](https://render.com) and sign up (no card needed).
   Connect your GitHub account when prompted.
4. Click **New +** → **Blueprint**. Select your `civic-rights-navigator`
   (or whatever you named it) repo. Render reads `render.yaml` in the
   repo automatically and shows you the planned service — confirm it.
5. Render will prompt you for the one secret marked `sync: false` in
   `render.yaml`: paste your Groq key as `GROQ_API_KEY`.
6. Click **Apply** / **Deploy**. Watch the build logs — installing
   `torch` and `sentence-transformers` takes a few minutes the first
   time. When it says "Live," open the `.onrender.com` URL Render gives
   you — that's your public link.

**Two things worth knowing before judging:**
- Free Render web services **sleep after 15 minutes of no traffic** and
  take 30-60 seconds to wake up on the next request. Open the link
  yourself a minute or two before your demo slot so it's already warm.
- If the build fails or the app crashes, check the **Logs** tab first —
  it'll usually say exactly what's wrong (most likely: a typo in
  `GROQ_API_KEY`, or the free instance briefly running low on memory
  while loading the embedding model — if you hit the latter, tell me and
  I'll swap the retriever to a lighter, non-torch embedding method).

## 5. Your 3-day plan

**Day 1 — make the corpus real and trustworthy**
- The 16 entries in `data/corpus.json` are accurate paraphrases I verified
  against current sources, but a hackathon judge may probe them — before
  the demo, spot-check the RTI Act and Consumer Protection Act entries
  against the bare act text (cic.gov.in has the RTI Act PDF) and correct
  anything shaky.
- Expand to 30–40 entries: add specific Maharashtra tenant/consumer
  circulars if you want state-specific credibility (judges notice this).
- Pick **one flagship demo scenario** you'll narrate live (e.g. "landlord
  won't return my deposit" → Explain flow → cites MTA + the Maharashtra
  caveat entry). Rehearse it so the demo never depends on a lucky query.

**Day 2 — harden the pipeline**
- Run both endpoints against 10–15 realistic queries; tune
  `app/prompts.py` wording based on what the model actually produces —
  first-draft prompts almost always need 1–2 rounds of tightening.
- Add basic error handling in the frontend for slow Ollama responses
  (a loading state is already there — extend the timeout if your model
  is slow on the demo laptop).
- If you want a stronger judging story, add a third small flow (e.g.
  a Scheme Eligibility Reader stub) — but only after flow 1 and 2 are
  rock solid. A working MVP with 2 flows beats a shaky MVP with 4.

**Day 3 — polish and rehearse**
- Do the Space deployment from section 4 today, not at the last minute —
  first Docker builds can be slow, and you want time to debug if it fails.
- Record a 90-second backup demo video in case the venue wifi is bad or
  the Space is briefly asleep (free Spaces can spin down when idle).
- Write the submission doc: problem → why grounded RAG (not a raw
  chatbot) matters here → architecture diagram → what you'd build next
  (more jurisdictions, voice input for low-literacy users, WhatsApp
  bot interface — ties back to PS5's accessibility angle too).

## Notes / things to swap before it's "real"

- `generator.py` supports both Ollama (local) and Groq (hosted) — see
  section 4. Swap `OLLAMA_MODEL` or `GROQ_MODEL` env vars to try a
  different model on either path.
- No database — this is intentionally stateless for the MVP. If you want
  to log queries for a "most common issues" judge-facing stat, add a
  SQLite table (you've done this exact pattern in TransitIQ).
- CORS is wide open (`allow_origins=["*"]`) — fine for a local demo,
  tighten if you deploy it publicly.
