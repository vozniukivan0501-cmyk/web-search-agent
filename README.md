# Web Search Agent (`Search Index`)

**Live Demo:** [https://web-search-agent-cwpw.onrender.com/](https://web-search-agent-cwpw.onrender.com/)

A multi-step web research agent that plans targeted sub-queries, runs a resilient multi-backend web search cascade with anti-decoy filtering, ranks candidates with a lightweight zero-ML lexical reranker (optimized for 512 MB RAM tiers), extracts readable page text, and synthesizes cited answers with Google Gemini.

Includes a FastAPI backend with Server-Sent Events (SSE) streaming real-time graph status updates to a clean editorial web UI (light and dark themes).

---

## Architecture

The agent runs as a 6-node state machine compiled with **LangGraph**:

```text
[START]
   |
   v
[Plan] -------> Breaks question into 1-3 targeted sub-queries (Gemini + Pydantic)
   |
   v
[Search] -----> Sequential paced ddgs cascade (DuckDuckGo -> Yahoo -> Startpage -> Brave -> Mojeek)
   |            + anti-decoy relevance filter + httpx fallback + Wikipedia REST API (uk -> en)
   v
[Rerank] -----> Lightweight lexical reranker (stopwords, suffix stemming, TF caps, .ua boost)
   |
   v
[Fetch] ------> Parallel HTTP extraction (pooled httpx + primp fallback on 403/406/429 + BS4)
   |
   v
[Synthesize] -> Grounded Markdown answer with inline citations (latest 3 unique pages)
   |
   v
[Evaluate] ---> Checks completeness; loops at most 2 steps by default (MAX_REASONING_STEPS=2)
   |
   +-- Incomplete & step < 2 (MAX_REASONING_STEPS) --> Loops back to [Plan]
   +-- Complete or max steps reached (2) ----------> [END]
```

### Why Lightweight Lexical Reranking?
Earlier versions used a local PyTorch Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) via `sentence-transformers`. On 512 MB free cloud tiers (such as Render Free), PyTorch plus transformer weights caused out-of-memory kills even with lazy loading. It was replaced with a deterministic lexical reranker featuring Ukrainian/Russian/English stopwords, suffix stemming, word-boundary matching, TF caps, unique-term coverage bonuses, and language/domain preference (~0 MB RAM overhead, ~1 ms per query).

### Language Policy
- Queries in **Ukrainian** (or any Cyrillic script) are always answered strictly in **Ukrainian** with `uk-UA` headers and `uk.wikipedia.org` fallback. The assistant never responds in Russian.
- Queries in **English** or other non-Russian languages are answered in the matching language (defaulting to English if ambiguous).

---

## Tech Stack

- **Orchestration:** LangGraph (`StateGraph` & conditional loops)
- **LLM Integration:** LlamaIndex (`llama-index-llms-google-genai` / `google-genai` SDK)
- **Web Search:** `ddgs` (TLS-impersonated multi-backend metasearch), `httpx`, Wikipedia REST API
- **Reranking:** Custom zero-ML lexical reranker with suffix stemming (`app/cross_encoder.py`)
- **Scraping:** Pooled `httpx.AsyncClient`, `primp` fallback on WAF blocks, `BeautifulSoup4`
- **Backend:** FastAPI, Uvicorn, `sse-starlette`
- **Frontend:** Vanilla HTML, CSS, JavaScript (`marked.js` + `DOMPurify` + `highlight.js`)
- **Containerization:** Docker (`python:3.11-slim`)

---

## Quickstart

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vozniukivan0501-cmyk/web-search-agent.git
   cd web-search-agent
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment (optional if entering API key in the browser UI):**
   ```bash
   cp .env.example .env
   ```
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

5. **Run the application:**
   ```bash
   python main.py
   ```
   Open [http://localhost:8000](http://localhost:8000).

### Docker

```bash
docker build -t web-search-agent .
docker run -d \
  --name search-agent \
  -p 8000:8000 \
  -e GOOGLE_API_KEY="your_gemini_api_key_here" \
  web-search-agent
```

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY` | *(None)* | Default server Gemini API key (optional if supplied in UI) |
| `MODEL_NAME` | `models/gemini-3.6-flash` | Gemini model identifier |
| `MAX_SEARCH_RESULTS` | `10` | Max unique search results collected per step |
| `TOP_K_RERANKED` | `3` | Top reranked pages fetched and passed to Gemini |
| `MAX_REASONING_STEPS` | `2` | Maximum planning/evaluation iterations (capped at 2 steps to stay within free-tier Gemini rate limits and keep latency low) |
| `HOST` | `0.0.0.0` | Bind host address |
| `PORT` | `8000` | Server port (overridden by cloud `$PORT` env var) |

> **API Key Precedence:** A user-provided key entered in the UI overrides `GOOGLE_API_KEY` on the server for that request only and is stored solely in the browser's `localStorage`.

---

## API Endpoints

- `POST /api/search` — Runs the graph and returns JSON `{ answer, sources, reasoning_steps, steps_taken }`.
- `POST /api/search/stream` — Runs the graph and streams SSE events (`status`, `error`, `final`).
- `GET /api/config` — Returns public config (`has_default_api_key`, `model`).
- `GET /api/health` — Lightweight health check endpoint for uptime monitoring / keep-alive pings.

---

## Deployment Notes (Render Free / 512 MB RAM)

- Runs comfortably inside **512 MB RAM** with `reload=False` and zero ML frameworks loaded.
- Render free web services spin down after 15 minutes of inactivity. Point an external cron service (e.g., [cron-job.org](https://cron-job.org) or UptimeRobot) at `GET /api/health` every 10 minutes (30 s timeout) to keep the instance warm.

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── config.py           # Pydantic settings loaded from .env / env vars
│   ├── agent.py            # Compiled graph singleton & SSE / JSON runners
│   ├── graph.py            # LangGraph state, reducers, 6 nodes, GoogleGenAI retry wrapper
│   ├── cross_encoder.py    # Zero-ML lexical reranker (stopwords, stemmer, .ua boost)
│   ├── search_tools.py     # Multi-backend ddgs cascade, anti-decoy filter, pooled fetcher
│   └── server.py           # FastAPI app, SSE endpoint, config/health routes, static mount
├── static/
│   ├── index.html          # Editorial Paper & Ink UI layout
│   ├── styles.css          # Light & dark theme CSS tokens and responsive styles
│   └── app.js              # SSE consumer, DOMPurify + marked renderer, execution trace
├── Dockerfile
├── .dockerignore
├── .env.example
├── requirements.txt
├── main.py                 # Entrypoint (respects $PORT, reload=False)
└── README.md
```
