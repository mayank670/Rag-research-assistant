# RAG Research Assistant

An AI research assistant built with **Flask · Gemini · LangGraph · ChromaDB**.
Upload PDFs and ask questions. The app retrieves the most relevant passages and answers with numbered source citations. Follow-up questions use the chat history. The frontend is plain HTML, CSS and JavaScript, with `marked` and `DOMPurify` bundled in `static/vendor`.

## Architecture

```
Question ─► [rewrite]    turn follow-ups into a standalone search query (uses chat history)
         ─► [retrieval]  top-6 chunks from ChromaDB (Gemini embeddings, cosine)
         ─► [validation] drop low-relevance chunks
         ─► [generation] Gemini answers from the excerpts, citing [Source N]
             └► [no_context] polite "not found" answer if nothing relevant
```

| Layer | Technology |
|---|---|
| Backend | Python 3.12 · Flask · Gunicorn |
| LLM | Gemini (`gemini-2.5-flash` by default, set by `GEMINI_MODEL`) via the `google-genai` SDK |
| Embeddings | `gemini-embedding-001` (768-dim, batched) |
| Vector store | ChromaDB (persistent, local) |
| Workflow | LangGraph |
| PDF parsing | PyMuPDF |

## Run locally

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # then put your key in GOOGLE_API_KEY
python app.py                    # http://localhost:5000
```

Get a free Gemini API key at https://aistudio.google.com/app/apikey

## Deploy to Render

1. Push this folder to a GitHub repo. `.gitignore` keeps `.env`, `venv/`, `uploads/` and `vectorstore/` out of the repo.
2. In Render, choose **New → Blueprint** and select the repo. Render reads `render.yaml`.
   (Or **New → Web Service** with:
   Build `pip install -r requirements.txt`,
   Start `gunicorn app:app --workers 1 --threads 4 --timeout 300 --bind 0.0.0.0:$PORT`,
   env var `PYTHON_VERSION=3.12.10`.)
3. Set **`GOOGLE_API_KEY`** in the service's *Environment* tab.
4. Deploy, then open the `.onrender.com` URL.

**Notes**
- **Free plan storage is temporary.** Uploaded documents are lost when the service restarts, redeploys or sleeps after 15 minutes idle. To keep them, use a paid instance with a persistent disk: uncomment `disk` in `render.yaml` and set `DATA_DIR=/var/data`.
- Keep `--workers 1`. ChromaDB's local store must be used by a single process; threads handle concurrency.
- The first request after the service sleeps takes about 30–60 seconds while it wakes up.
- This demo has no login, and every visitor shares the same document set.

## Environment variables

| Name | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Gemini API key |
| `FLASK_SECRET_KEY` | random | Flask session secret |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Chat/summarization model |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `DATA_DIR` | project folder | Where `vectorstore/` and temporary uploads are stored |
| `MAX_UPLOAD_MB` | `25` | Max upload size per request |

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/healthz` | Liveness check (used by Render) |
| GET | `/api/status` | API key and model status, document/chunk counts |
| POST | `/api/upload` | Upload PDFs (`files` multipart field) |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/<name>` | Remove a document |
| POST | `/api/ask` | `{question, history?, source?}` → answer + sources |
| POST | `/api/summarize` | `{source?}` → structured summary of one or all documents |
