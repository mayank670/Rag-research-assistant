"""
RAG Research Assistant - Flask Application
"""

import os
import logging
import threading
import unicodedata
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, render_template, request, jsonify, url_for  # noqa: E402
from werkzeug.exceptions import RequestEntityTooLarge  # noqa: E402

from utils.llm import api_key, GEMINI_MODEL, EMBEDDING_MODEL  # noqa: E402
from utils.pdf_loader import process_pdf  # noqa: E402
from utils.embeddings import (  # noqa: E402
    get_chroma_client,
    get_or_create_collection,
    store_chunks,
    delete_source_documents,
    list_documents,
)
from utils.summarizer import generate_summary  # noqa: E402
from graph.workflow import run_rag_pipeline  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.resolve()
# DATA_DIR lets you point storage at a persistent disk on Render (e.g. /var/data)
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR))).resolve()
UPLOAD_FOLDER = DATA_DIR / "uploads"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.urandom(32)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = (MAX_UPLOAD_MB + 1) * 1024 * 1024  # room for multipart overhead

chroma_client = get_chroma_client(str(VECTORSTORE_DIR))
collection = get_or_create_collection(chroma_client)
write_lock = threading.Lock()  # serialize writes to the vector store

logger.info(f"Data dir: {DATA_DIR} | model: {GEMINI_MODEL} | embeddings: {EMBEDDING_MODEL}")
if not api_key():
    logger.warning("GOOGLE_API_KEY is not set - uploads and questions will fail until it is configured.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_filename(raw: str) -> str:
    """Display name for a document. Keeps non-English letters; it is never used as a disk path."""
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in unicodedata.normalize("NFC", name) if ch.isprintable()).strip()
    if len(name) > 150:
        name = name[:146] + name[-4:]
    return name


@app.context_processor
def asset_helper():
    """Version static URLs by modification time so browsers never run stale JS or CSS."""
    def asset(path: str) -> str:
        version = int((BASE_DIR / "static" / path).stat().st_mtime)
        return url_for("static", filename=path, v=version)
    return {"asset": asset}


def allowed_file(filename: str) -> bool:
    return filename.lower().endswith(".pdf")


def require_api_key():
    if not api_key():
        return jsonify({"error": "GOOGLE_API_KEY is not configured on the server."}), 503
    return None


def friendly_error(e: Exception) -> str:
    msg = str(e)
    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return "The Gemini API key is invalid. Check GOOGLE_API_KEY."
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "Gemini rate limit reached. Please wait a minute and try again."
    if "503" in msg or "UNAVAILABLE" in msg:
        return "Gemini is overloaded right now. Please try again in a moment."
    return msg[:300]


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(RequestEntityTooLarge)
def too_large(_e):
    return jsonify({"error": f"Upload too large. Maximum is {MAX_UPLOAD_MB} MB per request."}), 413


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found."}), 404
    return e


@app.errorhandler(500)
def server_error(_e):
    return jsonify({"error": "Internal server error."}), 500


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/healthz")
def healthz():
    return "ok", 200


@app.route("/api/status")
def status():
    return jsonify({
        "status": "ok",
        "api_key_set": bool(api_key()),
        "model": GEMINI_MODEL,
        "max_upload_mb": MAX_UPLOAD_MB,
        "documents_loaded": len(list_documents(collection)),
        "total_chunks": collection.count(),
    })


@app.route("/api/upload", methods=["POST"])
def upload_pdf():
    err = require_api_key()
    if err:
        return err

    files = [f for f in request.files.getlist("files") if f and f.filename]
    if not files:
        return jsonify({"error": "No files selected."}), 400

    results = []
    for file in files:
        filename = clean_filename(file.filename)
        if not filename or not allowed_file(filename):
            results.append({"filename": file.filename, "success": False, "error": "Only PDF files are accepted."})
            continue

        save_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}.pdf"
        try:
            file.save(str(save_path))
            chunks, total_pages = process_pdf(str(save_path))
            with write_lock:
                num_stored = store_chunks(chunks, collection, filename, total_pages)
            results.append({"filename": filename, "success": True, "chunks": num_stored, "pages": total_pages})
        except ValueError as e:
            results.append({"filename": filename, "success": False, "error": str(e)})
        except Exception as e:
            logger.exception(f"Upload failed for {filename}")
            results.append({"filename": filename, "success": False, "error": f"Processing failed: {friendly_error(e)}"})
        finally:
            # The text now lives in the vector store; the raw PDF isn't needed.
            save_path.unlink(missing_ok=True)

    ok = sum(1 for r in results if r["success"])
    return jsonify({
        "results": results,
        "documents": list_documents(collection),
        "total_chunks": collection.count(),
        "message": f"{ok}/{len(results)} file(s) processed successfully.",
    })


@app.route("/api/documents", methods=["GET"])
def get_documents():
    return jsonify({"documents": list_documents(collection), "total_chunks": collection.count()})


@app.route("/api/documents/<path:filename>", methods=["DELETE"])
def delete_document(filename: str):
    if filename not in {d["filename"] for d in list_documents(collection)}:
        return jsonify({"error": "Document not found."}), 404
    with write_lock:
        delete_source_documents(collection, filename)
    return jsonify({
        "message": f"'{filename}' deleted.",
        "documents": list_documents(collection),
        "total_chunks": collection.count(),
    })


@app.route("/api/ask", methods=["POST"])
def ask_question():
    err = require_api_key()
    if err:
        return err

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    question = str(data.get("question", "")).strip()
    history = data.get("history") or []
    if not isinstance(history, list):
        history = []
    history = [h for h in history if isinstance(h, dict) and h.get("role") in ("user", "assistant")][-8:]

    if not question:
        return jsonify({"error": "Question cannot be empty."}), 400
    if len(question) > 4000:
        return jsonify({"error": "Question is too long (max 4000 characters)."}), 400
    if collection.count() == 0:
        return jsonify({"error": "Please upload at least one PDF before asking questions."}), 400

    source = data.get("source") or None
    if source and source not in {d["filename"] for d in list_documents(collection)}:
        return jsonify({"error": f"Document '{source}' is no longer available. Re-upload it or search all documents."}), 400

    try:
        result = run_rag_pipeline(question, collection, history, source)
    except Exception as e:
        logger.exception("Pipeline error")
        return jsonify({"error": friendly_error(e)}), 500

    if result.get("error"):
        return jsonify({"error": friendly_error(Exception(result["error"]))}), 502
    return jsonify(result)


@app.route("/api/summarize", methods=["POST"])
def summarize_documents():
    err = require_api_key()
    if err:
        return err

    doc_names = [d["filename"] for d in list_documents(collection)]
    if not doc_names:
        return jsonify({"error": "Please upload at least one PDF first."}), 400

    data = request.get_json(silent=True)
    source = data.get("source") if isinstance(data, dict) else None
    if source:
        if source not in doc_names:
            return jsonify({"error": f"Document '{source}' is no longer available."}), 400
        doc_names = [source]

    result = generate_summary(collection, doc_names)
    if "error" in result:
        return jsonify({"error": friendly_error(Exception(result["error"]))}), 502
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print(f"\nRAG Research Assistant running at http://localhost:{port}  (API key set: {bool(api_key())})\n")
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG") == "1")
