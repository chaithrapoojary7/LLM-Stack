import json as _json
import threading
import time
import os
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()

from fastapi import FastAPI, UploadFile, File, Header, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.security import APIKeyHeader
from typing import List, Optional

from rag.pipeline import (
    process_documents, ask_question, general_chat, summarize_docs,
    compare_docs, get_uploaded_docs, get_all_docs_count, has_docs,
)
from rag.agent import run_agent
from rag.llm import stream_llm
from core.security import (
    verify_api_key, sanitize_query, validate_file,
    chat_limiter, upload_limiter, get_client_ip, API_KEY_HEADER,
)
from core.logger import get_logger, new_request_id
from core.monitor import flush, track_rag_pipeline

logger = get_logger("main")

app = FastAPI(title="Multi-Doc AI Assistant", version="2.0.0")

# ── CORS ───────────────────────────────────────────────────────────────────
_default_allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "")
_allowed_origins = (
    [origin.strip() for origin in _allowed_origins_env.split(",") if origin.strip()]
    if _allowed_origins_env
    else _default_allowed_origins
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_processing_status = {"status": "idle", "message": "Ready"}


# ── Request logging middleware ─────────────────────────────────────────────

@app.middleware("http")
async def request_logger(request: Request, call_next):
    rid = new_request_id()
    start = time.perf_counter()
    logger.info(f"→ {request.method} {request.url.path} | ip={get_client_ip(request)}")
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000)
    logger.info(f"← {request.method} {request.url.path} | status={response.status_code} | {elapsed}ms")
    response.headers["X-Request-ID"] = rid
    return response


# ── Exception handler ──────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error on {request.url.path}: {exc}")
    return JSONResponse(status_code=500, content={"error": str(exc), "type": type(exc).__name__})


# ── Auth dependency ────────────────────────────────────────────────────────

async def require_api_key(api_key: str = Depends(API_KEY_HEADER)):
    verify_api_key(api_key)


# ── Upload ─────────────────────────────────────────────────────────────────

@app.post("/upload", dependencies=[Depends(require_api_key)])
async def upload(request: Request, files: List[UploadFile] = File(...)):
    upload_limiter.check(get_client_ip(request))

    file_data = []
    for f in files:
        content = await f.read()
        validate_file(f.filename, content)
        file_data.append((content, f.filename))

    logger.info(f"Upload: {[f[1] for f in file_data]}")
    t = threading.Thread(target=_run_in_thread, args=(file_data,), daemon=True)
    t.start()
    return {"message": f"Processing {len(file_data)} file(s) in background."}


@app.post("/upload/url", dependencies=[Depends(require_api_key)])
async def upload_url(request: Request, urls: List[str]):
    upload_limiter.check(get_client_ip(request))

    # Basic URL validation
    import re
    for url in urls:
        if not re.match(r"^https?://", url):
            raise HTTPException(status_code=400, detail=f"Invalid URL: {url}. Must start with http:// or https://")

    logger.info(f"URL ingest: {urls}")
    t = threading.Thread(target=_run_urls_in_thread, args=(urls,), daemon=True)
    t.start()
    return {"message": f"Processing {len(urls)} URL(s) in background."}


def _run_in_thread(file_data):
    global _processing_status
    try:
        names = [f[1] for f in file_data]
        logger.info(f"[UPLOAD] Step 1 — received files: {names}")
        _processing_status = {"status": "processing", "message": "Reading files..."}
        result = process_documents(file_data)
        skipped = result.get("skipped", [])
        indexed = result['indexed']
        logger.info(f"[UPLOAD] Step 2 — indexed={indexed} | skipped={skipped} | total_in_memory={get_all_docs_count()}")
        msg = f"{indexed} chunks indexed from {len(file_data)} file(s)"
        if skipped:
            msg += f" | Skipped duplicates: {', '.join(skipped)}"
        _processing_status = {"status": "done", "message": msg}
        logger.info(f"[UPLOAD] Done — {msg}")
    except Exception as e:
        logger.error(f"[UPLOAD] Failed: {e}")
        _processing_status = {"status": "error", "message": str(e)}


def _run_urls_in_thread(urls: list):
    global _processing_status
    try:
        _processing_status = {"status": "processing", "message": f"Loading {len(urls)} URL(s)..."}
        result = process_documents([], urls=urls)
        skipped = result.get("skipped", [])
        msg = f"{result['indexed']} chunks indexed from {len(urls)} URL(s)"
        if skipped:
            msg += f" | Skipped duplicates: {', '.join(skipped)}"
        _processing_status = {"status": "done", "message": msg}
        logger.info(f"URL ingest complete: {msg}")
    except Exception as e:
        logger.error(f"URL ingest failed: {e}")
        _processing_status = {"status": "error", "message": f"URL processing failed: {str(e)}"}


@app.delete("/documents/remove", dependencies=[Depends(require_api_key)])
def remove_doc(name: str):
    from rag.pipeline import _uploaded_docs, _all_docs, _rebuild_bm25
    if name in _uploaded_docs:
        _uploaded_docs.remove(name)
    to_remove = [d for d in _all_docs if d.metadata.get("source") == name]
    for d in to_remove:
        _all_docs.remove(d)
    _rebuild_bm25()
    logger.info(f"Removed doc: {name} | remaining_chunks={len(_all_docs)}")
    return {"message": f"Removed {name}"}


@app.get("/status")
def get_status():
    return _processing_status


@app.get("/documents", dependencies=[Depends(require_api_key)])
def list_docs():
    return {"docs": get_uploaded_docs()}


# ── Chat (Agent mode) ──────────────────────────────────────────────────────

@app.post("/chat", dependencies=[Depends(require_api_key)])
async def chat(
    request: Request,
    query: str,
    selected_doc: Optional[str] = None,
    x_session_id: Optional[str] = Header(default="default"),
):
    chat_limiter.check(get_client_ip(request))
    query = sanitize_query(query)
    context = {"session_id": x_session_id, "selected_doc": selected_doc}
    result = await run_agent(query, context)
    return {
        "response": result["answer"],
        "sources": result.get("sources", []),
        "trace": result.get("trace", []),
    }


# ── Streaming chat ─────────────────────────────────────────────────────────

_SUMMARIZE_WORDS = {"summarize", "summary", "overview", "brief", "tldr", "tl;dr", "outline", "highlight", "highlights"}


@app.get("/chat/stream", dependencies=[Depends(require_api_key)])
async def chat_stream(
    request: Request,
    query: str,
    selected_doc: Optional[str] = None,
    x_session_id: str = "default",
):
    chat_limiter.check(get_client_ip(request))
    query = sanitize_query(query)

    from rag.pipeline import _hybrid_retrieve, get_session_memory, QA_PROMPT, GENERAL_PROMPT, _is_general_query

    memory = get_session_memory(x_session_id)
    history = memory.get_context()

    q_tokens = set(query.lower().split())
    is_summarize = bool(q_tokens & _SUMMARIZE_WORDS) and has_docs()

    if is_summarize:
        summary_text, chunks_used, summary_prompt = await summarize_docs(selected_doc, session_id=x_session_id)

        async def summary_generator():
            for word in summary_text.split(" "):
                yield f"data: {_json.dumps({'token': word + ' '})}\n\n"
            yield f"data: {_json.dumps({'sources': [], 'mode': 'rag', 'done': True})}\n\n"
            yield "data: [DONE]\n\n"
            memory.add(query, summary_text)
            track_rag_pipeline(
                query=query,
                session_id=x_session_id,
                mode="summarize",
                chunks_retrieved=chunks_used,
                prompt=summary_prompt,
                output=summary_text,
            )

        return StreamingResponse(summary_generator(), media_type="text/event-stream")

    use_rag = False
    docs = []
    sources = []

    if has_docs() and not _is_general_query(query):
        scored = _hybrid_retrieve(query, selected_doc)
        if scored and float(scored[0][0]) >= 0.25:
            use_rag = True
            docs = [d for _, d in scored]
            sources = list({
                f"📄 {d.metadata.get('source')} — Page {d.metadata.get('page', 'N/A')}"
                for d in docs
            })

    if use_rag:
        context_text = "\n\n---\n\n".join([
            f"[{d.metadata.get('source')}, p.{d.metadata.get('page', 'N/A')}]\n{d.page_content[:400]}"
            for d in docs
        ])
        history_block = f"\nConversation so far:\n{history}\n" if history else ""
        prompt = QA_PROMPT.format(context=context_text, history_block=history_block, query=query)
    else:
        history_block = f"Conversation so far:\n{history}\n\n" if history else ""
        prompt = history_block + GENERAL_PROMPT.format(query=query)

    async def event_generator():
        full_answer = []
        async for token in stream_llm(prompt, session_id=x_session_id):
            full_answer.append(token)
            yield f"data: {_json.dumps({'token': token})}\n\n"
        final_answer = "".join(full_answer)
        yield f"data: {_json.dumps({'sources': sources, 'mode': 'rag' if use_rag else 'general', 'done': True})}\n\n"
        yield "data: [DONE]\n\n"
        memory.add(query, final_answer)
        track_rag_pipeline(
            query=query,
            session_id=x_session_id,
            mode="rag" if use_rag else "general",
            chunks_retrieved=len(docs),
            top_score=float(scored[0][0]) if use_rag and scored else 0.0,
            sources=sources,
            prompt=prompt,
            output=final_answer,
        )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Compare ────────────────────────────────────────────────────────────────

@app.post("/compare", dependencies=[Depends(require_api_key)])
async def compare(request: Request, doc1: str, doc2: str):
    chat_limiter.check(get_client_ip(request))
    return {"response": await compare_docs(doc1, doc2)}


# ── Health ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "docs_loaded": len(get_uploaded_docs()),
        "version": "2.0.0",
    }


# ── Shutdown ───────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    import shutil
    vector_path = os.getenv("VECTOR_PATH", "storage/faiss_index")
    if os.path.exists(vector_path):
        shutil.rmtree(vector_path)
        logger.info("Startup — cleared stale FAISS index")
    logger.info("Backend ready")


@app.on_event("shutdown")
async def shutdown():
    logger.info("Shutting down — flushing Langfuse traces")
    flush()
