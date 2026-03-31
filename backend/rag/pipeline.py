import os
import re
import logging
import hashlib
import tempfile
import threading
from pathlib import Path

# Suppress noisy model load warnings from sentence-transformers/transformers
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

from rag.memory import ChatMemory
from rag.llm import call_llm
from core.logger import get_logger

logger = get_logger("pipeline")

VECTOR_PATH = os.getenv("VECTOR_PATH", "storage/faiss_index")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

_vectorstore = None
_all_docs: list = []
_bm25: BM25Okapi | None = None
_uploaded_docs: list = []
_doc_hashes: set[str] = set()          # duplicate detection
_vs_lock = threading.Lock()
_sessions: dict[str, ChatMemory] = {}

# ── Prompts ────────────────────────────────────────────────────────────────

GENERAL_PROMPT = """You are a helpful AI assistant. Answer the question clearly and concisely.

Question: {query}

Answer:"""

QA_PROMPT = """You are a precise document analyst. Answer ONLY using the context below.
- Cite sources inline as [filename, p.N] after every factual claim.
- If the answer is not in the context, say exactly: "Not found in the provided documents."
- Never use outside knowledge. Never guess.

Context:
{context}
{history_block}
Question: {query}

Answer:"""

SUMMARY_PROMPT = """You are a document summarizer. Summarize ONLY using the content provided below.
- Do NOT use any outside knowledge.
- If something is not in the content, do not include it.

Provide:
- Main Topic (1 sentence)
- Key Points (bullet list, max 6, only from the content)
- Important Concepts (only terms found in the content)
- Conclusion (based only on the content)

Content:
{context}

Summary:"""

COMPARE_PROMPT = """Compare these two documents:
1. Purpose & Scope
2. Key Similarities
3. Key Differences
4. Unique strengths of each
5. Recommendation

Document 1 — {doc1}:
{context1}

Document 2 — {doc2}:
{context2}

Comparison:"""

# ── Session memory ─────────────────────────────────────────────────────────

def get_session_memory(session_id: str) -> ChatMemory:
    if session_id not in _sessions:
        _sessions[session_id] = ChatMemory(max_history=6)
    return _sessions[session_id]


# ── Vectorstore ────────────────────────────────────────────────────────────

def get_vectorstore():
    global _vectorstore, _all_docs, _bm25
    if _vectorstore is None and os.path.exists(os.path.join(VECTOR_PATH, "index.faiss")):
        try:
            _vectorstore = FAISS.load_local(
                VECTOR_PATH, embedding, allow_dangerous_deserialization=True
            )
            # Restore _all_docs from the loaded vectorstore so summarize/BM25 work after restart
            if not _all_docs:
                docs = _vectorstore.docstore._dict.values()
                _all_docs.extend(docs)
                _rebuild_bm25()
            logger.info(f"Loaded FAISS index from {VECTOR_PATH} | restored {len(_all_docs)} chunks")
        except Exception as e:
            logger.warning(f"Failed to load FAISS index, resetting: {e}")
            import shutil
            shutil.rmtree(VECTOR_PATH, ignore_errors=True)
            os.makedirs(VECTOR_PATH, exist_ok=True)
            _vectorstore = None
    return _vectorstore


def get_uploaded_docs():
    return _uploaded_docs

def get_all_docs_count():
    return len(_all_docs)


def has_docs() -> bool:
    return len(_uploaded_docs) > 0


# ── Intent detection ───────────────────────────────────────────────────────

_GENERAL_INTENT_PATTERNS = [
    "weather", "temperature", "forecast", "rain", "sunny", "climate",
    "prime minister", "president", "minister", "politician", "election",
    "news", "today", "current", "latest", "update", "stock", "price",
    "who is", "what is the capital", "how old is", "when was",
    "hello", "hi", "hey", "how are you", "good morning", "good evening",
    "tell me a joke", "what time", "date today",
]

_DOC_INTENT_PATTERNS = [
    "document", "doc", "pdf", "file", "uploaded", "resume", "report",
    "according to", "in the", "from the", "based on", "mention", "stated",
    "page", "chapter", "section", "paragraph", "author", "written",
    "key points", "key point", "main points", "main topic", "explain",
    "what does", "tell me about", "describe", "list", "findings", "conclusion",
    "analyse", "analyze", "what is in", "what's in", "tell me", "give me",
    "what are", "who is", "skills", "experience", "education", "projects",
]

def _is_general_query(query: str) -> bool:
    q = query.lower()
    if any(p in q for p in _DOC_INTENT_PATTERNS):
        return False
    if any(p in q for p in _GENERAL_INTENT_PATTERNS):
        return True
    return False


# ── BM25 ───────────────────────────────────────────────────────────────────

def _rebuild_bm25():
    global _bm25
    if _all_docs:
        corpus = [d.page_content.lower().split() for d in _all_docs]
        _bm25 = BM25Okapi(corpus)
        logger.debug(f"BM25 rebuilt with {len(_all_docs)} chunks")


# ── Hybrid retrieval ───────────────────────────────────────────────────────

def _hybrid_retrieve(query: str, selected_doc: str | None = None, k: int = 5) -> list:
    vs = get_vectorstore()
    if vs is None:
        return []

    dense_docs = vs.similarity_search(query, k=20)

    sparse_docs = []
    if _bm25 and _all_docs:
        scores = _bm25.get_scores(query.lower().split())
        top_idx = scores.argsort()[-20:][::-1]
        sparse_docs = [_all_docs[i] for i in top_idx if i < len(_all_docs)]

    seen, merged = set(), []
    for d in dense_docs + sparse_docs:
        h = hash(d.page_content[:120])
        if h not in seen:
            seen.add(h)
            merged.append(d)

    if selected_doc:
        filtered_by_doc = [d for d in merged if selected_doc in d.metadata.get("source", "")]
        merged = filtered_by_doc if filtered_by_doc else dense_docs

    if not merged:
        return []

    pairs = [(query, d.page_content) for d in merged]
    rerank_scores = _reranker.predict(pairs)
    ranked = sorted(zip(rerank_scores, merged), key=lambda x: x[0], reverse=True)

    filtered = [(s, d) for s, d in ranked if s > 0.2]
    result = (filtered if filtered else ranked)[:k]
    logger.debug(f"Hybrid retrieve: query='{query[:60]}' top_score={float(result[0][0]):.3f} docs={len(result)}")
    return result


# ── Document loaders by extension ─────────────────────────────────────────

def _load_file(file_bytes: bytes, filename: str) -> list[Document]:
    ext = Path(filename).suffix.lower()
    suffix = ext if ext else ".tmp"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        if ext == ".pdf":
            docs = PyPDFLoader(tmp_path).load()
        elif ext == ".docx":
            docs = Docx2txtLoader(tmp_path).load()
        elif ext in (".txt", ".md"):
            docs = TextLoader(tmp_path, encoding="utf-8").load()
        else:
            logger.warning(f"Unsupported file type: {ext}, attempting text load")
            docs = TextLoader(tmp_path, encoding="utf-8", autodetect_encoding=True).load()
    finally:
        os.unlink(tmp_path)

    for d in docs:
        d.metadata["source"] = filename
    logger.info(f"Loaded '{filename}' ({ext}) → {len(docs)} pages/sections")
    return docs


def _load_url(url: str) -> list[Document]:
    """Load content from a URL using requests + BeautifulSoup."""
    try:
        import requests
        from bs4 import BeautifulSoup
        headers = {"User-Agent": "Mozilla/5.0 (compatible; DocAI/1.0)"}
        resp = requests.get(url, timeout=60, headers=headers)
        resp.raise_for_status()
        
        # Handle PDF URLs differently
        if resp.headers.get('content-type', '').startswith('application/pdf'):
            # For PDF URLs, save temporarily and use PDF loader
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                tmp.write(resp.content)
                tmp_path = tmp.name
            try:
                docs = PyPDFLoader(tmp_path).load()
                for d in docs:
                    d.metadata["source"] = url
                logger.info(f"Loaded PDF from URL '{url}' → {len(docs)} pages")
                return docs
            finally:
                os.unlink(tmp_path)
        
        # Handle HTML content
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove script/style noise
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        
        # Try to find main content areas
        main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=re.compile(r'content|main|body', re.I))
        if main_content:
            text = main_content.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)
            
        if not text.strip():
            raise ValueError("No text content found at URL")
            
        # Limit content size and clean up
        text = text[:100000]  # Increased limit for better content capture
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Clean up excessive whitespace
        
        doc = Document(page_content=text, metadata={"source": url})
        logger.info(f"Loaded URL '{url}' → {len(text)} chars")
        return [doc]
    except Exception as e:
        logger.error(f"Failed to load URL '{url}': {e}")
        raise ValueError(f"Could not load URL: {url}. Error: {str(e)}")


# ── Ingest (SYNC — runs in background thread) ─────────────────────────────

def process_documents(file_data: list, urls: list[str] = None):
    """
    file_data: list of (bytes, filename)
    urls: optional list of URLs to ingest
    """
    global _vectorstore, _uploaded_docs, _all_docs

    documents = []
    skipped = []

    # ── Process files ──────────────────────────────────────────────────────
    for file_bytes, filename in file_data:
        file_hash = hashlib.sha256(file_bytes).hexdigest()

        if file_hash in _doc_hashes:
            logger.warning(f"Duplicate file skipped: '{filename}' (hash={file_hash[:8]})")
            skipped.append(filename)
            continue

        try:
            docs = _load_file(file_bytes, filename)
            documents.extend(docs)
            _doc_hashes.add(file_hash)
            if filename not in _uploaded_docs:
                _uploaded_docs.append(filename)
        except Exception as e:
            logger.error(f"Failed to process '{filename}': {e}")
            raise

    # ── Process URLs ───────────────────────────────────────────────────────
    for url in (urls or []):
        url_hash = hashlib.sha256(url.encode()).hexdigest()
        if url_hash in _doc_hashes:
            logger.warning(f"Duplicate URL skipped: {url}")
            skipped.append(url)
            continue
        try:
            docs = _load_url(url)
            documents.extend(docs)
            _doc_hashes.add(url_hash)
            if url not in _uploaded_docs:
                _uploaded_docs.append(url)
        except Exception as e:
            logger.error(f"Failed to load URL '{url}': {e}")
            raise

    if not documents:
        logger.info(f"No new documents to index. Skipped: {skipped}")
        return {"indexed": 0, "skipped": skipped}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " "],
    )
    split_docs = splitter.split_documents(documents)
    logger.info(f"Split into {len(split_docs)} chunks from {len(documents)} pages")

    new_vs = FAISS.from_documents(split_docs, embedding)

    with _vs_lock:
        existing = get_vectorstore()
        if existing is not None:
            existing.merge_from(new_vs)
            _vectorstore = existing
        else:
            _vectorstore = new_vs

        _all_docs.extend(split_docs)
        _rebuild_bm25()
        os.makedirs(VECTOR_PATH, exist_ok=True)
        _vectorstore.save_local(VECTOR_PATH)
        logger.info(f"FAISS index saved. Total chunks: {len(_all_docs)}")

    return {"indexed": len(split_docs), "skipped": skipped}


# Keep backward compat alias
def process_pdfs(file_data: list):
    return process_documents(file_data)


# ── General chat (no docs) ─────────────────────────────────────────────────

async def general_chat(query: str, session_id: str = "default") -> dict:
    memory = get_session_memory(session_id)
    history = memory.get_context()
    history_block = f"Conversation so far:\n{history}\n\n" if history else ""
    prompt = history_block + GENERAL_PROMPT.format(query=query)
    answer = await call_llm(prompt, session_id=session_id, trace_name="general_chat")
    memory.add(query, answer)
    return {"answer": answer, "sources": [], "confidence": 100, "mode": "general"}


# ── RAG Q&A ────────────────────────────────────────────────────────────────

async def ask_question(query: str, selected_doc: str | None = None, session_id: str = "default") -> dict:
    if not has_docs():
        return await general_chat(query, session_id)

    if _is_general_query(query):
        return await general_chat(query, session_id)

    scored = _hybrid_retrieve(query, selected_doc)

    if not scored:
        return await general_chat(query, session_id)

    top_score = float(scored[0][0])
    docs = [d for _, d in scored]

    if top_score < 0.35:
        logger.info(f"Low retrieval score ({top_score:.3f}), falling back to general chat")
        return await general_chat(query, session_id)

    context = "\n\n---\n\n".join([
        f"[{d.metadata.get('source')}, p.{d.metadata.get('page', 'N/A')}]\n{d.page_content[:400]}"
        for d in docs
    ])

    memory = get_session_memory(session_id)
    history = memory.get_context()
    history_block = f"\nConversation so far:\n{history}\n" if history else ""

    prompt = QA_PROMPT.format(context=context, history_block=history_block, query=query)
    answer = await call_llm(prompt, session_id=session_id, trace_name="rag_qa")
    memory.add(query, answer)

    sources = list({
        f"📄 {d.metadata.get('source')} — Page {d.metadata.get('page', 'N/A')}"
        for d in docs
    })

    return {
        "answer": answer,
        "sources": sources,
        "confidence": min(99, round(top_score * 100)),
        "mode": "rag",
    }


async def summarize_docs(selected_doc: str | None = None, session_id: str = "default") -> str:
    if not has_docs():
        return "⚠️ No documents uploaded yet."

    vs = get_vectorstore()
    if vs is None:
        return "No content found to summarize."

    if selected_doc:
        all_chunks = [d for d in _all_docs if selected_doc in d.metadata.get("source", "")]
        logger.info(f"Summarize | doc='{selected_doc}' | chunks_found={len(all_chunks)}")
    else:
        all_chunks = _all_docs[:]
        logger.info(f"Summarize | all docs | total_chunks={len(all_chunks)}")

    if not all_chunks:
        return "No content found to summarize."

    if len(all_chunks) <= 15:
        selected = all_chunks
    else:
        step = len(all_chunks) // 15
        selected = all_chunks[::step][:15]

    context = "\n\n".join([d.page_content[:400] for d in selected])
    logger.info(f"Summarize | sending {len(selected)} chunks | context_chars={len(context)} | calling LLM...")
    result = await call_llm(SUMMARY_PROMPT.format(context=context), max_tokens=600, session_id=session_id, trace_name="summarize")
    logger.info(f"Summarize | done | output_tokens≈{len(result.split())}")
    return result, len(selected), context


async def compare_docs(doc1: str, doc2: str) -> str:
    if not has_docs():
        return "⚠️ No documents uploaded yet."

    d1 = [d.page_content[:400] for d in _all_docs if doc1 in d.metadata.get("source", "")]
    d2 = [d.page_content[:400] for d in _all_docs if doc2 in d.metadata.get("source", "")]

    logger.info(f"Compare | doc1='{doc1}' chunks={len(d1)} | doc2='{doc2}' chunks={len(d2)}")

    if not d1 or not d2:
        missing = [x for x, d in [(doc1, d1), (doc2, d2)] if not d]
        return f"⚠️ Could not find content for: {', '.join(missing)}. Make sure both documents are uploaded."

    prompt = COMPARE_PROMPT.format(
        doc1=doc1, context1="\n\n".join(d1[:5]),
        doc2=doc2, context2="\n\n".join(d2[:5]),
    )
    logger.info(f"Compare | sending to LLM | context_chars={len(prompt)}")
    return await call_llm(prompt, max_tokens=800, trace_name="compare")
