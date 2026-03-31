import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()

from core.logger import get_logger

logger = get_logger("monitor")

_langfuse = None


def _init_langfuse():
    global _langfuse

    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    host = os.getenv("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")).strip()

    if not pk or not sk:
        logger.warning("Langfuse keys not found — tracing disabled.")
        return

    try:
        from langfuse import Langfuse
        _langfuse = Langfuse(public_key=pk, secret_key=sk, host=host)
        logger.info(f"Langfuse configured -> {host}")
    except Exception as e:
        logger.warning(f"Langfuse init failed: {e}")
        _langfuse = None


_init_langfuse()


def track_rag_pipeline(
    query: str,
    session_id: str,
    mode: str,
    chunks_retrieved: int = 0,
    top_score: float = 0.0,
    sources: list = None,
    prompt: str = "",
    output: str = "",
    model: str = "mistral",
    latency_ms: int = 0,
):
    logger.info(
        f"[TRACE] mode={mode} | chunks={chunks_retrieved} | top_score={top_score:.3f} "
        f"| tokens~{len(output.split())} | session={session_id}"
    )

    if not _langfuse:
        logger.warning("[TRACE] Langfuse not initialized — skipping")
        return

    try:
        from langfuse import propagate_attributes

        with propagate_attributes(session_id=session_id, trace_name=f"rag-{mode}"):
            # Span 1: retrieval info (only for rag mode)
            if mode == "rag" and chunks_retrieved > 0:
                with _langfuse.start_as_current_observation(
                    as_type="span",
                    name="hybrid-retrieval",
                    input=query,
                    metadata={
                        "chunks_retrieved": chunks_retrieved,
                        "top_score": round(top_score, 3),
                        "sources": sources or [],
                    },
                ) as span:
                    span.update(
                        output=f"{chunks_retrieved} chunks | top_score={top_score:.3f}"
                    )

            # Span 2: LLM generation
            with _langfuse.start_as_current_observation(
                as_type="generation",
                name=f"llm-{mode}",
                input=prompt[:2000],
                model=model,
                metadata={
                    "mode": mode,
                    "latency_ms": latency_ms,
                    "chunks_retrieved": chunks_retrieved,
                    "sources": sources or [],
                },
            ) as gen:
                gen.update(
                    output=output[:2000],
                    usage_details={
                        "input": len(prompt.split()),
                        "output": len(output.split()),
                    },
                )

        _langfuse.flush()
        logger.info(f"[LANGFUSE] ✅ stored | mode={mode} | session={session_id}")

    except Exception as e:
        logger.warning(f"[LANGFUSE] ❌ failed: {e}")


def flush():
    if _langfuse:
        try:
            _langfuse.flush()
        except Exception as e:
            logger.warning(f"[LANGFUSE] flush error: {e}")
