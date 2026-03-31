import os
import time
import httpx
import json
from dotenv import load_dotenv
from core.logger import get_logger

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
load_dotenv()

logger = get_logger("llm")

def _ollama_url():
    return os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

def _ollama_model():
    return os.getenv("OLLAMA_MODEL", "mistral")


async def call_llm(prompt: str, max_tokens: int = 1200, session_id: str = "default", trace_name: str = "llm_call") -> str:
    OLLAMA_URL = _ollama_url()
    OLLAMA_MODEL = _ollama_model()
    start = time.perf_counter()
    logger.debug(f"LLM call [{trace_name}] model={OLLAMA_MODEL} url={OLLAMA_URL} prompt_len={len(prompt)}")

    timeout = 600 if trace_name in ("summarize", "summarize_reduce", "compare") else 300

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            res = await client.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": max_tokens},
                },
            )
            res.raise_for_status()
            output = res.json().get("response", "No response from model.").strip()

        latency_ms = round((time.perf_counter() - start) * 1000)
        logger.info(f"LLM [{trace_name}] completed | latency={latency_ms}ms | output_tokens≈{len(output.split())}")
        return output

    except httpx.ConnectError:
        logger.error(f"Ollama not reachable at {OLLAMA_URL}")
        return "⚠️ Ollama is not running. Please run: ollama serve"
    except httpx.TimeoutException:
        logger.error(f"LLM timeout after {round((time.perf_counter()-start)*1000)}ms")
        return "⚠️ Model timed out. Try a shorter question."
    except Exception as e:
        logger.exception(f"LLM unexpected error: {e}")
        return f"⚠️ LLM Error: {str(e)}"


async def stream_llm(prompt: str, session_id: str = "default"):
    """Yields tokens one by one for streaming responses."""
    OLLAMA_URL = _ollama_url()
    OLLAMA_MODEL = _ollama_model()
    logger.debug(f"LLM stream start | model={OLLAMA_MODEL} | url={OLLAMA_URL} | prompt_len={len(prompt)}")
    start = time.perf_counter()
    token_count = 0
    full_output = []

    try:
        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream(
                "POST",
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": 0.3},
                },
            ) as res:
                async for line in res.aiter_lines():
                    if line:
                        chunk = json.loads(line)
                        if not chunk.get("done"):
                            token = chunk.get("response", "")
                            token_count += 1
                            full_output.append(token)
                            yield token
        latency_ms = round((time.perf_counter() - start) * 1000)
        logger.info(f"LLM stream complete | tokens={token_count} | latency={latency_ms}ms")
    except Exception as e:
        logger.error(f"LLM stream error: {e}")
        yield f"⚠️ Stream error: {str(e)}"
