import os
import re
import time
import hashlib
from collections import defaultdict
from fastapi import Request, HTTPException
from fastapi.security import APIKeyHeader

# ── API Key Auth ───────────────────────────────────────────────────────────

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_VALID_API_KEYS: set[str] = set(
    k.strip() for k in os.getenv("API_KEYS", "dev-key-12345").split(",") if k.strip()
)

def verify_api_key(api_key: str | None) -> None:
    if not api_key or api_key not in _VALID_API_KEYS:
        raise HTTPException(status_code=401, detail="Invalid or missing API key. Pass X-API-Key header.")


# ── Rate Limiter (in-memory, per IP) ──────────────────────────────────────

class RateLimiter:
    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds
        self._store: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> None:
        now = time.time()
        hits = self._store[key]
        # Remove expired timestamps
        self._store[key] = [t for t in hits if now - t < self.window]
        if len(self._store[key]) >= self.max_requests:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {self.max_requests} requests per {self.window}s. Slow down."
            )
        self._store[key].append(now)


chat_limiter = RateLimiter(max_requests=30, window_seconds=60)
upload_limiter = RateLimiter(max_requests=10, window_seconds=60)


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ── Input Sanitization ────────────────────────────────────────────────────

_MAX_QUERY_LEN = 2000
_INJECTION_PATTERNS = [
    r"ignore previous instructions",
    r"ignore all instructions",
    r"you are now",
    r"act as",
    r"jailbreak",
    r"<script",
    r"javascript:",
    r"eval\(",
    r"exec\(",
]

def sanitize_query(query: str) -> str:
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    query = query.strip()
    if len(query) > _MAX_QUERY_LEN:
        raise HTTPException(status_code=400, detail=f"Query too long. Max {_MAX_QUERY_LEN} characters.")
    q_lower = query.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, q_lower):
            raise HTTPException(status_code=400, detail="Query contains disallowed content.")
    return query


# ── File Validation ───────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/markdown",
}

def validate_file(filename: str, content: bytes) -> None:
    ext = os.path.splitext(filename.lower())[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{ext}' not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File '{filename}' exceeds {MAX_FILE_SIZE_MB}MB limit."
        )
    if len(content) == 0:
        raise HTTPException(status_code=400, detail=f"File '{filename}' is empty.")


def file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
