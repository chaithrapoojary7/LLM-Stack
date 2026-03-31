import asyncio
import httpx
import json
import sys
import os
from dotenv import load_dotenv

load_dotenv("../.env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

print(f"Testing: {OLLAMA_URL} model={OLLAMA_MODEL}")

async def test_stream():
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream(
                "POST", OLLAMA_URL,
                json={"model": OLLAMA_MODEL, "prompt": "What is Java? Answer in 2 sentences.", "stream": True, "options": {"temperature": 0.3}}
            ) as res:
                print(f"HTTP Status: {res.status_code}")
                count = 0
                async for line in res.aiter_lines():
                    if line:
                        chunk = json.loads(line)
                        if not chunk.get("done"):
                            sys.stdout.write(chunk.get("response", ""))
                            sys.stdout.flush()
                            count += 1
                print(f"\nTotal tokens: {count}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")

asyncio.run(test_stream())
