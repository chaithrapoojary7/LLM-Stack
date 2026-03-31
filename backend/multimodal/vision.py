import base64
import httpx


async def analyze_image(image_path: str, question: str = "Describe this image in detail") -> str:
    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        async with httpx.AsyncClient(timeout=120) as client:
            res = await client.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llava",
                    "prompt": question,
                    "images": [img_b64],
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
            )
            return res.json().get("response", "Could not analyze image.").strip()
    except FileNotFoundError:
        return "⚠️ Image file not found."
    except Exception as e:
        return f"⚠️ Vision error: {str(e)}"
