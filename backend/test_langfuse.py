from dotenv import load_dotenv
import os

load_dotenv("../.env")

pk = os.getenv("LANGFUSE_PUBLIC_KEY")
sk = os.getenv("LANGFUSE_SECRET_KEY")
host = os.getenv("LANGFUSE_HOST")

from langfuse import Langfuse, propagate_attributes

lf = Langfuse(public_key=pk, secret_key=sk, host=host)
lf.auth_check()
print("AUTH CHECK PASSED")

with propagate_attributes(session_id="test-session-001", trace_name="test_trace"):
    with lf.start_as_current_observation(
        as_type="generation",
        name="test_mistral_call",
        input="What is machine learning?",
        model="mistral",
        metadata={"latency_ms": 1200},
    ) as obs:
        obs.update(
            output="Machine learning is a subset of AI that enables systems to learn from data.",
            usage_details={"input": 6, "output": 15},
        )

lf.flush()
print("Trace sent! Check Langfuse -> Tracing -> Traces")
