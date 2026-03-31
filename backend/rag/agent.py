import json
from rag.llm import call_llm

# ── Tool registry ──────────────────────────────────────────────────────────

TOOLS = {
    "rag_search":    "Search documents and answer a specific question. Input: {query, doc_filter (optional)}",
    "summarize":     "Summarize one or all documents. Input: {doc_name (optional)}",
    "compare":       "Compare two documents. Input: {doc1, doc2}",
    "analyze_image": "Analyze an uploaded image or chart. Input: {image_path, question}",
}

PLANNER_PROMPT = """You are an AI agent. Given a user request, output a JSON execution plan.

Available tools:
{tools}

Rules:
- Use the minimum number of steps needed.
- Each step uses exactly one tool.
- Reference a previous step's output as "$step_N".
- Return ONLY valid JSON — no explanation, no markdown.

User request: {query}

JSON plan:
{{
  "reasoning": "one sentence explaining your plan",
  "steps": [
    {{"step": 1, "tool": "tool_name", "input": {{...}}}},
    ...
  ]
}}"""

RETRY_PROMPT = """Your previous response was not valid JSON. Try again.
Return ONLY a JSON object with keys "reasoning" and "steps". No markdown, no explanation.

User request: {query}

JSON plan:"""


# ── Plan parsing + validation ──────────────────────────────────────────────

def _parse_plan(raw: str) -> dict | None:
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start == -1 or end == 0:
            return None
        parsed = json.loads(raw[start:end])
        if not isinstance(parsed.get("steps"), list) or len(parsed["steps"]) == 0:
            return None
        for step in parsed["steps"]:
            if "tool" not in step or "input" not in step:
                return None
            if step["tool"] not in TOOLS:
                step["tool"] = "rag_search"  # coerce unknown tool to safe default
        return parsed
    except Exception:
        return None


def _fallback_plan(query: str) -> dict:
    return {
        "reasoning": "Fallback to direct RAG search.",
        "steps": [{"step": 1, "tool": "rag_search", "input": {"query": query}}],
    }


# ── Fast rule-based router (no LLM call for simple queries) ───────────────

_SUMMARIZE_KEYWORDS = {"summarize", "summary", "overview", "brief", "tldr", "tl;dr", "outline"}
_COMPARE_KEYWORDS   = {"compare", "difference", "differences", "vs", "versus", "contrast", "similar"}

def _rule_based_plan(query: str) -> dict | None:
    q = query.lower()
    tokens = set(q.split())

    if tokens & _SUMMARIZE_KEYWORDS:
        return {
            "reasoning": "User wants a summary.",
            "steps": [{"step": 1, "tool": "summarize", "input": {"doc_name": None}}],
        }

    if tokens & _COMPARE_KEYWORDS:
        # Only route to compare if we can't extract doc names — let executor handle it
        return {
            "reasoning": "User wants a comparison.",
            "steps": [{"step": 1, "tool": "rag_search", "input": {"query": query}}],
        }

    # Default: direct RAG — no LLM planning needed
    return {
        "reasoning": "Direct document search.",
        "steps": [{"step": 1, "tool": "rag_search", "input": {"query": query}}],
    }


# ── Planner (LLM only for explicit multi-step requests) ───────────────────

_MULTI_STEP_KEYWORDS = {"then", "after", "also", "and then", "first", "next", "finally", "analyze image", "image"}

async def plan(query: str) -> dict:
    q_lower = query.lower()

    # Use LLM planner only when query signals multi-step intent
    needs_llm = any(kw in q_lower for kw in _MULTI_STEP_KEYWORDS)

    if not needs_llm:
        return _rule_based_plan(query)

    tool_desc = "\n".join([f"- {k}: {v}" for k, v in TOOLS.items()])
    raw = await call_llm(PLANNER_PROMPT.format(tools=tool_desc, query=query), max_tokens=400)

    parsed = _parse_plan(raw)
    if parsed:
        return parsed

    raw2 = await call_llm(RETRY_PROMPT.format(query=query), max_tokens=300)
    return _parse_plan(raw2) or _fallback_plan(query)


# ── Executor ───────────────────────────────────────────────────────────────

async def execute_plan(plan_data: dict, context: dict) -> dict:
    from rag.pipeline import ask_question, summarize_docs, compare_docs

    results = {}
    all_sources = []
    trace = [f"🧠 Plan: {plan_data.get('reasoning', '')}"]

    for step in plan_data.get("steps", []):
        step_num = step["step"]
        tool = step["tool"]
        inp = _resolve_refs(step["input"], results)

        trace.append(f"🔧 Step {step_num}: {tool}")

        try:
            if tool == "rag_search":
                query_str = inp.get("query", "").strip()
                if not query_str:
                    raise ValueError("rag_search requires a non-empty query")
                result = await ask_question(
                    query_str,
                    inp.get("doc_filter"),
                    context.get("session_id", "default"),
                )
                output = result["answer"]
                all_sources = result.get("sources", [])

            elif tool == "summarize":
                output = await summarize_docs(inp.get("doc_name") or context.get("selected_doc"))

            elif tool == "compare":
                doc1 = inp.get("doc1", "").strip()
                doc2 = inp.get("doc2", "").strip()
                if not doc1 or not doc2:
                    raise ValueError("compare requires both doc1 and doc2")
                output = await compare_docs(doc1, doc2)

            elif tool == "analyze_image":
                from multimodal.vision import analyze_image
                image_path = inp.get("image_path", "").strip()
                if not image_path:
                    raise ValueError("analyze_image requires image_path")
                output = await analyze_image(image_path, inp.get("question", "Describe this image"))

            else:
                output = f"Unknown tool '{tool}' — skipped."

        except Exception as e:
            output = f"⚠️ Step {step_num} failed: {str(e)}"
            trace.append(f"❌ Step {step_num} error: {str(e)}")

        results[step_num] = output
        trace.append(f"✅ Step {step_num} done.")

    final_output = results.get(max(results.keys()), "Agent could not complete the task.")
    return {"answer": final_output, "sources": all_sources, "trace": trace}


def _resolve_refs(inp: dict, results: dict) -> dict:
    resolved = {}
    for k, v in inp.items():
        if isinstance(v, str) and v.startswith("$step_"):
            ref = int(v.replace("$step_", ""))
            resolved[k] = results.get(ref, v)
        else:
            resolved[k] = v
    return resolved


# ── Public entry point ─────────────────────────────────────────────────────

async def run_agent(query: str, context: dict) -> dict:
    plan_data = await plan(query)
    return await execute_plan(plan_data, context)
