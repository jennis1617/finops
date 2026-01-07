"""
CREWAI-BASED FINOPS ASSISTANT WITH MCP VERIFICATION
=================================================

Pipeline:
1. Fetch adaptive chunks from MCP server
2. Generate FinOps answer
3. Generate follow-up questions
4. Verify answer against retrieved chunks (LLM-as-a-Judge)

No static FinOps context.
All grounding comes from MCP chunks.
"""

# =========================
# 1. IMPORTS
# =========================

import os
import json
import requests
from typing import Dict, Any, List

from crewai import Agent, Task, Crew

# =========================
# 2. ENVIRONMENT CONFIG
# =========================

os.environ["LITELLM_DISABLE_TELEMETRY"] = "true"
os.environ["LITELLM_LOG"] = "ERROR"

MODEL = "groq/llama-3.1-8b-instant"

MCP_CHUNKS_URL = "http://localhost:8000/mcp/chunks"
MAX_CHUNKS = 6  # token safety

# =========================
# 3. MCP CHUNK FETCHER
# =========================

def fetch_mcp_chunks() -> List[dict]:
    """
    Fetches adaptive chunks from MCP server.
    Limits chunk count to avoid token overflow.
    """
    try:
        r = requests.get(MCP_CHUNKS_URL, timeout=10)
        r.raise_for_status()
        data = r.json()

        chunks = (
            data.get("current_chunks", []) +
            data.get("historical_chunks", [])
        )

        return chunks[:MAX_CHUNKS]

    except Exception:
        return []

# =========================
# 4. AGENT DEFINITIONS
# =========================

# ---- Answer Agent ----
answer_agent = Agent(
    role="FinOps Assistant",
    goal="Provide accurate, data-driven FinOps recommendations",
    backstory=(
        "You are a senior FinOps engineer who bases recommendations "
        "only on provided cost and utilization data."
    ),
    llm=MODEL,
    temperature=0.2,
    verbose=True
)

# ---- Follow-up Agent ----
followup_agent = Agent(
    role="FinOps Strategist",
    goal="Generate actionable follow-up questions",
    backstory=(
        "You help users explore deeper cost optimization opportunities."
    ),
    llm=MODEL,
    temperature=0.3,
    verbose=True
)

# ---- Evaluator / LLM Judge ----
evaluator_agent = Agent(
    role="FinOps Auditor",
    goal="Verify AI answers against MCP data and judge correctness",
    backstory=(
        "You strictly verify whether recommendations are supported "
        "by real cost and utilization data."
    ),
    llm=MODEL,
    temperature=0,
    verbose=True
)

# =========================
# 5. TASK DEFINITIONS
# =========================

# ---- Task 1: Answer ----
answer_task = Task(
    description="""
Use ONLY the retrieved MCP chunks to answer the FinOps question.

Rules:
- Base conclusions strictly on data
- Identify underutilization using CPU & memory
- Recommend rightsizing or optimization
- Do NOT invent metrics
- Be concise and practical

Question:
{question}

MCP Chunks:
{chunks}
""",
    expected_output="A data-grounded FinOps answer",
    agent=answer_agent
)

# ---- Task 2: Follow-ups ----
followup_task = Task(
    description="""
Based on the answer and MCP data,
generate EXACTLY 3 short follow-up questions.

Return ONLY valid JSON:
{
  "followups": ["q1", "q2", "q3"]
}
""",
    expected_output="JSON only",
    agent=followup_agent
)

# ---- Task 3: Evaluation (LLM-as-a-Judge) ----
evaluation_task = Task(
    description="""
You are an LLM Judge and FinOps Auditor.

Verify the answer AGAINST the MCP chunks.

Check:
- Are claims supported by data?
- Are recommendations justified?
- Is anything hallucinated?

Return ONLY valid JSON:

{
  "relevance": 0-10,
  "finops_accuracy": 0-10,
  "evidence_alignment": 0-10,
  "actionability": 0-10,
  "clarity": 0-10,
  "unsupported_claims": [],
  "contradicted_claims": [],
  "overall_score": 0-10,
  "explanation": "short justification"
}

Question:
{question}

Answer:
{answer}

MCP Chunks:
{chunks}
""",
    expected_output="STRICT JSON ONLY",
    agent=evaluator_agent
)

# =========================
# 6. CREW DEFINITION
# =========================

crew = Crew(
    agents=[answer_agent, followup_agent],
    tasks=[answer_task, followup_task],
    verbose=True
)

# =========================
# 7. SAFE JSON PARSER
# =========================

def safe_json(text: str) -> Dict[str, Any]:
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return {}

# =========================
# 8. MAIN PIPELINE
# =========================

def ask_llm(question: str) -> Dict[str, Any]:
    """
    End-to-end FinOps pipeline with MCP grounding and LLM judging.
    """

    chunks = fetch_mcp_chunks()
    chunks_str = json.dumps(chunks, indent=2)

    # Run answer + follow-ups
    result = crew.kickoff(
        inputs={
            "question": question,
            "chunks": chunks_str
        }
    )

    answer_text = result.tasks_output[0].raw
    followups_raw = result.tasks_output[1].raw

    # Run evaluation separately (LLM Judge)
    evaluation_raw = evaluator_agent.execute_task(
        task=evaluation_task,
        context={
            "question": question,
            "answer": answer_text,
            "chunks": chunks_str
        }
    )

    return {
        "answer": answer_text.strip(),
        "followups": safe_json(followups_raw).get("followups", []),
        "evaluation": safe_json(evaluation_raw)
    }

# =========================
# 9. CLI ENTRYPOINT
# =========================

if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else ""
    print(json.dumps(ask_llm(q), indent=2))
