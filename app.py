import streamlit as st
from finops_pipeline import ask_llm

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="FinOps MCP AI Assistant",
    page_icon="💸",
    layout="wide"
)

# ---------------- CUSTOM STYLES ----------------
st.markdown("""
<style>
/* Light background for main area */
[data-testid="stAppViewContainer"] {
    background-color: #f9fafb;
}
/* Sidebar color */
[data-testid="stSidebar"] {
    background-color: #e3f2fd;
}
/* Chat bubbles */
.stChatMessage div[data-testid="stMarkdownContainer"] {
    padding: 8px 12px;
    border-radius: 10px;
}
/* User bubble */
.stChatMessage[data-user="true"] div[data-testid="stMarkdownContainer"] {
    background-color: #d1c4e9;
}
/* Assistant bubble */
.stChatMessage div[data-testid="stMarkdownContainer"] {
    background-color: #fff9c4;
}
/* Headers */
h1, h2, h3 {
    color: #0d47a1;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 💸 FinOps MCP AI Assistant")
    st.markdown("""
**Capabilities**
- Detect overprovisioned resources
- Recommend rightsizing
- Estimate savings
- Explain decisions with evaluation
""")
    st.markdown("### 💡 Example Questions")
    examples = [
        "Which resources are consistently underutilized and should be downsized?",
        "How much cost could I save by rightsizing idle resources?",
        "Which regions have the most inefficient resource usage?",
        "Are there any spiky workloads that might need autoscaling instead of downsizing?",
        "Which resource types are costing the most relative to their usage?"
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["pending_query"] = ex

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "pending_query" not in st.session_state:
    st.session_state["pending_query"] = None

# ---------------- CACHE BACKEND CALL ----------------
@st.cache_data(show_spinner=False)
def run_pipeline(question: str):
    """
    Caches CrewAI results to prevent repeated expensive LLM calls
    on Streamlit reruns.
    """
    return ask_llm(question)

# ---------------- MAIN UI ----------------
st.title("💸 FinOps MCP AI Assistant")
st.caption("Real-time rightsizing insights powered by AI")

# ---- Replay chat history ----
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a FinOps question…")

# Handle sidebar follow-up click
if st.session_state["pending_query"] and not query:
    query = st.session_state["pending_query"]
    st.session_state["pending_query"] = None

# ---------------- BACKEND CALL ----------------
if query:
    # Store and display user message
    st.session_state["messages"].append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Analyzing cloud costs…"):
            result = run_pipeline(query)

            # ---------------- ANSWER ----------------
            st.markdown("### ✅ Answer")
            st.markdown(result.get("answer", ""))

            # ---------------- FOLLOW-UPS ----------------
            followups = result.get("followups", [])
            if followups:
                st.markdown("### 🔎 Suggested Follow-Up Questions")
                for i, f in enumerate(followups):
                    if st.button(f, key=f"followup_{query}_{i}"):
                        st.session_state["pending_query"] = f
                        st.rerun()

            # ---------------- EVALUATION ----------------
            evaluation = result.get("evaluation", {})
            if isinstance(evaluation, dict) and evaluation:
                st.markdown("### 📊 Evaluation Metrics")

                # Numeric scores table
                eval_rows = [
                    {"Metric": k.replace("_", " ").title(), "Score": v}
                    for k, v in evaluation.items()
                    if isinstance(v, (int, float))
                ]

                if eval_rows:
                    st.dataframe(
                        eval_rows,
                        use_container_width=True,
                        hide_index=True
                    )

                # Explanation (shown separately)
                explanation = evaluation.get("explanation")
                if explanation:
                    st.markdown("**🧠 Explanation**")
                    st.markdown(f"<div style='background-color:#e0f7fa; padding:10px; border-radius:8px'>{explanation}</div>", unsafe_allow_html=True)

            # Store assistant response
            st.session_state["messages"].append(
                {"role": "assistant", "content": result.get("answer", "")}
            )

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("FinOps optimization • CrewAI • Groq LLM • Dynamic Evaluation • Production Safe")
