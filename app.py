import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from verifier import extract_pdf_lines, audit_answer, build_summary

load_dotenv()
st.set_page_config(page_title="Answer Auditor", page_icon="🔎", layout="wide")
st.title("🔎 Answer Auditor")
st.caption("Verify each factual claim in an AI-generated answer against an uploaded company-results document.")

with st.sidebar:
    st.header("Configuration")
    # Keep credentials on the server; never display the API key in the UI.
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("OPENROUTER_API_KEY", "")
        except Exception:
            api_key = ""

    eval_model = "anthropic/claude-haiku-5.5"
    st.caption("Evaluation model: Claude Haiku 5.5")
    st.info("Claude Haiku 5.5 is used for BOTH claim extraction and final verification.")
    if not api_key:
        st.warning("OpenRouter API key is not configured. Add OPENROUTER_API_KEY to your .env file or Streamlit secrets.")

left, right = st.columns([1, 1])
with left:
    st.subheader("1. Company source document")
    pdf = st.file_uploader("Upload results PDF", type=["pdf"])
with right:
    st.subheader("2. AI answer")
    question = st.text_area("Customer question (optional)", height=90, placeholder="How were the Q2 results?")
    answer = st.text_area("Paste the AI-generated answer", height=220, placeholder="Paste the complete answer here...")

if st.button("Check answer", type="primary", use_container_width=True):
    if not api_key:
        st.error("Enter your OpenRouter API key in the sidebar.")
    elif not pdf:
        st.error("Upload the company's results PDF.")
    elif not answer.strip():
        st.error("Paste an AI answer to check.")
    else:
        try:
            with st.spinner("Reading the source document..."):
                source_lines = extract_pdf_lines(pdf.getvalue())
            if not source_lines:
                st.error("No readable text was found in this PDF. It may be scanned; OCR support is not included in this version.")
                st.stop()
            with st.spinner("Splitting the answer into claims and checking each claim with Claude Haiku 5.5..."):
                results = audit_answer(
                    api_key=api_key,
                    question=question,
                    answer=answer,
                    source_lines=source_lines,
                    evaluation_model=eval_model.strip()
                )
            st.session_state["audit_results"] = results
            st.session_state["source_lines"] = source_lines
            st.session_state["audit_question"] = question
            st.session_state["audit_answer"] = answer
        except Exception as exc:
            st.error(f"Audit failed: {exc}")

if "audit_results" in st.session_state:
    results = st.session_state["audit_results"]
    st.divider()
    st.subheader("3. Verification results")
    summary = build_summary(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total claims", summary["total"])
    c2.metric("Correct", summary["correct"])
    c3.metric("Wrong", summary["wrong"])
    c4.metric("Can't verify", summary["unverified"])

    for i, item in enumerate(results, 1):
        verdict = item.get("verdict", "Can't verify")
        color = {"Correct": "🟢", "Wrong": "🔴", "Can't verify": "🟡"}.get(verdict, "🟡")
        with st.expander(f"{color} Claim {i}: {item.get('claim', '')}", expanded=True):
            st.markdown(f"**Verdict:** `{verdict}`")
            st.write(item.get("explanation", ""))
            evidence = item.get("evidence", [])
            if evidence:
                st.markdown("**Exact source evidence**")
                for ev in evidence:
                    st.markdown(f"- **{ev.get('source_id', 'Source')}:** {ev.get('text', '')}")
            else:
                st.warning("No exact supporting or contradicting source line was identified.")
            if item.get("caveat"):
                st.caption(f"Note: {item['caveat']}")

    out = pd.DataFrame([{
        "Claim": x.get("claim", ""),
        "Verdict": x.get("verdict", ""),
        "Explanation": x.get("explanation", ""),
        "Evidence": " | ".join(f"{e.get('source_id')}: {e.get('text')}" for e in x.get("evidence", []))
    } for x in results])
    st.download_button(
        "Download audit as CSV",
        data=out.to_csv(index=False).encode("utf-8-sig"),
        file_name="answer_audit.csv",
        mime="text/csv"
    )

    with st.expander("View extracted source lines"):
        st.caption("References use page and line numbers, for example P2-L14.")
        st.text("\n".join(f"{x['source_id']}  {x['text']}" for x in st.session_state["source_lines"]))
