"""
app.py  -  Stage 4: the Streamlit frontend

Run (the backend must already be running in another terminal):
  streamlit run app.py
"""

import os

import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000/ask")

# What the user sees  ->  what the backend expects
MODES = {
    "No RAG (Vanilla LLM)": "none",
    "Keyword Search": "keyword",
    "Semantic Search": "semantic",
    "Hybrid Search": "hybrid",
}

st.set_page_config(page_title="CampusHelp AI", page_icon="🎓", layout="wide")


def call_backend(query, mode):
    """Send the question to FastAPI. Returns (data, error_message)."""
    try:
        resp = requests.post(
            BACKEND_URL, json={"query": query, "search_mode": mode}, timeout=120
        )
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach the backend. Start it with: uvicorn backend:app --reload"
    except requests.exceptions.Timeout:
        return None, "The backend took too long to answer."
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return None, f"Backend error ({resp.status_code}): {detail}"
    return resp.json(), None


def show_result(data, error, mode_label):
    """Draw the answer and the 'View Retrieved Sources' panel."""
    st.markdown(f"**{mode_label}**")
    if error:
        st.error(error)
        return
    st.markdown("##### Answer")
    st.write(data["answer"])
    sources = data["sources"]
    with st.expander(f"View Retrieved Sources ({len(sources)})"):
        if not sources:
            st.write("No chunks were sent to the model (the model answered on its own).")
        for s in sources:
            st.markdown(f"**{s['id']}**")
            st.text(s["text"])


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🎓 CampusHelp AI")
st.write(
    "Ask a question about the College Academic and Hostel Rulebook. "
    "Switch the search mode to see how Retrieval-Augmented Generation (RAG) "
    "changes the answer compared with a plain LLM."
)

mode_label = st.radio("Search Mode", list(MODES.keys()), horizontal=True, index=3)
question = st.text_input("Your question", placeholder="What is the hostel curfew time?")

col_a, col_b = st.columns([1, 1])
ask_clicked = col_a.button("Ask", type="primary")
compare_clicked = col_b.button("Compare: No RAG vs Hybrid")

if (ask_clicked or compare_clicked) and not question.strip():
    st.warning("Please type a question first.")

elif ask_clicked:
    with st.spinner("Thinking..."):
        data, error = call_backend(question, MODES[mode_label])
    show_result(data, error, mode_label)

elif compare_clicked:
    # Side by side: handy for the "No RAG vs Hybrid" screenshot.
    with st.spinner("Asking both..."):
        plain = call_backend(question, "none")
        hybrid = call_backend(question, "hybrid")
    left, right = st.columns(2)
    with left:
        show_result(plain[0], plain[1], "No RAG (Vanilla LLM)")
    with right:
        show_result(hybrid[0], hybrid[1], "Hybrid Search")
