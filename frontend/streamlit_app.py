from urllib.parse import quote

import requests
import os
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")

st.title("DocuMind")

if "messages" not in st.session_state:
    st.session_state.messages = []


def call_api(method, path, **kwargs):
    """Send a request to the backend. Raise a readable error if it fails."""
    try:
        response = requests.request(method, API_URL + path, timeout=300, **kwargs)
    except requests.ConnectionError:
        raise RuntimeError("Cannot reach the API. Is uvicorn running?")
    if not response.ok:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = f"Server error {response.status_code}. Check the API terminal."
        raise RuntimeError(detail)
    return response.json()


def show_sources(sources):
    if sources:
        with st.expander("Source passages"):
            for s in sources:
                st.markdown(f"**{s['document']}, page {s['page']}**")
                st.text(s["text"])


with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process") and files:
        for file in files:
            try:
                with st.spinner(f"Processing {file.name}..."):
                    result = call_api(
                        "POST",
                        "/documents",
                        files={"file": (file.name, file.getvalue(), "application/pdf")},
                    )
                if result["chunks_added"]:
                    st.success(f"{file.name}: {result['chunks_added']} chunks added")
                else:
                    st.info(f"{file.name}: already indexed")
            except RuntimeError as error:
                st.error(f"{file.name}: {error}")

    try:
        for name in call_api("GET", "/documents")["documents"]:
            left, right = st.columns([3, 1])
            left.write(name)
            if right.button("Delete", key=f"delete-{name}"):
                call_api("DELETE", f"/documents/{quote(name, safe='')}")
                st.rerun()
    except RuntimeError as error:
        st.error(str(error))

    if st.button("Clear conversation"):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        show_sources(message.get("sources"))

question = st.chat_input("Ask about your documents")
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and answering..."):
                result = call_api("POST", "/ask", json={"question": question})
        except RuntimeError as error:
            st.error(str(error))
        else:
            st.markdown(result["answer"])
            show_sources(result["sources"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "text": result["answer"],
                    "sources": result["sources"],
                }
            )