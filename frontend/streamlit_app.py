import tempfile
from pathlib import Path

import streamlit as st

from app.rag.rag_pipeline import NOT_FOUND, answer
from app.vectorstore.faiss_store import add_document, delete_document, load_store

UPLOAD_DIR = Path("data/uploads")

st.title("DocuMind")

# Streamlit reruns this whole file on every click.
# session_state is what survives between reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []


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
            name = Path(file.name).name
            try:
                with st.spinner(f"Processing {name}..."):
                    with tempfile.TemporaryDirectory() as folder:
                        temp_path = Path(folder) / name
                        temp_path.write_bytes(file.getvalue())
                        added = add_document(temp_path)
                    if added:
                        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                        (UPLOAD_DIR / name).write_bytes(file.getvalue())
                if added:
                    st.success(f"{name}: {added} chunks added")
                else:
                    st.info(f"{name}: already indexed")
            except Exception as error:
                st.error(f"{name}: {error}")

    for name in sorted({c["document"] for c in load_store()[1]}):
        left, right = st.columns([3, 1])
        left.write(name)
        if right.button("Delete", key=f"delete-{name}"):
            delete_document(name)
            (UPLOAD_DIR / name).unlink(missing_ok=True)
            st.rerun()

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
                text, chunks, _ = answer(question)
        except Exception as error:
            st.error(str(error))
        else:
            sources = [] if NOT_FOUND in text else chunks
            st.markdown(text)
            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "text": text, "sources": sources}
            )