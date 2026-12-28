"""Enterprise document assistant: document upload and conversational interface."""
import os

import httpx
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(
    page_title="Edureka AI | Enterprise Document Knowledge System",
    page_icon="📚",
    layout="wide",
)

# Presentation-only styling. The rest of the interface uses native Streamlit
# components, so document processing and chat continue to work as before.
st.markdown(
    """
    <style>
        .edureka-header {
            background: #17365D;
            color: #FFFFFF;
            padding: 1.65rem 1.9rem;
            border-radius: 12px;
            border-left: 6px solid #2CB1A1;
            margin-bottom: 0.85rem;
        }
        .edureka-header h1 {
            color: #FFFFFF;
            font-size: clamp(1.65rem, 2.8vw, 2.3rem);
            line-height: 1.2;
            font-weight: 700;
            margin: 0 0 0.7rem;
            padding: 0;
        }
        .edureka-header p {
            color: #E8F0F8;
            font-size: 1rem;
            line-height: 1.6;
            max-width: 78ch;
            margin: 0;
        }
        .edureka-start {
            background: #EAF6F4;
            color: #164E49;
            border: 1px solid #BCDCD6;
            border-left: 4px solid #147D72;
            border-radius: 8px;
            padding: 0.85rem 1.15rem;
            margin-bottom: 1.35rem;
            line-height: 1.55;
        }
        .edureka-start strong {
            color: #115C53;
        }
        button[kind="primary"]:not(:disabled) {
            background-color: #147D72;
            border-color: #147D72;
            color: #FFFFFF;
        }
        button[kind="primary"]:not(:disabled):hover {
            background-color: #105F56;
            border-color: #105F56;
            color: #FFFFFF;
        }
    </style>

    <section class="edureka-header" aria-labelledby="edureka-title">
        <h1 id="edureka-title">Edureka AI — Enterprise Document Knowledge System</h1>
        <p>
            This Generative AI and Agentic AI application turns uploaded
            enterprise documents into a searchable knowledge source.
            Using semantic search, Retrieval-Augmented Generation (RAG),
            conversational memory and Groq, it answers natural-language
            questions with references to the retrieved document sources.
        </p>
    </section>

    <div class="edureka-start">
        <strong>Getting started:</strong>
        Choose a document in the sidebar and click <strong>Load document</strong>.
        For Excel files, select a worksheet and click <strong>Index document</strong>.
        Once indexed, choose an answer mode and ask your first question below.
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("document", None)
st.session_state.setdefault("indexed", False)
st.session_state.setdefault("chat", [])
st.session_state.setdefault("chat_mode", "Conversational agent")


def call_api(path, *, method="POST", timeout=60, **kwargs):
    """Turn API failures into actionable UI errors."""
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
        if response.is_error:
            try:
                body = response.json()
                detail = body.get("message") or body.get("detail") or "The request failed."
            except ValueError:
                detail = f"Server error (HTTP {response.status_code})."
            st.error(str(detail))
            return None
        return response.json()
    except httpx.TimeoutException:
        st.error("The request timed out. Please try again.")
    except (httpx.RequestError, ValueError):
        st.error("The API is unavailable. Check that FastAPI is running.")
    return None


def index_document(document, sheet=None):
    data = {"document_id": document["document_id"]}
    if sheet:
        data["sheet"] = sheet
    result = call_api("/documents/index", json=data, timeout=120)
    if result is not None:
        st.session_state["indexed"] = True
        st.session_state["document"]["indexed_sheet"] = sheet
        st.session_state["document"]["chunk_count"] = result["chunk_count"]
        st.session_state["chat"] = []
    return result


with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Choose a document", type=["pdf", "txt", "csv", "xls", "xlsx"])
    st.caption("PDF, TXT, CSV, XLS, XLSX · up to 10 MB")
    if st.button("Load document", type="primary", disabled=uploaded is None, use_container_width=True):
        with st.spinner("Loading and indexing document..."):
            document = call_api(
                "/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
            )
            if document is not None:
                st.session_state["document"] = document
                st.session_state["indexed"] = False
                st.session_state["chat"] = []
                if not document.get("sheets"):
                    index_document(document)
    document = st.session_state["document"]
    if document:
        if st.session_state["indexed"]:
            st.success(document["filename"])
            if document.get("indexed_sheet"):
                st.caption(f"Worksheet: {document['indexed_sheet']}")
            st.caption(f"{document['chunk_count']} indexed chunks")
        else:
            worksheets = document.get("sheets", [])
            selected_sheet = st.selectbox("Worksheet", worksheets, key=f"sheet-{document['document_id']}") if worksheets else None
            if st.button("Index document", use_container_width=True):
                with st.spinner("Preparing search index..."):
                    if index_document(document, selected_sheet) is not None:
                        st.rerun()
    st.divider()
    mode = st.radio("Answer mode", ["Conversational agent", "Direct RAG"])
    st.caption(
        "Conversational agent: ask follow-up questions in context."
        if mode == "Conversational agent"
        else "Direct RAG: ask independent questions about the document."
    )
    if mode != st.session_state["chat_mode"]:
        st.session_state["chat_mode"] = mode
        st.session_state["chat"] = []
    if st.button("Clear conversation", use_container_width=True):
        st.session_state["chat"] = []

document = st.session_state["document"]
ready = document is not None and st.session_state["indexed"]
st.caption(
    "Ask a question or a follow-up about your document."
    if mode == "Conversational agent"
    else "Ask a standalone question about your document."
)

if not ready:
    st.info("Choose and load a document in the sidebar to begin.")
else:
    st.caption(f"Current document: {document['filename']}")

for turn in st.session_state["chat"]:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn.get("validation") and not turn["validation"].get("valid"):
            st.warning("Source citations could not be validated.")
        with st.expander("Sources and details"):
            sources = turn.get("sources", [])
            for source in sources:
                st.write(f"{source.get('source', 'Source')} — {source.get('filename', 'Document')}")
                if source.get("sheet"):
                    st.caption(f"Worksheet: {source['sheet']}")
                if source.get("chunk_index") is not None:
                    st.caption(f"Chunk {source['chunk_index']}")
            if not sources:
                st.caption("No sources returned.")
            if turn.get("resolved_question") and turn["resolved_question"] != turn["question"]:
                st.write("Resolved question:", turn["resolved_question"])
            if turn.get("validation"):
                st.json(turn["validation"])
            if turn.get("trace"):
                st.json(turn["trace"])

question = st.chat_input("Ask about your document", max_chars=500, disabled=not ready)
if question and ready and question.strip():
    with st.chat_message("user"):
        st.write(question)
    with st.spinner("Retrieving evidence and generating an answer..."):
        payload = {"question": question.strip(), "document_id": document["document_id"]}
        if mode == "Conversational agent":
            payload["history"] = [
                {"question": t["question"][:500], "answer": t["answer"][:3000]}
                for t in st.session_state["chat"]
                if t.get("validation", {}).get("valid")
                and not t.get("validation", {}).get("insufficient_evidence")
                and t.get("answer")
            ][-6:]
            result = call_api("/agent/query", json=payload, timeout=210)
        else:
            result = call_api("/rag/query", json=payload, timeout=120)
            if result is not None:
                result["validation"] = result.get("grounding", {})
                if result["validation"] and not result["validation"].get("valid"):
                    result["answer"] = (
                        "The answer could not be validated against the retrieved source labels. "
                        "Try Conversational agent mode for automatic citation repair."
                    )
        if result is not None:
            st.session_state["chat"].append({"question": question.strip(), **result})
            st.rerun()
