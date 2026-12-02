
from pathlib import Path
import hashlib

import streamlit as st
from langchain_ollama import ChatOllama

from ingest import DATA_DIR, get_vectorstore, ingest_pdf
from rag_pipeline import ask_university, LLM_MODEL


# Configure the Streamlit application
st.set_page_config(
    page_title="University RAG Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 University RAG Assistant")
st.caption("Ask questions using information from uploaded university documents.")


@st.cache_resource
def load_rag_components():
    """Load the vector database and language model once."""

    vectorstore = get_vectorstore()
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    return vectorstore, llm


vectorstore, llm = load_rag_components()


def save_uploaded_pdf(uploaded_file):
    """Save an uploaded PDF using a unique filename."""

    pdf_bytes = uploaded_file.getvalue()

    # Validate the PDF before saving it
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file.")

    original_filename = Path(uploaded_file.name).name
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:12]

    # Use the file hash to avoid overwriting PDFs with the same name
    saved_filename = f"{file_hash}_{original_filename}"
    pdf_path = DATA_DIR / saved_filename

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        pdf_path.write_bytes(pdf_bytes)

    return pdf_path, original_filename


# Sidebar for uploading and processing documents
with st.sidebar:
    st.header("📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", type="primary"):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:
            for uploaded_file in uploaded_files:
                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):

                        # Save the PDF and add its content to the knowledge base
                        pdf_path, original_filename = save_uploaded_pdf(
                            uploaded_file
                        )

                        ingest_pdf(
                            pdf_path,
                            vectorstore,
                            original_filename=original_filename
                        )

                    st.success(f"Processed: {original_filename}")

                except Exception as error:
                    st.error(f"Failed to process {uploaded_file.name}: {error}")

    st.divider()

    # Display the number of PDF files saved locally
    stored_documents = list(DATA_DIR.glob("*.pdf"))
    st.write(f"Stored PDF files: {len(stored_documents)}")


# Maintain chat messages during the current session
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous questions and answers
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View Retrieved Sources"):
                for source in message["sources"]:
                    st.write(
                        f"[Source {source['number']}] "
                        f"{source['document']} "
                        f"— Page {source['page']}"
                    )


# Receive a new question from the user
question = st.chat_input("Ask a question about the university...")

if question:

    # Save and display the user's question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Retrieve relevant document chunks and generate an answer
    with st.chat_message("assistant"):

        try:
            with st.spinner("Searching university documents..."):
                result = ask_university(question, vectorstore, llm)

            st.markdown(result["answer"])

            # Display the sources retrieved from ChromaDB
            if result["sources"]:
                with st.expander("View Retrieved Sources"):
                    for source in result["sources"]:
                        st.write(
                            f"[Source {source['number']}] "
                            f"{source['document']} "
                            f"— Page {source['page']}"
                        )

            # Save the assistant's response and source information
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })

        except Exception as error:
            st.error(f"Unable to generate an answer: {error}")
