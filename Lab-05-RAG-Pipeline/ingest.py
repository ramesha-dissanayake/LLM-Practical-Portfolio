
from pathlib import Path
import hashlib

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project paths and model configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "university_knowledge"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def get_vectorstore():
    """Connect to the local ChromaDB collection."""

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    return vectorstore


def ingest_pdf(pdf_path, vectorstore, original_filename=None):
    """Load, split, and index a PDF document."""

    # Identify the document using its contents
    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    # Avoid indexing the same document more than once
    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    if existing["ids"]:
        print(f"Already indexed: {original_filename or pdf_path.name}")
        return

    # Extract text and page metadata from the PDF
    loader = PyMuPDFLoader(str(pdf_path))
    documents = loader.load()

    # Divide the document into overlapping text chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        print(f"No extractable text: {pdf_path.name}")
        return

    # Preserve the original filename and document information
    filename = original_filename or pdf_path.name

    for chunk in chunks:
        chunk.metadata["filename"] = filename
        chunk.metadata["file_hash"] = file_hash

    # Assign stable identifiers to the document chunks
    chunk_ids = [
        f"{file_hash}_{i}"
        for i in range(len(chunks))
    ]

    # Generate embeddings and store the chunks in ChromaDB
    vectorstore.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    print(f"Indexed {filename}: {len(chunks)} chunks")


def main():
    """Index all PDF documents in the data directory."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found in the data folder.")
        return

    vectorstore = get_vectorstore()

    for pdf_path in pdf_files:
        ingest_pdf(pdf_path, vectorstore)

    print("Document ingestion completed.")


if __name__ == "__main__":
    main()
