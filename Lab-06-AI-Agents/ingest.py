
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# 1. Configure the document and database locations.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "university_knowledge"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


# 2. Connect to the ChromaDB vector database.
def get_vectorstore():

    # Initialize the embedding model through Ollama.
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Open or create the persistent vector database.
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )


# 3. Load, process and index university PDFs.
def ingest_documents():

    # Find all PDF documents in the data folder.
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("ERROR: No PDF documents found in the data folder.")
        return

    # Initialize the database and text splitter.
    vectorstore = get_vectorstore()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        # Avoid indexing the same filename multiple times.
        existing = vectorstore.get(
            where={"source": pdf_path.name},
            limit=1
        )

        if existing["ids"]:
            print("Already indexed. Skipping.")
            continue

        # Extract text and page metadata from the PDF.
        loader = PyMuPDFLoader(str(pdf_path))
        pages = loader.load()

        # Divide the document into smaller text chunks.
        chunks = splitter.split_documents(pages)

        if not chunks:
            print("No extractable text found. Skipping.")
            continue

        # Attach the PDF filename to each chunk for citations.
        for chunk in chunks:
            chunk.metadata["source"] = pdf_path.name

        # Store the document chunks and their embeddings.
        vectorstore.add_documents(chunks)

        print(f"Successfully indexed {len(chunks)} chunks.")

    print("\nDocument ingestion completed.")


# 4. Run ingestion when this file is executed.
if __name__ == "__main__":
    ingest_documents()
