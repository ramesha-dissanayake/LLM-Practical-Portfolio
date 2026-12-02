
import re

from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from rank_bm25 import BM25Okapi

from ingest import get_vectorstore
from rag_pipeline import ask_university, LLM_MODEL


# Hybrid retrieval configuration
CANDIDATE_K = 10
FINAL_K = 4
RRF_K = 60


def tokenize(text):
    """Convert text into lowercase tokens for keyword matching."""

    # Preserve module codes such as CS302.3 as single tokens
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower())


def load_chunks(vectorstore):
    """Load the indexed document chunks from ChromaDB for BM25 search."""

    data = vectorstore.get(
        include=["documents", "metadatas"]
    )

    chunks = [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(data["documents"], data["metadatas"])
        if text
    ]

    return chunks


def bm25_search(question, chunks, bm25, k=CANDIDATE_K):
    """Retrieve document chunks based on keyword relevance."""

    # Calculate BM25 relevance scores for the question
    scores = bm25.get_scores(tokenize(question))

    # Rank document chunks from highest to lowest score
    ranked = sorted(
        enumerate(scores),
        key=lambda item: item[1],
        reverse=True
    )

    # Keep chunks containing positively scored keyword matches
    documents = [
        chunks[index]
        for index, score in ranked
        if score > 0
    ]

    return documents[:k]


def document_key(document):
    """Identify a chunk using its document, page, and text."""

    return (
        document.metadata.get("file_hash", document.metadata.get("filename")),
        document.metadata.get("page"),
        document.page_content
    )


def reciprocal_rank_fusion(rankings, k=FINAL_K):
    """Combine retrieval rankings using Reciprocal Rank Fusion."""

    scores = {}
    documents = {}

    # Give each chunk points based on its position in each ranking
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):

            key = document_key(document)

            documents[key] = document

            scores[key] = scores.get(key, 0.0) + (
                1.0 / (RRF_K + rank)
            )

    # Sort the combined results by their final RRF scores
    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )

    return [
        documents[key]
        for key in ranked_keys[:k]
    ]


def hybrid_retrieve(question, vectorstore, chunks, bm25):
    """Combine vector retrieval and BM25 using RRF."""

    # Retrieve semantically similar chunks from ChromaDB
    vector_documents = vectorstore.similarity_search(
        question,
        k=CANDIDATE_K
    )

    # Retrieve chunks using keyword matching
    bm25_documents = bm25_search(
        question,
        chunks,
        bm25
    )

    # Combine both rankings and select the top four chunks
    documents = reciprocal_rank_fusion(
        [vector_documents, bm25_documents]
    )

    return documents


def main():
    """Run the university assistant using hybrid retrieval."""

    # Connect to the existing knowledge base
    vectorstore = get_vectorstore()

    # Prepare the BM25 index using the same stored document chunks
    chunks = load_chunks(vectorstore)

    if not chunks:
        print("No documents found. Please run ingest.py first.")
        return

    tokenized_chunks = [
        tokenize(chunk.page_content)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    # Initialise the local language model
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

    print("University RAG Assistant - Hybrid Retrieval")
    print("BM25 + Vector Search + RRF")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nAsk a university question: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        # Retrieve relevant chunks using hybrid search
        documents = hybrid_retrieve(
            question,
            vectorstore,
            chunks,
            bm25
        )

        # Generate an answer using the existing RAG pipeline
        result = ask_university(
            question,
            vectorstore,
            llm,
            documents=documents
        )

        print(f"\nAnswer:\n{result['answer']}")

        # Display the document sources selected by hybrid retrieval
        if result["sources"]:
            print("\nHybrid Retrieved Sources:")

            for source in result["sources"]:
                print(
                    f"[Source {source['number']}] "
                    f"{source['document']} "
                    f"(Page {source['page']})"
                )


if __name__ == "__main__":
    main()
