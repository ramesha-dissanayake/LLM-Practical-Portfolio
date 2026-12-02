
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

from ingest import get_vectorstore
from rag_pipeline import ask_university, LLM_MODEL

from advanced_rag.rag_hybrid import (
    CANDIDATE_K,
    tokenize,
    load_chunks,
    bm25_search,
    reciprocal_rank_fusion
)

from advanced_rag.rag_rerank import (
    RERANK_MODEL,
    rerank_documents
)


# Number of fused candidates passed to the cross-encoder
FUSED_K = 10


def hybrid_rerank_retrieve(question, vectorstore, chunks, bm25, reranker):
    """Combine hybrid retrieval with cross-encoder reranking."""

    # Retrieve semantically relevant chunks using vector search
    vector_documents = vectorstore.similarity_search(
        question,
        k=CANDIDATE_K
    )

    # Retrieve chunks using BM25 keyword matching
    bm25_documents = bm25_search(
        question,
        chunks,
        bm25,
        k=CANDIDATE_K
    )

    # Combine both rankings using Reciprocal Rank Fusion
    fused_documents = reciprocal_rank_fusion(
        [vector_documents, bm25_documents],
        k=FUSED_K
    )

    # Rerank fused candidates and retain the four most relevant chunks
    ranked_documents = rerank_documents(
        question,
        fused_documents,
        reranker
    )

    return ranked_documents


def main():
    """Run the university assistant with hybrid retrieval and reranking."""

    # Connect to the existing ChromaDB knowledge base
    vectorstore = get_vectorstore()

    # Load indexed chunks and prepare the BM25 keyword index
    chunks = load_chunks(vectorstore)

    if not chunks:
        print("No documents found. Please run ingest.py first.")
        return

    tokenized_chunks = [
        tokenize(chunk.page_content)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    # Initialise the language model and cross-encoder
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

    reranker = CrossEncoder(RERANK_MODEL)

    print("University RAG Assistant - Hybrid Retrieval + Reranking")
    print("BM25 + Vector Search + RRF + Cross-Encoder")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nAsk a university question: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        # Retrieve and rerank relevant document chunks
        documents = hybrid_rerank_retrieve(
            question,
            vectorstore,
            chunks,
            bm25,
            reranker
        )

        # Generate an answer using the existing RAG pipeline
        result = ask_university(
            question,
            vectorstore,
            llm,
            documents=documents
        )

        print(f"\nAnswer:\n{result['answer']}")

        # Display the final sources selected after reranking
        if result["sources"]:
            print("\nHybrid + Reranked Sources:")

            for source in result["sources"]:
                print(
                    f"[Source {source['number']}] "
                    f"{source['document']} "
                    f"(Page {source['page']})"
                )


if __name__ == "__main__":
    main()
