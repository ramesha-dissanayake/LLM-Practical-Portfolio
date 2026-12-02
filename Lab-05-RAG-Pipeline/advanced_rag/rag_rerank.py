
from sentence_transformers import CrossEncoder
from langchain_ollama import ChatOllama

from ingest import get_vectorstore
from rag_pipeline import ask_university, LLM_MODEL


# Retrieval and reranking configuration
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 10
FINAL_K = 4


def rerank_documents(question, documents, reranker):
    """Reorder retrieved chunks based on cross-encoder relevance scores."""

    if not documents:
        return []

    # Prepare question-document pairs for relevance scoring
    pairs = [
        (question, document.page_content)
        for document in documents
    ]

    # Calculate relevance scores for the retrieved chunks
    scores = reranker.predict(pairs)

    # Sort the chunks from highest to lowest relevance
    scored_documents = list(zip(documents, scores))

    scored_documents.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Select the four most relevant chunks
    ranked_documents = [
        document
        for document, score in scored_documents[:FINAL_K]
    ]

    return ranked_documents


def ask_university_reranked(question, vectorstore, llm, reranker):
    """Retrieve, rerank, and generate an answer using the selected chunks."""

    # Retrieve a larger candidate set using vector similarity search
    candidates = vectorstore.similarity_search(
        question,
        k=CANDIDATE_K
    )

    # Refine the retrieval results using the cross-encoder
    documents = rerank_documents(
        question,
        candidates,
        reranker
    )

    # Reuse the existing RAG answer-generation process
    return ask_university(
        question,
        vectorstore,
        llm,
        documents=documents
    )


def main():
    """Run the university RAG assistant with cross-encoder reranking."""

    # Load the existing knowledge base and models
    vectorstore = get_vectorstore()

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

    reranker = CrossEncoder(RERANK_MODEL)

    print("University RAG Assistant - Vector Retrieval + Reranking")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nAsk a university question: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        # Generate an answer using reranked document chunks
        result = ask_university_reranked(
            question,
            vectorstore,
            llm,
            reranker
        )

        print(f"\nAnswer:\n{result['answer']}")

        # Display the sources selected after reranking
        if result["sources"]:
            print("\nReranked Sources:")

            for source in result["sources"]:
                print(
                    f"[Source {source['number']}] "
                    f"{source['document']} "
                    f"(Page {source['page']})"
                )


if __name__ == "__main__":
    main()
