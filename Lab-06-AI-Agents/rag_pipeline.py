
from ingest import get_vectorstore


# 1. Search the university knowledge base.
def search_university(question: str) -> str:
    """Retrieve relevant university information with source references."""

    # Check that the question is not empty.
    if not question.strip():
        return "ERROR: Please provide a question."

    # Connect to the existing vector database.
    vectorstore = get_vectorstore()

    # Retrieve the three most relevant document chunks.
    documents = vectorstore.similarity_search(
        question,
        k=3
    )

    # Handle an empty knowledge base.
    if not documents:
        return "No university documents were found."

    # Prepare the retrieved evidence with source references.
    results = []

    for index, document in enumerate(documents, start=1):

        # Extract the document name and page number.
        filename = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", 0) + 1

        # Format the source and its retrieved content.
        source = (
            f"[Source {index}]\n"
            f"Document: {filename}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

        results.append(source)

    # Combine all retrieved sources into a single response.
    return "\n\n".join(results)


# 2. Test document retrieval independently.
if __name__ == "__main__":

    print("===================================")
    print("      UNIVERSITY RAG SEARCH")
    print("===================================")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        # Search the database and display retrieved evidence.
        result = search_university(question)

        print(f"\nRetrieved Evidence:\n{result}")
