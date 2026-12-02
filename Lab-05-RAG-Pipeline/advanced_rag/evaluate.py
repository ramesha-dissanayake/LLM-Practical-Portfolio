"""Evaluate four RAG retrieval configurations on the same handbook questions."""

import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean

from langchain_ollama import ChatOllama
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from ingest import get_vectorstore
from rag_pipeline import LLM_MODEL, ask_university
from advanced_rag.rag_hybrid import (
    bm25_search,
    load_chunks,
    reciprocal_rank_fusion,
    tokenize,
)
from advanced_rag.rag_rerank import RERANK_MODEL


# Evaluation uses five retrieved chunks for Recall@5 and MRR@5.
# Answer generation uses four chunks, matching the existing applications.
RETRIEVAL_K = 5
ANSWER_K = 4
CANDIDATE_K = 10
METHODS = ["vector", "vector_rerank", "hybrid", "hybrid_rerank"]

EVAL_FILE = Path(__file__).resolve().parent / "eval_set.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DETAILS_FILE = RESULTS_DIR / "evaluation_results.csv"
SUMMARY_FILE = RESULTS_DIR / "evaluation_summary.csv"


def rerank_top_five(question, documents, reranker):
    """Score question-chunk pairs and keep the five highest-ranked chunks."""

    if not documents:
        return []

    pairs = [(question, document.page_content) for document in documents]
    scores = reranker.predict(pairs)

    scored_documents = list(zip(documents, scores))
    scored_documents.sort(key=lambda item: float(item[1]), reverse=True)

    return [document for document, score in scored_documents[:RETRIEVAL_K]]


def retrieve(question, method, vectorstore, chunks, bm25, reranker, source_document):
    """Run one retrieval method using only the evaluation handbook."""

    # Restrict vector results to the document used for reference answers.
    def vector_search(k):
        return vectorstore.similarity_search(
            question,
            k=k,
            filter={"filename": source_document},
        )

    if method == "vector":
        return vector_search(RETRIEVAL_K)

    if method == "vector_rerank":
        candidates = vector_search(CANDIDATE_K)
        return rerank_top_five(question, candidates, reranker)

    vector_candidates = vector_search(CANDIDATE_K)
    keyword_candidates = bm25_search(question, chunks, bm25, k=CANDIDATE_K)

    if method == "hybrid":
        return reciprocal_rank_fusion(
            [vector_candidates, keyword_candidates], k=RETRIEVAL_K
        )

    if method == "hybrid_rerank":
        fused_candidates = reciprocal_rank_fusion(
            [vector_candidates, keyword_candidates], k=CANDIDATE_K
        )
        return rerank_top_five(question, fused_candidates, reranker)

    raise ValueError(f"Unknown retrieval method: {method}")


def retrieval_metrics(documents, relevant_pages):
    """Calculate page-based Recall@5 and reciprocal rank of the first relevant chunk."""

    retrieved_pages = [document.metadata.get("page", -1) + 1 for document in documents]
    relevant = set(relevant_pages)

    if not relevant:
        return retrieved_pages, None, None

    # A page counts as retrieved if any of its chunks appears in the top five.
    recall = len(relevant.intersection(retrieved_pages)) / len(relevant)

    reciprocal_rank = 0.0
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant:
            reciprocal_rank = 1.0 / rank
            break

    return retrieved_pages, recall, reciprocal_rank


def write_summary():
    """Summarise retrieval metrics and manually graded answer correctness."""

    with DETAILS_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        results = list(csv.DictReader(file))

    summary = []
    for method in METHODS:
        rows = [row for row in results if row["method"] == method]
        if not rows:
            continue

        answerable = [row for row in rows if row["answerable"] == "True"]
        graded = [row for row in rows if row["answer_correct"] in ("0", "1")]

        summary.append({
            "method": method,
            "recall_at_5": round(mean(float(row["recall_at_5"]) for row in answerable), 3),
            "mrr_at_5": round(mean(float(row["mrr_at_5"]) for row in answerable), 3),
            "avg_retrieval_seconds": round(mean(float(row["retrieval_seconds"]) for row in rows), 3),
            "avg_total_seconds": round(mean(float(row["total_seconds"]) for row in rows), 3),
            "answer_accuracy": round(mean(int(row["answer_correct"]) for row in graded), 3)
            if graded else "Not graded",
            "answers_graded": f"{len(graded)}/{len(rows)}",
        })

    with SUMMARY_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\nEvaluation summary:")
    for row in summary:
        print(
            f"{row['method']}: Recall@5={row['recall_at_5']}, "
            f"MRR@5={row['mrr_at_5']}, "
            f"average total latency={row['avg_total_seconds']}s, "
            f"answer accuracy={row['answer_accuracy']} "
            f"({row['answers_graded']} graded)"
        )
    print(f"\nSaved summary to: {SUMMARY_FILE}")


def run_evaluation():
    """Evaluate all methods and save individual answers for human review."""

    with EVAL_FILE.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)

    source_document = evaluation["source_document"]
    tests = evaluation["tests"]

    vectorstore = get_vectorstore()
    chunks = [
        chunk for chunk in load_chunks(vectorstore)
        if chunk.metadata.get("filename") == source_document
    ]

    if not chunks:
        raise ValueError(f"No indexed chunks found for {source_document}. Run ingest.py first.")

    # Prepare reusable models once; their initial loading is excluded from latency.
    bm25 = BM25Okapi([tokenize(chunk.page_content) for chunk in chunks])
    reranker = CrossEncoder(RERANK_MODEL)
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    fieldnames = [
        "id", "category", "method", "question", "answerable",
        "reference_answer", "relevant_pages", "retrieved_pages",
        "recall_at_5", "mrr_at_5", "retrieval_seconds",
        "generation_seconds", "total_seconds", "generated_answer",
        "answer_correct", "notes",
    ]

    # Write after each test so completed results remain available if interrupted.
    with DETAILS_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for test in tests:
            for method in METHODS:
                print(f"Running {test['id']} with {method}...", flush=True)

                retrieval_start = time.perf_counter()
                documents = retrieve(
                    test["question"], method, vectorstore, chunks,
                    bm25, reranker, source_document,
                )
                retrieval_seconds = time.perf_counter() - retrieval_start

                retrieved_pages, recall, reciprocal_rank = retrieval_metrics(
                    documents, test["relevant_pages"]
                )

                generation_start = time.perf_counter()
                result = ask_university(
                    test["question"], vectorstore, llm,
                    documents=documents[:ANSWER_K],
                )
                generation_seconds = time.perf_counter() - generation_start

                writer.writerow({
                    "id": test["id"],
                    "category": test["category"],
                    "method": method,
                    "question": test["question"],
                    "answerable": test["answerable"],
                    "reference_answer": test["reference_answer"],
                    "relevant_pages": ", ".join(map(str, test["relevant_pages"])),
                    "retrieved_pages": ", ".join(map(str, retrieved_pages)),
                    "recall_at_5": "" if recall is None else round(recall, 3),
                    "mrr_at_5": "" if reciprocal_rank is None else round(reciprocal_rank, 3),
                    "retrieval_seconds": round(retrieval_seconds, 3),
                    "generation_seconds": round(generation_seconds, 3),
                    "total_seconds": round(retrieval_seconds + generation_seconds, 3),
                    "generated_answer": result["answer"],
                    "answer_correct": "",
                    "notes": "",
                })
                file.flush()

    print(f"\nSaved individual results to: {DETAILS_FILE}")
    write_summary()


def main():
    parser = argparse.ArgumentParser(description="Evaluate university RAG methods.")
    parser.add_argument(
        "--summarize", action="store_true",
        help="Recalculate the summary after manually grading answers in the CSV.",
    )
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        write_summary()
    else:
        run_evaluation()


if __name__ == "__main__":
    main()
