from __future__ import annotations

import sys
from pathlib import Path

from src import (
    ChunkingStrategyComparator,
    Document,
    EmbeddingStore,
    FixedSizeChunker,
    RecursiveChunker,
    SentenceChunker,
    _mock_embed,
    compute_similarity,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DATASET = [
    ("python_intro.txt", "programming", "en", "educational"),
    ("vector_store_notes.md", "vector_store", "en", "technical_notes"),
    ("rag_system_design.md", "rag", "en", "system_design"),
    ("customer_support_playbook.txt", "support", "en", "playbook"),
    ("chunking_experiment_report.md", "chunking", "en", "experiment_report"),
    ("vi_retrieval_notes.md", "retrieval", "vi", "technical_notes"),
]

SIMILARITY_PAIRS = [
    (
        "Python is a high-level programming language.",
        "Python is widely used for data analysis and machine learning.",
        "high",
    ),
    (
        "A vector store keeps embeddings for similarity search.",
        "Vector databases store dense vectors and retrieve similar items.",
        "high",
    ),
    (
        "Metadata filters narrow the search space for a query.",
        "Filtering by metadata can improve retrieval precision.",
        "high",
    ),
    (
        "FastAPI can expose Python application logic over HTTP.",
        "Brown bears live in northern forests.",
        "low",
    ),
    (
        "Password recovery needs clear support steps.",
        "Deep learning uses neural networks with many layers.",
        "low",
    ),
]

BENCHMARK_QUERIES = [
    {
        "query": "How do metadata filters improve retrieval precision?",
        "gold": "Metadata filters narrow the search space by fields such as department, language, source, or access level so irrelevant documents are less likely to be returned.",
        "filter": None,
        "expected_sources": {"vector_store_notes.md", "vi_retrieval_notes.md", "customer_support_playbook.txt"},
    },
    {
        "query": "Why can chunks that are too small hurt retrieval quality?",
        "gold": "Chunks that are too small can lose context, return incomplete matches, and omit the surrounding instruction or caveat needed for an accurate answer.",
        "filter": None,
        "expected_sources": {"vector_store_notes.md", "chunking_experiment_report.md", "vi_retrieval_notes.md"},
    },
    {
        "query": "What should a RAG assistant do if retrieved context is insufficient?",
        "gold": "It should say the available context is insufficient or recommend escalation instead of inventing an unsupported answer.",
        "filter": None,
        "expected_sources": {"rag_system_design.md", "customer_support_playbook.txt"},
    },
    {
        "query": "Which Python frameworks are mentioned for exposing application logic over HTTP?",
        "gold": "FastAPI, Django, and Flask.",
        "filter": {"category": "programming"},
        "expected_sources": {"python_intro.txt"},
    },
    {
        "query": "Theo ghi chú tiếng Việt, vì sao recursive chunking thường được chọn?",
        "gold": "Recursive chunking thường được chọn vì ưu tiên tách theo đoạn rồi mới tách nhỏ hơn khi cần, giúp giữ ngữ cảnh mà vẫn kiểm soát kích thước chunk.",
        "filter": {"language": "vi"},
        "expected_sources": {"vi_retrieval_notes.md"},
    },
]

GROUP_STRATEGIES = [
    {
        "member": "Dương Đức Cường",
        "strategy": "RecursiveChunker(chunk_size=700) + category/language filters",
        "chunker": RecursiveChunker(chunk_size=700),
        "use_filters": True,
    },
    {
        "member": "Đinh Hoàng Nam",
        "strategy": "FixedSizeChunker(chunk_size=500, overlap=80)",
        "chunker": FixedSizeChunker(chunk_size=500, overlap=80),
        "use_filters": False,
    },
    {
        "member": "Bùi Hoàng Sơn",
        "strategy": "SentenceChunker(max_sentences_per_chunk=3)",
        "chunker": SentenceChunker(max_sentences_per_chunk=3),
        "use_filters": False,
    },
    {
        "member": "Ngô Minh Khánh",
        "strategy": "RecursiveChunker(chunk_size=500) + category/language filters",
        "chunker": RecursiveChunker(chunk_size=500),
        "use_filters": True,
    },
    {
        "member": "Bùi Như Kiệt",
        "strategy": "RecursiveChunker(chunk_size=900) + category/language filters",
        "chunker": RecursiveChunker(chunk_size=900),
        "use_filters": True,
    },
]


def load_raw_documents() -> list[Document]:
    documents = []
    for filename, category, language, doc_type in DATASET:
        path = Path("data") / filename
        documents.append(
            Document(
                id=path.stem,
                content=path.read_text(encoding="utf-8"),
                metadata={
                    "source": filename,
                    "category": category,
                    "language": language,
                    "doc_type": doc_type,
                },
            )
        )
    return documents


def build_chunked_store(chunker=None) -> EmbeddingStore:
    chunker = chunker or RecursiveChunker(chunk_size=700)
    store = EmbeddingStore(collection_name="sample_benchmark", embedding_fn=_mock_embed)
    chunk_docs: list[Document] = []

    for raw_doc in load_raw_documents():
        for chunk_index, chunk in enumerate(chunker.chunk(raw_doc.content)):
            metadata = dict(raw_doc.metadata)
            metadata["parent_doc_id"] = raw_doc.id
            metadata["chunk_index"] = chunk_index
            chunk_docs.append(
                Document(
                    id=f"{raw_doc.id}-chunk-{chunk_index}",
                    content=chunk,
                    metadata=metadata,
                )
            )

    store.add_documents(chunk_docs)
    return store


def print_document_inventory() -> None:
    print("DOCUMENT INVENTORY")
    for filename, category, language, doc_type in DATASET:
        path = Path("data") / filename
        text = path.read_text(encoding="utf-8")
        print(f"{filename}\tchars={len(text)}\tcategory={category}\tlanguage={language}\tdoc_type={doc_type}")


def print_chunking_baseline() -> None:
    print("\nCHUNKING BASELINE")
    comparator = ChunkingStrategyComparator()
    for filename in ["python_intro.txt", "vector_store_notes.md", "rag_system_design.md"]:
        text = (Path("data") / filename).read_text(encoding="utf-8")
        for strategy, stats in comparator.compare(text, chunk_size=500).items():
            print(f"{filename}\t{strategy}\tcount={stats['count']}\tavg_length={stats['avg_length']:.1f}")


def print_similarity_predictions() -> None:
    print("\nSIMILARITY PREDICTIONS")
    for index, (sentence_a, sentence_b, prediction) in enumerate(SIMILARITY_PAIRS, start=1):
        score = compute_similarity(_mock_embed(sentence_a), _mock_embed(sentence_b))
        print(f"{index}\tpredicted={prediction}\tactual={score:.4f}\t{sentence_a} | {sentence_b}")


def print_benchmark_results() -> None:
    print("\nBENCHMARK RESULTS")
    store = build_chunked_store()
    print(f"stored_chunks={store.get_collection_size()}")

    for index, benchmark in enumerate(BENCHMARK_QUERIES, start=1):
        query = benchmark["query"]
        metadata_filter = benchmark["filter"]
        results = store.search_with_filter(query, top_k=3, metadata_filter=metadata_filter)
        print(f"\nQ{index}: {query}")
        print(f"filter={metadata_filter}")
        print(f"gold={benchmark['gold']}")

        for rank, result in enumerate(results, start=1):
            metadata = result["metadata"]
            source = metadata.get("source", "unknown")
            relevant = source in benchmark["expected_sources"]
            preview = " ".join(result["content"].split())[:140]
            print(
                f"top{rank}\tscore={result['score']:.4f}\tsource={source}\t"
                f"chunk={metadata.get('chunk_index')}\trelevant={relevant}\tpreview={preview}"
            )


def score_results(results: list[dict], expected_sources: set[str]) -> int:
    if not results:
        return 0
    if results[0]["metadata"].get("source") in expected_sources:
        return 2
    if any(result["metadata"].get("source") in expected_sources for result in results[:3]):
        return 1
    return 0


def print_group_strategy_comparison() -> None:
    print("\nGROUP STRATEGY COMPARISON")
    for candidate in GROUP_STRATEGIES:
        store = build_chunked_store(candidate["chunker"])
        total_score = 0
        relevant_top3 = 0
        detail_scores = []

        for benchmark in BENCHMARK_QUERIES:
            metadata_filter = benchmark["filter"] if candidate["use_filters"] else None
            results = store.search_with_filter(
                benchmark["query"],
                top_k=3,
                metadata_filter=metadata_filter,
            )
            query_score = score_results(results, benchmark["expected_sources"])
            total_score += query_score
            detail_scores.append(query_score)
            if any(result["metadata"].get("source") in benchmark["expected_sources"] for result in results[:3]):
                relevant_top3 += 1

        print(
            f"{candidate['member']}\tstrategy={candidate['strategy']}\t"
            f"chunks={store.get_collection_size()}\tscore={total_score}/10\t"
            f"top3_relevant={relevant_top3}/5\tdetail={detail_scores}"
        )


def main() -> None:
    print_document_inventory()
    print_chunking_baseline()
    print_similarity_predictions()
    print_benchmark_results()
    print_group_strategy_comparison()


if __name__ == "__main__":
    main()
