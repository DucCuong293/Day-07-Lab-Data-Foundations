from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        results = self.store.search(question, top_k=top_k)
        if not results:
            context = "No relevant context was retrieved."
        else:
            context_blocks = []
            for index, result in enumerate(results, start=1):
                source = result.get("metadata", {}).get("source", result.get("metadata", {}).get("doc_id", "unknown"))
                context_blocks.append(
                    f"[Context {index} | score={result['score']:.4f} | source={source}]\n"
                    f"{result['content']}"
                )
            context = "\n\n".join(context_blocks)

        prompt = (
            "You are a knowledge-base assistant. Answer the question using only the "
            "retrieved context below. If the context is insufficient, say that the "
            "available context does not contain enough information.\n\n"
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Answer:"
        )
        return self.llm_fn(prompt)
