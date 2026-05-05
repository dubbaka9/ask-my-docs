from sentence_transformers import CrossEncoder
from hybrid_retriever import hybrid_search

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_results(query, docs, top_k=3):
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, score in scored_docs[:top_k]]


if __name__ == "__main__":
    query = "What is LangChain?"

    hybrid_docs = hybrid_search(query, bm25_k=5, vector_k=5)
    reranked_docs = rerank_results(query, hybrid_docs, top_k=3)

    for i, doc in enumerate(reranked_docs, 1):
        print(f"\nReranked Result {i}")
        print("Metadata:", doc.metadata)
        print("Content:", doc.page_content[:300])
