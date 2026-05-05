from reranker import rerank_results
from hybrid_retriever import hybrid_search

query = "What is LangChain?"

hybrid_docs = hybrid_search(query, bm25_k=5, vector_k=5)
top_docs = rerank_results(query, hybrid_docs, top_k=3)

print("\nAnswer based on retrieved sources:\n")

for i, doc in enumerate(top_docs, 1):
    source_id = f"S{i}"
    file_name = doc.metadata.get("file_name", "unknown")
    chunk_id = doc.metadata.get("chunk_id", "unknown")

    print(f"[{source_id}] Source: {file_name}, Chunk: {chunk_id}")
    print(doc.page_content[:400])
    print()
