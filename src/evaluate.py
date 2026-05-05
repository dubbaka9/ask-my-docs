from hybrid_retriever import hybrid_search
from reranker import rerank_results

eval_set = [
    {
        "question": "What is LangChain?",
        "expected_file": "doc2.txt"
    },
    {
        "question": "What is hybrid retrieval?",
        "expected_file": "doc3.txt"
    },
    {
        "question": "What are cross-encoders used for?",
        "expected_file": "doc4.txt"
    }
]

correct = 0

for item in eval_set:
    query = item["question"]
    expected_file = item["expected_file"]

    docs = hybrid_search(query, bm25_k=5, vector_k=5)
    reranked_docs = rerank_results(query, docs, top_k=3)

    predicted_files = [doc.metadata.get("file_name") for doc in reranked_docs]

    print("\nQuestion:", query)
    print("Expected:", expected_file)
    print("Retrieved:", predicted_files)

    if expected_file in predicted_files:
        correct += 1

accuracy = correct / len(eval_set)
print(f"\nAccuracy@3: {accuracy:.2f}")
