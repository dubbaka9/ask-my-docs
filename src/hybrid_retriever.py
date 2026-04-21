import os
import pickle
import re
from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
chunks_file = os.path.join(base_dir, "docs_chunks.pkl")
index_path = os.path.join(base_dir, "faiss_index")

# Load chunks
with open(chunks_file, "rb") as f:
    chunks = pickle.load(f)

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load FAISS index
vector_store = FAISS.load_local(
    index_path,
    embeddings,
    allow_dangerous_deserialization=True
)

# Better tokenization for BM25


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_corpus = [tokenize(doc.page_content) for doc in chunks]
bm25 = BM25Okapi(tokenized_corpus)

# BM25 keyword search


def bm25_search(query, top_k=3):
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    scored_docs = list(zip(chunks, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, score in scored_docs[:top_k]]

# FAISS vector search


def vector_search(query, top_k=3):
    return vector_store.similarity_search(query, k=top_k)

# Hybrid search


def hybrid_search(query, bm25_k=2, vector_k=2):
    bm25_results = bm25_search(query, top_k=bm25_k)
    vector_results = vector_search(query, top_k=vector_k)

    combined = []
    seen = set()

    for doc in bm25_results + vector_results:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id not in seen:
            combined.append(doc)
            seen.add(chunk_id)

    return combined


# Test query
if __name__ == "__main__":
    query = "What is LangChain?"
    results = hybrid_search(query)

    for i, doc in enumerate(results, 1):
        print(f"\nHybrid Result {i}")
        print("Metadata:", doc.metadata)
        print("Content:", doc.page_content[:300])
