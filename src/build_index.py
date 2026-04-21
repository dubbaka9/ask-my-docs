import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
chunks_file = os.path.join(base_dir, "docs_chunks.pkl")
index_path = os.path.join(base_dir, "faiss_index")

# Load chunks
with open(chunks_file, "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunks")

# Local embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Create FAISS index
vector_store = FAISS.from_documents(chunks, embeddings)

# Save FAISS index
vector_store.save_local(index_path)

print("FAISS index created successfully")
