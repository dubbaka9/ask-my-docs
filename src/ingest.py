from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders.unstructured import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pickle
import os
import uuid

# Get absolute path to project root
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
doc_path = os.path.join(base_dir, "data")

# Load all .txt files
loader = DirectoryLoader(
    doc_path,
    glob="**/*.txt",
    loader_cls=UnstructuredFileLoader
)

docs = loader.load()

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs_chunks = text_splitter.split_documents(docs)

#  metadata
for i, chunk in enumerate(docs_chunks):
    source = chunk.metadata.get("source", "unknown")

    chunk.metadata["chunk_id"] = f"chunk_{i}"
    chunk.metadata["doc_id"] = str(uuid.uuid4())
    chunk.metadata["file_name"] = os.path.basename(source)
    chunk.metadata["chunk_index"] = i

# Save chunks
with open("docs_chunks.pkl", "wb") as f:
    pickle.dump(docs_chunks, f)

print(f"Loaded and split {len(docs_chunks)} document chunks.")
