for i, chunk in enumerate(docs_chunks):
    chunk.metadata["chunk_id"] = f"chunk_{i}"
    chunk.metadata["source"] = chunk.metadata.get("source", "unknown")
    chunk.metadata["file_name"] = os.path.basename(
        chunk.metadata.get("source", "unknown"))
