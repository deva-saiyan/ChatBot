"""
embedder.py
-----------------------------------
Embedding + ChromaDB Module

Features:
1. Sentence Transformer Embeddings
2. Store Text Chunks in ChromaDB
3. Search Similar Chunks
4. Avoid Duplicate ID Errors
"""

import os
import uuid
import chromadb
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        db_path="database/chroma_db",
        collection_name="chatbot_documents"
    ):
        self.model_name = model_name
        self.db_path = db_path
        self.collection_name = collection_name

        os.makedirs(self.db_path, exist_ok=True)

        self.model = SentenceTransformer(self.model_name)

        self.client = chromadb.PersistentClient(path=self.db_path)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )

    # -------------------------------------------------
    # Generate Single Embedding
    # -------------------------------------------------

    def embed_text(self, text):
        if not text:
            return []

        return self.model.encode(text).tolist()

    # -------------------------------------------------
    # Generate Multiple Embeddings
    # -------------------------------------------------

    def embed_texts(self, texts):
        if not texts:
            return []

        return self.model.encode(texts).tolist()

    # -------------------------------------------------
    # Store Chunks
    # -------------------------------------------------

    def store_chunks(self, chunks, source_name="unknown"):
        """
        chunks can be:
        1. List of strings
           ["chunk one", "chunk two"]

        2. List of dictionaries
           [
             {
               "id": "file_chunk_0",
               "text": "chunk text",
               "metadata": {...}
             }
           ]
        """

        if not chunks:
            return {
                "status": False,
                "message": "No chunks found."
            }

        documents = []
        ids = []
        metadatas = []

        for index, item in enumerate(chunks):

            if isinstance(item, dict):
                text = item.get("text", "")
                metadata = item.get("metadata", {})
                chunk_id = item.get("id")
            else:
                text = str(item)
                metadata = {}
                chunk_id = None

            if not text.strip():
                continue

            if not chunk_id:
                chunk_id = f"{source_name}_chunk_{index}_{uuid.uuid4().hex[:8]}"

            metadata.update({
                "source": source_name,
                "chunk_index": index
            })

            documents.append(text)
            ids.append(chunk_id)
            metadatas.append(metadata)

        if not documents:
            return {
                "status": False,
                "message": "No valid text chunks found."
            }

        embeddings = self.embed_texts(documents)

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return {
            "status": True,
            "message": f"{len(documents)} chunks stored successfully.",
            "total_chunks": len(documents)
        }

    # -------------------------------------------------
    # Search Similar Chunks
    # -------------------------------------------------

    def search(self, query, top_k=5):
        if not query:
            return []

        query_embedding = self.embed_text(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        output = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, meta, distance in zip(documents, metadatas, distances):
            output.append({
                "text": doc,
                "metadata": meta,
                "distance": distance
            })

        return output

    # -------------------------------------------------
    # Count Documents
    # -------------------------------------------------

    def count(self):
        return self.collection.count()

    # -------------------------------------------------
    # Delete Collection Data
    # -------------------------------------------------

    def reset_collection(self):
        self.client.delete_collection(self.collection_name)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )

        return "Collection reset successfully."