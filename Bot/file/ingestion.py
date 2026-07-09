import os
from pathlib import Path

from file.document import DocumentLoader
from file.nlp import NLPProcessor
from file.chunks import TextChunker
from file.embedding import Embedder


class IngestionPipeline:
    def __init__(self):
        self.document_loader = DocumentLoader()
        self.nlp_processor = NLPProcessor()
        self.chunker = TextChunker(chunk_size=500, overlap=100)
        self.embedder = Embedder()

    def ingest_file(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            return {
                "status": False,
                "message": f"File not found: {file_path}"
            }

        source_name = file_path.stem

        print("Loading document...")
        raw_text = self.document_loader.load(file_path)

        print("Processing NLP...")
        nlp_result = self.nlp_processor.process(raw_text)
        cleaned_text = nlp_result["processed_text"]

        print("Creating chunks...")
        chunks = self.chunker.chunk_with_metadata(
            cleaned_text,
            source_name=source_name
        )

        print("Storing embeddings in ChromaDB...")
        result = self.embedder.store_chunks(
            chunks,
            source_name=source_name
        )

        return {
            "status": True,
            "message": "Document ingested successfully.",
            "file": str(file_path),
            "source_name": source_name,
            "total_chunks": len(chunks),
            "embedding_result": result
        }

    def ingest_folder(self, folder_path="data"):
        folder_path = Path(folder_path)

        if not folder_path.exists():
            return {
                "status": False,
                "message": f"Folder not found: {folder_path}"
            }

        supported_extensions = [".pdf", ".docx", ".txt", ".csv"]

        results = []

        for file_path in folder_path.iterdir():
            if file_path.suffix.lower() in supported_extensions:
                result = self.ingest_file(file_path)
                results.append(result)

        return results


if __name__ == "__main__":
    pipeline = IngestionPipeline()

    # Ingest single file
    result = pipeline.ingest_file("data/python.pdf")
    print(result)

    # Or ingest full folder
    # results = pipeline.ingest_folder("data")
    # print(results)