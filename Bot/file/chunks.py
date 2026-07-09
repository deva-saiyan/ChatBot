class TextChunker:
    def __init__(self, chunk_size=500, overlap=100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    # -------------------------------------------------
    # Word-Based Chunking
    # -------------------------------------------------

    def chunk_text(self, text):
        if not text:
            return []

        words = text.split()

        chunks = []
        start = 0

        while start < len(words):
            end = start + self.chunk_size
            chunk_words = words[start:end]

            chunk = " ".join(chunk_words)
            chunks.append(chunk)

            start = end - self.overlap

            if start < 0:
                start = 0

            if start >= len(words):
                break

        return chunks

    # -------------------------------------------------
    # Chunk With Metadata
    # -------------------------------------------------

    def chunk_with_metadata(self, text, source_name="unknown"):
        chunks = self.chunk_text(text)

        output = []

        for index, chunk in enumerate(chunks):
            output.append({
                "id": f"{source_name}_chunk_{index}",
                "text": chunk,
                "metadata": {
                    "source": source_name,
                    "chunk_id": index,
                    "word_count": len(chunk.split())
                }
            })

        return output