class PromptBuilder:
    def __init__(self, max_context_chars=6000, max_history_chars=2000):
        self.max_context_chars = max_context_chars
        self.max_history_chars = max_history_chars

    # -------------------------------------------------
    # Format Retrieved Context
    # -------------------------------------------------

    def format_context(self, retrieved_chunks):
        if not retrieved_chunks:
            return "No relevant context found."

        context_parts = []

        for index, item in enumerate(retrieved_chunks, start=1):
            text = item.get("text", "")

            metadata = item.get("metadata", {})
            source = metadata.get("source", "unknown")
            chunk_index = metadata.get("chunk_index", metadata.get("chunk_id", "N/A"))

            context_parts.append(
                f"[Chunk {index} | Source: {source} | Chunk ID: {chunk_index}]\n{text}"
            )

        context = "\n\n".join(context_parts)

        return context[:self.max_context_chars]

    # -------------------------------------------------
    # Format Chat History
    # -------------------------------------------------

    def format_history(self, history):
        """
        history format:
        [
            {"role": "user", "content": "What is Django?"},
            {"role": "assistant", "content": "Django is a Python web framework."}
        ]
        """

        if not history:
            return "No previous chat history."

        lines = []

        for item in history:
            role = item.get("role", "user")
            content = item.get("content", "")

            lines.append(f"{role.upper()}: {content}")

        history_text = "\n".join(lines)

        return history_text[-self.max_history_chars:]

    # -------------------------------------------------
    # Build RAG Prompt
    # -------------------------------------------------

    def build_prompt(self, question, retrieved_chunks=None, history=None):
        context = self.format_context(retrieved_chunks)
        chat_history = self.format_history(history)

        prompt = f"""
You are an intelligent NLP-powered RAG chatbot.

Your task:
Answer the user's question using the provided document context and chat history.

Rules:
1. Use the document context as the main source.
2. If the answer is not found in the context, say:
   "I could not find this information in the uploaded document."
3. Do not make up facts.
4. Keep the answer clear, accurate, and helpful.
5. If useful, mention the source chunk.

Chat History:
{chat_history}

Document Context:
{context}

User Question:
{question}

Answer:
"""

        return prompt.strip()

    # -------------------------------------------------
    # Build Simple Prompt Without RAG
    # -------------------------------------------------

    def build_simple_prompt(self, question, history=None):
        chat_history = self.format_history(history)

        prompt = f"""
You are a helpful chatbot.

Chat History:
{chat_history}

User Question:
{question}

Answer:
"""

        return prompt.strip()