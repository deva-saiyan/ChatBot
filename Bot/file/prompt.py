"""
prompt.py
-----------------------------------
RAG Prompt Builder
"""


class PromptBuilder:

    def __init__(
        self,
        max_context_chars=1800,
        max_history_chars=500
    ):
        self.max_context_chars = max_context_chars
        self.max_history_chars = max_history_chars

    # -------------------------------------------------
    # Convert Any Value to Safe Text
    # -------------------------------------------------

    def _to_text(self, value):
        if value is None:
            return ""

        # Handle LLM result dictionary
        if isinstance(value, dict):
            if "answer" in value:
                return str(value.get("answer", "")).strip()

            if "text" in value:
                return str(value.get("text", "")).strip()

            if "content" in value:
                return str(value.get("content", "")).strip()

            return str(value).strip()

        return str(value).strip()

    # -------------------------------------------------
    # Format Retrieved Context
    # -------------------------------------------------

    def format_context(self, retrieved_chunks):
        if not retrieved_chunks:
            return "No relevant information was found."

        context_parts = []

        for index, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):
            if not isinstance(chunk, dict):
                text = self._to_text(chunk)
                metadata = {}
            else:
                text = self._to_text(
                    chunk.get("text", "")
                )

                metadata = chunk.get(
                    "metadata",
                    {}
                )

            if not text:
                continue

            if not isinstance(metadata, dict):
                metadata = {}

            source = self._to_text(
                metadata.get(
                    "source",
                    "Unknown document"
                )
            )

            context_parts.append(
                f"Source {index}: {source}\n{text}"
            )

        if not context_parts:
            return "No relevant information was found."

        context = "\n\n".join(context_parts)

        return context[:self.max_context_chars]

    # -------------------------------------------------
    # Format Chat History
    # -------------------------------------------------

    def format_history(self, history):
        if not history:
            return "No previous conversation."

        lines = []

        for item in history:
            if not isinstance(item, dict):
                continue

            role = self._to_text(
                item.get("role", "user")
            )

            content = self._to_text(
                item.get("content", "")
            )

            if content:
                lines.append(
                    f"{role.capitalize()}: {content}"
                )

        if not lines:
            return "No previous conversation."

        history_text = "\n".join(lines)

        return history_text[
            -self.max_history_chars:
        ]

    # -------------------------------------------------
    # Build RAG Prompt
    # -------------------------------------------------

    def build_prompt(
        self,
        question,
        retrieved_chunks=None,
        history=None
    ):
        question = self._to_text(question)

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        context = self.format_context(
            retrieved_chunks
        )

        chat_history = self.format_history(
            history
        )

        prompt = f"""
You are an intelligent document question-answering assistant.

Use the supplied document information to answer the user's question.

Instructions:
1. Answer the question directly and naturally.
2. Do not mention retrieved chunks, excerpts, vector search, semantic search, or context.
3. Do not copy raw document text without rewriting it.
4. Summarize the information in clear and grammatically correct English.
5. Remove broken sentences, citation fragments, author names, and unrelated details.
6. Use only information supported by the supplied document.
7. If the information is unavailable, say:
   "I could not find this information in the uploaded document."
8. If the user asks for an abstract, produce one coherent abstract paragraph.
9. If the user asks for a list, use concise bullet points.
10. Do not reveal internal reasoning.

Previous conversation:
{chat_history}

Document information:
{context}

User question:
{question}

Final answer:
"""

        return prompt.strip()