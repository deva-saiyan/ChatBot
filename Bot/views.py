from django.shortcuts import render , redirect 
from django.http import HttpResponse
from django.contrib import messages


from .file.nlp import NLPProcessor
from .file.chunks import TextChunker
from .file.embedding import Embedder
from .file.document import DocumentLoader

def home (request):
    return render(request , 'home.html')


def ingest_view(request):
    message = ""
    total_chunks = 0

    if request.method == "POST":
        file = request.FILES.get("file")

        if file:
            document_loader = DocumentLoader()
            nlp_processor = NLPProcessor()
            chunker = TextChunker(chunk_size=500, overlap=100)
            embedder = Embedder()

            # 1. Extract text
            raw_text = document_loader.load(file)

            # 2. NLP cleaning
            nlp_result = nlp_processor.process(raw_text)
            cleaned_text = nlp_result["processed_text"]

            # 3. Chunking
            source_name = file.name.replace(" ", "_")

            chunks = chunker.chunk_with_metadata(
                cleaned_text,
                source_name=source_name
            )

            # 4. Store in ChromaDB
            result = embedder.store_chunks(
                chunks,
                source_name=source_name
            )

            total_chunks = len(chunks)
            message = result["message"]

    return render(request, "loader.html", {
        "message": message,
        "total_chunks": total_chunks
    })

#-------------------------------------------------------------------------------

# User Query
from .file.prompt import PromptBuilder
from .file.llm import OllamaLLM
from .file.history import ChatHistory


def chatbot_view(request):
    question = ""
    answer = ""
    retrieved_chunks = []

    embedder = Embedder()

    prompt_builder = PromptBuilder(
        max_context_chars=1800,
        max_history_chars=400
    )

    llm = OllamaLLM(
        model_name="deepseek-r1:7b",
        timeout=600
    )

    history = ChatHistory()

    if request.method == "POST":
        question = request.POST.get(
            "question",
            ""
        ).strip()

        if question:
            previous_history = (
                history.get_last_messages(6)
            )

            retrieved_chunks = embedder.search(
                query=question,
                top_k=2
            )

            prompt = prompt_builder.build_prompt(
                question=question,
                retrieved_chunks=retrieved_chunks,
                history=previous_history
            )

            result = llm.generate_with_options(
                prompt=prompt,
                temperature=0.1,
                max_tokens=500
            )

            if result.get("success"):
                answer = result.get(
                    "answer",
                    ""
                ).strip()
            else:
                answer = result.get(
                    "error",
                    "Unable to generate a response."
                )

            history.add_user_message(question)
            history.add_assistant_message(answer)
            history.save()

    return render(
        request,
        "chatbot.html",
        {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "history": history.get_history()
        }
    )