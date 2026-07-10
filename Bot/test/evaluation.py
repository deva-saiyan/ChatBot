"""
evaluation.py
---------------------------------------
RAG Chatbot Performance Evaluation

Evaluates:
1. Retrieval time
2. LLM response time
3. Total response time
4. Answer relevance
5. Retrieval similarity
6. Accuracy
7. Precision
8. Recall
9. F1-score
10. Generation success and failure
"""

import re
import time
from statistics import mean

from embedding import Embedder
from prompt import PromptBuilder
from llm import OllamaLLM


class ChatbotEvaluator:

    def __init__(
        self,
        model_name="deepseek-r1:7b",
        top_k=1
    ):
        self.embedder = Embedder()

        self.prompt_builder = PromptBuilder(
            max_context_chars=1200,
            max_history_chars=0
        )

        self.llm = OllamaLLM(
            model_name=model_name
        )

        self.top_k = top_k

    # -------------------------------------------------
    # Text Normalization
    # -------------------------------------------------

    def normalize_text(self, text):
        if text is None:
            return ""

        text = str(text).lower()

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    # -------------------------------------------------
    # Tokenization
    # -------------------------------------------------

    def tokenize(self, text):
        normalized_text = self.normalize_text(text)

        if not normalized_text:
            return set()

        return set(normalized_text.split())

    # -------------------------------------------------
    # Check Failed Generation
    # -------------------------------------------------

    def is_generation_failed(self, generated_answer):
        if not generated_answer:
            return True

        answer = self.normalize_text(generated_answer)

        failure_messages = [
            "ollama request timed out",
            "ollama is not running",
            "ollama request error",
            "ollama request failed",
            "no response generated",
            "empty response",
            "prompt is empty"
        ]

        return any(
            message in answer
            for message in failure_messages
        )

    # -------------------------------------------------
    # Answer Metrics
    # -------------------------------------------------

    def calculate_answer_metrics(
        self,
        generated_answer,
        expected_answer
    ):
        generated_tokens = self.tokenize(
            generated_answer
        )

        expected_tokens = self.tokenize(
            expected_answer
        )

        if not generated_tokens or not expected_tokens:
            return {
                "true_positive": 0,
                "false_positive": 0,
                "false_negative": 0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "answer_relevance": 0.0
            }

        true_positive = len(
            generated_tokens.intersection(
                expected_tokens
            )
        )

        false_positive = len(
            generated_tokens.difference(
                expected_tokens
            )
        )

        false_negative = len(
            expected_tokens.difference(
                generated_tokens
            )
        )

        precision_denominator = (
            true_positive + false_positive
        )

        recall_denominator = (
            true_positive + false_negative
        )

        precision = (
            true_positive / precision_denominator
            if precision_denominator > 0
            else 0.0
        )

        recall = (
            true_positive / recall_denominator
            if recall_denominator > 0
            else 0.0
        )

        f1_score = (
            2 * precision * recall /
            (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        # Jaccard similarity used as token-level accuracy
        union = generated_tokens.union(
            expected_tokens
        )

        accuracy = (
            true_positive / len(union)
            if union
            else 0.0
        )

        answer_relevance = recall

        return {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "accuracy": round(
                accuracy * 100,
                2
            ),
            "precision": round(
                precision * 100,
                2
            ),
            "recall": round(
                recall * 100,
                2
            ),
            "f1_score": round(
                f1_score * 100,
                2
            ),
            "answer_relevance": round(
                answer_relevance * 100,
                2
            )
        }

    # -------------------------------------------------
    # Retrieval Similarity
    # -------------------------------------------------

    def calculate_retrieval_score(
        self,
        retrieved_chunks
    ):
        if not retrieved_chunks:
            return 0.0

        similarities = []

        for chunk in retrieved_chunks:
            distance = chunk.get("distance")

            if distance is None:
                continue

            try:
                distance = float(distance)

                # Suitable when ChromaDB collection
                # uses cosine distance.
                similarity = max(
                    0.0,
                    1.0 - distance
                )

                similarities.append(
                    similarity
                )

            except (TypeError, ValueError):
                continue

        if not similarities:
            return 0.0

        return round(
            mean(similarities) * 100,
            2
        )

    # -------------------------------------------------
    # Generate Answer Safely
    # -------------------------------------------------

    def generate_answer(self, prompt):
        result = self.llm.generate_with_options(
            prompt=prompt,
            temperature=0.1,
            max_tokens=120
        )

        # Supports llm.py returning dictionary
        if isinstance(result, dict):
            return {
                "success": result.get(
                    "success",
                    False
                ),
                "answer": result.get(
                    "answer",
                    ""
                ),
                "error": result.get(
                    "error"
                )
            }

        # Supports older llm.py returning string
        generated_answer = str(
            result or ""
        ).strip()

        generation_failed = (
            self.is_generation_failed(
                generated_answer
            )
        )

        return {
            "success": not generation_failed,
            "answer": (
                generated_answer
                if not generation_failed
                else ""
            ),
            "error": (
                generated_answer
                if generation_failed
                else None
            )
        }

    # -------------------------------------------------
    # Evaluate One Question
    # -------------------------------------------------

    def evaluate_question(
        self,
        question,
        expected_answer=""
    ):
        total_start = time.perf_counter()

        question = str(question).strip()
        expected_answer = str(
            expected_answer
        ).strip()

        # ---------------------------------------------
        # Retrieval
        # ---------------------------------------------

        retrieval_start = (
            time.perf_counter()
        )

        retrieved_chunks = self.embedder.search(
            query=question,
            top_k=self.top_k
        )

        retrieval_time = (
            time.perf_counter()
            - retrieval_start
        )

        retrieval_score = (
            self.calculate_retrieval_score(
                retrieved_chunks
            )
        )

        # ---------------------------------------------
        # Prompt Construction
        # ---------------------------------------------

        prompt = self.prompt_builder.build_prompt(
            question=question,
            retrieved_chunks=retrieved_chunks,
            history=[]
        )

        # ---------------------------------------------
        # LLM Generation
        # ---------------------------------------------

        llm_start = time.perf_counter()

        generation_result = (
            self.generate_answer(prompt)
        )

        llm_time = (
            time.perf_counter()
            - llm_start
        )

        total_time = (
            time.perf_counter()
            - total_start
        )

        generated_answer = (
            generation_result["answer"]
        )

        generation_success = (
            generation_result["success"]
        )

        generation_error = (
            generation_result["error"]
        )

        # ---------------------------------------------
        # Answer Metrics
        # ---------------------------------------------

        if (
            generation_success
            and expected_answer
        ):
            metrics = (
                self.calculate_answer_metrics(
                    generated_answer,
                    expected_answer
                )
            )
        else:
            metrics = {
                "true_positive": 0,
                "false_positive": 0,
                "false_negative": 0,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "answer_relevance": None
            }

        return {
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,

            "generation_success": (
                generation_success
            ),

            "generation_error": (
                generation_error
            ),

            "retrieved_chunks": (
                retrieved_chunks
            ),

            "retrieval_score": (
                retrieval_score
            ),

            "answer_relevance": metrics[
                "answer_relevance"
            ],

            "accuracy": metrics[
                "accuracy"
            ],

            "precision": metrics[
                "precision"
            ],

            "recall": metrics[
                "recall"
            ],

            "f1_score": metrics[
                "f1_score"
            ],

            "true_positive": metrics[
                "true_positive"
            ],

            "false_positive": metrics[
                "false_positive"
            ],

            "false_negative": metrics[
                "false_negative"
            ],

            "retrieval_time_seconds": round(
                retrieval_time,
                3
            ),

            "llm_time_seconds": round(
                llm_time,
                3
            ),

            "total_time_seconds": round(
                total_time,
                3
            ),

            "answer_word_count": len(
                generated_answer.split()
            )
        }

    # -------------------------------------------------
    # Safe Mean
    # -------------------------------------------------

    def safe_mean(self, values, digits=2):
        valid_values = [
            value
            for value in values
            if value is not None
        ]

        if not valid_values:
            return None

        return round(
            mean(valid_values),
            digits
        )

    # -------------------------------------------------
    # Evaluate Dataset
    # -------------------------------------------------

    def evaluate_dataset(self, test_data):
        results = []

        for item in test_data:
            question = item.get(
                "question",
                ""
            )

            expected_answer = item.get(
                "expected_answer",
                ""
            )

            if not question.strip():
                continue

            result = self.evaluate_question(
                question=question,
                expected_answer=expected_answer
            )

            results.append(result)

        if not results:
            return {
                "results": [],
                "summary": {}
            }

        successful_results = [
            result
            for result in results
            if result["generation_success"]
        ]

        failed_results = [
            result
            for result in results
            if not result["generation_success"]
        ]

        success_rate = (
            len(successful_results)
            / len(results)
        ) * 100

        summary = {
            "total_questions": len(results),

            "successful_generations": len(
                successful_results
            ),

            "failed_generations": len(
                failed_results
            ),

            "generation_success_rate": round(
                success_rate,
                2
            ),

            "average_retrieval_score": (
                self.safe_mean(
                    [
                        result[
                            "retrieval_score"
                        ]
                        for result in results
                    ]
                )
            ),

            "average_answer_relevance": (
                self.safe_mean(
                    [
                        result[
                            "answer_relevance"
                        ]
                        for result
                        in successful_results
                    ]
                )
            ),

            "average_accuracy": (
                self.safe_mean(
                    [
                        result["accuracy"]
                        for result
                        in successful_results
                    ]
                )
            ),

            "average_precision": (
                self.safe_mean(
                    [
                        result["precision"]
                        for result
                        in successful_results
                    ]
                )
            ),

            "average_recall": (
                self.safe_mean(
                    [
                        result["recall"]
                        for result
                        in successful_results
                    ]
                )
            ),

            "average_f1_score": (
                self.safe_mean(
                    [
                        result["f1_score"]
                        for result
                        in successful_results
                    ]
                )
            ),

            "average_retrieval_time": (
                self.safe_mean(
                    [
                        result[
                            "retrieval_time_seconds"
                        ]
                        for result in results
                    ],
                    digits=3
                )
            ),

            "average_llm_time": (
                self.safe_mean(
                    [
                        result[
                            "llm_time_seconds"
                        ]
                        for result in results
                    ],
                    digits=3
                )
            ),

            "average_total_time": (
                self.safe_mean(
                    [
                        result[
                            "total_time_seconds"
                        ]
                        for result in results
                    ],
                    digits=3
                )
            )
        }

        return {
            "results": results,
            "summary": summary
        }