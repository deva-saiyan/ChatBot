from evaluation import ChatbotEvaluator
from test_qus import TEST_DATA


evaluator = ChatbotEvaluator(
    model_name="deepseek-r1:7b",
    top_k=1
)

evaluation = evaluator.evaluate_dataset(
    TEST_DATA
)

print("\nSummary")

for key, value in evaluation["summary"].items():
    print(f"{key}: {value}")


for result in evaluation["results"]:
    print("\n" + "-" * 60)

    print("Question:")
    print(result["question"])

    print("\nExpected Answer:")
    print(result["expected_answer"])

    if result["generation_success"]:
        print("\nGenerated Answer:")
        print(result["generated_answer"])

        print("\nAccuracy:", result["accuracy"])
        print("Precision:", result["precision"])
        print("Recall:", result["recall"])
        print("F1-Score:", result["f1_score"])
        print(
            "Answer Relevance:",
            result["answer_relevance"]
        )

    else:
        print("\nGeneration Failed:")
        print(result["generation_error"])

    print(
        "\nRetrieval Score:",
        result["retrieval_score"]
    )

    print(
        "Retrieval Time:",
        result["retrieval_time_seconds"]
    )

    print(
        "LLM Time:",
        result["llm_time_seconds"]
    )