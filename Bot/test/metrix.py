"""
metrics.py
-----------------------------------
Evaluation Metrics

1. Accuracy
2. Precision
3. Recall
4. F1-Score
"""

import re


class EvaluationMetrics:

    # -------------------------------------
    # Normalize Text
    # -------------------------------------

    def normalize(self, text):

        text = text.lower()

        text = re.sub(r"[^a-z0-9 ]", " ", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # -------------------------------------
    # Tokenize
    # -------------------------------------

    def tokenize(self, text):

        return set(
            self.normalize(text).split()
        )

    # -------------------------------------
    # Evaluate
    # -------------------------------------

    def evaluate(
        self,
        expected_answer,
        generated_answer
    ):

        expected = self.tokenize(expected_answer)

        generated = self.tokenize(generated_answer)

        tp = len(expected & generated)

        fp = len(generated - expected)

        fn = len(expected - generated)

        if tp + fp == 0:
            precision = 0
        else:
            precision = tp / (tp + fp)

        if tp + fn == 0:
            recall = 0
        else:
            recall = tp / (tp + fn)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = (
                2 * precision * recall
            ) / (precision + recall)

        union = len(expected | generated)

        if union == 0:
            accuracy = 0
        else:
            accuracy = tp / union

        return {

            "TP": tp,
            "FP": fp,
            "FN": fn,

            "Accuracy": round(
                accuracy * 100,
                2
            ),

            "Precision": round(
                precision * 100,
                2
            ),

            "Recall": round(
                recall * 100,
                2
            ),

            "F1-Score": round(
                f1 * 100,
                2
            )

        }