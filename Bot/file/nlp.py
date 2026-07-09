import re
import spacy


class NLPProcessor:
    def __init__(self, model_name="en_core_web_sm"):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise OSError(
                f"spaCy model '{model_name}' not found.\n"
                f"Install it using:\n"
                f"python -m spacy download {model_name}"
            )

    # -------------------------------------------------
    # 1. Regex Cleaning
    # -------------------------------------------------

    def regex_clean(self, text):
        if not text:
            return ""

        text = str(text)

        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"\S+@\S+", " ", text)
        text = re.sub(r"\n+", " ", text)
        text = re.sub(r"\t+", " ", text)
        text = re.sub(r"[^A-Za-z0-9\s.,;:!?()-]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # -------------------------------------------------
    # 2. Tokenization
    # -------------------------------------------------

    def tokenize(self, text):
        doc = self.nlp(text)
        return [token.text for token in doc]

    # -------------------------------------------------
    # 3. Lemmatization
    # -------------------------------------------------

    def lemmatize(self, text):
        doc = self.nlp(text)
        return [
            token.lemma_
            for token in doc
            if not token.is_punct and not token.is_space
        ]

    # -------------------------------------------------
    # 4. Stopword Removal
    # -------------------------------------------------

    def remove_stopwords(self, text):
        doc = self.nlp(text)
        return [
            token.text
            for token in doc
            if not token.is_stop
            and not token.is_punct
            and not token.is_space
        ]

    # -------------------------------------------------
    # 5. Named Entity Recognition
    # -------------------------------------------------

    def extract_entities(self, text):
        doc = self.nlp(text)

        entities = []

        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "description": spacy.explain(ent.label_)
            })

        return entities

    # -------------------------------------------------
    # Full NLP Pipeline
    # -------------------------------------------------

    def process(self, text):
        cleaned_text = self.regex_clean(text)

        tokens = self.tokenize(cleaned_text)

        lemmas = self.lemmatize(cleaned_text)

        filtered_tokens = self.remove_stopwords(cleaned_text)

        entities = self.extract_entities(cleaned_text)

        processed_text = " ".join(filtered_tokens)

        return {
            "cleaned_text": cleaned_text,
            "tokens": tokens,
            "lemmas": lemmas,
            "filtered_tokens": filtered_tokens,
            "processed_text": processed_text,
            "entities": entities
        }