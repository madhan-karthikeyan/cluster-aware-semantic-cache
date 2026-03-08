import os
import re


class Loader:

    def __init__(self, min_words=10):
        self.min_words = min_words

    # Public function
    def load_dataset(self, data_dir):

        documents = []
        labels = []

        for category in os.listdir(data_dir):

            category_path = os.path.join(data_dir, category)

            if not os.path.isdir(category_path):
                continue

            for filename in os.listdir(category_path):

                file_path = os.path.join(category_path, filename)

                try:
                    with open(file_path, "r", encoding="latin-1") as f:
                        text = f.read()

                    text = self._remove_headers(text)
                    text = self._remove_quotes(text)
                    text = self._clean_text(text)

                    if self._is_valid(text):
                        documents.append(text)
                        labels.append(category)

                except Exception:
                    continue

        return documents, labels

    # Remove email headers
    def _remove_headers(self, text):

        parts = text.split("\n\n", 1)

        if len(parts) > 1:
            return parts[1]

        return text

    # Remove quoted replies
    def _remove_quotes(self, text):

        lines = text.split("\n")

        cleaned_lines = [
            line for line in lines
            if not line.strip().startswith(">")
        ]

        return "\n".join(cleaned_lines)

    # Text cleaning
    def _clean_text(self, text):

        text = text.lower()

        text = re.sub(r"http\S+", " ", text)        # remove URLs
        text = re.sub(r"\S+@\S+", " ", text)        # remove emails
        text = re.sub(r"\d+", " ", text)            # remove numbers
        text = re.sub(r"[^\w\s]", " ", text)        # remove punctuation

        text = re.sub(r"\n+", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # Document quality filter
    def _is_valid(self, text):

        words = text.split()

        if len(words) < self.min_words:
            return False

        alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)

        if alpha_ratio < 0.6:
            return False

        return True