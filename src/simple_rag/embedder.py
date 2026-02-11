import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._is_fit = False

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts)
        self._is_fit = True
        return matrix.toarray()

    def transform(self, texts: list[str]) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("Embedder must be fit before calling transform")
        matrix = self.vectorizer.transform(texts)
        return matrix.toarray()
